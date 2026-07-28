"""MetaHarness — runtime-neutral agent operating system.

Vanta owns cognition and memory.
The MetaHarness owns orchestration and translation.
Drivers own runtime-specific mechanics.
Backends execute turns.
Policy remains host-controlled.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import time
from datetime import datetime, timezone
from typing import Any, AsyncIterable, AsyncIterator, Dict, List, Optional

from metaharness.core.canonical.session import RuntimeId, SessionHandle, TraceContext, RunPhase
from metaharness.core.canonical.turn import AgentTurn, AgentResult, HarnessIR
from metaharness.core.canonical.events import (
    ApprovalRequest,
    HarnessEvent,
    HarnessError,
    ToolResult,
)
from metaharness.core.canonical.turn import CanonicalMessage
from metaharness.core.canonical.capabilities import (
    CapabilityGraph,
    RuntimeCapabilities,
)
from metaharness.core.canonical.router import RuntimeRouter, RoutingDecision
from metaharness.core.canonical.policy import ExecutionPolicy
from metaharness.core.canonical.memory import MemoryItem
from metaharness.core.canonical.tools import CanonicalTool
from metaharness.core import (
    UniversalHarnessDriver,
    DriverRegistry,
)
from metaharness.core.event_bus import EventBus
from metaharness.core.policy_kernel_v2 import PolicyKernelV2
from metaharness.core.canonical.policy_v2 import ExecutionPolicy as ExecutionPolicyV2
from metaharness.tools.registry import ToolRegistry, ApprovalManager

logger = logging.getLogger("metaharness")


class MetaHarness:
    """The MetaHarness — runtime-neutral agent operating system.

    Core responsibilities:
    1. Select the runtime based on task capability
    2. Translate canonical turns into native formats via drivers
    3. Observe results and update capability graph
    4. Record failures and adapt strategies
    5. Share successful trajectories through UBLT
    """

    def __init__(
        self,
        drivers: Optional[DriverRegistry] = None,
        capabilities: Optional[CapabilityGraph] = None,
        router: Optional[RuntimeRouter] = None,
        policy_kernel: Optional[PolicyKernelV2] = None,
        event_bus: Optional[EventBus] = None,
        tool_registry: Optional[ToolRegistry] = None,
        approval_manager: Optional[ApprovalManager] = None,
    ):
        self.drivers = drivers or DriverRegistry()
        self.capabilities = capabilities or CapabilityGraph()
        self.router = router or RuntimeRouter()
        self.policy_kernel = policy_kernel or PolicyKernelV2()
        self.event_bus = event_bus or EventBus()
        self.tool_registry = tool_registry or ToolRegistry()
        self.approval_manager = approval_manager or ApprovalManager()
        self._sessions: Dict[str, SessionHandle] = {}

    # ─── Driver management ───────────────────────────────────────────────

    async def register_driver(self, driver: UniversalHarnessDriver) -> None:
        """Register a driver and probe its capabilities."""
        self.drivers.register(driver)

        # Probe capabilities at registration
        try:
            caps = await driver.probe_capabilities()
            self.capabilities.register(caps)
            logger.info(
                f"Registered driver {driver.runtime} v{driver.driver_version} "
                f"with {len(caps.records)} capabilities"
            )
        except Exception as e:
            logger.warning(
                f"Capability probe failed for {driver.runtime}: {e}. "
                "Using declared capabilities only."
            )
            # Register with minimal declared capabilities
            self.capabilities.register(
                RuntimeCapabilities(runtime=driver.runtime)
            )

    # ─── Runtime selection ───────────────────────────────────────────────

    async def select_runtime(
        self,
        turn: AgentTurn,
        runtime_override: Optional[RuntimeId] = None,
    ) -> RoutingDecision:
        """Select the best runtime for a turn."""
        if runtime_override:
            return RoutingDecision(
                runtime=runtime_override,
                score=1.0,
                confidence=1.0,
                reasoning=f"Runtime overridden to {runtime_override.value}",
            )

        # Build task description from messages
        task_text = " ".join(
            str(m.content)[:200] for m in turn.messages if m.content
        )

        return self.router.route(task_text, self.capabilities)

    # ─── Core execution ──────────────────────────────────────────────────

    async def run(
        self,
        turn: AgentTurn,
        runtime_override: Optional[RuntimeId] = None,
    ) -> AsyncIterator[HarnessEvent]:
        """Execute a turn through the MetaHarness.

        This is the primary execution path:
        1. Select runtime
        2. Get driver
        3. Apply policy
        4. Create session
        5. Execute
        6. Collect events
        """
        # 1. Select runtime
        routing = await self.select_runtime(turn, runtime_override)
        runtime = routing.runtime

        yield HarnessEvent.status(
            phase=RunPhase.INITIALIZING,
            detail=f"Selected runtime: {runtime.value} (score={routing.score:.2f})",
        )

        # 2. Get driver
        driver = self.drivers.get(runtime)
        if driver is None:
            yield HarnessEvent.with_error(
                error=HarnessError(
                    code="DRIVER_NOT_FOUND",
                    message=f"No driver registered for runtime '{runtime.value}'",
                )
            )
            return

        # 3. Compose host, driver, and turn policies through the v2 lattice.
        requested_policy = ExecutionPolicyV2.model_validate(turn.policy.model_dump())
        effective_policy = self.policy_kernel.get_effective_policy(
            runtime.value, requested_policy
        )

        # 4. Pre-filter exposed tools and record signed authorization decisions.
        allowed_tools: List[CanonicalTool] = []
        for tool in turn.tools:
            decision = self.policy_kernel.check_tool(
                tool, effective_policy, session_id=turn.session_id
            )
            if decision.allowed:
                allowed_tools.append(tool)
            else:
                yield HarnessEvent.warning(
                    "TOOL_BLOCKED",
                    f"Tool '{tool.name}' blocked by policy: {decision.reason}",
                )
        turn.tools = allowed_tools

        # 5. Create session.
        session = await driver.create_session()
        self._sessions[session.session_id] = session
        self.event_bus.set_run_id(session.session_id)
        yield HarnessEvent.run_started(session.session_id)

        steps = 0
        started = time.monotonic()
        try:
            # 6. Model → tool → result → continuation, bounded by host policy.
            while True:
                limit = self.policy_kernel.check_limit(
                    {"steps": steps}, effective_policy,
                    session_id=turn.session_id,
                )
                elapsed_ms = (time.monotonic() - started) * 1000
                if not limit.allowed or elapsed_ms >= effective_policy.limits.timeout_ms:
                    reason = limit.reason or f"Timeout ({effective_policy.limits.timeout_ms} ms) exceeded"
                    yield HarnessEvent.warning("LIMIT_EXCEEDED", reason)
                    return

                steps += 1
                tool_calls = []
                final_event = None
                async for event in driver.run_turn(session, turn):
                    if event.type == "tool-call" and event.tool_call is not None:
                        tool_calls.append(event.tool_call)
                    elif event.type == "final":
                        final_event = event
                    yield event

                if not tool_calls:
                    if final_event is None:
                        yield HarnessEvent.with_error(HarnessError(
                            code="DRIVER_PROTOCOL_ERROR",
                            message="Driver produced neither a tool call nor a final result",
                        ))
                    return

                for call in tool_calls:
                    tool = next((candidate for candidate in turn.tools if (
                        candidate.id == call.canonical_tool_id
                        or candidate.name == call.canonical_tool_id
                        or candidate.id == call.tool_name
                        or candidate.name == call.tool_name
                        or self.tool_registry.resolve_native_name(candidate.name, runtime) == call.tool_name
                    )), None)
                    if tool is None:
                        yield HarnessEvent.warning(
                            "TOOL_NOT_EXPOSED", f"Tool '{call.tool_name}' was not exposed to this turn"
                        )
                        return

                    tenant = call.arguments.get("tenant_id") or call.arguments.get("tenant")
                    allowed_tenants = effective_policy.memory.allowed_tenants
                    if tenant and allowed_tenants and tenant not in allowed_tenants:
                        yield HarnessEvent.warning(
                            "TENANT_BLOCKED", f"Tenant '{tenant}' is outside the allowed tenant boundary"
                        )
                        return

                    approval_required = (
                        tool.requires_approval
                        or effective_policy.effective_tool_approval(tool.id)
                        or effective_policy.effective_tool_approval(tool.name)
                    )
                    approval = self.approval_manager.request_pending(call.tool_call_id)
                    if approval_required and not (approval and approval.approved):
                        yield HarnessEvent(
                            type="approval-request",
                            approval_request=ApprovalRequest(
                                request_id=call.tool_call_id,
                                tool_name=tool.name,
                                arguments=call.arguments,
                                reason="Tool contract or effective policy requires explicit approval",
                                requester="metaharness",
                            ),
                        )
                        return

                    executor = self.tool_registry.get_executor(tool.id)
                    if executor is None:
                        yield HarnessEvent.warning(
                            "TOOL_EXECUTOR_MISSING", f"No host executor is bound for '{tool.id}'"
                        )
                        return

                    tool_started = time.monotonic()
                    error = None
                    result: Any = None
                    try:
                        result = executor(call.arguments)
                        if inspect.isawaitable(result):
                            result = await result
                    except Exception as exc:
                        error = str(exc)
                    duration_ms = (time.monotonic() - tool_started) * 1000
                    tool_result = ToolResult(
                        tool_call_id=call.tool_call_id,
                        tool_name=tool.name,
                        result=result,
                        error=error,
                        duration_ms=duration_ms,
                    )
                    yield HarnessEvent.with_tool_result(tool_result)
                    self.capabilities.update_observation(
                        runtime, "tool-calls", success=error is None,
                        latency_ms=duration_ms,
                    )
                    turn.messages.append(CanonicalMessage(
                        role="assistant",
                        content="",
                        tool_calls=[{
                            "id": call.tool_call_id,
                            "type": "function",
                            "function": {
                                "name": call.tool_name,
                                "arguments": json.dumps(call.arguments, sort_keys=True),
                            },
                        }],
                    ))
                    turn.messages.append(CanonicalMessage(
                        role="tool",
                        name=call.tool_name,
                        tool_call_id=call.tool_call_id,
                        content=json.dumps(
                            {"result": result, "error": error}, default=str, sort_keys=True
                        ),
                    ))
                    # A forced initial call must not force endless calls after observation.
                    turn.metadata["tool_choice"] = "auto"
        finally:
            await driver.destroy_session(session)

    # ─── Session management ──────────────────────────────────────────────

    def get_session(self, session_id: str) -> Optional[SessionHandle]:
        return self._sessions.get(session_id)

    def list_sessions(self) -> List[SessionHandle]:
        return list(self._sessions.values())

    # ─── Evaluation ──────────────────────────────────────────────────────

    async def evaluate_driver(
        self,
        runtime: RuntimeId,
        suite_id: str,
    ) -> Dict[str, Any]:
        """Evaluate a driver against a conformance suite."""
        driver = self.drivers.get(runtime)
        if driver is None:
            return {"error": f"Driver '{runtime}' not found"}

        results = {
            "runtime": runtime.value,
            "suite": suite_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "tests": [],
        }

        # Basic session lifecycle test
        try:
            session = await driver.create_session()
            caps = await driver.probe_capabilities()
            await driver.destroy_session(session)
            results["tests"].append({
                "name": "session-lifecycle",
                "passed": True,
                "capabilities": len(caps.records),
            })
        except Exception as e:
            results["tests"].append({
                "name": "session-lifecycle",
                "passed": False,
                "error": str(e),
            })

        return results

    # ─── Status ──────────────────────────────────────────────────────────

    def get_status(self) -> Dict[str, Any]:
        """Get MetaHarness status."""
        return {
            "schema_version": "vanta.hir.v1",
            "drivers": {
                rid.value: {"version": d.driver_version}
                for rid, d in self.drivers._drivers.items()
            },
            "capabilities": {
                rid: len(rc.records)
                for rid, rc in self.capabilities.runtimes.items()
            },
            "sessions": len(self._sessions),
            "tools": self.tool_registry.count,
            "event_bus": self.event_bus.get_stats(),
        }
