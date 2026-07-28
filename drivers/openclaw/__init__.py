"""OpenClaw driver — controlled execution via sandboxed runtime.

OpenClaw provides controlled, prepared, sandboxed execution.
All filesystem and network access is mediated through pre-configured leases.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from typing import Any, AsyncIterator, Dict, List, Optional

from metaharness.core import UniversalHarnessDriver, SessionHandle, SessionCheckpoint
from metaharness.core.canonical.session import RuntimeId, RunPhase
from metaharness.core.canonical.turn import AgentTurn, AgentResult, CanonicalMessage
from metaharness.core.canonical.events import (
    HarnessEvent, HarnessError, PlanGraph,
)
from metaharness.core.canonical.capabilities import (
    RuntimeCapabilities, CapabilityRecord,
    CAPABILITY_SESSIONS, CAPABILITY_TOOL_CALLS, CAPABILITY_SANDBOX,
    CAPABILITY_CODE_EXECUTION,
)
from metaharness.core.canonical.memory import MemoryItem

logger = logging.getLogger("metaharness.driver.openclaw")


class OpenClawDriver(UniversalHarnessDriver):
    """OpenClaw driver — controlled sandboxed execution.

    OpenClaw prepares a controlled execution environment with:
    - Pre-configured filesystem leases
    - Network access controlled through domain allowlists
    - Sandboxed shell and code execution
    - No persistent memory between sessions
    """

    def __init__(self, openclaw_endpoint: Optional[str] = None):
        self._endpoint = openclaw_endpoint or "http://localhost:9090"
        self._sessions: Dict[str, Any] = {}

    @property
    def runtime(self) -> RuntimeId:
        return RuntimeId.OPENCLAW

    @property
    def driver_version(self) -> str:
        return "0.1.0"

    async def probe_capabilities(self) -> RuntimeCapabilities:
        return RuntimeCapabilities(
            runtime=RuntimeId.OPENCLAW,
            records=[
                CapabilityRecord(
                    capability=CAPABILITY_SESSIONS, supported=True, confidence=1.0, source="declared",
                ),
                CapabilityRecord(
                    capability=CAPABILITY_TOOL_CALLS, supported=True, confidence=0.9, source="declared",
                ),
                CapabilityRecord(
                    capability=CAPABILITY_SANDBOX, supported=True, confidence=1.0, source="declared",
                    constraints={
                        "filesystem_isolation": True,
                        "network_controlled": True,
                        "process_isolation": True,
                    },
                ),
                CapabilityRecord(
                    capability=CAPABILITY_CODE_EXECUTION, supported=True, confidence=1.0, source="declared",
                    constraints={"sandbox_only": True},
                ),
                CapabilityRecord(
                    capability="filesystem_read", supported=True, confidence=1.0, source="declared",
                ),
                CapabilityRecord(
                    capability="filesystem_write", supported=True, confidence=1.0, source="declared",
                    constraints={"lease_required": True},
                ),
            ],
        )

    async def create_session(
        self,
        options: Optional[Dict[str, Any]] = None,
    ) -> SessionHandle:
        session_id = uuid.uuid4().hex
        handle = SessionHandle(
            session_id=session_id,
            runtime=RuntimeId.OPENCLAW,
            native_session_id=session_id,
        )
        self._sessions[session_id] = {"handle": handle, "leases": []}
        return handle

    async def attach_session(self, session: SessionHandle) -> None:
        if session.session_id not in self._sessions:
            self._sessions[session.session_id] = {"handle": session, "leases": []}

    async def resume_session(self, session: SessionHandle) -> None:
        # OpenClaw does not support resume — create new
        raise NotImplementedError("OpenClaw does not support session resume")

    async def render_turn(
        self,
        turn: AgentTurn,
        capabilities: RuntimeCapabilities,
    ) -> Dict[str, Any]:
        """Render to OpenClaw-controlled execution format."""
        instruction = ""
        for msg in turn.messages:
            if msg.role == "user" and isinstance(msg.content, str):
                instruction = msg.content
                break

        # Map canonical tools to OpenClaw bindings
        allowed_actions = []
        for tool in turn.tools:
            binding = tool.bindings.get("openclaw")
            if binding:
                allowed_actions.append(binding.native_name)

        return {
            "instruction": instruction,
            "allowed_actions": allowed_actions,
            "filesystem": {
                "readable": turn.policy.filesystem.readable_roots,
                "writable": turn.policy.filesystem.writable_roots,
            },
            "network": {
                "enabled": turn.policy.network.enabled,
                "allowed_domains": turn.policy.network.allowed_domains,
            },
        }

    async def run_turn(
        self,
        session: SessionHandle,
        turn: AgentTurn,
    ) -> AsyncIterator[HarnessEvent]:
        """Execute a turn through OpenClaw."""
        yield HarnessEvent.status(phase=RunPhase.INITIALIZING, detail="Preparing OpenClaw sandbox")
        yield HarnessEvent.status(phase=RunPhase.RENDERING, detail="Rendered to OpenClaw controlled format")
        yield HarnessEvent.status(phase=RunPhase.EXECUTING, detail="Executing in sandbox")

        yield HarnessEvent.text_delta("OpenClaw sandbox execution (simulated)")

        result = AgentResult(
            session_id=session.session_id,
            messages=[CanonicalMessage(role="assistant", content="OpenClaw execution complete")],
        )
        yield HarnessEvent.final(result.model_dump())

    async def destroy_session(self, session: SessionHandle) -> None:
        self._sessions.pop(session.session_id, None)
