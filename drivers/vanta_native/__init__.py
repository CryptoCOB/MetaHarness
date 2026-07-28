"""Vanta-native driver — the canonical reference driver.

Direct connection to the Vanta cognitive pipeline without translation overhead.
This is the baseline for all driver conformance tests.
"""

from __future__ import annotations

import asyncio
import json
import logging
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Dict, List, Optional

from metaharness.core import UniversalHarnessDriver, DriverRegistry, SessionHandle, SessionCheckpoint
from metaharness.core.canonical.session import RuntimeId, RunPhase
from metaharness.core.canonical.turn import AgentTurn, AgentResult, ArtifactDescriptor
from metaharness.core.canonical.events import HarnessEvent, ToolCall, ToolResult, HarnessError
from metaharness.core.canonical.capabilities import (
    RuntimeCapabilities,
    CapabilityRecord,
    CAPABILITY_SESSIONS,
    CAPABILITY_RESUME,
    CAPABILITY_STREAMING,
    CAPABILITY_TOOL_CALLS,
    CAPABILITY_APPROVALS,
    CAPABILITY_MEMORY_HOOKS,
    CAPABILITY_PLANNING,
    CAPABILITY_CODE_EXECUTION,
    CAPABILITY_MULTI_TURN,
    CAPABILITY_CONCURRENT_TOOLS,
)
from metaharness.core.canonical.tools import CanonicalTool

logger = logging.getLogger("metaharness.driver.vanta")


class VantaNativeDriver(UniversalHarnessDriver):
    """Native Vanta driver — direct access to Vanta's cognitive pipeline.

    No translation overhead — this is the reference implementation.
    """

    def __init__(self, vanta_endpoint: Optional[str] = None, model: str = "vanta-native",
                 timeout_seconds: float = 120.0):
        self._live = vanta_endpoint is not None
        self._endpoint = (vanta_endpoint or "http://localhost:1234").rstrip("/")
        self._model = model
        self._timeout_seconds = timeout_seconds
        self._sessions: Dict[str, Any] = {}

    @property
    def runtime(self) -> RuntimeId:
        return RuntimeId.VANTA

    @property
    def driver_version(self) -> str:
        return "0.1.0"

    async def probe_capabilities(self) -> RuntimeCapabilities:
        """Vanta has all capabilities natively."""
        return RuntimeCapabilities(
            runtime=RuntimeId.VANTA,
            records=[
                CapabilityRecord(
                    capability=CAPABILITY_SESSIONS, supported=True, confidence=1.0, source="declared",
                ),
                CapabilityRecord(
                    capability=CAPABILITY_RESUME, supported=True, confidence=1.0, source="declared",
                ),
                CapabilityRecord(
                    capability=CAPABILITY_STREAMING, supported=True, confidence=1.0, source="declared",
                ),
                CapabilityRecord(
                    capability=CAPABILITY_TOOL_CALLS, supported=True, confidence=1.0, source="declared",
                    constraints={"parallel_calls": True, "approval_required_for": ["bash", "write"]},
                ),
                CapabilityRecord(
                    capability=CAPABILITY_APPROVALS, supported=True, confidence=1.0, source="declared",
                ),
                CapabilityRecord(
                    capability=CAPABILITY_MEMORY_HOOKS, supported=True, confidence=1.0, source="declared",
                ),
                CapabilityRecord(
                    capability=CAPABILITY_PLANNING, supported=True, confidence=1.0, source="declared",
                ),
                CapabilityRecord(
                    capability=CAPABILITY_CODE_EXECUTION, supported=True, confidence=1.0, source="declared",
                ),
                CapabilityRecord(
                    capability=CAPABILITY_MULTI_TURN, supported=True, confidence=1.0, source="declared",
                ),
                CapabilityRecord(
                    capability=CAPABILITY_CONCURRENT_TOOLS, supported=True, confidence=1.0, source="declared",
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
            runtime=RuntimeId.VANTA,
            native_session_id=session_id,
            metadata=options or {},
        )
        self._sessions[session_id] = {"handle": handle, "messages": []}
        return handle

    async def attach_session(self, session: SessionHandle) -> None:
        if session.session_id not in self._sessions:
            self._sessions[session.session_id] = {"handle": session, "messages": []}

    async def resume_session(self, session: SessionHandle) -> None:
        # Vanta sessions are naturally resumable
        await self.attach_session(session)

    async def render_turn(
        self,
        turn: AgentTurn,
        capabilities: RuntimeCapabilities,
    ) -> Dict[str, Any]:
        """Render to Vanta's native OpenAI-compatible API format."""
        messages = []
        for msg in turn.messages:
            entry = {"role": msg.role}
            if isinstance(msg.content, str):
                entry["content"] = msg.content
            elif msg.content:
                entry["content"] = msg.content
            if msg.tool_calls:
                entry["tool_calls"] = msg.tool_calls
            if msg.tool_call_id:
                entry["tool_call_id"] = msg.tool_call_id
            messages.append(entry)

        payload: Dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "stream": False,
            "max_tokens": turn.metadata.get("max_tokens", 256),
            "temperature": turn.metadata.get("temperature", 0.0),
            "cognitive_mode": turn.metadata.get("cognitive_mode", "disabled"),
        }
        if turn.tools:
            payload["tools"] = []
            for tool in turn.tools:
                binding = tool.bindings.get(self.runtime.value)
                native_name = binding.native_name if binding else tool.name
                schema = binding.native_schema if binding and binding.native_schema else tool.input_schema
                payload["tools"].append({
                    "type": "function",
                    "function": {
                        "name": native_name,
                        "description": tool.description,
                        "parameters": schema or {"type": "object", "properties": {}},
                    },
                })
            payload["tool_choice"] = turn.metadata.get("tool_choice", "auto")
        return payload

    async def run_turn(
        self,
        session: SessionHandle,
        turn: AgentTurn,
    ) -> AsyncIterator[HarnessEvent]:
        """Execute a turn against Vanta's inference endpoint."""
        from metaharness.core.canonical.turn import CanonicalMessage

        # Convert to Vanta-native format
        payload = await self.render_turn(turn, RuntimeCapabilities(runtime=RuntimeId.VANTA))

        yield HarnessEvent.status(phase=RunPhase.RENDERING, detail="Rendered Vanta-native format")

        # Emit plan if present (Vanta can plan)
        yield HarnessEvent.status(phase=RunPhase.EXECUTING, detail="Executing on Vanta runtime")

        if not self._live:
            yield HarnessEvent.text_delta("Vanta-native execution (simulated)")
            result = AgentResult(
                session_id=session.session_id,
                messages=[CanonicalMessage(role="assistant", content="Vanta-native execution complete")],
            )
            yield HarnessEvent.final(result.model_dump())
            return

        def post_completion() -> Dict[str, Any]:
            request = urllib.request.Request(
                f"{self._endpoint}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=self._timeout_seconds) as response:
                return json.loads(response.read().decode("utf-8"))

        try:
            response = await asyncio.to_thread(post_completion)
            message = response["choices"][0]["message"]
        except (KeyError, ValueError, urllib.error.URLError, TimeoutError) as exc:
            yield HarnessEvent.with_error(HarnessError(
                code="VANTA_ENDPOINT_ERROR",
                message=str(exc),
                recoverable=True,
            ))
            return

        tool_calls = message.get("tool_calls") or []
        for raw_call in tool_calls:
            function = raw_call.get("function") or {}
            arguments = function.get("arguments") or {}
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    arguments = {"_raw": arguments}
            native_name = function.get("name", "")
            canonical = next((
                tool for tool in turn.tools
                if (tool.bindings.get(self.runtime.value) and
                    tool.bindings[self.runtime.value].native_name == native_name)
                or tool.name == native_name
            ), None)
            yield HarnessEvent.with_tool_call(ToolCall(
                tool_call_id=raw_call.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                tool_name=native_name,
                arguments=arguments,
                canonical_tool_id=canonical.id if canonical else None,
            ))
        if tool_calls:
            return

        content = message.get("content") or ""
        if content:
            yield HarnessEvent.text_delta(content)
        result = AgentResult(
            session_id=session.session_id,
            messages=[CanonicalMessage(role="assistant", content=content)],
            metadata={"usage": response.get("usage", {})},
        )
        yield HarnessEvent.final(result.model_dump())

    async def destroy_session(self, session: SessionHandle) -> None:
        self._sessions.pop(session.session_id, None)

    async def checkpoint(
        self,
        session: SessionHandle,
    ) -> SessionCheckpoint:
        return SessionCheckpoint(
            session_id=session.session_id,
            metadata={"native_session_id": session.native_session_id},
        )

    async def restore(
        self,
        checkpoint: SessionCheckpoint,
    ) -> SessionHandle:
        return SessionHandle(
            session_id=checkpoint.session_id,
            runtime=RuntimeId.VANTA,
            native_session_id=checkpoint.metadata.get("native_session_id"),
        )
