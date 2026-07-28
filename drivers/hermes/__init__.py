"""Hermes driver — translates HIR turns into Hermes-native format.

Renders canonical turns into structured Prompts, Memory Items, and Tool Descriptors
as expected by the Hermes Agent runtime.
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Dict, List, Optional

from metaharness.core import UniversalHarnessDriver, SessionHandle, SessionCheckpoint
from metaharness.core.canonical.session import RuntimeId, RunPhase
from metaharness.core.canonical.turn import AgentTurn, AgentResult, CanonicalMessage
from metaharness.core.canonical.events import (
    HarnessEvent, ToolCall, ToolResult, HarnessError,
    PlanGraph, PlanPatch,
)
from metaharness.core.canonical.capabilities import (
    RuntimeCapabilities, CapabilityRecord,
    CAPABILITY_SESSIONS, CAPABILITY_RESUME, CAPABILITY_STREAMING,
    CAPABILITY_TOOL_CALLS, CAPABILITY_APPROVALS, CAPABILITY_SUBAGENTS,
    CAPABILITY_ATTACHMENTS, CAPABILITY_MEMORY_HOOKS,
    CAPABILITY_PLANNING, CAPABILITY_MULTI_TURN, CAPABILITY_CONCURRENT_TOOLS,
)
from metaharness.core.canonical.memory import MemoryItem

logger = logging.getLogger("metaharness.driver.hermes")


class HermesDriver(UniversalHarnessDriver):
    """Hermes Agent driver.

    Translates canonical HIR turns into Hermes Agent native formats:
    - Memory items are rendered as system-prompt context
    - Tools are bound to Hermes tool names
    - Messages use OpenAI-compatible format
    """

    def __init__(
        self,
        hermes_endpoint: Optional[str] = None,
        strategy: str = "xml_memory",
    ):
        self._endpoint = hermes_endpoint or "http://localhost:8000"
        self._strategy = strategy  # render strategy selected by MetaHarness learning
        self._sessions: Dict[str, Any] = {}

    @property
    def runtime(self) -> RuntimeId:
        return RuntimeId.HERMES

    @property
    def driver_version(self) -> str:
        return "0.1.0"

    async def probe_capabilities(self) -> RuntimeCapabilities:
        return RuntimeCapabilities(
            runtime=RuntimeId.HERMES,
            records=[
                CapabilityRecord(
                    capability=CAPABILITY_SESSIONS, supported=True, confidence=0.99, source="declared",
                ),
                CapabilityRecord(
                    capability=CAPABILITY_RESUME, supported=True, confidence=0.95, source="declared",
                ),
                CapabilityRecord(
                    capability=CAPABILITY_STREAMING, supported=True, confidence=1.0, source="declared",
                ),
                CapabilityRecord(
                    capability=CAPABILITY_TOOL_CALLS, supported=True, confidence=0.99, source="declared",
                    constraints={"approval_required_for": ["terminal", "write_file"]},
                ),
                CapabilityRecord(
                    capability=CAPABILITY_APPROVALS, supported=True, confidence=0.9, source="declared",
                ),
                CapabilityRecord(
                    capability=CAPABILITY_SUBAGENTS, supported=True, confidence=0.95, source="declared",
                ),
                CapabilityRecord(
                    capability=CAPABILITY_ATTACHMENTS, supported=True, confidence=1.0, source="declared",
                ),
                CapabilityRecord(
                    capability=CAPABILITY_MEMORY_HOOKS, supported=True, confidence=0.9, source="declared",
                ),
                CapabilityRecord(
                    capability=CAPABILITY_PLANNING, supported=True, confidence=0.8, source="declared",
                ),
                CapabilityRecord(
                    capability=CAPABILITY_MULTI_TURN, supported=True, confidence=1.0, source="declared",
                ),
                CapabilityRecord(
                    capability=CAPABILITY_CONCURRENT_TOOLS, supported=True, confidence=0.8, source="declared",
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
            runtime=RuntimeId.HERMES,
            native_session_id=session_id,
        )
        self._sessions[session_id] = {"handle": handle, "messages": [], "memory": []}
        return handle

    async def attach_session(self, session: SessionHandle) -> None:
        if session.session_id not in self._sessions:
            self._sessions[session.session_id] = {"handle": session, "messages": []}

    async def resume_session(self, session: SessionHandle) -> None:
        await self.attach_session(session)

    async def render_turn(
        self,
        turn: AgentTurn,
        capabilities: RuntimeCapabilities,
    ) -> Dict[str, Any]:
        """Render a canonical turn to Hermes-native format.

        Hermes uses:
        - OpenAI-compatible message format
        - Memory items injected as system-level context
        - Tools as function definitions
        """
        messages = []

        # Build system message with policy and memory
        system_parts = [f"Execution policy: {turn.policy.permission_mode}"]
        if turn.memory:
            system_parts.append("Memory context:")
            for item in turn.memory:
                system_parts.append(f"  [{item.kind}] {item.content[:200]}")

        messages.append({
            "role": "system",
            "content": "\n".join(system_parts),
        })

        # Convert canonical messages
        for msg in turn.messages:
            entry = {"role": msg.role}
            if isinstance(msg.content, str):
                entry["content"] = msg.content
            elif msg.content:
                entry["content"] = json.dumps(msg.content)
            if msg.tool_calls:
                entry["tool_calls"] = msg.tool_calls
            if msg.tool_call_id:
                entry["tool_call_id"] = msg.tool_call_id
            messages.append(entry)

        # Convert tools to OpenAI function definitions
        tools = []
        for tool in turn.tools:
            binding = tool.bindings.get("hermes")
            tools.append({
                "type": "function",
                "function": {
                    "name": binding.native_name if binding else tool.name,
                    "description": tool.description,
                    "parameters": tool.input_schema or {"type": "object", "properties": {}},
                },
            })

        return {
            "messages": messages,
            "tools": tools if tools else None,
            "stream": True,
        }

    async def run_turn(
        self,
        session: SessionHandle,
        turn: AgentTurn,
    ) -> AsyncIterator[HarnessEvent]:
        """Execute a turn through Hermes Agent."""
        payload = await self.render_turn(turn, await self.probe_capabilities())

        yield HarnessEvent.status(phase=RunPhase.RENDERING, detail="Rendered to Hermes format")
        yield HarnessEvent.status(phase=RunPhase.EXECUTING, detail=f"Executing on Hermes ({self._strategy})")

        # In production, this would call the Hermes API.
        # Yield placeholder events for the execution.
        yield HarnessEvent.text_delta("Hermes execution (simulated)")

        # Emit final result
        result = AgentResult(
            session_id=session.session_id,
            messages=[
                CanonicalMessage(
                    role="assistant",
                    content="Hermes execution complete",
                )
            ],
        )
        yield HarnessEvent.final(result.model_dump())

    async def destroy_session(self, session: SessionHandle) -> None:
        self._sessions.pop(session.session_id, None)

    @property
    def strategy(self) -> str:
        return self._strategy

    @strategy.setter
    def strategy(self, value: str) -> None:
        self._strategy = value
