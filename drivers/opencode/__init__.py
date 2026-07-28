"""OpenCode driver — translates HIR turns into OpenCode-native task format.

OpenCode is optimized for coding tasks and shell execution.
Renders canonical turns into task definitions with file-scoped context.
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
    HarnessEvent, ToolCall, ToolResult, HarnessError,
    PlanGraph,
)
from metaharness.core.canonical.capabilities import (
    RuntimeCapabilities, CapabilityRecord,
    CAPABILITY_SESSIONS, CAPABILITY_TOOL_CALLS, CAPABILITY_CODE_EXECUTION,
    CAPABILITY_CONCURRENT_TOOLS,
)
from metaharness.core.canonical.memory import MemoryItem

logger = logging.getLogger("metaharness.driver.opencode")


class OpenCodeDriver(UniversalHarnessDriver):
    """OpenCode driver — optimized for coding and shell tasks.

    OpenCode uses a task-file format with:
    - Instructions as the primary goal
    - File paths for context
    - Shell commands for execution
    """

    def __init__(self, opencode_endpoint: Optional[str] = None):
        self._endpoint = opencode_endpoint or "http://localhost:8080"
        self._sessions: Dict[str, Any] = {}

    @property
    def runtime(self) -> RuntimeId:
        return RuntimeId.OPENCODE

    @property
    def driver_version(self) -> str:
        return "0.1.0"

    async def probe_capabilities(self) -> RuntimeCapabilities:
        return RuntimeCapabilities(
            runtime=RuntimeId.OPENCODE,
            records=[
                CapabilityRecord(
                    capability=CAPABILITY_SESSIONS, supported=True, confidence=1.0, source="declared",
                ),
                CapabilityRecord(
                    capability=CAPABILITY_TOOL_CALLS, supported=True, confidence=1.0, source="declared",
                    constraints={
                        "approval_required_for": ["bash"],
                    },
                ),
                CapabilityRecord(
                    capability=CAPABILITY_CODE_EXECUTION, supported=True, confidence=1.0, source="declared",
                    constraints={"sandbox_exec": True},
                ),
                CapabilityRecord(
                    capability=CAPABILITY_CONCURRENT_TOOLS, supported=True, confidence=0.9, source="declared",
                ),
                CapabilityRecord(
                    capability="read", supported=True, confidence=1.0, source="declared",
                ),
                CapabilityRecord(
                    capability="write", supported=True, confidence=1.0, source="declared",
                ),
                CapabilityRecord(
                    capability="git", supported=True, confidence=0.95, source="declared",
                ),
                CapabilityRecord(
                    capability="web_search", supported=True, confidence=0.8, source="declared",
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
            runtime=RuntimeId.OPENCODE,
            native_session_id=session_id,
        )
        self._sessions[session_id] = {"handle": handle, "artifacts": []}
        return handle

    async def attach_session(self, session: SessionHandle) -> None:
        if session.session_id not in self._sessions:
            self._sessions[session.session_id] = {"handle": session, "artifacts": []}

    async def resume_session(self, session: SessionHandle) -> None:
        await self.attach_session(session)

    async def render_turn(
        self,
        turn: AgentTurn,
        capabilities: RuntimeCapabilities,
    ) -> Dict[str, Any]:
        """Render to OpenCode-native task format.

        OpenCode expects:
        - A task file with instructions
        - File paths as context
        - Shell commands for execution
        """
        # Extract the primary instruction from user messages
        instruction = ""
        for msg in turn.messages:
            if msg.role == "user" and isinstance(msg.content, str):
                instruction = msg.content
                break

        # Build context from files and memory
        context_parts = []
        for f in turn.files:
            context_parts.append(f"File: {f.path}")
        for mem in turn.memory:
            context_parts.append(f"Context: {mem.content[:200]}")

        return {
            "task": instruction,
            "context": context_parts,
            "policy": {
                "permission_mode": turn.policy.permission_mode,
                "filesystem": {
                    "readable": turn.policy.filesystem.readable_roots,
                    "writable": turn.policy.filesystem.writable_roots,
                },
            },
        }

    async def run_turn(
        self,
        session: SessionHandle,
        turn: AgentTurn,
    ) -> AsyncIterator[HarnessEvent]:
        """Execute a turn through OpenCode."""
        yield HarnessEvent.status(phase=RunPhase.RENDERING, detail="Rendered to OpenCode task format")
        yield HarnessEvent.status(phase=RunPhase.EXECUTING, detail="Executing on OpenCode")

        yield HarnessEvent.text_delta("OpenCode execution (simulated)")

        result = AgentResult(
            session_id=session.session_id,
            messages=[CanonicalMessage(role="assistant", content="OpenCode execution complete")],
        )
        yield HarnessEvent.final(result.model_dump())

    async def destroy_session(self, session: SessionHandle) -> None:
        self._sessions.pop(session.session_id, None)

    async def approve(
        self,
        session: SessionHandle,
        request_id: str,
        decision: str,
    ) -> None:
        """OpenCode supports approval for bash commands."""
        logger.info(f"OpenCode approval: {request_id} → {decision}")
