"""Enhanced session state machine with explicit states and transitions.

States:
  CREATED → ACTIVE → WAITING_APPROVAL
  ACTIVE → CHECKPOINTING → CHECKPOINTED → MIGRATING → RESTORING → ACTIVE
  ACTIVE → FAILED → CHECKPOINTED
  ACTIVE → DESTROYED
  CHECKPOINTED → DESTROYED

Invalid transitions fail closed.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Set

from pydantic import BaseModel, Field

from metaharness.core.canonical.session import RuntimeId, RunPhase, TraceContext


class SessionState(str, Enum):
    """Explicit session lifecycle states."""
    CREATED = "created"
    ACTIVE = "active"
    WAITING_APPROVAL = "waiting_approval"
    CHECKPOINTING = "checkpointing"
    CHECKPOINTED = "checkpointed"
    MIGRATING = "migrating"
    RESTORING = "restoring"
    FAILED = "failed"
    DESTROYED = "destroyed"


# ─── State machine ────────────────────────────────────────────────────────────

# Valid transitions: from_state -> {to_state, ...}
VALID_TRANSITIONS: Dict[SessionState, Set[SessionState]] = {
    SessionState.CREATED: {SessionState.ACTIVE, SessionState.FAILED, SessionState.DESTROYED},
    SessionState.ACTIVE: {
        SessionState.ACTIVE,
        SessionState.WAITING_APPROVAL,
        SessionState.CHECKPOINTING,
        SessionState.FAILED,
        SessionState.DESTROYED,
    },
    SessionState.WAITING_APPROVAL: {SessionState.ACTIVE, SessionState.FAILED, SessionState.DESTROYED},
    SessionState.CHECKPOINTING: {SessionState.CHECKPOINTED, SessionState.FAILED},
    SessionState.CHECKPOINTED: {
        SessionState.RESTORING,
        SessionState.MIGRATING,
        SessionState.DESTROYED,
        SessionState.FAILED,
    },
    SessionState.MIGRATING: {SessionState.RESTORING, SessionState.FAILED, SessionState.DESTROYED},
    SessionState.RESTORING: {SessionState.ACTIVE, SessionState.FAILED},
    SessionState.FAILED: {SessionState.CHECKPOINTED, SessionState.DESTROYED},
    SessionState.DESTROYED: set(),  # Terminal state
}


class InvalidTransitionError(Exception):
    """Raised when an invalid session state transition is attempted."""
    def __init__(self, from_state: SessionState, to_state: SessionState):
        self.from_state = from_state
        self.to_state = to_state
        super().__init__(f"Invalid transition: {from_state.value} → {to_state.value}")


# ─── Canonical checkpoint ─────────────────────────────────────────────────────


class PendingTool(BaseModel):
    """A tool call that is pending or in-flight."""
    tool_call_id: str
    tool_name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)
    status: str = "pending"  # "pending" | "approved" | "denied" | "executing" | "completed"
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class CompletedTool(BaseModel):
    """A completed tool call with result."""
    tool_call_id: str
    tool_name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)
    result: Any = None
    error: Optional[str] = None
    duration_ms: Optional[float] = None
    approved: bool = True
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class CanonicalCheckpoint(BaseModel):
    """Full canonical session checkpoint for cross-runtime migration."""
    schema_version: str = "vanta.checkpoint.v1"
    checkpoint_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    session_id: str
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    # Session state
    messages: List[Dict[str, Any]] = Field(default_factory=list)
    plan: Dict[str, Any] = Field(default_factory=dict)
    pending_tools: List[PendingTool] = Field(default_factory=list)
    completed_tools: List[CompletedTool] = Field(default_factory=list)

    # Policy
    effective_policy: Dict[str, Any] = Field(default_factory=dict)

    # Memory
    memory_references: List[str] = Field(default_factory=list)
    memory_items: List[Dict[str, Any]] = Field(default_factory=list)

    # Artifacts
    artifacts: List[Dict[str, Any]] = Field(default_factory=list)

    # Runtime provenance
    runtime_provenance: Dict[str, Any] = Field(default_factory=dict)

    # Trace
    trace_cursor: int = 0
    trace: Optional[TraceContext] = None


# ─── Session state machine ────────────────────────────────────────────────────


class SessionEntry(BaseModel):
    """Internal session state with full metadata."""
    session_id: str
    runtime: RuntimeId
    native_session_id: Optional[str] = None
    state: SessionState = SessionState.CREATED
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    transitions: List[Dict[str, Any]] = Field(default_factory=list)
    checkpoint: Optional[CanonicalCheckpoint] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class SessionStateMachine:
    """Enforces session lifecycle state transitions.

    Every session follows:
      CREATED → ACTIVE → ... → DESTROYED

    Invalid transitions fail closed (raise InvalidTransitionError).
    """

    def __init__(self):
        self._sessions: Dict[str, SessionEntry] = {}

    def create(self, runtime: RuntimeId, native_session_id: Optional[str] = None) -> SessionEntry:
        """Create a new session in CREATED state."""
        entry = SessionEntry(
            session_id=uuid.uuid4().hex,
            runtime=runtime,
            native_session_id=native_session_id,
            state=SessionState.CREATED,
        )
        self._sessions[entry.session_id] = entry
        self._record_transition(entry, SessionState.CREATED, "created")
        return entry

    def transition(self, session_id: str, to_state: SessionState, reason: str = "") -> SessionEntry:
        """Transition a session to a new state. Raises InvalidTransitionError if invalid."""
        entry = self._sessions.get(session_id)
        if entry is None:
            raise KeyError(f"Session not found: {session_id}")

        from_state = entry.state

        if to_state not in VALID_TRANSITIONS.get(from_state, set()):
            raise InvalidTransitionError(from_state, to_state)

        entry.state = to_state
        entry.updated_at = datetime.now(timezone.utc).isoformat()
        self._record_transition(entry, to_state, reason)

        return entry

    def get(self, session_id: str) -> Optional[SessionEntry]:
        return self._sessions.get(session_id)

    def list_active(self) -> List[SessionEntry]:
        return [
            s for s in self._sessions.values()
            if s.state not in (SessionState.DESTROYED, SessionState.FAILED)
        ]

    def list_by_state(self, state: SessionState) -> List[SessionEntry]:
        return [s for s in self._sessions.values() if s.state == state]

    def _record_transition(self, entry: SessionEntry, to_state: SessionState, reason: str) -> None:
        entry.transitions.append({
            "from": entry.transitions[-1]["to"] if entry.transitions else None,
            "to": to_state.value,
            "reason": reason,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })

    def create_checkpoint(self, session_id: str) -> CanonicalCheckpoint:
        """Create a canonical checkpoint from a session."""
        entry = self.get(session_id)
        if entry is None:
            raise KeyError(f"Session not found: {session_id}")

        checkpoint = CanonicalCheckpoint(
            session_id=session_id,
        )
        entry.checkpoint = checkpoint
        return checkpoint

    def get_stats(self) -> Dict[str, Any]:
        states: Dict[str, int] = {}
        for s in self._sessions.values():
            states[s.state.value] = states.get(s.state.value, 0) + 1
        return {
            "total": len(self._sessions),
            "by_state": states,
        }
