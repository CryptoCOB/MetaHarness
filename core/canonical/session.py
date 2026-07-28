"""Session handle and session management types for HIR."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, Optional

from pydantic import BaseModel, Field


class RuntimeId(str, Enum):
    """Supported runtime identifiers."""
    VANTA = "vanta"
    HERMES = "hermes"
    OPENCODE = "opencode"
    OPENCLAW = "openclaw"
    CUSTOM = "custom"

    @classmethod
    def _missing_(cls, value: str) -> RuntimeId:
        """Allow arbitrary string identifiers for custom runtimes."""
        return cls.CUSTOM


class RunPhase(str, Enum):
    """Phase of a running agent turn."""
    INITIALIZING = "initializing"
    PROBING = "probing"
    RENDERING = "rendering"
    EXECUTING = "executing"
    TOOL_CALL = "tool_call"
    APPROVAL_PENDING = "approval_pending"
    MEMORY_READ = "memory_read"
    MEMORY_WRITE = "memory_write"
    CHECKPOINTING = "checkpointing"
    COMPLETING = "completing"
    ERROR = "error"
    CANCELLED = "cancelled"


class SessionStatus(str, Enum):
    ACTIVE = "active"
    PAUSED = "paused"
    CHECKPOINTED = "checkpointed"
    COMPLETED = "completed"
    DESTROYED = "destroyed"
    FAILED = "failed"


class SessionHandle(BaseModel):
    """Handle to an active session on a runtime."""
    session_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    runtime: RuntimeId
    native_session_id: Optional[str] = None
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    status: SessionStatus = SessionStatus.ACTIVE
    metadata: Dict[str, Any] = Field(default_factory=dict)


class SessionCheckpoint(BaseModel):
    """Serializable snapshot of a session state."""
    checkpoint_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    session_id: str
    runtime: RuntimeId
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    native_checkpoint_id: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class TraceContext(BaseModel):
    """Trace context for distributed tracing across runtimes."""
    trace_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    parent_span_id: Optional[str] = None
    span_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:16])
    tags: Dict[str, str] = Field(default_factory=dict)
