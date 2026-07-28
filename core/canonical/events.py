"""Universal event stream types for the MetaHarness event bus.

This is how Vanta can watch another runtime's cognition without depending
on its native event vocabulary.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, Field

from metaharness.core.canonical.session import RunPhase
from metaharness.core.canonical.turn import ArtifactDescriptor
from metaharness.core.canonical.memory import MemoryItem, MemoryReference
from metaharness.core.canonical.genesis import (
    CompressionRecord,
    GenesisRecord,
    LifecycleTransition,
)


class PlanGraph(BaseModel):
    """Structured plan representation."""
    goals: List[str] = Field(default_factory=list)
    steps: List[Dict[str, Any]] = Field(default_factory=list)
    dependencies: Dict[str, List[str]] = Field(default_factory=dict)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class PlanPatch(BaseModel):
    """Incremental update to a plan."""
    added_steps: List[Dict[str, Any]] = Field(default_factory=list)
    modified_steps: List[Dict[str, Any]] = Field(default_factory=list)
    removed_step_ids: List[str] = Field(default_factory=list)


class ToolCall(BaseModel):
    """Record of a tool invocation."""
    tool_call_id: str
    tool_name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)
    canonical_tool_id: Optional[str] = None


class ToolResult(BaseModel):
    """Result from a tool invocation."""
    tool_call_id: str
    tool_name: str
    result: Any = None
    error: Optional[str] = None
    duration_ms: Optional[float] = None


class ApprovalRequest(BaseModel):
    """A pending approval request."""
    request_id: str
    tool_name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)
    reason: Optional[str] = None
    requester: str = "runtime"


class SessionCheckpoint(BaseModel):
    """Serializable session snapshot."""
    checkpoint_id: str
    session_id: str
    metadata: Dict[str, Any] = Field(default_factory=dict)


class HarnessError(BaseModel):
    """Structured error from a harness."""
    code: str
    message: str
    details: Dict[str, Any] = Field(default_factory=dict)
    recoverable: bool = False


# ─── Event union ──────────────────────────────────────────────────────────────


class HarnessEvent(BaseModel):
    """A single universal event from the MetaHarness."""

    type: str
    run_id: Optional[str] = None
    timestamp: Optional[str] = None

    # Event-specific payloads (only the relevant field is populated)
    phase: Optional[RunPhase] = None
    detail: Optional[str] = None
    text: Optional[str] = None
    summary: Optional[str] = None
    plan: Optional[PlanGraph] = None
    plan_patch: Optional[PlanPatch] = None
    tool_call: Optional[ToolCall] = None
    tool_result: Optional[ToolResult] = None
    approval_request: Optional[ApprovalRequest] = None
    artifact: Optional[ArtifactDescriptor] = None
    memory_records: Optional[List[MemoryReference]] = None
    memory_record: Optional[MemoryItem] = None
    checkpoint: Optional[SessionCheckpoint] = None
    warning_code: Optional[str] = None
    warning_detail: Optional[str] = None
    error: Optional[HarnessError] = None
    result: Optional[Any] = None
    genesis_record: Optional[GenesisRecord] = None
    compression_record: Optional[CompressionRecord] = None
    lifecycle_transition: Optional[LifecycleTransition] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

    # ─── Factory methods for clean construction ───────────────────────────

    @classmethod
    def run_started(cls, run_id: str) -> "HarnessEvent":
        return cls(type="run-started", run_id=run_id)

    @classmethod
    def status(cls, phase: RunPhase, detail: Optional[str] = None) -> "HarnessEvent":
        return cls(type="status", phase=phase, detail=detail)

    @classmethod
    def text_delta(cls, text: str) -> "HarnessEvent":
        return cls(type="text-delta", text=text)

    @classmethod
    def reasoning_summary(cls, summary: str) -> "HarnessEvent":
        return cls(type="reasoning-summary", summary=summary)

    @classmethod
    def plan_created(cls, plan: PlanGraph) -> "HarnessEvent":
        return cls(type="plan-created", plan=plan)

    @classmethod
    def plan_updated(cls, patch: PlanPatch) -> "HarnessEvent":
        return cls(type="plan-updated", plan_patch=patch)

    @classmethod
    def with_tool_call(cls, call: ToolCall) -> "HarnessEvent":
        """Construct a tool-call event without shadowing the payload field."""
        return cls(type="tool-call", tool_call=call)

    @classmethod
    def with_tool_result(cls, result: ToolResult) -> "HarnessEvent":
        """Construct a tool-result event without shadowing the payload field."""
        return cls(type="tool-result", tool_result=result)

    @classmethod
    def with_approval_request(cls, request: ApprovalRequest) -> "HarnessEvent":
        return cls(type="approval-request", approval_request=request)

    @classmethod
    def with_artifact(cls, artifact: ArtifactDescriptor) -> "HarnessEvent":
        return cls(type="artifact", artifact=artifact)

    @classmethod
    def memory_read(cls, records: List[MemoryReference]) -> "HarnessEvent":
        return cls(type="memory-read", memory_records=records)

    @classmethod
    def memory_write(cls, record: MemoryItem) -> "HarnessEvent":
        return cls(type="memory-write", memory_record=record)

    @classmethod
    def with_checkpoint(cls, checkpoint: SessionCheckpoint) -> "HarnessEvent":
        return cls(type="checkpoint", checkpoint=checkpoint)

    @classmethod
    def warning(cls, code: str, detail: str) -> "HarnessEvent":
        return cls(type="warning", warning_code=code, warning_detail=detail)

    @classmethod
    def with_error(cls, error: HarnessError) -> "HarnessEvent":
        return cls(type="error", error=error)

    @classmethod
    def final(cls, result: Any) -> "HarnessEvent":
        return cls(type="final", result=result)

    @classmethod
    def genesis(cls, event_type: str, record: GenesisRecord) -> "HarnessEvent":
        """Emit a canonical Genesis lifecycle event carrying the full contract."""
        return cls(type=event_type, genesis_record=record)

    @classmethod
    def compression(cls, event_type: str, record: CompressionRecord) -> "HarnessEvent":
        """Emit a canonical BLT compression or continuity event."""
        return cls(type=event_type, compression_record=record)

    @classmethod
    def lifecycle(cls, event_type: str, transition: LifecycleTransition) -> "HarnessEvent":
        """Emit a canonical Fermi lifecycle transition event."""
        return cls(type=event_type, lifecycle_transition=transition)
