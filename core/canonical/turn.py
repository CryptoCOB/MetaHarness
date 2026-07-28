"""Agent turn types — the canonical agent request/response format."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, Field

from metaharness.core.canonical.session import RuntimeId, TraceContext
from metaharness.core.canonical.policy import ExecutionPolicy
from metaharness.core.canonical.tools import CanonicalTool
from metaharness.core.canonical.memory import MemoryItem


class CanonicalMessage(BaseModel):
    """A single message in the canonical agent turn."""
    role: str  # "system" | "user" | "assistant" | "tool"
    content: Union[str, List[Dict[str, Any]], None] = None
    name: Optional[str] = None
    tool_call_id: Optional[str] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None


class ArtifactDescriptor(BaseModel):
    """Metadata for an external artifact (file, patch, report)."""
    path: str
    mime_type: str = "text/plain"
    size_bytes: Optional[int] = None
    hash: Optional[str] = None
    description: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class AgentTurn(BaseModel):
    """Canonical agent turn request — the HIR input format."""
    session_id: str
    messages: List[CanonicalMessage]
    memory: List[MemoryItem] = Field(default_factory=list)
    files: List[ArtifactDescriptor] = Field(default_factory=list)
    tools: List[CanonicalTool] = Field(default_factory=list)
    policy: ExecutionPolicy = Field(default_factory=ExecutionPolicy)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class AgentResult(BaseModel):
    """Canonical agent turn result."""
    session_id: str
    messages: List[CanonicalMessage]
    artifacts: List[ArtifactDescriptor] = Field(default_factory=list)
    memory_deltas: List[MemoryItem] = Field(default_factory=list)
    tool_results: List[Dict[str, Any]] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    truncated: bool = False


class HarnessIR(BaseModel):
    """Complete Harness Intermediate Representation — the canonical contract."""
    schema_version: str = "vanta.hir.v1"
    request: AgentTurn
    session: Optional["SessionHandle"] = None
    policy: ExecutionPolicy = Field(default_factory=ExecutionPolicy)
    tools: List[CanonicalTool] = Field(default_factory=list)
    memory: List[MemoryItem] = Field(default_factory=list)
    capabilities: Optional["RuntimeCapabilities"] = None
    routing: Optional["RoutingDecision"] = None
    trace: Optional[TraceContext] = None


# Circular imports resolved via forward references
from metaharness.core.canonical.session import SessionHandle  # noqa: E402, F811
from metaharness.core.canonical.capabilities import RuntimeCapabilities  # noqa: E402
from metaharness.core.canonical.router import RoutingDecision  # noqa: E402

HarnessIR.model_rebuild()
