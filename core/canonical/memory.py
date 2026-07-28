"""Memory item types for HIR — the canonical memory representation."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class MemoryItem(BaseModel):
    """A single memory record."""
    id: str
    kind: str  # "fact" | "context" | "trajectory" | "capability" | "failure" | "adapter_profile"
    content: str
    source: str  # "agent" | "user" | "system"
    tenant: str = "default"
    importance: float = 0.5
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    tags: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    signature: Optional[str] = None  # BLT key or hash


class MemoryReference(BaseModel):
    """Reference to a stored memory record."""
    id: str
    snippet: Optional[str] = None
    kind: Optional[str] = None
    score: Optional[float] = None
    source: Optional[str] = None


class MemoryQuery(BaseModel):
    """Query for memory retrieval."""
    query: str
    limit: int = 10
    min_score: float = 0.0
    kinds: List[str] = Field(default_factory=list)
    tenants: List[str] = Field(default_factory=list)
    tags: List[str] = Field(default_factory=list)
