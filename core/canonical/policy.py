"""ExecutionPolicy — host-authoritative permission and constraint model.

The host—not the backend harness—must remain authoritative for:
permissions, tenant isolation, tool approvals, filesystem access,
network access, token budgets, timeouts, maximum steps,
secret handling, and memory-write permissions.

A driver may reduce permissions, but it must never silently expand them.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class FilesystemPolicy(BaseModel):
    """Filesystem access constraints."""
    readable_roots: List[str] = Field(default_factory=list)
    writable_roots: List[str] = Field(default_factory=list)
    allow_symlinks: bool = False
    max_file_size_mb: Optional[float] = None
    block_patterns: List[str] = Field(default_factory=list)  # glob patterns to deny


class NetworkPolicy(BaseModel):
    """Network access constraints."""
    enabled: bool = True
    allowed_domains: List[str] = Field(default_factory=list)  # empty = any
    blocked_domains: List[str] = Field(default_factory=list)
    allowed_ports: List[int] = Field(default_factory=list)  # empty = any
    max_requests_per_min: Optional[int] = None


class ToolsPolicy(BaseModel):
    """Tool-level constraints."""
    allow: List[str] = Field(default_factory=list)  # tool ids or names, empty = any
    deny: List[str] = Field(default_factory=list)
    approval_required: List[str] = Field(default_factory=list)
    max_tool_calls_per_turn: int = 50
    tool_timeout_ms: int = 120_000


class LimitsPolicy(BaseModel):
    """Hard limits on agent execution."""
    max_steps: int = 100
    timeout_ms: int = 600_000
    max_tokens: int = 128_000
    max_cost: Optional[float] = None
    max_input_chars: Optional[int] = None


class MemoryPolicy(BaseModel):
    """Memory access constraints."""
    can_read: bool = True
    can_write: bool = True
    allowed_tenants: List[str] = Field(default_factory=list)  # empty = any


class ExecutionPolicy(BaseModel):
    """Complete host-authoritative execution policy.

    The policy kernel enforces these constraints across all runtimes.
    Drivers may reduce permissions but must never silently expand them.
    """
    permission_mode: str = "edit-workspace"  # "read-only" | "edit-workspace" | "full"

    filesystem: FilesystemPolicy = Field(default_factory=FilesystemPolicy)
    network: NetworkPolicy = Field(default_factory=NetworkPolicy)
    tools: ToolsPolicy = Field(default_factory=ToolsPolicy)
    limits: LimitsPolicy = Field(default_factory=LimitsPolicy)
    memory: MemoryPolicy = Field(default_factory=MemoryPolicy)

    labels: Dict[str, str] = Field(default_factory=dict)  # for policy matching

    def effective_tool_approval(self, tool_id: str) -> bool:
        """Check if a tool requires approval under this policy."""
        if tool_id in self.tools.approval_required:
            return True
        if self.permission_mode == "read-only":
            return True  # everything requires approval in read-only
        return False
