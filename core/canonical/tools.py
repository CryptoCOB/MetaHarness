"""Canonical tool descriptors and runtime-specific bindings.

Tools should be canonical resources with runtime-specific bindings.
The model should not need to know runtime-specific tool names.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class RuntimeToolBinding(BaseModel):
    """Runtime-specific mapping for a canonical tool."""
    native_name: str
    native_schema: Dict[str, Any] = Field(default_factory=dict)
    render_hint: Optional[str] = None  # "function-call" | "xml" | "markdown" | ...
    extra_params: Dict[str, Any] = Field(default_factory=dict)


class CanonicalTool(BaseModel):
    """A canonical tool resource with runtime-specific bindings."""
    id: str
    name: str
    description: str
    input_schema: Dict[str, Any] = Field(default_factory=dict)
    output_schema: Dict[str, Any] = Field(default_factory=dict)

    risk: str = "medium"  # "low" | "medium" | "high" | "critical"
    side_effects: bool = False
    requires_approval: bool = False

    bindings: Dict[str, RuntimeToolBinding] = Field(default_factory=dict)
    category: str = "general"
    tags: List[str] = Field(default_factory=list)


class ToolApproval(BaseModel):
    """Record of a tool approval decision."""
    tool_call_id: str
    tool_name: str
    approved: bool
    approved_by: str = "policy"  # "policy" | "human" | "auto"
    reason: Optional[str] = None
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class ToolRegistryEntry(BaseModel):
    """Entry in the tool registry with capability constraints."""
    tool: CanonicalTool
    enabled: bool = True
    available_runtimes: List[str] = Field(default_factory=list)
    constraints: Dict[str, Any] = Field(default_factory=dict)


# ─── Canonical built-in tool set ──────────────────────────────────────────────

BUILTIN_TOOLS = {
    "filesystem.read": CanonicalTool(
        id="fs_read",
        name="filesystem.read",
        description="Read a file from the filesystem",
        risk="low",
        side_effects=False,
        requires_approval=False,
        bindings={
            "hermes": RuntimeToolBinding(native_name="read_file"),
            "opencode": RuntimeToolBinding(native_name="read"),
            "openclaw": RuntimeToolBinding(native_name="filesystem_read"),
            "vanta": RuntimeToolBinding(native_name="read_file"),
        },
    ),
    "filesystem.write": CanonicalTool(
        id="fs_write",
        name="filesystem.write",
        description="Write content to a file",
        risk="high",
        side_effects=True,
        requires_approval=False,
        bindings={
            "hermes": RuntimeToolBinding(native_name="write_file"),
            "opencode": RuntimeToolBinding(native_name="write"),
            "openclaw": RuntimeToolBinding(native_name="filesystem_write"),
            "vanta": RuntimeToolBinding(native_name="write_file"),
        },
    ),
    "filesystem.search": CanonicalTool(
        id="fs_search",
        name="filesystem.search",
        description="Search for files or content in the filesystem",
        risk="low",
        side_effects=False,
        requires_approval=False,
        bindings={
            "hermes": RuntimeToolBinding(native_name="search_files"),
            "opencode": RuntimeToolBinding(native_name="grep"),
            "vanta": RuntimeToolBinding(native_name="search_files"),
        },
    ),
    "shell.execute": CanonicalTool(
        id="shell_exec",
        name="shell.execute",
        description="Execute a shell command",
        risk="critical",
        side_effects=True,
        requires_approval=True,
        bindings={
            "hermes": RuntimeToolBinding(native_name="terminal"),
            "opencode": RuntimeToolBinding(native_name="bash"),
            "openclaw": RuntimeToolBinding(native_name="sandbox_exec"),
            "vanta": RuntimeToolBinding(native_name="terminal"),
        },
    ),
    "web.search": CanonicalTool(
        id="web_search",
        name="web.search",
        description="Search the web for information",
        risk="low",
        side_effects=False,
        requires_approval=False,
        bindings={
            "hermes": RuntimeToolBinding(native_name="web_search"),
            "opencode": RuntimeToolBinding(native_name="web_search"),
            "openclaw": RuntimeToolBinding(native_name="web_search"),
            "vanta": RuntimeToolBinding(native_name="web_search"),
        },
    ),
    "code.execute": CanonicalTool(
        id="code_exec",
        name="code.execute",
        description="Execute code in a sandboxed environment",
        risk="high",
        side_effects=True,
        requires_approval=True,
        bindings={
            "hermes": RuntimeToolBinding(native_name="execute_code"),
            "opencode": RuntimeToolBinding(native_name="code_exec"),
            "vanta": RuntimeToolBinding(native_name="execute_code"),
        },
    ),
    "memory.read": CanonicalTool(
        id="memory_read",
        name="memory.read",
        description="Read from persistent memory",
        risk="low",
        side_effects=False,
        requires_approval=False,
        bindings={
            "hermes": RuntimeToolBinding(native_name="memory"),
            "vanta": RuntimeToolBinding(native_name="memory_search"),
        },
    ),
    "memory.write": CanonicalTool(
        id="memory_write",
        name="memory.write",
        description="Write to persistent memory",
        risk="high",
        side_effects=True,
        requires_approval=True,
        bindings={
            "hermes": RuntimeToolBinding(native_name="memory"),
            "vanta": RuntimeToolBinding(native_name="memory_store"),
        },
    ),
}
