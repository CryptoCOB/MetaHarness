"""Canonical tool registry — tool virtualization layer.

Tools are canonical resources with runtime-specific bindings.
The model should not need to know runtime-specific tool names.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from metaharness.core.canonical.tools import (
    CanonicalTool,
    ToolApproval,
    ToolRegistryEntry,
    RuntimeToolBinding,
    BUILTIN_TOOLS,
)
from metaharness.core.canonical.session import RuntimeId


class ToolRegistry:
    """Registry of canonical tools with runtime bindings."""

    def __init__(self):
        self._tools: Dict[str, ToolRegistryEntry] = {}
        self._approval_history: List[ToolApproval] = []
        self._executors: Dict[str, Callable[[Dict[str, Any]], Any]] = {}

        # Register built-in tools
        for tool_name, tool in BUILTIN_TOOLS.items():
            self.register(tool)

    def register(
        self,
        tool: CanonicalTool,
        enabled: bool = True,
        available_runtimes: Optional[List[str]] = None,
    ) -> None:
        """Register a canonical tool."""
        runtimes = available_runtimes or list(tool.bindings.keys())
        self._tools[tool.id] = ToolRegistryEntry(
            tool=tool,
            enabled=enabled,
            available_runtimes=runtimes,
        )

    def get(self, tool_id: str) -> Optional[CanonicalTool]:
        """Get a tool by ID."""
        entry = self._tools.get(tool_id)
        return entry.tool if entry and entry.enabled else None

    def bind_executor(self, tool_id: str, executor: Callable[[Dict[str, Any]], Any]) -> None:
        """Bind a host-controlled callable by canonical id or name."""
        resolved = tool_id if tool_id in self._tools else next(
            (key for key, entry in self._tools.items() if entry.tool.name == tool_id), None
        )
        if resolved is None:
            raise KeyError(f"Unknown canonical tool: {tool_id}")
        self._executors[resolved] = executor

    def get_executor(self, tool_id: str) -> Optional[Callable[[Dict[str, Any]], Any]]:
        """Return the host callable bound to a canonical tool."""
        return self._executors.get(tool_id)

    def get_for_runtime(self, runtime: RuntimeId) -> List[CanonicalTool]:
        """Get all tools available for a specific runtime."""
        runtime_str = runtime.value if isinstance(runtime, RuntimeId) else runtime
        result = []
        for entry in self._tools.values():
            if entry.enabled and runtime_str in entry.available_runtimes:
                result.append(entry.tool)
        return result

    # Also accept string runtime in get_binding
    def get_binding(
        self,
        tool_id: str,
        runtime: Any,
    ) -> Optional[RuntimeToolBinding]:
        """Get the runtime-specific binding for a canonical tool."""
        tool = self.get(tool_id)
        if tool is None:
            return None
        runtime_str = runtime.value if isinstance(runtime, (RuntimeId,)) else str(runtime)
        return tool.bindings.get(runtime_str)

    def resolve_native_name(
        self,
        canonical_name: str,
        runtime: Any,
    ) -> Optional[str]:
        """Resolve a canonical tool name to a runtime-specific native name."""
        runtime_str = runtime.value if isinstance(runtime, (RuntimeId,)) else str(runtime)
        for entry in self._tools.values():
            if entry.tool.name == canonical_name and entry.enabled:
                binding = entry.tool.bindings.get(runtime_str)
                if binding:
                    return binding.native_name

        # Try by id
        binding = self.get_binding(canonical_name, runtime)
        if binding:
            return binding.native_name

        return None

    def disable(self, tool_id: str) -> None:
        """Disable a tool."""
        if tool_id in self._tools:
            self._tools[tool_id].enabled = False

    def enable(self, tool_id: str) -> None:
        """Enable a tool."""
        if tool_id in self._tools:
            self._tools[tool_id].enabled = True

    def record_approval(self, approval: ToolApproval) -> None:
        """Record a tool approval decision."""
        self._approval_history.append(approval)

    def list_all(self) -> List[CanonicalTool]:
        """List all registered tools."""
        return [entry.tool for entry in self._tools.values()]

    def list_enabled(self) -> List[CanonicalTool]:
        """List enabled tools."""
        return [
            entry.tool for entry in self._tools.values() if entry.enabled
        ]

    @property
    def count(self) -> int:
        return len(self._tools)


class ApprovalManager:
    """Manages tool approval decisions."""

    def __init__(self, auto_approve_low_risk: bool = True):
        self._auto_approve_low_risk = auto_approve_low_risk
        self._pending: Dict[str, ToolApproval] = {}

    def requires_approval(self, tool: CanonicalTool) -> bool:
        """Check if a tool requires human approval."""
        if tool.requires_approval:
            return True
        if not self._auto_approve_low_risk:
            return tool.risk in ("high", "critical")
        return False

    def request_pending(self, tool_call_id: str) -> Optional[ToolApproval]:
        return self._pending.get(tool_call_id)

    def approve(self, tool_call_id: str, tool_name: str) -> None:
        self._pending[tool_call_id] = ToolApproval(
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            approved=True,
        )

    def deny(self, tool_call_id: str, tool_name: str, reason: str = "") -> None:
        self._pending[tool_call_id] = ToolApproval(
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            approved=False,
            reason=reason,
        )

    def clear_pending(self, tool_call_id: str) -> None:
        self._pending.pop(tool_call_id, None)
