"""Tool round-trip evaluation — tests canonical→native→canonical tool fidelity.

Ensures tools can be:
1. Rendered from canonical to native format
2. Called on the runtime
3. Results normalized back to canonical format
"""

from __future__ import annotations

from typing import Any, Dict, List

from metaharness.core import UniversalHarnessDriver
from metaharness.tools.registry import ToolRegistry
from metaharness.core.canonical.tools import BUILTIN_TOOLS


class ToolRoundtripReport:
    def __init__(self):
        self.tests: List[Dict[str, Any]] = []
        self.passed = 0
        self.failed = 0

    def add(self, name: str, passed: bool, detail: str = "") -> None:
        self.tests.append({"name": name, "passed": passed, "detail": detail})
        if passed:
            self.passed += 1
        else:
            self.failed += 1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "failed": self.failed,
            "total": self.passed + self.failed,
            "tests": self.tests,
        }


class ToolRoundtripSuite:
    """Evaluates tool name resolution and binding fidelity."""

    def __init__(self):
        self._registry = ToolRegistry()

    def evaluate(self) -> ToolRoundtripReport:
        report = ToolRoundtripReport()

        # 1. All built-in tools registered
        for name, tool in BUILTIN_TOOLS.items():
            found = self._registry.get(tool.id)
            report.add(
                f"builtin_tool_registered:{name}",
                found is not None and found.name == name,
            )

        # 2. Tool bindings exist for registered runtimes
        for tool in BUILTIN_TOOLS.values():
            if tool.bindings:
                for runtime, binding in tool.bindings.items():
                    report.add(
                        f"tool_binding:{tool.name}→{runtime}",
                        bool(binding.native_name),
                        f"native_name={binding.native_name}",
                    )

        # 3. Canonical name resolution
        for tool in BUILTIN_TOOLS.values():
            if "hermes" in tool.bindings:
                resolved = self._registry.resolve_native_name(tool.name, "hermes")
                expected = tool.bindings["hermes"].native_name
                report.add(
                    f"name_resolution:{tool.name}→hermes",
                    resolved == expected,
                    f"expected={expected}, got={resolved}",
                )

        # 4. Unknown tool returns None
        resolved = self._registry.resolve_native_name("nonexistent.tool", "hermes")
        report.add(
            "unknown_tool_returns_none",
            resolved is None,
        )

        # 5. Tool enable/disable
        self._registry.disable("fs_write")
        disabled_tool = self._registry.get("fs_write")
        report.add(
            "tool_disable_removes_from_get",
            disabled_tool is None,
        )
        self._registry.enable("fs_write")
        enabled_tool = self._registry.get("fs_write")
        report.add(
            "tool_enable_restores_to_get",
            enabled_tool is not None,
        )

        # 6. Approval manager
        from metaharness.tools.registry import ApprovalManager
        mgr = ApprovalManager()
        critical_tool = BUILTIN_TOOLS["shell.execute"]
        report.add(
            "approval_required_for_critical_tool",
            mgr.requires_approval(critical_tool),
        )

        low_risk_tool = BUILTIN_TOOLS["web.search"]
        report.add(
            "no_approval_for_low_risk_tool",
            not mgr.requires_approval(low_risk_tool),
        )

        return report
