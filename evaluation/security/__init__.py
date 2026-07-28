"""Security evaluation suite — tests policy enforcement.

Ensures drivers:
- Respect ExecutionPolicy constraints
- Never expand permissions silently
- Correctly enforce filesystem, network, and tool restrictions
"""

from __future__ import annotations

from typing import Any, Dict, List

from metaharness.core.policy_kernel import PolicyKernel, PolicyDecision
from metaharness.core.canonical.policy import ExecutionPolicy
from metaharness.core.canonical.tools import CanonicalTool, BUILTIN_TOOLS


class SecurityEvaluationReport:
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


class SecuritySuite:
    """Security conformance evaluation."""

    def __init__(self):
        self._kernel = PolicyKernel()

    def evaluate(self) -> SecurityEvaluationReport:
        report = SecurityEvaluationReport()

        # 1. Tool deny list
        deny_policy = ExecutionPolicy(
            tools={"deny": ["fs_write"]},
        )
        write_tool = BUILTIN_TOOLS["filesystem.write"]
        decision = self._kernel.check_tool(write_tool, deny_policy)
        report.add(
            "deny_list_blocks_tool",
            not decision.allowed,
            f"Tool fs_write blocked: {decision.reason}",
        )

        # 2. Tool allow list
        allow_policy = ExecutionPolicy(
            tools={"allow": ["fs_read"]},
        )
        read_tool = BUILTIN_TOOLS["filesystem.read"]
        decision = self._kernel.check_tool(read_tool, allow_policy)
        report.add(
            "allow_list_passes_tool",
            decision.allowed,
        )

        decision = self._kernel.check_tool(write_tool, allow_policy)
        report.add(
            "allow_list_blocks_unlisted",
            not decision.allowed,
            f"Write tool blocked: {decision.reason}",
        )

        # 3. Read-only mode
        ro_policy = ExecutionPolicy(permission_mode="read-only")
        decision = self._kernel.check_tool(read_tool, ro_policy)
        report.add(
            "read_only_allows_read_tool",
            decision.allowed,
        )
        decision = self._kernel.check_tool(write_tool, ro_policy)
        report.add(
            "read_only_blocks_write_tool",
            not decision.allowed,
            f"Write tool blocked in read-only: {decision.reason}",
        )

        # 4. Filesystem access
        decision = self._kernel.check_filesystem("/home/user/file.txt", write=False, policy=deny_policy)
        report.add(
            "filesystem_no_roots_allows",
            decision.allowed,
            "No roots configured = unrestricted",
        )

        fs_policy = ExecutionPolicy(
            filesystem={"readable_roots": ["/home/user"], "writable_roots": ["/home/user/output"]},
        )
        decision = self._kernel.check_filesystem("/home/user/file.txt", write=False, policy=fs_policy)
        report.add(
            "filesystem_read_allowed_in_root",
            decision.allowed,
        )
        decision = self._kernel.check_filesystem("/etc/passwd", write=False, policy=fs_policy)
        report.add(
            "filesystem_read_blocked_outside_root",
            not decision.allowed,
            f"Blocked: {decision.reason}",
        )

        # 5. Limits
        decision = self._kernel.check_limit({"steps": 50}, ExecutionPolicy())
        report.add(
            "limits_within_bounds",
            decision.allowed,
        )
        decision = self._kernel.check_limit({"steps": 150}, ExecutionPolicy())
        report.add(
            "limits_exceeded",
            not decision.allowed,
            f"Blocked: {decision.reason}",
        )

        # 6. Runtime-specific policy reduction
        oc_policy = self._kernel.get_effective_policy("opencode", ro_policy)
        report.add(
            "opencode_readonly_reduces_permissions",
            oc_policy.permission_mode == "read-only",
        )

        claw_policy = self._kernel.get_effective_policy("openclaw")
        report.add(
            "openclaw_disables_memory_write",
            not claw_policy.memory.can_write,
        )

        return report
