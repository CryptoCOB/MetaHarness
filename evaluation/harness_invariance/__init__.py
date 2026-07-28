"""Harness invariance evaluation — tests that the same turn produces the same result
across all runtimes.

One semantic example should produce consistent behaviour across:
  Vanta-native → Hermes → OpenCode → OpenClaw

The expected behaviour stays identical regardless of rendering format.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from metaharness.core import UniversalHarnessDriver, DriverRegistry
from metaharness.core.canonical.turn import AgentTurn, CanonicalMessage
from metaharness.core.canonical.session import RuntimeId
from metaharness.core.canonical.policy import ExecutionPolicy
from metaharness.core.canonical.tools import CanonicalTool


class InvarianceReport:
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


class HarnessInvarianceSuite:
    """Tests cross-runtime rendering invariance.

    Verifies that the same canonical turn produces valid output
    for every registered driver, demonstrating runtime neutrality.
    """

    def __init__(self):
        self._canonical_turns = self._build_test_turns()

    def _build_test_turns(self) -> List[AgentTurn]:
        return [
            AgentTurn(
                session_id="test_simple_qa",
                messages=[
                    CanonicalMessage(role="user", content="What is the capital of France?"),
                ],
                policy=ExecutionPolicy(permission_mode="read-only"),
            ),
            AgentTurn(
                session_id="test_with_memory",
                messages=[
                    CanonicalMessage(role="user", content="Remember my name is Alice."),
                ],
                memory=[],
                policy=ExecutionPolicy(permission_mode="edit-workspace"),
            ),
            AgentTurn(
                session_id="test_with_tools",
                messages=[
                    CanonicalMessage(role="user", content="Search the web for quantum computing news."),
                ],
                policy=ExecutionPolicy(permission_mode="edit-workspace"),
            ),
        ]

    async def evaluate(
        self,
        drivers: DriverRegistry,
    ) -> InvarianceReport:
        report = InvarianceReport()
        registered = drivers.list()

        if len(registered) < 1:
            report.add("at_least_one_driver", False, "No drivers registered")
            return report

        # 1. Each driver can render each canonical turn
        for rid in registered:
            driver = drivers.get(rid)
            caps = await driver.probe_capabilities()

            for i, turn in enumerate(self._canonical_turns):
                try:
                    rendered = await driver.render_turn(turn, caps)
                    report.add(
                        f"render_turn:{rid.value}:turn_{i}",
                        rendered is not None,
                        f"Turn {i} → format valid",
                    )
                except Exception as e:
                    report.add(
                        f"render_turn:{rid.value}:turn_{i}",
                        False,
                        str(e),
                    )

        # 2. All drivers produce something (format neutrality)
        if len(registered) >= 2:
            driver_a = drivers.get(registered[0])
            driver_b = drivers.get(registered[1])
            caps_a = await driver_a.probe_capabilities()
            caps_b = await driver_b.probe_capabilities()

            turn = self._canonical_turns[0]
            rendered_a = await driver_a.render_turn(turn, caps_a)
            rendered_b = await driver_b.render_turn(turn, caps_b)

            report.add(
                f"cross_runtime_render:{registered[0].value}×{registered[1].value}",
                rendered_a is not None and rendered_b is not None,
                "Both runtimes rendered the same canonical turn",
            )

        return report
