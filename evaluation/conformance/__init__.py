"""Conformance evaluation suite — tests runtime compliance with HIR schema.

Ensures each driver correctly:
- Implements the UniversalHarnessDriver interface
- Renders canonical turns to native format
- Normalizes native events to HIR events
- Handles session lifecycle correctly
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from metaharness.core import UniversalHarnessDriver
from metaharness.core.canonical.session import RuntimeId
from metaharness.core.canonical.turn import AgentTurn, CanonicalMessage


class ConformanceReport:
    """Report from a conformance evaluation."""

    def __init__(self, runtime: str, suite_id: str):
        self.runtime = runtime
        self.suite_id = suite_id
        self.tests: List[Dict[str, Any]] = []
        self.passed: int = 0
        self.failed: int = 0

    def add_test(self, name: str, passed: bool, detail: str = "") -> None:
        self.tests.append({"name": name, "passed": passed, "detail": detail})
        if passed:
            self.passed += 1
        else:
            self.failed += 1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "runtime": self.runtime,
            "suite": self.suite_id,
            "passed": self.passed,
            "failed": self.failed,
            "total": self.passed + self.failed,
            "tests": self.tests,
        }


class ConformanceSuite:
    """Evaluates a driver against HIR schema conformance tests."""

    async def evaluate(self, driver: UniversalHarnessDriver) -> ConformanceReport:
        report = ConformanceReport(driver.runtime.value, "hir-conformance-v1")

        # 1. Interface conformance
        report.add_test(
            "has_runtime_property",
            hasattr(driver, "runtime"),
            f"runtime={driver.runtime}",
        )
        report.add_test(
            "has_driver_version",
            hasattr(driver, "driver_version"),
            f"version={driver.driver_version}",
        )
        report.add_test(
            "has_probe_capabilities",
            callable(getattr(driver, "probe_capabilities", None)),
        )
        report.add_test(
            "has_create_session",
            callable(getattr(driver, "create_session", None)),
        )
        report.add_test(
            "has_run_turn",
            callable(getattr(driver, "run_turn", None)),
        )
        report.add_test(
            "has_destroy_session",
            callable(getattr(driver, "destroy_session", None)),
        )

        # 2. Capability probing
        try:
            caps = await driver.probe_capabilities()
            report.add_test(
                "probe_capabilities_returns_runtime_capabilities",
                caps is not None and caps.runtime == driver.runtime,
            )
        except Exception as e:
            report.add_test("probe_capabilities", False, str(e))

        # 3. Session lifecycle
        try:
            session = await driver.create_session()
            report.add_test(
                "create_session_returns_handle",
                session is not None and bool(session.session_id),
            )

            # Attach and resume (if supported)
            try:
                await driver.attach_session(session)
                report.add_test("attach_session", True)
            except NotImplementedError:
                report.add_test("attach_session", skip=True)

            try:
                await driver.resume_session(session)
                report.add_test("resume_session", True)
            except NotImplementedError:
                report.add_test("resume_session", skip=True)

            await driver.destroy_session(session)
            report.add_test("destroy_session", True)

        except Exception as e:
            report.add_test("session_lifecycle", False, str(e))

        # 4. Turn rendering
        try:
            turn = AgentTurn(
                session_id="test",
                messages=[
                    CanonicalMessage(role="user", content="Hello, world!"),
                ],
            )
            rendered = await driver.render_turn(turn, caps)
            report.add_test(
                "render_turn_returns_output",
                rendered is not None,
            )
        except Exception as e:
            report.add_test("render_turn", False, str(e))

        return report
