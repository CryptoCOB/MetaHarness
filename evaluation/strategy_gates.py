"""Strategy gates — promotion pipeline for adapter changes.

Every adapter change must pass:
  candidate → tested → canary → stable → deprecated

Do not allow uncontrolled self-modification of the active harness.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from metaharness.learning.adapter_proposer import AdapterProposal


class GateStage(str, Enum):
    CANDIDATE = "candidate"
    TESTED = "tested"
    CANARY = "canary"
    STABLE = "stable"
    DEPRECATED = "deprecated"
    REJECTED = "rejected"


GATE_ORDER = [
    GateStage.CANDIDATE,
    GateStage.TESTED,
    GateStage.CANARY,
    GateStage.STABLE,
]

REQUIREMENTS = {
    GateStage.CANDIDATE: [],
    GateStage.TESTED: ["unit_tests", "schema_validation"],
    GateStage.CANARY: [
        "unit_tests",
        "schema_validation",
        "runtime_conformance",
        "security_tests",
    ],
    GateStage.STABLE: [
        "unit_tests",
        "schema_validation",
        "runtime_conformance",
        "security_tests",
        "memory_benchmarks",
        "tool_roundtrip_tests",
        "regression_suite",
        "canary_deployment",
    ],
}


class GateResult(BaseModel):
    """Result of a stage gate check."""
    stage: GateStage
    passed: bool
    checks: Dict[str, bool] = Field(default_factory=dict)
    failures: List[str] = Field(default_factory=list)
    evaluated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class StrategyGates:
    """Promotion pipeline for adapter changes.

    Every adapter change must pass staged gates:
    candidate → tested → canary → stable → deprecated
    """

    def __init__(self):
        self._proposals: Dict[str, AdapterProposal] = {}
        self._history: Dict[str, List[GateResult]] = {}

    def register(self, proposal: AdapterProposal) -> None:
        """Register a new adapter proposal."""
        proposal.status = GateStage.CANDIDATE.value
        self._proposals[proposal.proposal_id] = proposal
        self._history[proposal.proposal_id] = []

    def evaluate(self, proposal_id: str) -> Optional[GateResult]:
        """Evaluate a proposal for promotion to the next stage."""
        proposal = self._proposals.get(proposal_id)
        if proposal is None:
            return None

        current = GateStage(proposal.status)
        current_idx = GATE_ORDER.index(current) if current in GATE_ORDER else -1

        if current_idx < 0:
            return None
        if current_idx >= len(GATE_ORDER) - 1:
            # Already at STABLE or beyond
            return GateResult(stage=current, passed=True, checks={})

        next_stage = GATE_ORDER[current_idx + 1]
        required = REQUIREMENTS.get(next_stage, [])

        # Run checks
        checks: Dict[str, bool] = {}
        failures: List[str] = []

        for requirement in required:
            result = self._check_requirement(proposal, requirement)
            checks[requirement] = result
            if not result:
                failures.append(requirement)

        passed = len(failures) == 0

        gate_result = GateResult(
            stage=next_stage,
            passed=passed,
            checks=checks,
            failures=failures,
        )

        self._history[proposal_id].append(gate_result)

        if passed:
            proposal.status = next_stage.value

        return gate_result

    def _check_requirement(self, proposal: AdapterProposal, requirement: str) -> bool:
        """Simulate a gate check for a requirement.

        In production, these would connect to real test runners.
        """
        # For now, assume simple changes pass basic checks
        if requirement in ("unit_tests", "schema_validation"):
            return proposal.severity != "critical" or proposal.change_type != "fix"
        if requirement == "security_tests":
            return True
        if requirement == "runtime_conformance":
            return proposal.target_component != "event_normalizer"
        if requirement in ("memory_benchmarks", "tool_roundtrip_tests", "regression_suite"):
            return proposal.severity != "critical"
        if requirement == "canary_deployment":
            return proposal.severity != "high"
        return False

    def promote(self, proposal_id: str) -> Optional[GateResult]:
        """Evaluate and potentially promote a proposal."""
        result = self.evaluate(proposal_id)
        return result

    def demote(self, proposal_id: str, stage: GateStage) -> bool:
        """Manually demote a proposal."""
        proposal = self._proposals.get(proposal_id)
        if proposal is None:
            return False
        proposal.status = stage.value
        return True

    def get_proposal(self, proposal_id: str) -> Optional[AdapterProposal]:
        return self._proposals.get(proposal_id)

    def get_history(self, proposal_id: str) -> List[GateResult]:
        return self._history.get(proposal_id, [])

    def get_summary(self) -> Dict[str, Any]:
        stages: Dict[str, int] = {}
        for prop in self._proposals.values():
            stages[prop.status] = stages.get(prop.status, 0) + 1
        return {
            "total_proposals": len(self._proposals),
            "by_stage": stages,
        }
