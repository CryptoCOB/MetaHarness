"""Adapter proposer — generates adapter changes from failure traces.

Level 3: Adapter proposal generation.
Vanta can generate proposed adapter changes from failure traces.
Generated changes remain candidates — not live production updates.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from metaharness.core.canonical.session import RuntimeId
from metaharness.learning.failure_clustering import FailureSignature


class AdapterProposal(BaseModel):
    """A candidate adapter change generated from failure analysis."""
    proposal_id: str = Field(default_factory=lambda: f"prop_{int(datetime.now().timestamp())}")
    runtime: str
    target_component: str  # e.g., "renderer", "event_normalizer", "tool_binding"
    change_type: str      # e.g., "fix", "optimize", "add_strategy"
    description: str
    motivation: str       # what failure triggered this
    diff_hint: str        # description of the code change
    severity: str = "medium"  # "low" | "medium" | "high" | "critical"
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    status: str = "candidate"  # "candidate" | "tested" | "canary" | "stable" | "deprecated" | "rejected"


class AdapterProposer:
    """Generates adapter proposals from failure traces.

    Observed failure → Proposed fix pattern:
    - "approval-mismatch" → Preserve native approval request identifier
    - "timeout" → Increase timeout or switch strategy
    - "malformed-output" → Fix event normalizer regex
    - "tool-roundtrip-failure" → Fix tool argument schema mapping
    """

    def __init__(self):
        self._proposals: List[AdapterProposal] = []

    def propose_from_failure(
        self,
        runtime: RuntimeId,
        failure: FailureSignature,
    ) -> Optional[AdapterProposal]:
        """Generate a proposal from a failure signature."""
        proposal = self._create_proposal(runtime, failure)
        if proposal:
            self._proposals.append(proposal)
        return proposal

    def _create_proposal(
        self,
        runtime: RuntimeId,
        failure: FailureSignature,
    ) -> Optional[AdapterProposal]:
        sig = failure.signature.lower()

        if "approval" in sig:
            return AdapterProposal(
                runtime=runtime.value,
                target_component="approval_manager",
                change_type="fix",
                description="Preserve native approval request identifier in canonical event metadata",
                motivation=f"Recurring approval mismatch ({failure.count} occurrences). "
                           "Native IDs are not surviving the canonical translation.",
                diff_hint="Add native_request_id field to ApprovalRequest. "
                          "Update event normalizer to preserve it.",
                severity="high",
            )

        if "timeout" in sig or "latency" in sig:
            return AdapterProposal(
                runtime=runtime.value,
                target_component="renderer",
                change_type="optimize",
                description="Reduce rendering overhead or switch to streaming strategy",
                motivation=f"Timeout failures ({failure.count} occurrences). "
                           "Rendering or execution is exceeding limits.",
                diff_hint="Implement incremental rendering. "
                          "Consider strategy switch to streaming-first.",
                severity="medium",
            )

        if "malformed" in sig or "parse" in sig:
            return AdapterProposal(
                runtime=runtime.value,
                target_component="event_normalizer",
                change_type="fix",
                description="Fix event normalizer for malformed runtime output",
                motivation=f"Malformed output detected ({failure.count} occurrences). "
                           "Event normalizer is failing to parse native format.",
                diff_hint="Add fallback parser. "
                          "Validate output schema before normalization.",
                severity="high",
            )

        if "tool" in sig and ("roundtrip" in sig or "argument" in sig):
            return AdapterProposal(
                runtime=runtime.value,
                target_component="tool_binding",
                change_type="fix",
                description="Fix tool argument schema mapping for canonical→native conversion",
                motivation=f"Tool roundtrip failures ({failure.count} occurrences). "
                           "Canonical arguments are not mapping to native tool params.",
                diff_hint="Verify tool argument schema translation. "
                          "Add unit tests for each canonical→native tool mapping.",
                severity="critical",
            )

        if "memory" in sig and ("fidelity" in sig or "write" in sig):
            return AdapterProposal(
                runtime=runtime.value,
                target_component="memory_hooks",
                change_type="add_strategy",
                description="Add new memory injection strategy for model family",
                motivation=f"Memory fidelity failures ({failure.count} occurrences). "
                           "Current strategy is not persisting memory items correctly.",
                diff_hint="Implement alternative memory injection strategy. "
                          "Test with model family and current context length.",
                severity="medium",
            )

        return None

    def propose_all_from_failures(
        self,
        runtime: RuntimeId,
        failures: List[FailureSignature],
    ) -> List[AdapterProposal]:
        """Generate proposals from all failure signatures for a runtime."""
        proposals = []
        for failure in failures:
            if failure.count >= 3:  # Only propose for recurring failures
                prop = self.propose_from_failure(runtime, failure)
                if prop:
                    proposals.append(prop)
        return proposals

    def get_proposals(
        self,
        runtime: Optional[RuntimeId] = None,
        status: Optional[str] = None,
    ) -> List[AdapterProposal]:
        """Get proposals, optionally filtered."""
        results = self._proposals
        if runtime:
            results = [p for p in results if p.runtime == runtime.value]
        if status:
            results = [p for p in results if p.status == status]
        return results

    def update_status(self, proposal_id: str, status: str) -> bool:
        """Update a proposal's status (promotion gate)."""
        for proposal in self._proposals:
            if proposal.proposal_id == proposal_id:
                proposal.status = status
                return True
        return False
