from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum


class ValidationTier(IntEnum):
    UNVERIFIED = 0
    SIMULATION_VALIDATED = 1
    CONFORMANCE_VALIDATED = 2
    SHADOW_VALIDATED = 3
    INTERVENTION_VALIDATED = 4


@dataclass(frozen=True)
class ValidationClaim:
    claim_id: str
    tier: ValidationTier
    dataset_hash: str
    runtime_matrix: tuple[str, ...]
    sample_count: int
    holdout_count: int
    metrics: dict[str, float]
    evidence_artifacts: tuple[str, ...]
    limitations: tuple[str, ...] = ()

    def display(self) -> str:
        return f"{self.claim_id}: {self.tier.name} ({self.sample_count} samples; limitations: {', '.join(self.limitations) or 'none'})"
