"""Shadow sampler — decides which production trajectories get replayed through the instrumented runtime.

Sampling policy:
  40% failures and hard-gate rejections
  20% low-confidence probe or evaluator cases
  15% novel task families
  10% adapter regression cases
  10% successful control samples
   5% frozen benchmarks

Overall sampled volume: ~10-15% of production tasks.
Internal selection favours information-rich runs.
"""

from __future__ import annotations

import hashlib
import random
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from metaharness.trajectory.collector import TrajectoryEnvelope
from metaharness.trajectory.evaluator import GateResult


RNG = random.Random(42)


# Sampling policy buckets
SAMPLING_BUCKETS = {
    "failure": 0.40,         # Failures and hard-gate rejections
    "low_confidence": 0.20,  # Low-confidence probe or evaluator cases
    "novel": 0.15,           # Novel task families
    "regression": 0.10,      # Adapter regression cases
    "control": 0.10,         # Successful control samples
    "benchmark": 0.05,       # Frozen benchmarks
}

BUCKET_NAMES = list(SAMPLING_BUCKETS.keys())
BUCKET_RATES = [SAMPLING_BUCKETS[b] for b in BUCKET_NAMES]


class ShadowSampler:
    """Decides which production trajectories get shadow execution.

    Maintains per-bucket counts and enforces overall sampling rate
    of roughly 10-15% of production volume.
    """

    def __init__(self, sampling_rate: float = 0.12):
        self.sampling_rate = sampling_rate
        self._bucket_counts: Dict[str, int] = {b: 0 for b in BUCKET_NAMES}
        self._total_decisions = 0
        self._total_sampled = 0

    def should_sample(self, envelope: TrajectoryEnvelope,
                      evaluation: Optional[GateResult] = None) -> Tuple[bool, str]:
        """Decide whether a production trajectory should be shadow-replayed.

        Returns (should_sample, bucket_name).
        """
        self._total_decisions += 1

        # Determine which bucket this trajectory falls into
        bucket = self._classify(envelope, evaluation)

        # Check if this bucket is under its allocation
        bucket_count = self._bucket_counts.get(bucket, 0)
        total_sampled = self._total_sampled

        # Compute target count for this bucket
        target_total = max(1, int(total_sampled / self.sampling_rate)) if total_sampled > 0 else 1000
        target_bucket = int(target_total * SAMPLING_BUCKETS.get(bucket, 0.1) * self.sampling_rate)

        if bucket_count < target_bucket or total_sampled < 10:
            self._bucket_counts[bucket] = bucket_count + 1
            self._total_sampled += 1
            return True, bucket

        # If bucket is full, probabilistic fallback
        if RNG.random() < self.sampling_rate:
            self._bucket_counts[bucket] = bucket_count + 1
            self._total_sampled += 1
            return True, bucket

        return False, bucket

    def _classify(self, envelope: TrajectoryEnvelope,
                  evaluation: Optional[GateResult] = None) -> str:
        """Classify a trajectory into a sampling bucket."""
        # Failures
        if evaluation and not evaluation.passed:
            return "failure"

        if envelope.error:
            return "failure"

        # Low confidence
        if evaluation and evaluation.score < 0.6:
            return "low_confidence"

        # Novel task families (heuristic: family not seen before)
        family = envelope.semantic_case_id.split("_")[0] if envelope.semantic_case_id else ""
        if family and not hasattr(self, f"_seen_family_{family}"):
            setattr(self, f"_seen_family_{family}", True)
            return "novel"

        # Control
        if evaluation and evaluation.score >= 0.8:
            return "control"

        # Default to control
        return "control"

    def select_for_replay(
        self,
        candidates: List[Tuple[TrajectoryEnvelope, Optional[GateResult]]],
        max_selections: int = 20,
    ) -> List[int]:
        """Select indices from candidates for shadow replay.

        Applies the sampling policy to choose the most informative subset.
        """
        selected = []
        scored = []

        for idx, (env, eval_) in enumerate(candidates):
            should, bucket = self.should_sample(env, eval_)
            if should:
                scored.append((idx, bucket))

        # Sort to prioritize failures and low-confidence
        priority = {"failure": 0, "low_confidence": 1, "novel": 2,
                     "regression": 3, "control": 4, "benchmark": 5}
        scored.sort(key=lambda x: priority.get(x[1], 99))

        selected = [idx for idx, _ in scored[:max_selections]]
        return selected

    def get_stats(self) -> Dict[str, Any]:
        """Get sampling statistics."""
        total_sampled = self._total_sampled
        total_decisions = self._total_decisions or 1
        return {
            "sampling_rate": self.sampling_rate,
            "total_decisions": self._total_decisions,
            "total_sampled": total_sampled,
            "actual_rate": round(total_sampled / total_decisions, 4),
            "bucket_counts": dict(self._bucket_counts),
        }
