"""Enhanced capability graph — Bayesian Beta-Binomial evidence model.

For each runtime (R), capability (C), and operating context (x):

  θ_{R,C,x} ~ Beta(α_{R,C,x}, β_{R,C,x})

After success:
  α ← λα + 1
  β ← λβ

After failure:
  α ← λα
  β ← λβ + 1

E[θ] = α / (α + β)

Capability key:
  (runtime, driver_version, model, capability, task_class, constraint_profile)
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

from metaharness.core.canonical.session import RuntimeId


# Default evidence decay factor (λ)
DEFAULT_DECAY = 0.98


class BetaCapabilityRecord(BaseModel):
    """Bayesian Beta-Binomial capability record with evidence decay.

    Maintains (α, β) for posterior estimation of reliability.
    """
    runtime: str
    driver_version: str = "0.0.0"
    model: str = "any"
    capability: str
    task_class: str = "any"
    constraint_profile: str = "default"

    # Beta-Binomial parameters
    alpha: float = 1.0  # Prior successes + 1
    beta: float = 1.0   # Prior failures + 1

    # Observed performance
    sample_count: int = 0
    last_updated: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    # Optional latency tracking
    total_latency_ms: float = 0.0
    latency_sample_count: int = 0

    source: str = "declared"

    @property
    def expected_reliability(self) -> float:
        """E[θ] = α / (α + β)"""
        total = self.alpha + self.beta
        if total == 0:
            return 0.5
        return self.alpha / total

    @property
    def confidence(self) -> float:
        """Approximate confidence based on sample size.
        Uses the variance of Beta: σ² = αβ / ((α+β)²(α+β+1))
        Confidence = 1 - sqrt(variance)
        """
        total = self.alpha + self.beta
        if total <= 2:
            return 0.5  # Low confidence with minimal data
        variance = (self.alpha * self.beta) / (total ** 2 * (total + 1))
        return 1.0 - math.sqrt(variance)

    @property
    def success_rate(self) -> float:
        """Observed success rate for backward compatibility."""
        successes = self.alpha - 1.0  # Remove prior
        total = self.sample_count
        if total == 0:
            return 0.0
        return max(0.0, successes / total)

    def record_success(self, decay: float = DEFAULT_DECAY) -> None:
        """α ← λα + 1"""
        self.alpha = decay * self.alpha + 1.0
        self.beta = decay * self.beta
        self.sample_count += 1
        self.last_updated = datetime.now(timezone.utc).isoformat()
        self.source = "observed"

    def record_failure(self, decay: float = DEFAULT_DECAY) -> None:
        """β ← λβ + 1"""
        self.alpha = decay * self.alpha
        self.beta = decay * self.beta + 1.0
        self.sample_count += 1
        self.last_updated = datetime.now(timezone.utc).isoformat()
        self.source = "observed"

    def record_latency(self, latency_ms: float) -> None:
        self.total_latency_ms += latency_ms
        self.latency_sample_count += 1

    @property
    def average_latency_ms(self) -> Optional[float]:
        if self.latency_sample_count == 0:
            return None
        return self.total_latency_ms / self.latency_sample_count

    def to_capability_key(self) -> str:
        return f"{self.runtime}|{self.driver_version}|{self.model}|{self.capability}|{self.task_class}|{self.constraint_profile}"


# ─── Standard capability names (importable) ───────────────────────────────────

CAPABILITY_SESSIONS = "sessions"
CAPABILITY_RESUME = "resume"
CAPABILITY_STREAMING = "streaming"
CAPABILITY_TOOL_CALLS = "tool-calls"
CAPABILITY_APPROVALS = "approvals"
CAPABILITY_SANDBOX = "sandbox"
CAPABILITY_SUBAGENTS = "subagents"
CAPABILITY_ATTACHMENTS = "attachments"
CAPABILITY_STRUCTURED_OUTPUT = "structured-output"
CAPABILITY_MEMORY_HOOKS = "memory-hooks"
CAPABILITY_PLANNING = "planning"
CAPABILITY_CODE_EXECUTION = "code-execution"
CAPABILITY_MULTI_TURN = "multi-turn"
CAPABILITY_CONCURRENT_TOOLS = "concurrent-tools"
CAPABILITY_HARNESS_INVARIANCE = "harness-invariance"
CAPABILITY_MIGRATION = "migration"
CAPABILITY_CHECKPOINTING = "checkpointing"


class BayesianCapabilityGraph(BaseModel):
    """Capability graph using Beta-Binomial evidence.

    Maintains posterior distributions for each (runtime, capability, context) key.
    Supports evidence decay so the system can adapt as runtimes change.
    """

    records: Dict[str, BetaCapabilityRecord] = Field(default_factory=dict)
    last_updated: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def _key(
        self,
        runtime: RuntimeId,
        capability: str,
        driver_version: str = "0.0.0",
        model: str = "any",
        task_class: str = "any",
        constraint_profile: str = "default",
    ) -> str:
        return f"{runtime.value}|{driver_version}|{model}|{capability}|{task_class}|{constraint_profile}"

    def _get_or_create(
        self,
        runtime: RuntimeId,
        capability: str,
        driver_version: str = "0.0.0",
        model: str = "any",
        task_class: str = "any",
        constraint_profile: str = "default",
    ) -> BetaCapabilityRecord:
        key = self._key(runtime, capability, driver_version, model, task_class, constraint_profile)
        record = self.records.get(key)
        if record is None:
            record = BetaCapabilityRecord(
                runtime=runtime.value,
                driver_version=driver_version,
                model=model,
                capability=capability,
                task_class=task_class,
                constraint_profile=constraint_profile,
            )
            self.records[key] = record
        return record

    def record_success(
        self,
        runtime: RuntimeId,
        capability: str,
        driver_version: str = "0.0.0",
        model: str = "any",
        task_class: str = "any",
        constraint_profile: str = "default",
        latency_ms: Optional[float] = None,
        decay: float = DEFAULT_DECAY,
    ) -> BetaCapabilityRecord:
        """Record a success and update the posterior."""
        record = self._get_or_create(runtime, capability, driver_version, model, task_class, constraint_profile)
        record.record_success(decay)
        if latency_ms is not None:
            record.record_latency(latency_ms)
        self.last_updated = datetime.now(timezone.utc).isoformat()
        return record

    def record_failure(
        self,
        runtime: RuntimeId,
        capability: str,
        driver_version: str = "0.0.0",
        model: str = "any",
        task_class: str = "any",
        constraint_profile: str = "default",
        latency_ms: Optional[float] = None,
        decay: float = DEFAULT_DECAY,
    ) -> BetaCapabilityRecord:
        """Record a failure and update the posterior."""
        record = self._get_or_create(runtime, capability, driver_version, model, task_class, constraint_profile)
        record.record_failure(decay)
        if latency_ms is not None:
            record.record_latency(latency_ms)
        self.last_updated = datetime.now(timezone.utc).isoformat()
        return record

    def get_reliability(
        self,
        runtime: RuntimeId,
        capability: str,
        driver_version: str = "0.0.0",
        model: str = "any",
        task_class: str = "any",
        constraint_profile: str = "default",
    ) -> float:
        """Get expected reliability E[θ] = α / (α + β) for a capability."""
        record = self._get_or_create(runtime, capability, driver_version, model, task_class, constraint_profile)
        return record.expected_reliability

    def get_confidence(
        self,
        runtime: RuntimeId,
        capability: str,
        driver_version: str = "0.0.0",
        model: str = "any",
        task_class: str = "any",
        constraint_profile: str = "default",
    ) -> float:
        """Get confidence (1 - σ) for the capability estimate."""
        record = self._get_or_create(runtime, capability, driver_version, model, task_class, constraint_profile)
        return record.confidence

    def supports(
        self,
        runtime: RuntimeId,
        capability: str,
        threshold: float = 0.5,
        **context,
    ) -> bool:
        """Check if a runtime supports a capability with sufficient reliability."""
        rel = self.get_reliability(runtime, capability, **context)
        return rel >= threshold

    def best_runtime(
        self,
        capability: str,
        available_runtimes: Optional[List[RuntimeId]] = None,
        **context,
    ) -> Optional[RuntimeId]:
        """Find the runtime with the highest expected reliability for a capability."""
        best = None
        best_rel = -1.0
        runtimes = available_runtimes or list(RuntimeId)
        for rid in runtimes:
            if rid == RuntimeId.CUSTOM:
                continue
            rel = self.get_reliability(rid, capability, **context)
            if rel > best_rel:
                best_rel = rel
                best = rid
        return best

    def query(
        self,
        runtime: RuntimeId,
        capability: str,
        **context,
    ) -> Optional[BetaCapabilityRecord]:
        """Get the full capability record (backward-compatible)."""
        key = self._key(runtime, capability, **context)
        return self.records.get(key)

    def get_stats(self) -> Dict[str, Any]:
        """Get summary statistics."""
        if not self.records:
            return {"total_records": 0}
        by_runtime: Dict[str, int] = {}
        by_capability: Dict[str, int] = {}
        total_samples = 0
        for rec in self.records.values():
            by_runtime[rec.runtime] = by_runtime.get(rec.runtime, 0) + 1
            by_capability[rec.capability] = by_capability.get(rec.capability, 0) + 1
            total_samples += rec.sample_count
        return {
            "total_records": len(self.records),
            "total_samples": total_samples,
            "by_runtime": by_runtime,
            "by_capability": by_capability,
        }
