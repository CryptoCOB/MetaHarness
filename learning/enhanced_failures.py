"""Enhanced failure clustering — structured failure signatures with counterfactual replay support.

Every failure record includes:
  runtime, driver_version, model, task_class, strategy,
  phase, error_code, event_prefix, policy_state,
  context_length, memory_count, reproducible flag

Supports counterfactual replay: same turn + alternate renderer, parser, context, etc.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from metaharness.core.canonical.session import RuntimeId


class StructuredFailureRecord(BaseModel):
    """Full structured failure signature with replay metadata."""
    failure_id: str = Field(default_factory=lambda: f"fail_{datetime.now(timezone.utc).timestamp():.0f}")

    # Identity
    runtime: str
    driver_version: str = "0.0.0"
    model: str = "any"
    task_class: str = "any"
    strategy: str = "default"

    # Failure context
    phase: str = "unknown"  # "render" | "execute" | "tool_call" | "tool_result_parse" | "memory" | "policy"
    error_code: str
    error_message: str = ""

    # Execution context at time of failure
    event_prefix: List[str] = Field(default_factory=list)  # last 5 event types
    policy_state: Dict[str, Any] = Field(default_factory=dict)
    context_length: int = 0
    memory_count: int = 0

    # Reproducibility
    reproducible: bool = True
    replay_hints: Dict[str, Any] = Field(default_factory=dict)

    # Timing
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    # Diagnostics
    diagnosed_cause: Optional[str] = None
    related_failures: List[str] = Field(default_factory=list)


class FailureCluster(BaseModel):
    """A cluster of related failures."""
    cluster_id: str = Field(default_factory=lambda: f"fc_{datetime.now(timezone.utc).timestamp():.0f}")
    error_code: str
    runtime: str
    count: int = 0
    first_seen: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    last_seen: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    records: List[StructuredFailureRecord] = Field(default_factory=list)
    diagnosed_cause: Optional[str] = None


class CounterfactualProbe:
    """Represents a controlled change to test a failure hypothesis.

    Replay the failed turn under:
      same turn + alternate renderer
      same turn + alternate parser
      same turn + shorter context
      same turn + different tool binding
      same turn + different runtime
    """

    def __init__(self, original: StructuredFailureRecord):
        self.original = original
        self.probes: List[Dict[str, Any]] = []

    def add_probe(
        self,
        variant: str,
        hypothesis: str,
        expected_outcome: str,
    ) -> None:
        self.probes.append({
            "variant": variant,
            "hypothesis": hypothesis,
            "expected_outcome": expected_outcome,
        })

    def to_dict(self) -> Dict[str, Any]:
        return {
            "original_failure_id": self.original.failure_id,
            "original_error_code": self.original.error_code,
            "probes": self.probes,
        }


class EnhancedFailureClusterer:
    """Enhanced failure clustering with structured records and replay support.

    Groups failures by (runtime, error_code, phase) triple.
    Generates counterfactual probes for root cause diagnosis.
    """

    def __init__(self):
        self._clusters: Dict[str, FailureCluster] = {}
        self._records: List[StructuredFailureRecord] = []
        self._probes: List[CounterfactualProbe] = []

    def record_failure(
        self,
        runtime: RuntimeId,
        error_code: str,
        error_message: str = "",
        phase: str = "unknown",
        driver_version: str = "0.0.0",
        model: str = "any",
        task_class: str = "any",
        strategy: str = "default",
        event_prefix: Optional[List[str]] = None,
        policy_state: Optional[Dict[str, Any]] = None,
        context_length: int = 0,
        memory_count: int = 0,
        reproducible: bool = True,
        diagnosed_cause: Optional[str] = None,
    ) -> StructuredFailureRecord:
        """Record a structured failure event."""
        record = StructuredFailureRecord(
            runtime=runtime.value if isinstance(runtime, RuntimeId) else runtime,
            driver_version=driver_version,
            model=model,
            task_class=task_class,
            strategy=strategy,
            phase=phase,
            error_code=error_code,
            error_message=error_message,
            event_prefix=event_prefix or [],
            policy_state=policy_state or {},
            context_length=context_length,
            memory_count=memory_count,
            reproducible=reproducible,
            diagnosed_cause=diagnosed_cause,
        )
        self._records.append(record)

        # Find or create cluster
        cluster_key = f"{runtime.value if isinstance(runtime, RuntimeId) else runtime}|{error_code}|{phase}"
        cluster = self._clusters.get(cluster_key)
        if cluster is None:
            cluster = FailureCluster(
                error_code=error_code,
                runtime=runtime.value if isinstance(runtime, RuntimeId) else runtime,
                diagnosed_cause=diagnosed_cause,
            )
            self._clusters[cluster_key] = cluster

        cluster.count += 1
        cluster.last_seen = record.timestamp
        cluster.records.append(record)

        return record

    def create_counterfactual_probes(
        self,
        record: StructuredFailureRecord,
    ) -> CounterfactualProbe:
        """Generate counterfactual probes for a failure record."""
        probe = CounterfactualProbe(record)

        # Alternate renderer
        probe.add_probe(
            variant="alternate_renderer",
            hypothesis="Failure is specific to the current rendering strategy",
            expected_outcome="error_code differs or resolves",
        )

        # Alternate parser (if phase involves parsing)
        if "parse" in record.phase.lower() or "result" in record.phase.lower():
            probe.add_probe(
                variant="alternate_parser",
                hypothesis="Failure is caused by parser not handling this output format",
                expected_outcome="error resolves with fallback parser",
            )

        # Shorter context
        if record.context_length > 8000:
            probe.add_probe(
                variant="shorter_context",
                hypothesis="Failure is caused by context overflow or truncation",
                expected_outcome="error resolves with context under 8K",
            )

        # Different tool binding
        probe.add_probe(
            variant="alternate_tool_binding",
            hypothesis="Failure is caused by incorrect tool argument mapping",
            expected_outcome="error_code changes or resolves",
        )

        # Different runtime
        probe.add_probe(
            variant="alternate_runtime",
            hypothesis="Failure is specific to this runtime version",
            expected_outcome="error does not reproduce on other runtime",
        )

        self._probes.append(probe)
        return probe

    def get_clusters(
        self,
        runtime: Optional[str] = None,
        error_code: Optional[str] = None,
    ) -> List[FailureCluster]:
        """Get failure clusters, optionally filtered."""
        results = []
        for cluster in self._clusters.values():
            if runtime and cluster.runtime != runtime:
                continue
            if error_code and cluster.error_code != error_code:
                continue
            results.append(cluster)
        return results

    def get_top_failures(self, runtime: str, limit: int = 5) -> List[FailureCluster]:
        """Get top N most frequent failure clusters for a runtime."""
        clusters = [c for c in self._clusters.values() if c.runtime == runtime]
        sorted_clusters = sorted(clusters, key=lambda c: c.count, reverse=True)
        return sorted_clusters[:limit]

    def get_summary(self) -> Dict[str, Any]:
        return {
            "total_records": len(self._records),
            "total_clusters": len(self._clusters),
            "total_probes": len(self._probes),
            "by_runtime": {
                rid: sum(1 for c in self._clusters.values() if c.runtime == rid)
                for rid in set(c.runtime for c in self._clusters.values())
            },
        }
