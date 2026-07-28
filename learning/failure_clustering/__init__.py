"""Failure clustering — identifies failure signatures across runtime executions.

Level 1: Observational profiling.
Groups failures by signature, tracks frequency, and identifies root causes.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from metaharness.core.canonical.session import RuntimeId


class FailureSignature(BaseModel):
    """A cluster of similar failures."""
    signature: str  # e.g., "approval-mismatch", "tool-timeout", "malformed-output"
    runtime: str
    count: int = 0
    first_seen: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    last_seen: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    examples: List[str] = Field(default_factory=list)
    diagnosed_cause: Optional[str] = None


class FailureClusterer:
    """Clusters failures by signature for root cause analysis.

    Identifies:
    - Recurring failure patterns (approval mismatch, timeout, malformed output)
    - Runtime-specific failure signatures
    - Most common failure types per runtime
    """

    def __init__(self):
        self._clusters: Dict[str, List[FailureSignature]] = defaultdict(list)
        self._raw_failures: List[Dict[str, Any]] = []

    def record_failure(
        self,
        runtime: RuntimeId,
        signature: str,
        detail: str,
        diagnosed_cause: Optional[str] = None,
    ) -> FailureSignature:
        """Record a failure event."""
        self._raw_failures.append({
            "runtime": runtime.value,
            "signature": signature,
            "detail": detail,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })

        # Find or create cluster
        cluster = self._find_cluster(runtime, signature)
        if cluster is None:
            cluster = FailureSignature(
                signature=signature,
                runtime=runtime.value,
                diagnosed_cause=diagnosed_cause,
            )
            self._clusters[runtime.value].append(cluster)

        cluster.count += 1
        cluster.last_seen = datetime.now(timezone.utc).isoformat()
        if detail not in cluster.examples:
            cluster.examples.append(detail)

        return cluster

    def _find_cluster(
        self,
        runtime: RuntimeId,
        signature: str,
    ) -> Optional[FailureSignature]:
        for cluster in self._clusters.get(runtime.value, []):
            if cluster.signature == signature:
                return cluster
        return None

    def get_failures(self, runtime: Optional[RuntimeId] = None) -> List[FailureSignature]:
        """Get failure signatures, optionally filtered by runtime."""
        if runtime:
            return list(self._clusters.get(runtime.value, []))
        results = []
        for clusters in self._clusters.values():
            results.extend(clusters)
        return results

    def get_top_failures(self, runtime: RuntimeId, limit: int = 5) -> List[FailureSignature]:
        """Get top N most frequent failures for a runtime."""
        clusters = self._clusters.get(runtime.value, [])
        sorted_clusters = sorted(clusters, key=lambda c: c.count, reverse=True)
        return sorted_clusters[:limit]

    def get_summary(self) -> Dict[str, Any]:
        """Get failure clustering summary."""
        return {
            "total_raw_failures": len(self._raw_failures),
            "total_clusters": sum(len(v) for v in self._clusters.values()),
            "by_runtime": {
                runtime: len(clusters)
                for runtime, clusters in self._clusters.items()
            },
        }
