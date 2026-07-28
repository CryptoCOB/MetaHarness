"""Strategy selector — measures which rendering strategies work best.

Level 2: Adapter strategy selection.
Each driver can have multiple rendering strategies.
The strategy selector measures which one works best for:
  model family, task category, context length, memory type, tool configuration.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from metaharness.core.canonical.session import RuntimeId


class StrategyRecord(BaseModel):
    """Record of a rendering strategy's performance."""
    runtime: str
    strategy: str  # e.g., "xml_memory", "json_memory", "system_memory", "tool_injected_memory"
    model: str
    task_class: str
    success_rate: float = 0.0
    sample_count: int = 0
    avg_latency_ms: Optional[float] = None
    last_used: Optional[str] = None
    confidence: float = 0.0


class StrategySelector:
    """Selects the best rendering strategy based on historical performance.

    Maintains strategy records for each (runtime, model, task_class) tuple.
    The MetaHarness learning layer updates these records from execution outcomes.
    """

    def __init__(self):
        self._records: Dict[str, StrategyRecord] = {}

    def _key(self, runtime: str, model: str, task_class: str, strategy: str) -> str:
        return f"{runtime}::{model}::{task_class}::{strategy}"

    def record_outcome(
        self,
        runtime: RuntimeId,
        strategy: str,
        model: str,
        task_class: str,
        success: bool,
        latency_ms: Optional[float] = None,
    ) -> StrategyRecord:
        """Record an execution outcome for a strategy."""
        key = self._key(runtime.value, model, task_class, strategy)
        record = self._records.get(key)

        if record is None:
            record = StrategyRecord(
                runtime=runtime.value,
                strategy=strategy,
                model=model,
                task_class=task_class,
            )
            self._records[key] = record

        # Update running success rate
        record.sample_count += 1
        record.last_used = datetime.now(timezone.utc).isoformat()

        new_rate = (
            (record.success_rate * (record.sample_count - 1) + (1.0 if success else 0.0))
            / record.sample_count
        )
        record.success_rate = new_rate

        # Confidence increases with samples
        record.confidence = min(1.0, record.sample_count / 100.0)

        if latency_ms is not None:
            if record.avg_latency_ms is None:
                record.avg_latency_ms = latency_ms
            else:
                record.avg_latency_ms = (
                    (record.avg_latency_ms * (record.sample_count - 1) + latency_ms)
                    / record.sample_count
                )

        return record

    def select_strategy(
        self,
        runtime: RuntimeId,
        model: str,
        task_class: str,
        available_strategies: List[str],
    ) -> str:
        """Select the best strategy for a (runtime, model, task_class) combination."""
        best_strategy = available_strategies[0]
        best_rate = -1.0

        for strategy in available_strategies:
            key = self._key(runtime.value, model, task_class, strategy)
            record = self._records.get(key)
            if record and record.confidence > 0.1:
                # Weight by confidence
                weighted_rate = record.success_rate * record.confidence
                if weighted_rate > best_rate:
                    best_rate = weighted_rate
                    best_strategy = strategy

        return best_strategy

    def get_strategies(
        self,
        runtime: Optional[RuntimeId] = None,
        model: Optional[str] = None,
    ) -> List[StrategyRecord]:
        """Get strategy records, optionally filtered."""
        results = []
        for record in self._records.values():
            if runtime and record.runtime != runtime.value:
                continue
            if model and record.model != model:
                continue
            results.append(record)
        return results

    def get_stats(self) -> Dict[str, Any]:
        return {
            "total_strategies": len(self._records),
            "by_runtime": {
                rid: sum(1 for r in self._records.values() if r.runtime == rid)
                for rid in set(r.runtime for r in self._records.values())
            },
        }
