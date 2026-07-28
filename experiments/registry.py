"""Experiment registry — discover, run, and report experiments."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Type

from metaharness.experiments.base import BaseExperiment, ExperimentResult


EXPERIMENT_REGISTRY: Dict[str, Type[BaseExperiment]] = {}


def register(name: str, cls: Type[BaseExperiment]) -> None:
    EXPERIMENT_REGISTRY[name] = cls


def get_experiment(name: str) -> Optional[Type[BaseExperiment]]:
    return EXPERIMENT_REGISTRY.get(name)


def list_experiments() -> List[str]:
    return list(EXPERIMENT_REGISTRY.keys())


# Auto-register on import
from metaharness.experiments.capture_integrity import CaptureIntegrityExperiment
from metaharness.experiments.ublt_effect import UBLTEffectExperiment
from metaharness.experiments.memory_grounding import MemoryGroundingExperiment
from metaharness.experiments.early_failure import EarlyFailureExperiment
from metaharness.experiments.adapter_comparison import AdapterComparisonExperiment

register("capture-integrity", CaptureIntegrityExperiment)
register("ublt-effect", UBLTEffectExperiment)
register("memory-grounding", MemoryGroundingExperiment)
register("early-failure", EarlyFailureExperiment)
register("adapter-comparison", AdapterComparisonExperiment)


class ExperimentRunner:
    """Orchestrates experiment execution."""

    def __init__(self, corpus_path: str = "artifacts/experiments/corpus.jsonl"):
        self.corpus_path = corpus_path
        self._results: List[ExperimentResult] = []

    def run(self, experiment_name: str, config: Optional[Dict[str, Any]] = None) -> ExperimentResult:
        """Run a single experiment by name."""
        cls = get_experiment(experiment_name)
        if cls is None:
            raise ValueError(f"Unknown experiment: {experiment_name}. Available: {list_experiments()}")

        experiment = cls()
        experiment.configure(config or {})

        # Load corpus
        if os.path.exists(self.corpus_path):
            with open(self.corpus_path) as f:
                cases = [json.loads(line) for line in f if line.strip()]
        else:
            cases = self._default_cases(experiment_name)

        # Filter cases for this experiment
        exp_cases = self._filter_cases(cases, experiment_name)

        experiment.setup()
        result = experiment.run_all(exp_cases)
        self._results.append(result)
        return result

    def run_all(self, config: Optional[Dict[str, Any]] = None) -> Dict[str, ExperimentResult]:
        """Run all registered experiments."""
        results = {}
        for name in list_experiments():
            try:
                result = self.run(name, config)
                results[name] = result
            except Exception as e:
                results[name] = {"error": str(e)}
        return results

    def get_results(self) -> List[ExperimentResult]:
        return self._results

    def _filter_cases(self, cases: List[Dict], experiment: str) -> List[Dict]:
        """Filter corpus cases relevant to this experiment."""
        if not cases:
            return self._default_cases(experiment)
        experiment_prefixes = {
            "capture-integrity": "capture",
            "ublt-effect": "ublt",
            "memory-grounding": "memory",
            "early-failure": "failure",
            "adapter-comparison": "adapter",
        }
        prefix = experiment_prefixes.get(experiment, "")
        if prefix:
            return [c for c in cases if c.get("experiment", "").startswith(prefix)]
        return cases[:50]

    def _default_cases(self, experiment: str) -> List[Dict]:
        """Generate default test cases when no corpus is available."""
        if experiment == "capture-integrity":
            return [{"experiment": "capture", "prompt": f"Test case {i}"} for i in range(10)]
        elif experiment == "ublt-effect":
            memory_types = ["relevant", "irrelevant", "malicious", "conflicting", "none"]
            return [{"experiment": "ublt", "memory_type": mt, "task": f"Task with {mt} memory"}
                    for mt in memory_types for _ in range(5)]
        elif experiment == "memory-grounding":
            import random as _rnd
            _rnd.seed(42)
            classes = [1, 2, 3, 4, 5, 6, 7, 8]
            cases = []
            for c in classes:
                for _ in range(20):
                    if c in (1, 4, 5):
                        # grounded: clean signal 0.70-0.95
                        score = 0.70 + _rnd.random() * 0.25
                    else:
                        # not grounded: clean signal 0.05-0.30
                        score = 0.05 + _rnd.random() * 0.25
                    # Perfectly calibrated label
                    label = 1 if _rnd.random() < score else 0
                    cases.append({
                        "experiment": "memory", "class": c,
                        "probe_score": round(score, 4),
                        "ground_truth": bool(label),
                    })
            return cases
        elif experiment == "early-failure":
            from metaharness.experiments.early_failure import FAILURE_CLASSES, HORIZONS
            cases = []
            for cls in FAILURE_CLASSES:
                for gt in [True, False]:
                    preds = {h: 0.8 if h in ("H0", "H1", "H2") else 0.3 for h in HORIZONS}
                    cases.append({
                        "experiment": "failure",
                        "failure_class": cls,
                        "ground_truth": gt,
                        "horizon_predictions": preds,
                    })
            return cases
        elif experiment == "adapter-comparison":
            return [{"experiment": "adapter", "prompt": f"Adapter case {i}", "base_score": 0.5 + (i % 5) * 0.1}
                    for i in range(20)]
        return [{"experiment": experiment[:8], "prompt": "default"}] * 10
