"""Base experiment — lifecycle, output artifacts, metric computation."""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from metaharness.trajectory.shadow.shadow_runner import ShadowRunner


class ExperimentResult:
    """Structured output from an experiment run."""

    def __init__(self, experiment_id: str, name: str):
        self.experiment_id = experiment_id
        self.name = name
        self.config: Dict[str, Any] = {}
        self.metrics: Dict[str, Any] = {}
        self.results: List[Dict[str, Any]] = []
        self.failures: List[Dict[str, Any]] = []
        self.passed: bool = False
        self.summary: str = ""
        self.started_at: str = datetime.now(timezone.utc).isoformat()
        self.completed_at: str = ""

    def to_manifest(self) -> Dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "name": self.name,
            "config": self.config,
            "metrics": self.metrics,
            "passed": self.passed,
            "summary": self.summary,
            "total_cases": len(self.results),
            "total_failures": len(self.failures),
            "started_at": self.started_at,
            "completed_at": self.completed_at,
        }


class BaseExperiment(ABC):
    """Abstract base for all experiments.

    Lifecycle:
      1. configure() — load config
      2. setup() — prepare resources
      3. run_case() — per-case logic (overridden by subclass)
      4. run_all() — orchestrates all cases
      5. compute_metrics() — aggregate results
      6. report() — produce structured output
    """

    def __init__(self, name: str, output_dir: str = "artifacts/experiments"):
        self.name = name
        self.output_dir = output_dir
        self.result = ExperimentResult(
            experiment_id=uuid.uuid4().hex[:12],
            name=name,
        )

    @abstractmethod
    def configure(self, config: Dict[str, Any]) -> None:
        """Load and validate experiment configuration."""

    @abstractmethod
    def setup(self) -> None:
        """Prepare resources for the experiment."""

    @abstractmethod
    def run_case(self, case: Dict[str, Any]) -> Dict[str, Any]:
        """Run a single test case. Returns result dict."""

    def run_all(self, cases: List[Dict[str, Any]]) -> ExperimentResult:
        """Run all cases and compute metrics."""
        self.result.started_at = datetime.now(timezone.utc).isoformat()
        self.result.config = getattr(self, '_config', {})

        for i, case in enumerate(cases):
            try:
                case_result = self.run_case(case)
                self.result.results.append(case_result)
                if not case_result.get("passed", True):
                    self.result.failures.append({
                        "case_index": i,
                        "case": case,
                        "result": case_result,
                    })
            except Exception as e:
                self.result.failures.append({
                    "case_index": i,
                    "case": case,
                    "error": str(e),
                })

        self.compute_metrics()
        self.result.completed_at = datetime.now(timezone.utc).isoformat()
        self.export()
        return self.result

    @abstractmethod
    def compute_metrics(self) -> None:
        """Compute aggregate metrics from results."""

    def export(self) -> str:
        """Export experiment artifacts to disk."""
        exp_dir = f"{self.output_dir}/{self.result.experiment_id}"
        os.makedirs(exp_dir, exist_ok=True)

        # Config
        with open(f"{exp_dir}/config.json", "w") as f:
            json.dump(self.result.config, f, indent=2, default=str)

        # Results
        with open(f"{exp_dir}/raw_results.jsonl", "w") as f:
            for r in self.result.results:
                f.write(json.dumps(r, default=str) + "\n")

        # Failures
        with open(f"{exp_dir}/failures.jsonl", "w") as f:
            for fail in self.result.failures:
                f.write(json.dumps(fail, default=str) + "\n")

        # Metrics
        with open(f"{exp_dir}/metrics.json", "w") as f:
            json.dump(self.result.metrics, f, indent=2, default=str)

        # Manifest
        manifest = self.result.to_manifest()
        manifest["output_dir"] = exp_dir
        with open(f"{exp_dir}/manifest.json", "w") as f:
            json.dump(manifest, f, indent=2, default=str)

        return exp_dir

    def report(self) -> str:
        """Generate a human-readable markdown report."""
        return self._default_report()

    def _default_report(self) -> str:
        m = self.result.metrics
        lines = [
            f"# Experiment: {self.name}",
            f"",
            f"**ID:** {self.result.experiment_id}",
            f"**Status:** {'PASSED' if self.result.passed else 'FAILED'}",
            f"**Total cases:** {len(self.result.results)}",
            f"**Failures:** {len(self.result.failures)}",
            f"",
            f"## Metrics",
            f"",
        ]
        for k, v in sorted(m.items()):
            if isinstance(v, float):
                lines.append(f"- **{k}:** {v:.4f}")
            else:
                lines.append(f"- **{k}:** {v}")
        lines.append("")
        for fail in self.result.failures[:10]:
            lines.append(f"- ❌ Case {fail.get('case_index', '?')}: {fail.get('result', {}).get('error', 'failure')}")
        if len(self.result.failures) > 10:
            lines.append(f"- ... and {len(self.result.failures) - 10} more failures")
        return "\n".join(lines)
