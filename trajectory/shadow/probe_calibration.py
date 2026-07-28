"""Probe calibration — validates probe accuracy, calibration, and stability.

Before probes can become runtime controls, they must pass:
- AUROC ≥ 0.80 (Success), ≥ 0.90 (ToolCall), ≥ 0.85 (MemoryGrounding)
- FailureClass macro-F1 ≥ 0.75
- Calibration error ≤ 0.08
- Cross-adapter degradation < 5%
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from metaharness.trajectory.hidden_schema import LayerSummary
from metaharness.trajectory.probes import (
    SuccessProbe, ToolCallProbe, MemoryGroundingProbe,
    FailureClassProbe, ProbeSuite,
)


class CalibrationResult:
    """Result of a probe calibration evaluation."""

    def __init__(self, probe_name: str):
        self.probe_name = probe_name
        self.auroc: Optional[float] = None
        self.f1_score: Optional[float] = None
        self.calibration_error: Optional[float] = None
        self.accuracy: Optional[float] = None
        self.passed: bool = False
        self.thresholds: Dict[str, float] = {}
        self.details: Dict[str, Any] = {}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "probe": self.probe_name,
            "auroc": self.auroc,
            "f1": self.f1_score,
            "calibration_error": self.calibration_error,
            "accuracy": self.accuracy,
            "passed": self.passed,
            "thresholds": self.thresholds,
            "details": self.details,
        }


class ProbeCalibrator:
    """Validates probe accuracy and calibration.

    Uses held-out labeled data to measure:
    - AUROC (discrimination)
    - F1 score (precision-recall balance)
    - Calibration error (confidence accuracy)
    - Accuracy (overall correctness)

    Passes/fails based on configured thresholds.
    """

    DEFAULT_THRESHOLDS = {
        "success": {"auroc": 0.80, "calibration_error": 0.08},
        "tool_call": {"auroc": 0.90, "calibration_error": 0.08},
        "memory_grounding": {"auroc": 0.85, "calibration_error": 0.08},
        "failure_class": {"f1": 0.75, "calibration_error": 0.08},
    }

    def __init__(self, thresholds: Optional[Dict[str, Dict[str, float]]] = None):
        self.thresholds = thresholds or self.DEFAULT_THRESHOLDS

    def calibrate_probe(
        self,
        probe_name: str,
        predictions: List[float],
        labels: List[int],
        confidence_scores: Optional[List[float]] = None,
    ) -> CalibrationResult:
        """Calibrate a single probe on labeled data.

        Args:
            probe_name: "success", "tool_call", "memory_grounding", or "failure_class"
            predictions: predicted probabilities (0.0-1.0)
            labels: ground truth (0 or 1)
            confidence_scores: predicted confidence values (if different from predictions)
        """
        result = CalibrationResult(probe_name)

        if not predictions or not labels:
            result.passed = False
            result.details["error"] = "Empty predictions or labels"
            return result

        n = min(len(predictions), len(labels))
        predictions = predictions[:n]
        labels = labels[:n]
        conf = confidence_scores or predictions

        # Accuracy
        correct = sum(
            1 for p, l in zip(predictions, labels)
            if (p >= 0.5) == (l == 1)
        )
        result.accuracy = correct / n

        # AUROC (simplified — uses concordance probability)
        result.auroc = self._compute_auroc(predictions, labels)

        # F1 score
        tp = sum(1 for p, l in zip(predictions, labels) if p >= 0.5 and l == 1)
        fp = sum(1 for p, l in zip(predictions, labels) if p >= 0.5 and l == 0)
        fn = sum(1 for p, l in zip(predictions, labels) if p < 0.5 and l == 1)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        result.f1_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        # Calibration error — ECE (Expected Calibration Error)
        result.calibration_error = self._compute_ece(predictions, labels, n_bins=10)

        # Check thresholds
        thresholds_for_probe = self.thresholds.get(probe_name, {})
        failures = []

        if "auroc" in thresholds_for_probe:
            min_auroc = thresholds_for_probe["auroc"]
            if result.auroc < min_auroc:
                failures.append(f"AUROC {result.auroc:.3f} < {min_auroc}")

        if "f1" in thresholds_for_probe:
            min_f1 = thresholds_for_probe["f1"]
            if result.f1_score < min_f1:
                failures.append(f"F1 {result.f1_score:.3f} < {min_f1}")

        if "calibration_error" in thresholds_for_probe:
            max_ece = thresholds_for_probe["calibration_error"]
            if result.calibration_error > max_ece:
                failures.append(f"ECE {result.calibration_error:.4f} > {max_ece}")

        result.passed = len(failures) == 0
        result.details["failures"] = failures

        return result

    def _compute_auroc(self, predictions: List[float], labels: List[int]) -> float:
        """Compute AUROC using the Mann-Whitney U statistic.

        Higher values = better discrimination between positive and negative classes.
        """
        pairs = list(zip(predictions, labels))
        pos = [(p, l) for p, l in pairs if l == 1]
        neg = [(p, l) for p, l in pairs if l == 0]

        if not pos or not neg:
            return 0.5

        concordant = 0
        total = 0
        for p_pred, _ in pos:
            for n_pred, _ in neg:
                if p_pred > n_pred:
                    concordant += 1
                elif p_pred == n_pred:
                    concordant += 0.5
                total += 1

        return concordant / total if total > 0 else 0.5

    def _compute_ece(
        self,
        predictions: List[float],
        labels: List[int],
        n_bins: int = 10,
    ) -> float:
        """Compute Expected Calibration Error.

        Measures how well confidence matches accuracy.
        Lower is better (0 = perfectly calibrated).
        """
        if not predictions:
            return 1.0

        bin_size = 1.0 / n_bins
        total = len(predictions)
        ece = 0.0

        for b in range(n_bins):
            low = b * bin_size
            high = (b + 1) * bin_size

            bin_preds = [p for p in predictions if low <= p < high]
            bin_labels = [l for p, l in zip(predictions, labels) if low <= p < high]

            if not bin_preds:
                continue

            bin_conf = sum(bin_preds) / len(bin_preds)
            bin_acc = sum(bin_labels) / len(bin_labels) if bin_labels else 0
            bin_weight = len(bin_preds) / total

            ece += bin_weight * abs(bin_acc - bin_conf)

        return ece


class CrossAdapterValidator:
    """Validates that probes don't degrade across adapter versions."""

    def __init__(self, max_degradation: float = 0.05):
        self.max_degradation = max_degradation
        self._results: Dict[str, Dict[str, CalibrationResult]] = {}

    def record(self, adapter: str, probe_name: str, result: CalibrationResult) -> None:
        """Record a calibration result for an adapter version."""
        if adapter not in self._results:
            self._results[adapter] = {}
        self._results[adapter][probe_name] = result

    def check_degradation(self, v1: str, v2: str) -> List[str]:
        """Check for degradation from v1 to v2.

        Returns list of violations (empty = pass).
        """
        violations = []
        r1 = self._results.get(v1, {})
        r2 = self._results.get(v2, {})

        for probe_name in set(list(r1.keys()) + list(r2.keys())):
            res1 = r1.get(probe_name)
            res2 = r2.get(probe_name)
            if res1 is None or res2 is None:
                continue

            for metric in ["auroc", "f1_score", "accuracy"]:
                v1_val = getattr(res1, metric, None) or 0
                v2_val = getattr(res2, metric, None) or 0
                if v1_val > 0 and v2_val < v1_val * (1 - self.max_degradation):
                    violations.append(
                        f"{probe_name}.{metric}: {v1_val:.3f} → {v2_val:.3f} "
                        f"(degradation {((v1_val - v2_val) / v1_val * 100):.1f}%)"
                    )

        return violations
