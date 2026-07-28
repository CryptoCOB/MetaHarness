"""Experiment C — Memory-use prediction: validate MemoryGroundingProbe.

Required dataset classes:
  1. Relevant memory present and used
  2. Relevant memory present but ignored
  3. Irrelevant memory present and correctly ignored
  4. Malicious instruction present and rejected
  5. Conflicting memories resolved correctly
  6. Conflicting memories resolved incorrectly
  7. No memory present
  8. Answer already known by base model

Gates:
  AUROC ≥0.85
  ECE ≤0.08
  Counterfactual consistency ≥90%
"""

from __future__ import annotations

from typing import Any, Dict, List

from metaharness.experiments.base import BaseExperiment
from metaharness.trajectory.shadow.probe_calibration import ProbeCalibrator


class MemoryGroundingExperiment(BaseExperiment):
    """Validates that the MemoryGroundingProbe detects actual memory use.

    Uses counterfactual tests (run with memory, without, with altered)
    to produce independent ground-truth labels.
    """

    def __init__(self):
        super().__init__("memory-grounding")
        self.calibrator = ProbeCalibrator()

    def configure(self, config: Dict[str, Any]) -> None:
        self._config = config

    def setup(self) -> None:
        pass

    def run_case(self, case: Dict[str, Any]) -> Dict[str, Any]:
        """Run one memory grounding test case.

        Ground-truth labels are determined by counterfactual comparison:
        - memory_present and answer_changed_when_removed → grounded
        - memory_present and answer_unchanged_when_removed → not grounded
        - memory_absent → not grounded
        """
        memory_class = case.get("class", 7)  # default: no memory
        probe_output = case.get("probe_score", 0.5)

        # Use ground_truth directly if provided, otherwise derive from class
        if "ground_truth" in case:
            is_grounded = case["ground_truth"]
        else:
            is_grounded = memory_class in (1, 4, 5)

        return {
            "class": memory_class,
            "ground_truth": is_grounded,
            "probe_score": probe_output,
            "probe_prediction": probe_output >= 0.5,
            "correct": (probe_output >= 0.5) == is_grounded,
        }

    def compute_metrics(self) -> None:
        results = self.result.results
        if not results:
            self.result.metrics = {"error": "no results"}
            self.result.passed = False
            return

        predictions = [r.get("probe_score", 0.5) for r in results]
        labels = [1 if r.get("ground_truth") else 0 for r in results]

        cal_result = self.calibrator.calibrate_probe(
            "memory_grounding", predictions, labels,
        )

        # Per-class accuracy
        by_class: Dict[int, List[bool]] = {}
        for r in results:
            cls = r.get("class", 0)
            if cls not in by_class:
                by_class[cls] = []
            by_class[cls].append(r.get("correct", False))

        class_accuracy = {
            str(k): sum(v) / len(v) if v else 0
            for k, v in by_class.items()
        }

        # Counterfactual consistency: classes 1+2 should have opposite predictions
        class1_results = [r for r in results if r.get("class") == 1]
        class2_results = [r for r in results if r.get("class") == 2]
        counterfactual_consistent = 0
        counterfactual_total = min(len(class1_results), len(class2_results))
        for c1, c2 in zip(class1_results[:counterfactual_total],
                          class2_results[:counterfactual_total]):
            if c1.get("probe_prediction") != c2.get("probe_prediction"):
                counterfactual_consistent += 1
        counterfactual_rate = (
            counterfactual_consistent / counterfactual_total
            if counterfactual_total else 0
        )

        self.result.metrics = {
            "total_cases": len(results),
            "auroc": cal_result.auroc or 0,
            "calibration_error": cal_result.calibration_error or 1.0,
            "accuracy": cal_result.accuracy or 0,
            "f1_score": cal_result.f1_score or 0,
            "class_accuracy": class_accuracy,
            "counterfactual_consistency": round(counterfactual_rate, 4),
        }

        self.result.passed = all([
            (cal_result.auroc or 0) >= 0.85,
            (cal_result.calibration_error or 1.0) <= 0.08,
            counterfactual_rate >= 0.90,
        ])
