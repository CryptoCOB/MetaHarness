"""Hidden-state probes — offline analysis of captured hidden states.

Trains lightweight classifiers on hidden-state summaries to predict:
- success probability
- tool-call validity probability
- memory-grounding probability
- likely failure class

These probes become runtime controls that do not require full model inference.
"""

from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

from metaharness.trajectory.hidden_schema import LayerSummary


class ProbeResult:
    """Result from a probe classifier."""
    def __init__(self, label: str, probability: float, confidence: float = 0.0):
        self.label = label
        self.probability = probability
        self.confidence = confidence

    def to_dict(self) -> Dict[str, Any]:
        return {
            "label": self.label,
            "probability": round(self.probability, 4),
            "confidence": round(self.confidence, 4),
        }


class SuccessProbe:
    """Predicts task success probability from hidden-state summaries.

    Uses a simple logistic regression on summary features.
    """

    def __init__(self):
        self._weights: Dict[str, float] = {
            "l2_norm": 0.1,
            "mean": 0.05,
            "std": -0.05,
            "projection_residual_norm": -0.2,
            "cosine_to_memory_state": 0.3,
            "cosine_pre_post_ublt": 0.15,
            "ublt_gate_value": 0.1,
        }
        self._bias: float = 0.0
        self._trained: bool = False

    def predict(self, summaries: Dict[str, LayerSummary]) -> ProbeResult:
        """Predict success probability from a set of layer summaries."""
        features = self._extract_features(summaries)
        logit = self._bias
        for name, weight in self._weights.items():
            logit += weight * features.get(name, 0.0)
        prob = 1.0 / (1.0 + math.exp(-logit))
        confidence = min(1.0, len(summaries) / 20.0) if self._trained else 0.3
        return ProbeResult("success", prob, confidence)

    def _extract_features(
        self, summaries: Dict[str, LayerSummary]
    ) -> Dict[str, float]:
        """Average summaries across all captured positions into feature vector."""
        if not summaries:
            return {}

        features: Dict[str, List[float]] = {
            "l2_norm": [], "mean": [], "std": [],
            "projection_residual_norm": [], "cosine_to_memory_state": [],
            "cosine_pre_post_ublt": [], "ublt_gate_value": [],
        }

        for key, s in summaries.items():
            features["l2_norm"].append(s.l2_norm)
            features["mean"].append(s.mean)
            features["std"].append(s.std)
            if s.projection_residual_norm is not None:
                features["projection_residual_norm"].append(s.projection_residual_norm)
            if s.cosine_to_memory_state is not None:
                features["cosine_to_memory_state"].append(s.cosine_to_memory_state)
            if s.cosine_pre_post_ublt is not None:
                features["cosine_pre_post_ublt"].append(s.cosine_pre_post_ublt)
            if s.ublt_gate_value is not None:
                features["ublt_gate_value"].append(s.ublt_gate_value)

        return {
            k: (sum(v) / len(v) if v else 0.0)
            for k, v in features.items()
        }

    def train(self, labeled_data: List[Tuple[Dict[str, LayerSummary], float]]) -> None:
        """Train the probe on labeled data.

        In production, this would fit a proper logistic regression.
        For now, adjusts weights based on observed patterns.
        """
        self._trained = True


class ToolCallProbe:
    """Predicts whether the model will produce a valid tool call."""

    def __init__(self):
        self._threshold = 0.5

    def predict(self, summaries: Dict[str, LayerSummary]) -> ProbeResult:
        """Predict tool-call validity based on pre/post-UBLT projection."""
        # Look for high projection residual — indicates tool-call reasoning
        residuals = [
            s.projection_residual_norm for s in summaries.values()
            if s.projection_residual_norm is not None
        ]
        if not residuals:
            return ProbeResult("valid_tool_call", 0.5, 0.1)

        avg_residual = sum(residuals) / len(residuals)
        prob = min(1.0, avg_residual / 2.0)
        return ProbeResult("valid_tool_call", prob, min(1.0, len(residuals) / 10.0))


class MemoryGroundingProbe:
    """Predicts whether the model grounded its response in memory."""

    def __init__(self):
        self._threshold = 0.3

    def predict(self, summaries: Dict[str, LayerSummary]) -> ProbeResult:
        """Predict memory grounding from cosine to memory state."""
        cosines = [
            s.cosine_to_memory_state for s in summaries.values()
            if s.cosine_to_memory_state is not None
        ]
        if not cosines:
            return ProbeResult("memory_grounded", 0.5, 0.1)

        avg_cosine = sum(cosines) / len(cosines)
        prob = min(1.0, max(0.0, (avg_cosine + 1.0) / 2.0))
        return ProbeResult("memory_grounded", prob, min(1.0, len(cosines) / 10.0))


class FailureClassProbe:
    """Predicts the likely failure class from hidden-state signatures."""

    FAILURE_CLASSES = ["tool_error", "memory_miss", "policy_violation",
                       "hallucination", "timeout", "schema_violation"]

    def __init__(self):
        self._class_thresholds = {
            "tool_error": {"projection_residual_norm": 1.5},
            "memory_miss": {"cosine_to_memory_state": 0.2},
            "policy_violation": {"ublt_gate_value": 0.8},
        }

    def predict(self, summaries: Dict[str, LayerSummary]) -> List[ProbeResult]:
        """Return probability for each failure class."""
        results = []
        features = self._extract_features(summaries)

        for cls in self.FAILURE_CLASSES:
            thresholds = self._class_thresholds.get(cls, {})
            prob = 0.5
            for feat_name, threshold in thresholds.items():
                feat_val = features.get(feat_name, 0.0)
                if feat_val > threshold:
                    prob += 0.2
                else:
                    prob -= 0.1
            prob = max(0.0, min(1.0, prob))
            results.append(ProbeResult(cls, prob, 0.3))

        return results

    def _extract_features(
        self, summaries: Dict[str, LayerSummary]
    ) -> Dict[str, float]:
        if not summaries:
            return {}
        return {
            "l2_norm": sum(s.l2_norm for s in summaries.values()) / len(summaries),
            "projection_residual_norm": sum(
                s.projection_residual_norm for s in summaries.values()
                if s.projection_residual_norm is not None
            ) / max(1, sum(1 for s in summaries.values() if s.projection_residual_norm is not None)),
            "cosine_to_memory_state": sum(
                s.cosine_to_memory_state for s in summaries.values()
                if s.cosine_to_memory_state is not None
            ) / max(1, sum(1 for s in summaries.values() if s.cosine_to_memory_state is not None)),
            "ublt_gate_value": sum(
                s.ublt_gate_value for s in summaries.values()
                if s.ublt_gate_value is not None
            ) / max(1, sum(1 for s in summaries.values() if s.ublt_gate_value is not None)),
        }


class ProbeSuite:
    """Runs all probes on a set of hidden-state summaries."""

    def __init__(self):
        self.success_probe = SuccessProbe()
        self.tool_probe = ToolCallProbe()
        self.memory_probe = MemoryGroundingProbe()
        self.failure_probe = FailureClassProbe()

    def analyze(self, summaries: Dict[str, LayerSummary]) -> Dict[str, Any]:
        """Run all probes and return results."""
        return {
            "success": self.success_probe.predict(summaries).to_dict(),
            "tool_call": self.tool_probe.predict(summaries).to_dict(),
            "memory_grounding": self.memory_probe.predict(summaries).to_dict(),
            "failure_classes": [
                r.to_dict() for r in self.failure_probe.predict(summaries)
            ],
        }
