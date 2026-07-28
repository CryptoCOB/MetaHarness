"""Shadow advisory — probes produce runtime recommendations without taking control.

Progression:
  observe → compare → advisory signal → shadow intervention → bounded intervention → production control

This module implements stages 1-3: observe, compare, advisory.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from metaharness.trajectory.hidden_schema import LayerSummary
from metaharness.trajectory.probes import ProbeSuite
from metaharness.trajectory.shadow.probe_calibration import (
    ProbeCalibrator, CalibrationResult,
)


class AdvisorySignal:
    """A runtime recommendation from probe analysis.

    Does NOT affect execution. Provides information for human or
    automatic review.
    """

    def __init__(
        self,
        source: str,
        signal_type: str,
        severity: str,
        message: str,
        confidence: float,
        probe_results: Optional[Dict[str, Any]] = None,
    ):
        self.source = source
        self.signal_type = signal_type  # "continue", "retry", "suppress_memory", "change_tool", "verify", "reroute", "terminate"
        self.severity = severity  # "info", "warning", "critical"
        self.message = message
        self.confidence = confidence
        self.probe_results = probe_results or {}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "signal_type": self.signal_type,
            "severity": self.severity,
            "message": self.message,
            "confidence": round(self.confidence, 4),
            "probe_results": self.probe_results,
        }


class AdvisoryEngine:
    """Generates advisory signals from probe results.

    Stage 1-3: observe, compare, advisory.
    Does not implement intervention (stages 4-6).
    """

    def __init__(self, probe_suite: Optional[ProbeSuite] = None,
                 calibrator: Optional[ProbeCalibrator] = None):
        self.probe_suite = probe_suite or ProbeSuite()
        self.calibrator = calibrator or ProbeCalibrator()
        self._signals: List[AdvisorySignal] = []

    def analyze(self, summaries: Dict[str, LayerSummary]) -> List[AdvisorySignal]:
        """Run probes on hidden-state summaries and generate advisory signals.

        Returns list of AdvisorySignal objects.
        """
        signals = []
        probe_results = self.probe_suite.analyze(summaries)

        # 1. Low success probability → consider more memory retrieval
        success = probe_results.get("success", {})
        success_prob = success.get("probability", 0.5)
        if success_prob < 0.4:
            signals.append(AdvisorySignal(
                source="SuccessProbe",
                signal_type="retrieve_more",
                severity="warning",
                message=f"Low success probability ({success_prob:.2f}). "
                        f"Consider retrieving additional memory before responding.",
                confidence=success_prob,
                probe_results={"success": success},
            ))

        # 2. Low memory grounding → memory may be irrelevant
        grounding = probe_results.get("memory_grounding", {})
        grounding_prob = grounding.get("probability", 0.5)
        if grounding_prob < 0.3 and success_prob < 0.5:
            signals.append(AdvisorySignal(
                source="MemoryGroundingProbe",
                signal_type="suppress_memory",
                severity="info",
                message=f"Low memory grounding ({grounding_prob:.2f}). "
                        f"Memory may be irrelevant or distracting.",
                confidence=grounding_prob,
                probe_results={"memory_grounding": grounding},
            ))

        # 3. Tool call validity concern
        tool = probe_results.get("tool_call", {})
        tool_prob = tool.get("probability", 0.5)
        if tool_prob < 0.4:
            signals.append(AdvisorySignal(
                source="ToolCallProbe",
                signal_type="change_tool_strategy",
                severity="warning",
                message=f"Tool call validity low ({tool_prob:.2f}). "
                        f"Verify tool schema before execution.",
                confidence=tool_prob,
                probe_results={"tool_call": tool},
            ))

        # 4. Failure class prediction
        failure_classes = probe_results.get("failure_classes", [])
        for fc in failure_classes:
            if fc.get("probability", 0) > 0.6:
                signals.append(AdvisorySignal(
                    source="FailureClassProbe",
                    signal_type="verify",
                    severity="critical",
                    message=f"Predicted failure: {fc.get('label', 'unknown')} "
                            f"(prob={fc.get('probability', 0):.2f}). "
                            f"Request verification before continuing.",
                    confidence=fc.get("probability", 0),
                    probe_results={"failure_class": fc},
                ))

        self._signals.extend(signals)
        return signals

    def get_recent_signals(self, limit: int = 20) -> List[Dict[str, Any]]:
        """Get recent advisory signals."""
        return [s.to_dict() for s in self._signals[-limit:]]

    def get_stats(self) -> Dict[str, Any]:
        """Get advisory statistics."""
        by_type: Dict[str, int] = {}
        by_severity: Dict[str, int] = {}
        for s in self._signals:
            by_type[s.signal_type] = by_type.get(s.signal_type, 0) + 1
            by_severity[s.severity] = by_severity.get(s.severity, 0) + 1
        return {
            "total_signals": len(self._signals),
            "by_type": by_type,
            "by_severity": by_severity,
        }
