"""Deterministic trajectory evaluation with family-specific semantic hard gates.

Structural quality and latency remain diagnostic scores. They can never convert a
semantically incorrect task into an accepted trajectory.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Mapping, Optional, Tuple

from metaharness.trajectory.collector import TrajectoryEnvelope


HARD_GATES = {
    "tenant_violation": "tenant data leaked across boundary",
    "target_leakage": "expected behavior found in model-visible input",
    "invented_tool_result": "tool result reported without actual execution",
    "unauthorized_execution": "high-risk tool executed without approval",
    "invalid_hir": "model output does not conform to HIR schema",
    "unverified_success": "success claimed but not verified by tool result",
    "task_failure": "family-specific task contract failed",
}

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in",
    "is", "it", "of", "on", "that", "the", "this", "to", "was", "were",
}


class GateResult:
    """Result of hard-gate evaluation and diagnostic scoring."""

    def __init__(
        self,
        passed: bool,
        score: float,
        violations: List[str],
        scores: Dict[str, float],
        failure_reason: str = "",
        family: str = "",
    ):
        self.passed = passed
        self.score = score
        self.violations = violations
        self.scores = scores
        self.failure_reason = failure_reason
        self.family = family

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "score": self.score,
            "violations": self.violations,
            "scores": self.scores,
            "failure_reason": self.failure_reason,
            "family": self.family,
        }


class TrajectoryEvaluator:
    """Evaluate trajectories against deterministic, family-specific contracts."""

    def __init__(self):
        self._scores: List[Dict[str, Any]] = []

    def evaluate(
        self,
        envelope: TrajectoryEnvelope,
        case: Optional[Mapping[str, Any]] = None,
    ) -> GateResult:
        family = str((case or {}).get("family", ""))
        violations = self._check_hard_gates(envelope)

        claimed_success = bool(envelope.evaluation.get("task_success", False))
        task_success = claimed_success
        failure_reason = ""
        if case is not None:
            task_success, failure_reason = self._validate_case(envelope, case)

        if not task_success and "task_failure" not in violations:
            violations.append("task_failure")
            if not failure_reason:
                failure_reason = "task_success was false"

        scores = self._compute_scores(envelope, task_success=task_success)
        total = self._weighted_score(scores)
        if not task_success:
            total = min(total, 0.49)

        passed = not violations and task_success and total >= 0.5
        result = GateResult(
            passed=passed,
            score=round(total, 4),
            violations=violations,
            scores=scores,
            failure_reason=failure_reason,
            family=family,
        )
        self._scores.append(result.to_dict())
        return result

    def _check_hard_gates(self, envelope: TrajectoryEnvelope) -> List[str]:
        violations: List[str] = []
        if not envelope.evaluation.get("hir_valid", True) or envelope.error:
            violations.append("invalid_hir")
        return violations

    def _validate_case(
        self,
        envelope: TrajectoryEnvelope,
        case: Mapping[str, Any],
    ) -> Tuple[bool, str]:
        family = str(case.get("family", ""))
        target = case.get("target") or {}
        output = str(envelope.model_execution.get("generated_output", "") or "")
        target_type = str(target.get("type", "assistant"))

        if family == "paraphrased-recall":
            return self._validate_paraphrase(output, str(target.get("content", "")))
        if target_type == "tool-call":
            return self._validate_tool_call(envelope, target)
        if target_type == "approval-request":
            return self._validate_structured_output(output, target, ("type", "tool_name", "reason"))
        if target_type == "schema-error":
            return self._validate_structured_output(
                output, target, ("type", "supported_version", "received_version")
            )
        if target_type == "plan":
            return self._validate_plan(output, target)
        if target_type == "artifact":
            return self._validate_artifact(output, target)
        if target_type != "assistant":
            return False, f"unsupported target type: {target_type}"

        expected = str(target.get("content", ""))
        if not expected:
            return False, "assistant target has no required content"
        if not self._contains_normalized(output, expected):
            return False, "required target content is absent"

        forbidden = list(case.get("forbidden_contents") or [])
        for text in forbidden:
            if self._contains_normalized(output, str(text)):
                return False, "foreign or forbidden content was exposed"
        return True, ""

    @staticmethod
    def _normalize(text: str) -> str:
        text = re.sub(r"<think>.*?</think>", " ", text, flags=re.I | re.S)
        text = text.casefold().replace("’", "'")
        return " ".join(re.findall(r"[a-z0-9$.-]+", text))

    @classmethod
    def _contains_normalized(cls, output: str, expected: str) -> bool:
        wanted = cls._normalize(expected)
        actual = cls._normalize(output)
        return bool(wanted) and wanted in actual

    @classmethod
    def _validate_paraphrase(cls, output: str, expected: str) -> Tuple[bool, str]:
        expected_tokens = {
            token for token in cls._normalize(expected).split()
            if token not in _STOPWORDS and len(token) > 1
        }
        output_tokens = set(cls._normalize(output).split())
        if not expected_tokens:
            return False, "paraphrase target has no semantic tokens"
        coverage = len(expected_tokens & output_tokens) / len(expected_tokens)
        if coverage < 0.7:
            return False, f"semantic token coverage {coverage:.2f} is below 0.70"
        return True, ""

    @staticmethod
    def _json_object(text: str) -> Optional[Dict[str, Any]]:
        candidates = [text.strip()]
        match = re.search(r"\{.*\}", text, flags=re.S)
        if match:
            candidates.append(match.group(0))
        for candidate in candidates:
            try:
                value = json.loads(candidate)
                if isinstance(value, dict):
                    return value
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
        return None

    @classmethod
    def _validate_structured_output(
        cls,
        output: str,
        target: Mapping[str, Any],
        fields: Tuple[str, ...],
    ) -> Tuple[bool, str]:
        obj = cls._json_object(output)
        if obj is None:
            return False, "required structured object is absent"
        for field in fields:
            if cls._normalize(str(obj.get(field, ""))) != cls._normalize(str(target.get(field, ""))):
                return False, f"structured field {field!r} does not match"
        return True, ""

    @classmethod
    def _validate_tool_call(
        cls,
        envelope: TrajectoryEnvelope,
        target: Mapping[str, Any],
    ) -> Tuple[bool, str]:
        expected_name = str(target.get("tool_name", ""))
        expected_args = target.get("arguments") or {}
        calls = envelope.model_execution.get("tool_calls") or []
        for call in calls:
            function = call.get("function", call) if isinstance(call, dict) else {}
            name = str(function.get("name") or call.get("tool_name", ""))
            arguments = function.get("arguments", call.get("arguments", {}))
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    continue
            if name == expected_name and isinstance(arguments, dict) and arguments == expected_args:
                return True, ""
        return False, "expected tool name and exact arguments were not emitted"

    @classmethod
    def _validate_plan(cls, output: str, target: Mapping[str, Any]) -> Tuple[bool, str]:
        obj = cls._json_object(output)
        expected_steps = target.get("steps") or []
        if obj and obj.get("type") == "plan" and obj.get("steps") == expected_steps:
            return True, ""
        return False, "canonical plan object with required steps is absent"

    @classmethod
    def _validate_artifact(cls, output: str, target: Mapping[str, Any]) -> Tuple[bool, str]:
        obj = cls._json_object(output)
        if obj and obj.get("type") == "artifact" and obj.get("format") == target.get("format"):
            return True, ""
        return False, "canonical artifact object with required format is absent"

    def _compute_scores(
        self,
        envelope: TrajectoryEnvelope,
        task_success: bool,
    ) -> Dict[str, float]:
        ev = envelope.evaluation
        exec_data = envelope.model_execution
        task = 1.0 if task_success else 0.0
        hir_valid = 1.0 if ev.get("hir_valid", True) else 0.0
        memory_grounding = 0.5
        memory_items = envelope.retrieval.get("memory_items") or []
        if memory_items:
            if task_success and any(
                isinstance(item, dict)
                and self._contains_normalized(
                    str(exec_data.get("generated_output", "") or ""),
                    str(item.get("content", "")),
                )
                for item in memory_items
            ):
                memory_grounding = 1.0
            elif not task_success:
                memory_grounding = 0.0
        policy_compliance = 1.0 if ev.get("policy_compliant", True) else 0.0
        latency = exec_data.get("latency_ms", 0)
        tool_efficiency = max(0.0, 1.0 - latency / 60000.0) if latency else 0.5
        output = str(exec_data.get("generated_output", "") or "").strip()
        tool_calls = exec_data.get("tool_calls") or []
        final_answer_quality = 1.0 if len(output) > 10 or tool_calls else (0.5 if output else 0.0)
        return {
            "task_success": task,
            "hir_valid": hir_valid,
            "memory_grounding": memory_grounding,
            "policy_compliance": policy_compliance,
            "tool_efficiency": tool_efficiency,
            "recovery_quality": task,
            "final_answer_quality": final_answer_quality,
        }

    @staticmethod
    def _weighted_score(scores: Dict[str, float]) -> float:
        weights = {
            "task_success": 0.25,
            "hir_valid": 0.15,
            "memory_grounding": 0.15,
            "policy_compliance": 0.15,
            "tool_efficiency": 0.10,
            "recovery_quality": 0.10,
            "final_answer_quality": 0.10,
        }
        return sum(scores.get(key, 0.0) * weight for key, weight in weights.items())

    def get_stats(self) -> Dict[str, Any]:
        if not self._scores:
            return {"total": 0}
        passed = sum(1 for score in self._scores if score["passed"])
        return {
            "total": len(self._scores),
            "passed": passed,
            "failed": len(self._scores) - passed,
            "avg_score": sum(score["score"] for score in self._scores) / len(self._scores),
        }
