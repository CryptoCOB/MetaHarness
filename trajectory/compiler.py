"""Trajectory Compiler — converts trajectories into SFT, preference, and repair datasets.

Source tagging prevents self-training collapse:
  - human_gold: 1.0 weight
  - deterministic_gold: 1.0 weight
  - tool_verified: 1.0 weight
  - critic_repaired: 0.8 weight
  - cross_model_generated: 0.6 weight
  - model_self_generated: 0.3-0.5 weight
  - unverified: 0 weight
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from metaharness.trajectory.collector import TrajectoryEnvelope
from metaharness.trajectory.evaluator import TrajectoryEvaluator, GateResult


SOURCE_WEIGHTS = {
    "human_gold": 1.0,
    "deterministic_gold": 1.0,
    "tool_verified": 1.0,
    "critic_repaired": 0.8,
    "cross_model_generated": 0.6,
    "model_self_generated": 0.4,
    "unverified": 0.0,
}


class TrajectoryCompiler:
    """Converts evaluated trajectories into training-ready datasets.

    Three output formats:
    1. SFT: clean input-output pairs for QLoRA
    2. Preference: (prompt, chosen, rejected) for DPO/ORPO
    3. Failure-repair: (failed_action, error, corrected_action)
    """

    def __init__(self, evaluator: Optional[TrajectoryEvaluator] = None):
        self.evaluator = evaluator or TrajectoryEvaluator()
        self._sft_records: List[Dict[str, Any]] = []
        self._preference_pairs: List[Dict[str, Any]] = []
        self._repair_records: List[Dict[str, Any]] = []

    def compile_sft(
        self,
        envelope: TrajectoryEnvelope,
        evaluation: GateResult,
    ) -> Optional[Dict[str, Any]]:
        """Convert a successful trajectory into an SFT record.

        Only accepts trajectories that pass hard gates and have score >= 0.5.
        """
        if not evaluation.passed or evaluation.score < 0.5:
            return None

        # Extract user message
        messages = envelope.input.get("messages", [])
        if not messages:
            return None

        # Build clean SFT record — input/target separated
        user_msg = messages[-1].get("content", "") if len(messages) > 0 else ""
        assistant_output = (
            envelope.model_execution.get("generated_output", "") or ""
        ).strip()

        if not user_msg or not assistant_output:
            return None

        record = {
            "messages": [
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": assistant_output},
            ],
            "source": envelope.target_origin,
            "weight": SOURCE_WEIGHTS.get(envelope.target_origin, 0.3),
            "semantic_case_id": envelope.semantic_case_id,
            "trajectory_id": envelope.trajectory_id,
            "adapter": envelope.adapter,
            "score": evaluation.score,
        }

        self._sft_records.append(record)
        return record

    def compile_preference(
        self,
        chosen: TrajectoryEnvelope,
        rejected: TrajectoryEnvelope,
        chosen_eval: GateResult,
        rejected_eval: GateResult,
    ) -> Optional[Dict[str, Any]]:
        """Create a preference pair from two trajectories of the same task."""
        if chosen.semantic_case_id != rejected.semantic_case_id:
            return None

        # Extract the prompt (shared between chosen and rejected)
        prompt = chosen.input.get("messages", [{}])[-1].get("content", "")
        if not prompt:
            return None

        record = {
            "prompt": prompt,
            "chosen": {
                "content": chosen.model_execution.get("generated_output", ""),
                "score": chosen_eval.score,
                "source": chosen.target_origin,
            },
            "rejected": {
                "content": rejected.model_execution.get("generated_output", ""),
                "score": rejected_eval.score,
                "source": rejected.target_origin,
            },
            "semantic_case_id": chosen.semantic_case_id,
        }

        self._preference_pairs.append(record)
        return record

    def compile_repair(
        self,
        failed: TrajectoryEnvelope,
        failure_eval: GateResult,
        corrected_output: str,
        diagnosis: str = "",
    ) -> Optional[Dict[str, Any]]:
        """Convert a failed trajectory into a repair record.

        Args:
            failed: the failed trajectory
            failure_eval: the gate result for the failed trajectory
            corrected_output: the corrected assistant response
            diagnosis: short description of what went wrong
        """
        user_msg = failed.input.get("messages", [{}])[-1].get("content", "")
        if not user_msg or not corrected_output:
            return None

        record = {
            "messages": [
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": corrected_output},
            ],
            "source": "critic_repaired",
            "weight": 0.8,
            "failure_trajectory_id": failed.trajectory_id,
            "failure_error": failed.error or "",
            "failure_score": failure_eval.score,
            "diagnosis": diagnosis,
            "semantic_case_id": failed.semantic_case_id,
        }

        self._repair_records.append(record)
        return record

    def export_sft(self, filepath: str) -> str:
        """Export SFT records to JSONL."""
        os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
        with open(filepath, "w") as f:
            for r in self._sft_records:
                f.write(json.dumps(r, default=str) + "\n")
        return filepath

    def export_preference(self, filepath: str) -> str:
        """Export preference pairs to JSONL."""
        os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
        with open(filepath, "w") as f:
            for r in self._preference_pairs:
                f.write(json.dumps(r, default=str) + "\n")
        return filepath

    def export_repair(self, filepath: str) -> str:
        """Export failure-repair records to JSONL."""
        os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
        with open(filepath, "w") as f:
            for r in self._repair_records:
                f.write(json.dumps(r, default=str) + "\n")
        return filepath

    def get_stats(self) -> Dict[str, Any]:
        return {
            "sft_records": len(self._sft_records),
            "preference_pairs": len(self._preference_pairs),
            "repair_records": len(self._repair_records),
            "total": len(self._sft_records) + len(self._preference_pairs) + len(self._repair_records),
            "by_source": dict(
                (s, sum(1 for r in self._sft_records if r.get("source") == s))
                for s in set(r.get("source", "") for r in self._sft_records)
            ),
        }
