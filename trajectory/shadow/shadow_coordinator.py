"""Shadow coordinator — orchestrates shadow execution alongside production.

Manages the lifecycle:
  1. Production request completes
  2. Sampler decides if this trajectory should be shadow-replayed
  3. If yes, enqueue it for shadow execution
  4. Shadow runner executes in the chosen replay mode
  5. Hidden-state artifacts are stored and linked to the trajectory
  6. Probes analyze the captured data
"""

from __future__ import annotations

import hashlib
import json
import os
import queue
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from metaharness.trajectory.collector import TrajectoryEnvelope
from metaharness.trajectory.evaluator import GateResult, TrajectoryEvaluator
from metaharness.trajectory.hidden_schema import (
    CaptureLevel, LayerSummary, TokenSpan, HiddenStateArtifact,
)
from metaharness.trajectory.hidden_storage import HiddenStateStorage
from metaharness.trajectory.probes import ProbeSuite
from metaharness.trajectory.shadow.shadow_runner import ShadowRunner
from metaharness.trajectory.shadow.shadow_sampler import ShadowSampler


class ShadowCoordinator:
    """Orchestrates shadow execution alongside production inference.

    Thread-safe: runs on a background thread so it never blocks production.

    Usage:
        coordinator = ShadowCoordinator()
        coordinator.start()

        # After each production trajectory:
        coordinator.submit_trajectory(envelope, gate_result)

        # Later:
        coordinator.stop()
    """

    def __init__(
        self,
        runner: Optional[ShadowRunner] = None,
        sampler: Optional[ShadowSampler] = None,
        storage: Optional[HiddenStateStorage] = None,
        probe_suite: Optional[ProbeSuite] = None,
        evaluator: Optional[TrajectoryEvaluator] = None,
        max_queue_size: int = 100,
    ):
        self.runner = runner or ShadowRunner()
        self.sampler = sampler or ShadowSampler()
        self.storage = storage or HiddenStateStorage()
        self.probe_suite = probe_suite or ProbeSuite()
        self.evaluator = evaluator or TrajectoryEvaluator()

        self._queue: queue.Queue = queue.Queue(maxsize=max_queue_size)
        self._results: List[Dict[str, Any]] = []
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._total_submitted = 0
        self._total_replayed = 0

    def start(self) -> None:
        """Start the background shadow processing thread."""
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._process_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop the background thread."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)

    def submit_trajectory(
        self,
        envelope: TrajectoryEnvelope,
        evaluation: Optional[GateResult] = None,
    ) -> bool:
        """Submit a production trajectory for shadow replay consideration.

        Returns True if the trajectory was accepted for replay.
        """
        self._total_submitted += 1

        # Sampling decision
        should_replay, bucket = self.sampler.should_sample(envelope, evaluation)
        if not should_replay:
            return False

        # Enqueue for shadow processing
        try:
            self._queue.put_nowait({
                "envelope": envelope,
                "evaluation": evaluation.to_dict() if evaluation else {},
                "bucket": bucket,
                "submitted_at": datetime.now(timezone.utc).isoformat(),
            })
            self._total_replayed += 1
            return True
        except queue.Full:
            return False

    def _process_loop(self) -> None:
        """Background loop that processes shadow replay tasks."""
        while self._running:
            try:
                task = self._queue.get(timeout=1)
            except queue.Empty:
                continue

            try:
                result = self._execute_shadow(task)
                self._results.append(result)
            except Exception as e:
                self._results.append({
                    "status": "error",
                    "error": str(e),
                    "submitted_at": task.get("submitted_at", ""),
                })

    def _execute_shadow(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """Execute one shadow replay task.

        Steps:
        1. Determine replay mode based on bucket
        2. Run the shadow model
        3. Store hidden-state artifacts
        4. Run probes
        5. Return result with artifact references
        """
        envelope: TrajectoryEnvelope = task["envelope"]
        bucket = task["bucket"]
        trajectory_id = envelope.trajectory_id

        # 1. Determine replay mode
        mode = self._select_replay_mode(bucket)

        # 2. Build prompt from trajectory input
        messages = envelope.input.get("messages", [])
        prompt = messages[-1].get("content", "") if messages else ""

        # 3. Run shadow model
        replay_result = self.runner.run_replay(
            prompt=prompt,
            mode=mode,
        )

        # 4. Store hidden-state artifact
        summaries_dict = replay_result.get("summaries", {})
        layer_summaries = {}
        for key, s in summaries_dict.items():
            if isinstance(s, dict):
                layer_summaries[key] = {
                    "default": LayerSummary(**s)
                }

        spans = [
            TokenSpan(kind="user_final", start=10, end=12),
            TokenSpan(kind="final_answer", start=50, end=55),
        ]

        artifact, artifact_path = self.storage.store_summaries(
            trajectory_id=f"shadow_{trajectory_id}",
            summaries=layer_summaries,
            captured_layers=replay_result.get("captured_layers", []),
            captured_spans=spans,
        )

        # 5. Run probes
        flat_summaries = {}
        for key, inner in layer_summaries.items():
            if isinstance(inner, dict):
                for subkey, s in inner.items():
                    if isinstance(s, LayerSummary):
                        flat_summaries[f"{key}_{subkey}"] = s
        probe_results = self.probe_suite.analyze(flat_summaries)

        return {
            "status": "complete",
            "trajectory_id": trajectory_id,
            "shadow_artifact_id": f"shadow_{trajectory_id}",
            "replay_mode": mode,
            "bucket": bucket,
            "replay_result": {
                "latency_ms": replay_result.get("latency_ms", 0),
                "mode": mode,
            },
            "artifact_path": artifact_path,
            "probe_results": probe_results,
            "completed_at": datetime.now(timezone.utc).isoformat(),
        }

    def _select_replay_mode(self, bucket: str) -> str:
        """Select replay mode based on sampling bucket."""
        mode_map = {
            "failure": "teacher_forced",
            "low_confidence": "deterministic",
            "novel": "native_shadow",
            "regression": "deterministic",
            "control": "deterministic",
            "benchmark": "deterministic",
        }
        return mode_map.get(bucket, "deterministic")

    def get_results(
        self,
        min_score: float = 0.0,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        """Get shadow execution results, optionally filtered."""
        return self._results[-limit:]

    def get_stats(self) -> Dict[str, Any]:
        """Get coordinator statistics."""
        return {
            "running": self._running,
            "total_submitted": self._total_submitted,
            "total_replayed": self._total_replayed,
            "queue_size": self._queue.qsize(),
            "results_count": len(self._results),
            "sampler": self.sampler.get_stats(),
        }
