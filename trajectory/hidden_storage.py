"""Hidden-state storage — safetensors, compression, manifests, budget enforcement.

Three storage levels:
  Level 0 — summaries-only JSON (default for successful runs)
  Level 1 — selected vectors in safetensors (failures, regressions)
  Level 2 — full selected-layer tensors in safetensors (benchmarks, experiments)
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from metaharness.trajectory.hidden_schema import (
    CaptureLevel,
    CapturePolicy,
    HiddenStateArtifact,
    HiddenStateManifest,
    HiddenCaptureBudget,
    LayerSummary,
    TokenSpan,
    CAPTURE_LEVEL_ORDER,
)


class HiddenStateStorage:
    """Manages hidden-state artifacts: summaries, vectors, full tensors.

    Uses three storage levels with automatic downgrade on budget exhaustion.
    """

    def __init__(
        self,
        base_path: str = "artifacts/hidden",
        budget: Optional[HiddenCaptureBudget] = None,
    ):
        self.base_path = base_path
        self.budget = budget or HiddenCaptureBudget()
        self._runs_this_hour: List[float] = []
        self._bytes_this_run: int = 0

    def resolve_capture_level(
        self,
        requested: CaptureLevel,
        is_failure: bool = False,
    ) -> CaptureLevel:
        """Resolve the effective capture level based on budget and context.

        Automatic downgrade:
        - Full tensors → selected vectors if hourly budget exceeded
        - Selected vectors → summaries only if run budget exceeded
        """
        # Clean old hourly entries
        now = time.time()
        self._runs_this_hour = [t for t in self._runs_this_hour if now - t < 3600]

        if requested == CaptureLevel.FULL_TENSORS:
            if len(self._runs_this_hour) >= self.budget.max_full_tensor_runs_per_hour:
                return CaptureLevel.SELECTED_VECTORS
            self._runs_this_hour.append(now)

        if CAPTURE_LEVEL_ORDER[requested] >= 1 and is_failure:
            # Failures get one level up if budget allows
            pass  # Keep requested level for failures

        return requested

    def store_summaries(
        self,
        trajectory_id: str,
        summaries: Dict[str, Dict[str, LayerSummary]],
        captured_layers: List[int],
        captured_spans: List[TokenSpan],
    ) -> Tuple[HiddenStateArtifact, str]:
        """Store a summaries-only artifact. Level 0.

        Returns (artifact, path).
        """
        artifact = HiddenStateArtifact(
            trajectory_id=trajectory_id,
            status="complete",
            capture_level=CaptureLevel.SUMMARIES_ONLY,
            captured_layers=captured_layers,
            captured_token_spans=captured_spans,
            summaries=summaries,
        )

        path = self._write_artifact(trajectory_id, "summaries", artifact)
        return artifact, path

    def store_vectors(
        self,
        trajectory_id: str,
        summaries: Dict[str, Dict[str, LayerSummary]],
        captured_layers: List[int],
        captured_spans: List[TokenSpan],
        vectors: Dict[str, Any],  # {layer_token_key: [float, ...]}
    ) -> Tuple[HiddenStateArtifact, str]:
        """Store selected vectors. Level 1.

        vectors dict keys: "layer_{idx}_token_{pos}" -> list of floats
        """
        artifact = HiddenStateArtifact(
            trajectory_id=trajectory_id,
            status="complete",
            capture_level=CaptureLevel.SELECTED_VECTORS,
            captured_layers=captured_layers,
            captured_token_spans=captured_spans,
            summaries=summaries,
        )

        # Write vectors as JSON (for now; safetensors is preferred for production)
        artifact_dir = self._artifact_dir(trajectory_id)
        os.makedirs(artifact_dir, exist_ok=True)

        vec_path = os.path.join(artifact_dir, "vectors.json")
        with open(vec_path, "w") as f:
            json.dump(vectors, f, default=str)

        artifact.artifact_manifest = os.path.relpath(vec_path, self.base_path)
        path = self._write_artifact(trajectory_id, "vectors", artifact)
        return artifact, path

    def store_tensors(
        self,
        trajectory_id: str,
        summaries: Dict[str, Dict[str, LayerSummary]],
        captured_layers: List[int],
        captured_spans: List[TokenSpan],
        tensors: Dict[str, Any],  # {layer_key: [[float, ...], ...]} or safetensors
    ) -> Tuple[HiddenStateArtifact, str]:
        """Store full tensors. Level 2.

        In production, this would use safetensors.
        For now, stores as JSON with compression hints.
        """
        artifact = HiddenStateArtifact(
            trajectory_id=trajectory_id,
            status="complete",
            capture_level=CaptureLevel.FULL_TENSORS,
            captured_layers=captured_layers,
            captured_token_spans=captured_spans,
            summaries=summaries,
        )

        artifact_dir = self._artifact_dir(trajectory_id)
        os.makedirs(artifact_dir, exist_ok=True)

        tensor_path = os.path.join(artifact_dir, "tensors.json")
        with open(tensor_path, "w") as f:
            json.dump({"__format__": "layer_x_token", "data": tensors}, f, default=str)

        artifact.artifact_manifest = os.path.relpath(tensor_path, self.base_path)
        path = self._write_artifact(trajectory_id, "tensors", artifact)
        return artifact, path

    def _artifact_dir(self, trajectory_id: str) -> str:
        return os.path.join(self.base_path, trajectory_id)

    def _write_artifact(
        self, trajectory_id: str, kind: str, artifact: HiddenStateArtifact,
    ) -> str:
        """Write artifact metadata and return the manifest path."""
        artifact_dir = self._artifact_dir(trajectory_id)
        os.makedirs(artifact_dir, exist_ok=True)

        # Write artifact metadata
        meta_path = os.path.join(artifact_dir, "artifact.json")
        with open(meta_path, "w") as f:
            f.write(artifact.model_dump_json(indent=2))

        # Write manifest
        manifest = HiddenStateManifest(
            trajectory_id=trajectory_id,
            model="ornith-1.0-9b",
            adapter="base",
            capture_level=artifact.capture_level,
            summaries=artifact.summaries,
        )
        manifest_path = os.path.join(artifact_dir, "manifest.json")
        with open(manifest_path, "w") as f:
            f.write(manifest.model_dump_json(indent=2))

        return manifest_path

    def get_artifact(self, trajectory_id: str) -> Optional[HiddenStateArtifact]:
        """Load a stored artifact by trajectory ID."""
        path = os.path.join(self._artifact_dir(trajectory_id), "artifact.json")
        if not os.path.exists(path):
            return None
        with open(path) as f:
            return HiddenStateArtifact(**json.load(f))

    def get_artifact_path(self, trajectory_id: str) -> Optional[str]:
        """Get the directory path for a stored artifact."""
        path = self._artifact_dir(trajectory_id)
        return path if os.path.exists(path) else None

    def get_stats(self) -> Dict[str, Any]:
        """Get storage statistics."""
        if not os.path.exists(self.base_path):
            return {"total_artifacts": 0, "total_bytes": 0}

        total_bytes = 0
        artifact_count = 0
        levels: Dict[str, int] = {}

        for entry in os.listdir(self.base_path):
            entry_path = os.path.join(self.base_path, entry)
            if os.path.isdir(entry_path):
                meta = os.path.join(entry_path, "artifact.json")
                if os.path.exists(meta):
                    artifact_count += 1
                    try:
                        with open(meta) as f:
                            data = json.load(f)
                            levels[data.get("capture_level", "unknown")] = \
                                levels.get(data.get("capture_level", "unknown"), 0) + 1
                    except Exception:
                        pass

        # Walk the tree for size
        for dirpath, _, filenames in os.walk(self.base_path):
            for fn in filenames:
                fp = os.path.join(dirpath, fn)
                try:
                    total_bytes += os.path.getsize(fp)
                except OSError:
                    pass

        return {
            "total_artifacts": artifact_count,
            "total_bytes": total_bytes,
            "by_level": levels,
        }
