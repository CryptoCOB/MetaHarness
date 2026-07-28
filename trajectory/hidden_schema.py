"""Hidden-state schemas — Pydantic models for captured activations, summaries, and manifests.

Three storage levels:
  Level 0 — summaries only (default for successful runs)
  Level 1 — selected vectors (failures, regressions, new task families)
  Level 2 — full selected-layer tensors (frozen benchmarks, architecture experiments)
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class CaptureLevel(str, Enum):
    SUMMARIES_ONLY = "summaries"
    SELECTED_VECTORS = "vectors"
    FULL_TENSORS = "full_tensors"


CAPTURE_LEVEL_ORDER = {
    CaptureLevel.SUMMARIES_ONLY: 0,
    CaptureLevel.SELECTED_VECTORS: 1,
    CaptureLevel.FULL_TENSORS: 2,
}


class TokenSpan(BaseModel):
    """A span of token positions with semantic meaning."""
    kind: str  # "user_final", "memory_boundary", "tool_name", "tool_arg", "error", "final_answer", "ublt_injection"
    start: int
    end: int


class LayerSummary(BaseModel):
    """Pooled summary statistics for one layer at one token position."""
    l2_norm: float = 0.0
    mean: float = 0.0
    std: float = 0.0
    max_abs: float = 0.0
    projection_residual_norm: Optional[float] = None
    cosine_to_memory_state: Optional[float] = None
    cosine_pre_post_ublt: Optional[float] = None
    ublt_gate_value: Optional[float] = None
    projection_input_norm: Optional[float] = None
    projection_output_norm: Optional[float] = None


class CapturePolicy(BaseModel):
    """Configurable capture targeting — uses relative positions for portability."""
    layer_targets: Dict[str, float] = Field(default_factory=lambda: {
        "early": 0.15,
        "pre_ublt": -1,    # injection_layer - 1 (resolved at capture time)
        "post_ublt": 1,    # injection_layer + 1
        "middle": 0.50,
        "late": 0.85,
        "pre_lm_head": -1,  # last layer
    })

    token_targets: List[str] = Field(default_factory=lambda: [
        "user_final", "memory_boundary", "tool_name",
        "tool_arg", "error", "final_answer", "ublt_injection",
    ])

    capture_level: CaptureLevel = CaptureLevel.SUMMARIES_ONLY
    ublt_injection_layer: Optional[int] = None  # resolved from model config

    max_capture_bytes: int = 500_000_000  # 500 MB per run
    max_tokens: int = 4096
    capture_timeout_ms: int = 5000

    def resolve_absolute_indices(self, num_layers: int) -> Dict[str, int]:
        """Resolve relative layer targets to absolute indices."""
        indices = {}
        for name, target in self.layer_targets.items():
            if target == -1:
                indices[name] = num_layers - 1
            elif isinstance(target, float) and 0 < target < 1:
                indices[name] = int(target * num_layers)
            elif isinstance(target, int) and target >= 0:
                indices[name] = target
            else:
                indices[name] = int(num_layers * 0.5)
        return indices


class HiddenStateArtifact(BaseModel):
    """Reference to a stored hidden-state artifact."""
    trajectory_id: str
    capture_policy: str = "strategic-v1"
    status: str = "pending"  # "pending" | "complete" | "failed" | "downgraded"
    capture_level: CaptureLevel = CaptureLevel.SUMMARIES_ONLY

    captured_layers: List[int] = Field(default_factory=list)
    captured_token_spans: List[TokenSpan] = Field(default_factory=list)
    summaries: Dict[str, Dict[str, LayerSummary]] = Field(default_factory=dict)
    # keyed by "layer_idx:token_idx" -> LayerSummary

    artifact_manifest: Optional[str] = None
    error: Optional[str] = None


class HiddenStateManifest(BaseModel):
    """Manifest file for stored tensor artifacts."""
    manifest_version: str = "vanta.hidden.v1"
    trajectory_id: str
    model: str
    adapter: str
    num_layers: int = 0
    num_tokens: int = 0
    capture_level: CaptureLevel

    files: List[Dict[str, Any]] = Field(default_factory=list)
    # [{path, format, layers, tokens, sha256, bytes}]

    summaries: Dict[str, Dict[str, LayerSummary]] = Field(default_factory=dict)
    created_at: str = Field(default_factory=lambda: __import__("datetime").datetime.now(
        __import__("datetime").timezone.utc).isoformat())


class HiddenCaptureBudget(BaseModel):
    """Hard limits for hidden-state capture."""
    max_capture_bytes_per_run: int = 500_000_000
    max_full_tensor_runs_per_hour: int = 10
    max_tokens_for_capture: int = 4096
    capture_timeout_ms: int = 5000
