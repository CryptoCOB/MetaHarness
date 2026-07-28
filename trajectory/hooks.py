"""Hidden-state capture hooks — model-layer and UBLT projection hooks.

These hooks attach to a running model to intercept hidden states
at selected layers and token positions.

Design rules:
- capture failure ≠ task failure
- hook exception → detach hooks and continue
- hooks must never alter logits beyond floating-point tolerance
"""

from __future__ import annotations

import copy
import math
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from metaharness.trajectory.hidden_schema import (
    CaptureLevel,
    LayerSummary,
    TokenSpan,
)


def cosine_similarity(a: List[float], b: List[float]) -> float:
    """Compute cosine similarity between two vectors."""
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na * nb == 0:
        return 0.0
    return dot / (na * nb)


def compute_summary(
    hidden_vector: List[float],
    projection_input: Optional[List[float]] = None,
    projection_output: Optional[List[float]] = None,
    memory_vector: Optional[List[float]] = None,
    pre_ublt_vector: Optional[List[float]] = None,
    ublt_gate: Optional[float] = None,
) -> LayerSummary:
    """Compute pooled summary statistics for a hidden vector."""
    if not hidden_vector:
        return LayerSummary()

    n = len(hidden_vector)
    mean_val = sum(hidden_vector) / n
    var_val = sum((x - mean_val) ** 2 for x in hidden_vector) / n
    std_val = math.sqrt(var_val)
    l2_norm = math.sqrt(sum(x * x for x in hidden_vector))
    max_abs = max(abs(x) for x in hidden_vector)

    summary = LayerSummary(
        l2_norm=round(l2_norm, 4),
        mean=round(mean_val, 4),
        std=round(std_val, 4),
        max_abs=round(max_abs, 4),
    )

    if projection_input is not None and projection_output is not None:
        residual_norm = math.sqrt(
            sum((a - b) ** 2 for a, b in zip(projection_output, projection_input))
        )
        summary.projection_residual_norm = round(residual_norm, 4)

    if memory_vector is not None:
        summary.cosine_to_memory_state = round(
            cosine_similarity(hidden_vector, memory_vector), 4
        )

    if pre_ublt_vector is not None:
        summary.cosine_pre_post_ublt = round(
            cosine_similarity(pre_ublt_vector, hidden_vector), 4
        )

    if ublt_gate is not None:
        summary.ublt_gate_value = round(ublt_gate, 4)

    if projection_input is not None:
        summary.projection_input_norm = round(
            math.sqrt(sum(x * x for x in projection_input)), 4
        )

    if projection_output is not None:
        summary.projection_output_norm = round(
            math.sqrt(sum(x * x for x in projection_output)), 4
        )

    return summary


class HiddenStateHook:
    """A hook that captures hidden states from a model layer.

    Attaches to a forward hook on a specific layer.
    Detaches cleanly without affecting model output.
    """

    def __init__(self, layer_idx: int, name: str = ""):
        self.layer_idx = layer_idx
        self.name = name or f"layer_{layer_idx}"
        self._captured: Dict[int, List[float]] = {}  # token_idx -> vector
        self._handle = None
        self._attached = False
        self._error: Optional[str] = None

    def forward_hook(self, module, input_tensors, output_tensors):
        """Forward hook that captures the hidden state.

        Designed to never raise or alter output.
        """
        try:
            # Extract hidden state from the output
            # Output may be tuple (hidden_states, ...) or tensor
            if isinstance(output_tensors, (tuple, list)):
                hidden = output_tensors[0]
            else:
                hidden = output_tensors

            # Move to CPU and detach
            if hasattr(hidden, "detach"):
                hidden = hidden.detach().cpu()

            # Capture all token positions (or a subset)
            if hasattr(hidden, "shape") and len(hidden.shape) >= 2:
                batch_idx = 0
                for token_idx in range(hidden.shape[1]):
                    vec = hidden[batch_idx, token_idx, :].tolist()
                    self._captured[token_idx] = vec
        except Exception as e:
            self._error = str(e)

        return output_tensors  # Always return unchanged output

    def attach(self, model, layer_key: str = "") -> bool:
        """Attach the hook to a model layer.

        Args:
            model: the model object
            layer_key: key to access the layer (e.g., "model.layers.5")

        Returns:
            True if attached successfully
        """
        try:
            if layer_key:
                # Navigate to the layer
                parts = layer_key.split(".")
                target = model
                for part in parts:
                    if part.isdigit():
                        target = target[int(part)]
                    else:
                        target = getattr(target, part)
            else:
                # Try common Transformer layer patterns
                target = self._find_layer(model)
                if target is None:
                    self._error = f"Could not find layer {self.layer_idx}"
                    return False

            self._handle = target.register_forward_hook(self.forward_hook)
            self._attached = True
            return True

        except Exception as e:
            self._error = str(e)
            return False

    def _find_layer(self, model) -> Optional[Any]:
        """Find a model layer by index using common Transformer patterns."""
        patterns = [
            ("model.layers", self.layer_idx),
            ("transformer.h", self.layer_idx),
            ("gpt_neox.layers", self.layer_idx),
            ("encoder.layer", self.layer_idx),
            ("decoder.layer", self.layer_idx),
        ]
        for attr, idx in patterns:
            try:
                layers = getattr(model, attr.split(".")[0], None)
                if layers is not None:
                    for part in attr.split(".")[1:]:
                        layers = getattr(layers, part, None)
                    if layers is not None and hasattr(layers, "__getitem__"):
                        return layers[idx]
            except (IndexError, AttributeError, TypeError):
                continue
        return None

    def detach(self) -> None:
        """Detach the hook cleanly."""
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        self._attached = False

    def get_vector(self, token_idx: int) -> Optional[List[float]]:
        """Get the captured vector for a token position."""
        return self._captured.get(token_idx)

    def get_vectors(self) -> Dict[int, List[float]]:
        """Get all captured vectors."""
        return dict(self._captured)

    def is_attached(self) -> bool:
        return self._attached

    @property
    def error(self) -> Optional[str]:
        return self._error


class UBLTProjectionHook:
    """Hook for UBLT projection layer — captures pre/post projection states.

    Attaches before and after the UBLT injection point.
    """

    def __init__(self, layer_idx: int):
        self.layer_idx = layer_idx
        self._pre_vector: Optional[List[float]] = None
        self._post_vector: Optional[List[float]] = None
        self._gate_value: Optional[float] = None
        self._handle = None
        self._error: Optional[str] = None

    def pre_hook(self, module, args):
        """Capture the state before the UBLT projection."""
        try:
            if args and hasattr(args[0], "detach"):
                self._pre_vector = args[0].detach().cpu().tolist()
        except Exception as e:
            self._error = str(e)
        return args

    def post_hook(self, module, args, output):
        """Capture the state after the UBLT projection."""
        try:
            if hasattr(output, "detach"):
                self._post_vector = output.detach().cpu().tolist()
            # Try to extract gate value from module
            if hasattr(module, "gate") and hasattr(module.gate, "item"):
                self._gate_value = module.gate.item()
        except Exception as e:
            self._error = str(e)
        return output

    def attach(self, ublt_module) -> bool:
        """Attach hooks around a UBLT module."""
        try:
            self._handle = ublt_module.register_forward_hook(self.post_hook)
            return True
        except Exception as e:
            self._error = str(e)
            return False

    def detach(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def get_summary(self) -> LayerSummary:
        """Compute summary from pre/post vectors."""
        if self._post_vector is None:
            return LayerSummary()
        return compute_summary(
            hidden_vector=self._post_vector,
            projection_input=self._pre_vector,
            projection_output=self._post_vector,
            ublt_gate=self._gate_value,
        )


class HookManager:
    """Manages a set of hooks attached to a model.

    Ensures:
    - All hooks detach cleanly
    - Hook failure does not affect inference
    - Capture state is collectable after forward pass
    """

    def __init__(self):
        self._hooks: Dict[str, HiddenStateHook] = {}
        self._ublt_hooks: Dict[str, UBLTProjectionHook] = {}
        self._error: Optional[str] = None

    def add_hook(self, name: str, hook: HiddenStateHook) -> None:
        self._hooks[name] = hook

    def add_ublt_hook(self, name: str, hook: UBLTProjectionHook) -> None:
        self._ublt_hooks[name] = hook

    def attach_all(self, model, ublt_modules: Optional[Dict[str, Any]] = None) -> int:
        """Attach all registered hooks. Returns number of successful attachments."""
        success = 0
        for name, hook in self._hooks.items():
            try:
                if hook.attach(model, name):
                    success += 1
            except Exception:
                pass

        if ublt_modules:
            for name, module in ublt_modules.items():
                try:
                    hook = UBLTProjectionHook(layer_idx=0)
                    if hook.attach(module):
                        self._ublt_hooks[name] = hook
                        success += 1
                except Exception:
                    pass

        return success

    def detach_all(self) -> None:
        """Detach all hooks cleanly."""
        for hook in self._hooks.values():
            try:
                hook.detach()
            except Exception:
                pass
        for hook in self._ublt_hooks.values():
            try:
                hook.detach()
            except Exception:
                pass
        self._hooks.clear()
        self._ublt_hooks.clear()

    def collect_summaries(
        self,
        token_spans: List[TokenSpan],
    ) -> Dict[str, Dict[str, LayerSummary]]:
        """Collect summaries at the key layer+token positions.

        Returns: {"layer_5_token_12": LayerSummary, ...}
        """
        summaries = {}
        for span in token_spans:
            for token_idx in range(span.start, span.end + 1):
                for name, hook in self._hooks.items():
                    vec = hook.get_vector(token_idx)
                    if vec is not None:
                        key = f"{name}_token_{token_idx}"
                        summaries[key] = compute_summary(vec)

                for name, ublt_hook in self._ublt_hooks.items():
                    key = f"ublt_{name}_token_{token_idx}"
                    summary = ublt_hook.get_summary()
                    if summary.l2_norm > 0 or summary.mean != 0:
                        summaries[key] = summary

        return summaries
