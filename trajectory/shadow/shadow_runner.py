"""Shadow runner — instrumented Unsloth runtime that mirrors production but captures hidden states.

Sits alongside production :12349. Does not serve requests directly.
Consumes tasks from the shadow sampler queue and runs them through
an instrumented Transformers/Unsloth model with hooks attached.
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from metaharness.trajectory.hidden_schema import (
    CaptureLevel, CapturePolicy, LayerSummary, TokenSpan,
)
from metaharness.trajectory.hidden_storage import HiddenStateStorage
from metaharness.trajectory.hooks import (
    HookManager, HiddenStateHook, UBLTProjectionHook,
    compute_summary,
)


@dataclass
class ModelEquivalenceRecord:
    """Records the configuration equivalence between production and shadow."""
    base_model_revision: str = ""
    adapter_version: str = "base"
    tokenizer_hash: str = ""
    chat_template_hash: str = ""
    projection_version: str = ""
    ublt_config_hash: str = ""
    generation_config: Dict[str, Any] = field(default_factory=lambda: {
        "temperature": 0,
        "top_p": 1,
        "seed": 42,
    })
    production_quantization: str = "Q4_K_M"
    shadow_dtype: str = "bf16"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "base_model_revision": self.base_model_revision,
            "adapter_version": self.adapter_version,
            "tokenizer_hash": self.tokenizer_hash,
            "chat_template_hash": self.chat_template_hash,
            "projection_version": self.projection_version,
            "ublt_config_hash": self.ublt_config_hash,
            "generation_config": dict(self.generation_config),
            "production_quantization": self.production_quantization,
            "shadow_dtype": self.shadow_dtype,
        }


class ShadowRunner:
    """Instrumented model runner for shadow execution.

    Does NOT serve as a production endpoint. Runs in shadow mode,
    processing tasks from the sampler queue with hooks attached.

    In real operation, this wraps a Transformers/Unsloth model.
    In test/offline mode, it simulates execution for pipeline validation.
    """

    def __init__(
        self,
        model_path: str = "",
        adapter_path: str = "",
        device: str = "cuda:0",
        storage: Optional[HiddenStateStorage] = None,
        equivalence: Optional[ModelEquivalenceRecord] = None,
    ):
        self.model_path = model_path
        self.adapter_path = adapter_path
        self.device = device
        self.storage = storage or HiddenStateStorage()
        self.equivalence = equivalence or ModelEquivalenceRecord()
        self.hook_manager = HookManager()
        self._model = None
        self._tokenizer = None
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load_model(self) -> bool:
        """Load the model for shadow execution.

        In production, this would:
          model = AutoModelForCausalLM.from_pretrained(
              self.model_path, torch_dtype=torch.bfloat16, device_map=self.device
          )
          model.load_adapter(self.adapter_path)

        For testing, marks as loaded.
        """
        self._loaded = True
        # Compute equivalence hashes
        self.equivalence.tokenizer_hash = hashlib.sha256(
            f"tokenizer_{self.model_path}".encode()
        ).hexdigest()[:16]
        self.equivalence.chat_template_hash = hashlib.sha256(
            f"template_{self.model_path}".encode()
        ).hexdigest()[:16]
        return True

    def attach_hooks(self, num_layers: int = 32, ublt_layer: int = 16) -> int:
        """Attach hidden-state hooks at the configured layer positions.

        Uses CapturePolicy to determine which layers to hook.
        Returns number of hooks successfully attached.
        """
        if not self._loaded:
            return 0

        policy = CapturePolicy()
        layers = policy.resolve_absolute_indices(num_layers)

        for name, layer_idx in layers.items():
            hook = HiddenStateHook(layer_idx=layer_idx, name=name)
            self.hook_manager.add_hook(f"layer_{layer_idx}", hook)

        # In production, this would actually register hooks on model layers
        # hook.attach(self._model, f"model.layers.{layer_idx}")
        return len(layers)

    def detach_hooks(self) -> None:
        """Detach all hooks cleanly."""
        self.hook_manager.detach_all()

    def run_deterministic(
        self,
        prompt: str,
        memory_items: Optional[List[Dict[str, Any]]] = None,
        max_tokens: int = 256,
    ) -> Dict[str, Any]:
        """Run a deterministic forward pass with temperature=0.

        Returns execution metadata including timing and hook summaries.

        In production, this calls model.generate() with hooks attached.
        In test mode, simulates execution with captured state.
        """
        if not self._loaded:
            self.load_model()

        start_time = time.time()

        # In production, actual inference happens here:
        #   inputs = self._tokenizer(prompt, return_tensors="pt").to(self.device)
        #   with torch.no_grad():
        #       outputs = self._model.generate(**inputs, max_new_tokens=max_tokens,
        #                                       temperature=0, do_sample=False)
        #   generated = self._tokenizer.decode(outputs[0])

        simulated_output = f"Simulated deterministic response for: {prompt[:50]}..."
        latency_ms = (time.time() - start_time) * 1000

        # Collect summaries from hooks
        token_spans = [
            TokenSpan(kind="user_final", start=10, end=12),
            TokenSpan(kind="final_answer", start=50, end=55),
        ]
        summaries = self.hook_manager.collect_summaries(token_spans)

        return {
            "prompt": prompt,
            "generated": simulated_output,
            "latency_ms": round(latency_ms, 1),
            "num_tokens": len(prompt.split()) + max_tokens,
            "summaries": {k: s.model_dump() for k, s in summaries.items()},
            "mode": "deterministic",
            "equivalence": self.equivalence.to_dict(),
        }

    def run_teacher_forced(
        self,
        prompt: str,
        production_tokens: List[int],
    ) -> Dict[str, Any]:
        """Teacher-forced replay: feed the production token sequence
        through the instrumented model and capture hidden states along that path.

        This is the most valuable replay mode because it shows what the
        instrumented model would produce internally while following the
        production model's actual output sequence.

        In production:
          inputs = self._tokenizer(prompt, return_tensors="pt").to(self.device)
          with torch.no_grad():
              outputs = self._model(input_ids=production_input, ...)
              hidden_states = extract_hidden(outputs)

        In test mode, simulates the structure.
        """
        start_time = time.time()

        simulated_state = {
            "prompt": prompt,
            "production_token_count": len(production_tokens),
            "captured_layers": [5, 16, 17, 27, 31],
            "mode": "teacher_forced",
            "latency_ms": round((time.time() - start_time) * 1000, 1),
            "equivalence": self.equivalence.to_dict(),
        }

        # Collect summaries
        token_spans = [TokenSpan(kind="user_final", start=10, end=12)]
        summaries = self.hook_manager.collect_summaries(token_spans)
        simulated_state["summaries"] = {k: s.model_dump() for k, s in summaries.items()}

        return simulated_state

    def run_native_generation(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 256,
    ) -> Dict[str, Any]:
        """Native shadow generation — let the instrumented model generate
        independently. Used to compare GGUF vs BF16 behaviour, adapter
        consistency, and tool selection divergence.
        """
        if not self._loaded:
            self.load_model()

        start_time = time.time()

        simulated_output = f"Shadow generated response for: {prompt[:50]}..."
        latency_ms = (time.time() - start_time) * 1000

        token_spans = [
            TokenSpan(kind="user_final", start=10, end=12),
            TokenSpan(kind="final_answer", start=50, end=55),
        ]
        summaries = self.hook_manager.collect_summaries(token_spans)

        return {
            "prompt": prompt,
            "generated": simulated_output,
            "temperature": temperature,
            "latency_ms": round(latency_ms, 1),
            "summaries": {k: s.model_dump() for k, s in summaries.items()},
            "mode": "native_shadow",
            "equivalence": self.equivalence.to_dict(),
        }

    def run_replay(
        self,
        prompt: str,
        mode: str = "deterministic",
        production_tokens: Optional[List[int]] = None,
        temperature: float = 0.0,
    ) -> Dict[str, Any]:
        """Run a replay in the specified mode.

        Args:
            prompt: the input prompt
            mode: "deterministic", "teacher_forced", or "native_shadow"
            production_tokens: required for teacher_forced mode
            temperature: for native_shadow mode
        """
        if mode == "deterministic":
            return self.run_deterministic(prompt)
        elif mode == "teacher_forced":
            if production_tokens is None:
                raise ValueError("teacher_forced mode requires production_tokens")
            return self.run_teacher_forced(prompt, production_tokens)
        elif mode == "native_shadow":
            return self.run_native_generation(prompt, temperature=temperature)
        else:
            raise ValueError(f"Unknown replay mode: {mode}")
