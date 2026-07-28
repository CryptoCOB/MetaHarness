"""Hidden-state capture policy — coordinates what to capture, where, and how.

Configurable layer/token targeting via CapturePolicy.
Three levels (summaries → vectors → full tensors).
Does NOT run inference — hooks do that. This file orchestrates the policy.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

from metaharness.trajectory.hidden_schema import (
    CaptureLevel,
    CapturePolicy,
    HiddenStateArtifact,
    LayerSummary,
    TokenSpan,
    HiddenCaptureBudget,
)
from metaharness.trajectory.hidden_storage import HiddenStateStorage


class HiddenCapturePolicy:
    """Coordinates hidden-state capture for a single trajectory.

    Responsibilities:
    - Resolve capture level based on budget and task
    - Determine which layers and tokens to capture
    - Track capture budget for this run
    - Produce HiddenStateArtifact for the trajectory envelope
    """

    def __init__(
        self,
        policy: Optional[CapturePolicy] = None,
        storage: Optional[HiddenStateStorage] = None,
        budget: Optional[HiddenCaptureBudget] = None,
    ):
        self.policy = policy or CapturePolicy()
        self.storage = storage or HiddenStateStorage()
        self.budget = budget or HiddenCaptureBudget()
        self._start_time: Optional[float] = None
        self._bytes_used: int = 0

    def start_run(self) -> None:
        """Begin tracking capture budget for a run."""
        self._start_time = time.time()
        self._bytes_used = 0

    def select_capture_level(
        self,
        is_failure: bool = False,
        is_benchmark: bool = False,
        is_novel: bool = False,
        requested: CaptureLevel = CaptureLevel.SUMMARIES_ONLY,
    ) -> CaptureLevel:
        """Select the appropriate capture level for this run.

        Rules:
        - Benchmarks: Level 2 (full tensors)
        - Failures/novel: Level 1 (selected vectors)
        - Normal success: Level 0 (summaries)
        """
        if is_benchmark:
            return self.storage.resolve_capture_level(CaptureLevel.FULL_TENSORS)
        if is_failure or is_novel:
            return self.storage.resolve_capture_level(CaptureLevel.SELECTED_VECTORS)
        return self.storage.resolve_capture_level(requested)

    def select_layers(self, num_layers: int) -> List[int]:
        """Resolve layer targets to absolute indices."""
        abs_indices = self.policy.resolve_absolute_indices(num_layers)
        return list(set(abs_indices.values()))

    def select_token_spans(
        self,
        tokenizer_output: Dict[str, Any],
        has_memory: bool = False,
        has_tool_call: bool = False,
        has_error: bool = False,
    ) -> List[TokenSpan]:
        """Identify semantically important token spans.

        Args:
            tokenizer_output: dict with 'input_ids', 'attention_mask', etc.
            has_memory: whether the input contains memory items
            has_tool_call: whether the output contains a tool call
            has_error: whether the trajectory ended with an error
        """
        spans = []
        input_ids = tokenizer_output.get("input_ids", [])
        num_tokens = len(input_ids)

        if num_tokens == 0:
            return spans

        # Final user token
        user_boundary = self._find_user_assistant_boundary(tokenizer_output)
        if user_boundary > 0:
            spans.append(TokenSpan(
                kind="user_final",
                start=user_boundary - 1,
                end=user_boundary,
            ))

        # Memory boundaries — look for memory markers
        if has_memory:
            for idx, tid in enumerate(input_ids):
                if isinstance(tid, int) and tid in self._memory_markers(tokenizer_output):
                    spans.append(TokenSpan(
                        kind="memory_boundary",
                        start=max(0, idx - 1),
                        end=min(num_tokens - 1, idx + 1),
                    ))

        # Final answer span — last meaningful tokens
        if num_tokens > 10:
            spans.append(TokenSpan(
                kind="final_answer",
                start=num_tokens - 5,
                end=num_tokens - 1,
            ))

        return spans[:20]  # Limit to 20 spans

    def _find_user_assistant_boundary(
        self, tokenizer_output: Dict[str, Any]
    ) -> int:
        """Find the approximate boundary between user and assistant tokens."""
        input_ids = tokenizer_output.get("input_ids", [])
        # In production, this would use the actual tokenizer's chat template.
        # For now, estimate at 70% of the way through.
        if not input_ids:
            return 0
        return int(len(input_ids) * 0.7)

    def _memory_markers(self, tokenizer_output: Dict[str, Any]) -> set:
        """Return token IDs that indicate memory boundaries."""
        return set()

    def check_budget(
        self, bytes_needed: int, num_tokens: int
    ) -> Tuple[bool, str]:
        """Check if the capture is within budget.

        Returns (allowed, reason).
        """
        elapsed = time.time() - (self._start_time or time.time())

        if self._bytes_used + bytes_needed > self.budget.max_capture_bytes_per_run:
            return False, f"Capture byte budget exceeded ({self._bytes_used + bytes_needed} > {self.budget.max_capture_bytes_per_run})"

        if num_tokens > self.budget.max_tokens_for_capture:
            return False, f"Token budget exceeded ({num_tokens} > {self.budget.max_tokens_for_capture})"

        if elapsed * 1000 > self.budget.capture_timeout_ms:
            return False, f"Capture timeout ({elapsed * 1000:.0f}ms > {self.budget.capture_timeout_ms}ms)"

        return True, "ok"

    def add_capture_bytes(self, byte_count: int) -> None:
        """Increment the byte counter for this run."""
        self._bytes_used += byte_count
