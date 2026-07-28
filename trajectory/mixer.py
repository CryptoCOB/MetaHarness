"""Dataset Mixer — combines static + live + failure-repair + replay buffer with source weights.

Prevents self-training collapse by maintaining a replay buffer:
  40% foundational UBLT semantics
  25% tool/HIR cases
  15% failure recovery
  10% latest regressions
  10% real task trajectories
"""

from __future__ import annotations

import json
import os
import random
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from metaharness.dataset.generator_v2 import SemanticCaseGeneratorV2
from metaharness.dataset.renderer_v2 import MultiDialectRendererV2, DialectRendererV2
from metaharness.trajectory.compiler import TrajectoryCompiler, SOURCE_WEIGHTS

RNG = random.Random(42)


class ReplayBuffer:
    """Maintains a replay buffer of previous adapter versions' training data."""

    def __init__(self, max_size: int = 5000):
        self.max_size = max_size
        self._records: List[Dict[str, Any]] = []

    def add(self, records: List[Dict[str, Any]]) -> None:
        self._records.extend(records)
        if len(self._records) > self.max_size:
            self._records = self._records[-self.max_size:]

    def sample(self, count: int) -> List[Dict[str, Any]]:
        """Random sample from the replay buffer."""
        if not self._records:
            return []
        k = min(count, len(self._records))
        return RNG.sample(self._records, k)

    @property
    def size(self) -> int:
        return len(self._records)


class DatasetMixer:
    """Mixes multiple data sources into a balanced training dataset.

    Source weights prevent self-training collapse:
      human_gold: 1.0
      deterministic_gold: 1.0
      tool_verified: 1.0
      critic_repaired: 0.8
      cross_model_generated: 0.6
      model_self_generated: 0.4
      unverified: 0.0
    """

    def __init__(self, replay_buffer: Optional[ReplayBuffer] = None):
        self.replay_buffer = replay_buffer or ReplayBuffer()
        self.compiler = TrajectoryCompiler()

    def mix_static_dataset(self, count: int = 2000) -> List[Dict[str, Any]]:
        """Generate SFT records from the static semantic case generator.

        Renders each canonical case through a random dialect.
        Tags as 'deterministic_gold' with weight 1.0.
        """
        gen = SemanticCaseGeneratorV2()
        renderer = MultiDialectRendererV2()
        cases = gen.generate_all()
        RNG.shuffle(cases)

        records = []
        for case in cases[:count]:
            # Pick a random dialect for diversity
            dialect = RNG.choice(DialectRendererV2.SUPPORTED_DIALECTS)
            rendered = renderer.render_case(case, dialects=[dialect])[0]

            messages = []
            inp = rendered.get("input", {})
            msgs = inp.get("messages", [])
            if msgs:
                messages.extend(msgs)
            elif inp.get("instruction"):
                messages.append({"role": "user", "content": inp["instruction"]})

            target = rendered.get("target", {})
            if not messages or not target:
                continue

            assistant_content = target.get("content", "")
            if not assistant_content and target.get("type") == "assistant":
                assistant_content = target.get("content", "")

            if messages and assistant_content:
                records.append({
                    "messages": [
                        {"role": "user", "content": messages[-1].get("content", "")},
                        {"role": "assistant", "content": assistant_content},
                    ],
                    "source": "deterministic_gold",
                    "weight": 1.0,
                    "semantic_case_id": rendered["semantic_case_id"],
                    "dialect": dialect,
                    "family": case.family,
                })

        return records

    def mix_trajectory_sft(
        self,
        compiler: TrajectoryCompiler,
        count: int = 1000,
    ) -> List[Dict[str, Any]]:
        """Sample SFT records from the trajectory compiler."""
        records = compiler._sft_records
        if not records:
            return []
        k = min(count, len(records))
        return RNG.sample(records, k)

    def mix_repair(
        self,
        compiler: TrajectoryCompiler,
        count: int = 500,
    ) -> List[Dict[str, Any]]:
        """Sample repair records from the trajectory compiler."""
        records = compiler._repair_records
        if not records:
            return []
        k = min(count, len(records))
        return RNG.sample(records, k)

    def mix_balanced(
        self,
        static: List[Dict[str, Any]],
        trajectory_sft: List[Dict[str, Any]],
        repair: List[Dict[str, Any]],
        total_target: int = 5000,
    ) -> List[Dict[str, Any]]:
        """Mix sources in balanced proportions.

        40% foundational UBLT semantics (static)
        25% tool/HIR cases (trajectory)
        15% failure recovery (repair)
        10% replay buffer
        10% real task trajectories (same as trajectory_sft for now)
        """
        target_static = int(total_target * 0.40)
        target_trajectory = int(total_target * 0.35)  # 25% tool + 10% real
        target_repair = int(total_target * 0.15)
        target_replay = int(total_target * 0.10)

        mixed = []

        # Static
        k = min(target_static, len(static))
        mixed.extend(RNG.sample(static, k) if static else [])

        # Trajectory SFT
        k = min(target_trajectory, len(trajectory_sft))
        mixed.extend(RNG.sample(trajectory_sft, k) if trajectory_sft else [])

        # Repair
        k = min(target_repair, len(repair))
        mixed.extend(RNG.sample(repair, k) if repair else [])

        # Replay buffer
        k = min(target_replay, self.replay_buffer.size)
        if k > 0:
            mixed.extend(self.replay_buffer.sample(k))

        RNG.shuffle(mixed)
        return mixed
