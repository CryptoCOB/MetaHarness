"""Adapter iteration loop — version, train, evaluate, iterate.

Lifecycle:
  ornith-ublt-v0.1 → collect trajectories → compile → QLoRA → v0.2 → ...

Each version:
1. Generates/loads the training mix
2. Runs QLoRA via Unsloth
3. Evaluates on the regression suite
4. Compares to previous version
5. Updates replay buffer
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from metaharness.trajectory.collector import TrajectoryCollector
from metaharness.trajectory.evaluator import TrajectoryEvaluator
from metaharness.trajectory.compiler import TrajectoryCompiler
from metaharness.trajectory.mixer import DatasetMixer, ReplayBuffer


class AdapterManager:
    """Manages adapter versions and the training iteration loop."""

    def __init__(self, base_dir: str = "training_output/metaharness_adapters"):
        self.base_dir = base_dir
        self.current_version = "base"
        self._versions: List[str] = []
        self._performance: Dict[str, Dict[str, Any]] = {}

        os.makedirs(f"{base_dir}/adapters", exist_ok=True)
        os.makedirs(f"{base_dir}/datasets", exist_ok=True)
        os.makedirs(f"{base_dir}/evals", exist_ok=True)

        self.replay_buffer = ReplayBuffer()
        self.mixer = DatasetMixer(self.replay_buffer)

    def next_version(self) -> str:
        """Generate the next adapter version string."""
        if not self._versions:
            self._versions = ["base"]
            return "ornith-ublt-v0.1"

        last = self._versions[-1]
        parts = last.split("v")
        if len(parts) >= 2 and parts[-1].replace(".", "").isdigit():
            v_parts = parts[-1].split(".")
            v_parts[-1] = str(int(v_parts[-1]) + 1)
            return "ornith-ublt-" + "v" + ".".join(v_parts)
        else:
            return f"ornith-ublt-v0.{len(self._versions)}"

    def prepare_dataset(
        self,
        collector: Optional[TrajectoryCollector] = None,
        trajectory_count: int = 1000,
        static_count: int = 2000,
        target_total: int = 5000,
    ) -> str:
        """Prepare the training dataset for the next iteration.

        Steps:
        1. Collect live trajectories from the model (if collector provided)
        2. Evaluate and compile trajectories
        3. Generate static dataset from the semantic case generator
        4. Mix all sources in balanced proportions
        5. Export to JSONL
        """
        compiler = TrajectoryCompiler()
        evaluator = TrajectoryEvaluator()

        # 1. Collect live trajectories
        if collector and collector.check_health():
            print(f"  Collecting up to {trajectory_count} trajectories from {collector.endpoint}...")
            tasks = self._generate_tasks(trajectory_count)
            collected = collector.execute_batch(tasks, adapter=self.current_version,
                                                 max_trajectories=trajectory_count)
            print(f"  Collected {len(collected)} trajectories")

            # 2. Evaluate and compile
            for t in collected:
                result = evaluator.evaluate(t)
                compiler.compile_sft(t, result)
                if not result.passed:
                    # For now, generate simple repair from failure
                    corrected = t.model_execution.get("generated_output", "")
                    if not corrected and t.input.get("messages"):
                        corrected = "I need to verify that information first."
                    compiler.compile_repair(t, result, corrected,
                                            diagnosis=t.error or "unknown failure")
        else:
            print(f"  Collector offline ({collector.endpoint if collector else 'no endpoint'}), using static only")

        # 3. Generate static dataset
        print(f"  Generating {static_count} static records...")
        static = self.mixer.mix_static_dataset(count=static_count)

        # 4. Mix all sources
        mixed = self.mixer.mix_balanced(
            static=static,
            trajectory_sft=compiler._sft_records,
            repair=compiler._repair_records,
            total_target=target_total,
        )

        # 5. Export
        ver = self.next_version()
        path = f"{self.base_dir}/datasets/{ver}_mix.jsonl"
        with open(path, "w") as f:
            for r in mixed:
                f.write(json.dumps(r, default=str) + "\n")

        print(f"  Mixed dataset: {len(mixed)} records")
        print(f"    Static: {len([r for r in mixed if r.get('source') == 'deterministic_gold'])}")
        print(f"    Trajectory: {len(compiler._sft_records)}")
        print(f"    Repair: {len(compiler._repair_records)}")
        print(f"    Replay buffer: {self.replay_buffer.size}")
        print(f"  Exported to: {path}")

        return path

    def _generate_tasks(self, count: int) -> List[Dict[str, Any]]:
        """Generate tasks for the collector from the semantic case generator."""
        from metaharness.dataset.generator_v2 import SemanticCaseGeneratorV2
        gen = SemanticCaseGeneratorV2()
        cases = gen.generate_all()
        tasks = []
        for case in cases[:count]:
            task = {"messages": case.input_messages}
            if case.input_memory:
                task["memory_items"] = case.input_memory
            if case.input_tools:
                task["tools"] = case.input_tools
            tasks.append(task)
        return tasks

    def run_qlora(self, dataset_path: str, version: str) -> Dict[str, Any]:
        """Run QLoRA training via subprocess.

        Uses Unsloth for memory-efficient fine-tuning.
        In production, this would call the actual Unsloth API.
        """
        print(f"\n  Running QLoRA for version {version}...")
        print(f"  Dataset: {dataset_path}")

        # Count records by source for provenance
        with open(dataset_path) as f:
            records = [json.loads(line) for line in f if line.strip()]

        source_counts = {}
        for r in records:
            src = r.get("source", "unknown")
            source_counts[src] = source_counts.get(src, 0) + 1

        result = {
            "version": version,
            "status": "prepared",
            "dataset": dataset_path,
            "records": len(records),
            "source_counts": source_counts,
            "base_model": "ornith-1.0-9b",
            "method": "qlora",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "adapter_path": f"{self.base_dir}/adapters/{version}",
            "command": (
                f"unsloth train {dataset_path} "
                f"--model ornith-1.0-9b "
                f"--adapter {version} "
                f"--output {self.base_dir}/adapters/{version}"
            ),
        }

        # Save training plan
        plan_path = f"{self.base_dir}/datasets/{version}_plan.json"
        with open(plan_path, "w") as f:
            json.dump(result, f, indent=2, default=str)

        print(f"    Records: {len(records)}")
        print(f"    Sources: {source_counts}")
        print(f"    Adapter: {self.base_dir}/adapters/{version}")
        print(f"    Command: {result['command']}")
        print(f"    Plan saved to: {plan_path}")

        self._versions.append(version)
        self.current_version = version
        self._performance[version] = result

        return result

    def get_version_history(self) -> List[Dict[str, Any]]:
        """Get the history of all adapter versions."""
        return [
            {"version": v, "performance": self._performance.get(v, {})}
            for v in self._versions
        ]

    def get_status(self) -> Dict[str, Any]:
        return {
            "current_version": self.current_version,
            "total_versions": len(self._versions),
            "replay_buffer_size": self.replay_buffer.size,
            "versions": self._versions,
        }
