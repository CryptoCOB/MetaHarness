"""Capability profiler — observes runtime behaviour and updates capability graph.

Level 1: Observational profiling.
Updates capability records with observed success rates, latencies, and constraints.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from metaharness.core.canonical.capabilities import CapabilityGraph, CapabilityRecord
from metaharness.core.canonical.session import RuntimeId
from metaharness.learning.trajectory_recorder import TrajectoryRecorder


class CapabilityProfiler:
    """Observes runtime behaviour and updates the capability graph.

    Converts trajectory data into capability record updates:
    - Tool-call success rates
    - Average latency
    - Approval behaviour
    - Timeout patterns
    - Session resume success
    """

    def __init__(self, capability_graph: CapabilityGraph, recorder: TrajectoryRecorder):
        self._graph = capability_graph
        self._recorder = recorder

    def profile_tool_calls(self, runtime: RuntimeId) -> None:
        """Profile tool-call capability for a runtime from trajectory data."""
        trajectories = self._recorder.get_recent(limit=100, runtime=runtime.value)

        if not trajectories:
            return

        total_tool_calls = 0
        successful_tool_calls = 0
        total_latency = 0.0
        latency_count = 0

        for traj in trajectories:
            for step in traj.steps:
                if step.event_type == "tool-result":
                    total_tool_calls += 1
                    if not step.had_error:
                        successful_tool_calls += 1
                    if step.latency_ms is not None:
                        total_latency += step.latency_ms
                        latency_count += 1

        if total_tool_calls == 0:
            return

        success_rate = successful_tool_calls / total_tool_calls
        avg_latency = total_latency / latency_count if latency_count > 0 else None

        rc = self._graph.get_capabilities(runtime)
        if rc:
            rc.update_from_observation(
                "tool-calls",
                success=(success_rate >= 0.5),
                latency_ms=avg_latency,
            )

    def profile_completion_rate(self, runtime: RuntimeId) -> None:
        """Profile session completion rate from trajectory data."""
        trajectories = self._recorder.get_recent(limit=100, runtime=runtime.value)

        if not trajectories:
            return

        successes = sum(1 for t in trajectories if t.success)
        total = len(trajectories)
        rate = successes / total if total > 0 else 0.0

        rc = self._graph.get_capabilities(runtime)
        if rc:
            rc.update_from_observation("sessions", success=(rate >= 0.5))

    def profile_all(self, runtime: RuntimeId) -> None:
        """Run all profiling passes for a runtime."""
        self.profile_tool_calls(runtime)
        self.profile_completion_rate(runtime)
