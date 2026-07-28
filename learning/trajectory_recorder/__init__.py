"""Trajectory recorder — captures and stores execution trajectories.

Level 1: Observational profiling.
Records accepted input formats, emitted event types, tool-call accuracy,
approval behaviour, timeout patterns, session success rates, and memory fidelity.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from metaharness.core.canonical.session import RuntimeId
from metaharness.core.canonical.events import HarnessEvent
from metaharness.core.canonical.turn import AgentTurn, AgentResult


class TrajectoryStep(BaseModel):
    """A single step in an execution trajectory."""
    event_type: str
    tool_name: Optional[str] = None
    tool_call_id: Optional[str] = None
    had_error: bool = False
    latency_ms: Optional[float] = None
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class Trajectory(BaseModel):
    """Complete execution trajectory for analysis."""
    run_id: str
    runtime: str
    task_class: Optional[str] = None
    started_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    completed_at: Optional[str] = None
    steps: List[TrajectoryStep] = Field(default_factory=list)
    success: Optional[bool] = None
    error_count: int = 0
    tool_call_count: int = 0
    total_latency_ms: Optional[float] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class TrajectoryRecorder:
    """Records execution trajectories for observational profiling.

    Used by:
    - Capability profiler to update runtime performance metrics
    - Strategy selector to evaluate rendering strategies
    - Failure clusterer to identify failure patterns
    """

    def __init__(self):
        self._trajectories: Dict[str, Trajectory] = {}
        self._completed: List[Trajectory] = []

    def start_run(
        self,
        run_id: str,
        runtime: str,
        task_class: Optional[str] = None,
    ) -> None:
        """Begin recording a trajectory."""
        self._trajectories[run_id] = Trajectory(
            run_id=run_id,
            runtime=runtime,
            task_class=task_class,
        )

    def record_event(self, run_id: str, event: HarnessEvent) -> None:
        """Record a step from a harness event."""
        traj = self._trajectories.get(run_id)
        if traj is None:
            return

        step = TrajectoryStep(
            event_type=event.type,
        )

        if event.tool_call:
            step.tool_name = event.tool_call.tool_name
            step.tool_call_id = event.tool_call.tool_call_id

        if event.tool_result:
            step.had_error = event.tool_result.error is not None
            step.latency_ms = event.tool_result.duration_ms
            step.tool_name = event.tool_result.tool_name

        traj.steps.append(step)
        traj.tool_call_count = sum(
            1 for s in traj.steps if s.event_type == "tool-call"
        )
        traj.error_count = sum(1 for s in traj.steps if s.had_error)

    def complete_run(
        self,
        run_id: str,
        success: bool,
        result: Optional[AgentResult] = None,
    ) -> Optional[Trajectory]:
        """Mark a run as complete."""
        traj = self._trajectories.pop(run_id, None)
        if traj is None:
            return None

        traj.completed_at = datetime.now(timezone.utc).isoformat()
        traj.success = success

        # Calculate total latency
        latencies = [
            s.latency_ms for s in traj.steps
            if s.latency_ms is not None
        ]
        if latencies:
            traj.total_latency_ms = sum(latencies)

        self._completed.append(traj)
        return traj

    def get_recent(self, limit: int = 10, runtime: Optional[str] = None) -> List[Trajectory]:
        """Get recent completed trajectories, optionally filtered by runtime."""
        results = self._completed
        if runtime:
            results = [t for t in results if t.runtime == runtime]
        return results[-limit:]

    def get_stats(self) -> Dict[str, Any]:
        """Get aggregate trajectory statistics."""
        if not self._completed:
            return {"total": 0}

        by_runtime: Dict[str, int] = {}
        by_success: Dict[str, int] = {"true": 0, "false": 0}
        total_tool_calls = 0

        for t in self._completed:
            by_runtime[t.runtime] = by_runtime.get(t.runtime, 0) + 1
            by_success[str(t.success).lower()] = by_success.get(str(t.success).lower(), 0) + 1
            total_tool_calls += t.tool_call_count

        return {
            "total": len(self._completed),
            "by_runtime": by_runtime,
            "by_success": by_success,
            "total_tool_calls": total_tool_calls,
            "avg_tool_calls_per_run": total_tool_calls / len(self._completed) if self._completed else 0,
        }
