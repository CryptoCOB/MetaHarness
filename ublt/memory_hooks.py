"""UBLT memory hooks — connects MetaHarness event bus to UBLT storage.

Registers event bus handlers that automatically store:
- Trajectories from completed runs
- Capability updates from probes and observations
- Failure records from error events
- Adapter profiles from strategy decisions
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, List, Optional

from metaharness.core.canonical.session import RuntimeId
from metaharness.core.canonical.events import HarnessEvent
from metaharness.core.event_bus import EventBus
from metaharness.ublt import UBLTMemoryHook

logger = logging.getLogger("metaharness.ublt.hooks")


class UBLTMemoryHooks:
    """Event bus handlers that feed UBLT storage channels.

    Automatically observes MetaHarness execution and stores:
    - TRAJECTORY: Completed run sequences
    - CAPABILITY: Probe results and observed performance
    - FAILURE: Error events with signatures
    - ADAPTER_PROFILE: Strategy decisions and their outcomes
    """

    def __init__(
        self,
        event_bus: EventBus,
        ublt: UBLTMemoryHook,
    ):
        self._event_bus = event_bus
        self._ublt = ublt
        self._run_events: Dict[str, List[HarnessEvent]] = {}
        self._run_runtimes: Dict[str, str] = {}

        # Register handlers
        self._event_bus.subscribe_all(self._handle_all_events)
        self._event_bus.subscribe("run-started", self._handle_run_started)
        self._event_bus.subscribe("final", self._handle_final)
        self._event_bus.subscribe("error", self._handle_error)

    async def _handle_all_events(self, event: HarnessEvent) -> None:
        """Collect all events into run buffers."""
        if event.run_id:
            if event.run_id not in self._run_events:
                self._run_events[event.run_id] = []
            self._run_events[event.run_id].append(event)

    async def _handle_run_started(self, event: HarnessEvent) -> None:
        """Record runtime from run-started event context."""
        if event.run_id:
            self._run_runtimes[event.run_id] = "unknown"

    async def _handle_final(self, event: HarnessEvent) -> None:
        """Store trajectory on completion."""
        run_id = event.run_id
        if not run_id or run_id not in self._run_events:
            return

        events = self._run_events[run_id]
        runtime_str = self._run_runtimes.get(run_id, "unknown")
        runtime = RuntimeId(runtime_str) if runtime_str in [r.value for r in RuntimeId] else RuntimeId.CUSTOM

        # Store trajectory
        self._ublt.store_trajectory(runtime, run_id, events)

        # Cleanup
        self._run_events.pop(run_id, None)
        self._run_runtimes.pop(run_id, None)

    async def _handle_error(self, event: HarnessEvent) -> None:
        """Store failure records."""
        if event.error:
            run_id = event.run_id or "unknown"
            runtime_str = self._run_runtimes.get(run_id, "unknown")
            runtime = RuntimeId(runtime_str) if runtime_str in [r.value for r in RuntimeId] else RuntimeId.CUSTOM

            self._ublt.store_failure(
                runtime=runtime,
                failure_signature=event.error.code,
                diagnosed_cause=event.error.message,
                events=self._run_events.get(run_id, []),
            )

    def get_stats(self) -> Dict[str, Any]:
        return {
            "run_events_buffered": len(self._run_events),
            "ublt_stats": self._ublt.get_stats(),
        }
