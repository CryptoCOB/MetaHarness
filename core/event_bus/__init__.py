"""Event bus — universal event stream for the MetaHarness.

All runtime events are normalized into HarnessEvent and published
through this bus. Vanta and other consumers subscribe to observe
cognition without depending on native event vocabularies.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Dict, List, Optional

from metaharness.core.canonical.events import HarnessEvent


EventHandler = Callable[[HarnessEvent], Awaitable[None]]


class EventBus:
    """Universal event bus for the MetaHarness.

    All drivers emit normalized HarnessEvent instances through this bus.
    The bus fans out to registered handlers for logging, storage, monitoring,
    and cross-runtime observation.
    """

    def __init__(self):
        self._handlers: Dict[str, List[EventHandler]] = {}
        self._wildcard_handlers: List[EventHandler] = []
        self._event_log: List[HarnessEvent] = []
        self._log_capacity: int = 10_000
        self._run_id: Optional[str] = None

    @property
    def run_id(self) -> Optional[str]:
        return self._run_id

    def set_run_id(self, run_id: str) -> None:
        self._run_id = run_id

    def subscribe(self, event_type: str, handler: EventHandler) -> None:
        """Subscribe to a specific event type."""
        if event_type not in self._handlers:
            self._handlers[event_type] = []
        self._handlers[event_type].append(handler)

    def subscribe_all(self, handler: EventHandler) -> None:
        """Subscribe to all event types."""
        self._wildcard_handlers.append(handler)

    def unsubscribe(self, event_type: str, handler: EventHandler) -> None:
        """Unsubscribe from a specific event type."""
        if event_type in self._handlers:
            self._handlers[event_type] = [
                h for h in self._handlers[event_type] if h is not handler
            ]

    async def publish(self, event: HarnessEvent) -> None:
        """Publish an event to all subscribers."""
        # Add run_id if not set
        if not event.timestamp:
            event.timestamp = datetime.now(timezone.utc).isoformat()
        if not event.run_id and self._run_id:
            event.run_id = self._run_id

        # Ring buffer log
        self._event_log.append(event)
        if len(self._event_log) > self._log_capacity:
            self._event_log = self._event_log[-self._log_capacity:]

        # Dispatch to type-specific handlers
        handlers: List[EventHandler] = []
        if event.type in self._handlers:
            handlers.extend(self._handlers[event.type])
        handlers.extend(self._wildcard_handlers)

        for handler in handlers:
            try:
                await handler(event)
            except Exception:
                pass  # handler errors don't break the bus

    def get_log(self, event_type: Optional[str] = None) -> List[HarnessEvent]:
        """Get events from the ring buffer, optionally filtered by type."""
        if event_type is None:
            return list(self._event_log)
        return [e for e in self._event_log if e.type == event_type]

    def clear_log(self) -> None:
        """Clear the event log (keeps handlers registered)."""
        self._event_log.clear()

    async def replay(self, events: List[HarnessEvent]) -> None:
        """Replay a sequence of events through the bus."""
        for event in events:
            await self.publish(event)

    def get_stats(self) -> Dict[str, Any]:
        """Get event bus statistics."""
        type_counts: Dict[str, int] = {}
        for event in self._event_log:
            type_counts[event.type] = type_counts.get(event.type, 0) + 1
        return {
            "total_events": len(self._event_log),
            "by_type": type_counts,
            "subscribers": {
                "type_specific": {k: len(v) for k, v in self._handlers.items()},
                "wildcard": len(self._wildcard_handlers),
            },
        }
