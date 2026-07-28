from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import uuid
from typing import Any, Iterable


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()


@dataclass(frozen=True)
class CanonicalEvent:
    protocol_version: int
    session_id: str
    turn_id: str | None
    type: str
    payload: dict[str, Any]
    sequence: int
    event_id: str = field(default_factory=lambda: f"evt_{uuid.uuid4().hex}")
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    causation_id: str | None = None
    correlation_id: str | None = None
    runtime: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    previous_hash: str | None = None
    hash: str = ""

    def sealed(self, previous_hash: str | None) -> "CanonicalEvent":
        record = asdict(self) | {"previous_hash": previous_hash, "hash": ""}
        digest = hashlib.sha256(_canonical(record)).hexdigest()
        return CanonicalEvent(**(asdict(self) | {"previous_hash": previous_hash, "hash": digest}))


@dataclass
class SessionState:
    status: str = "new"
    turns: int = 0
    final_text: str = ""
    tool_transactions: dict[str, str] = field(default_factory=dict)
    unknown_events: list[str] = field(default_factory=list)


class EventStore:
    """Append-only in-memory store. Swap the port, not the protocol, for durable storage."""
    def __init__(self) -> None:
        self._events: list[CanonicalEvent] = []

    @property
    def events(self) -> tuple[CanonicalEvent, ...]:
        return tuple(self._events)

    def append(self, event: CanonicalEvent) -> CanonicalEvent:
        if event.sequence != len(self._events):
            raise ValueError("event sequence must be contiguous")
        sealed = event.sealed(self._events[-1].hash if self._events else None)
        self._events.append(sealed)
        return sealed

    def verify(self) -> bool:
        previous = None
        for index, event in enumerate(self._events):
            if event.sequence != index or event.previous_hash != previous or event.sealed(previous).hash != event.hash:
                return False
            previous = event.hash
        return True

    def replay(self, events: Iterable[CanonicalEvent] | None = None) -> SessionState:
        state = SessionState()
        for event in events or self._events:
            if event.type == "session.started": state.status = "active"
            elif event.type == "turn.started": state.turns += 1
            elif event.type == "text.final": state.final_text = str(event.payload.get("text", ""))
            elif event.type == "tool.transaction": state.tool_transactions[str(event.payload["idempotency_key"])] = str(event.payload["phase"])
            elif event.type == "session.completed": state.status = "completed"
            else: state.unknown_events.append(event.type)  # forward-compatible replay
        return state
