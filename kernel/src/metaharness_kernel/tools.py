from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class SideEffect(StrEnum):
    PURE = "pure"
    READ_ONLY = "read_only"
    IDEMPOTENT_WRITE = "idempotent_write"
    NON_IDEMPOTENT_WRITE = "non_idempotent_write"
    IRREVERSIBLE = "irreversible"


class ToolPhase(StrEnum):
    PROPOSED = "proposed"
    AUTHORIZED = "authorized"
    DISPATCHED = "dispatched"
    ACKNOWLEDGED = "acknowledged"
    COMMITTED = "committed"
    COMPENSATED = "compensated"
    FAILED = "failed"
    INDETERMINATE = "indeterminate"


_ALLOWED = {ToolPhase.PROPOSED: {ToolPhase.AUTHORIZED, ToolPhase.FAILED}, ToolPhase.AUTHORIZED: {ToolPhase.DISPATCHED, ToolPhase.FAILED}, ToolPhase.DISPATCHED: {ToolPhase.ACKNOWLEDGED, ToolPhase.FAILED, ToolPhase.INDETERMINATE}, ToolPhase.ACKNOWLEDGED: {ToolPhase.COMMITTED, ToolPhase.COMPENSATED, ToolPhase.FAILED}, ToolPhase.COMMITTED: set(), ToolPhase.COMPENSATED: set(), ToolPhase.FAILED: set(), ToolPhase.INDETERMINATE: set()}


@dataclass
class ToolTransaction:
    idempotency_key: str
    tool_name: str
    side_effect: SideEffect
    phase: ToolPhase = ToolPhase.PROPOSED
    arguments: dict[str, Any] = field(default_factory=dict)
    authorization: dict[str, Any] = field(default_factory=dict)
    result: Any = None

    @property
    def retry_safe(self) -> bool:
        return self.side_effect in {SideEffect.PURE, SideEffect.READ_ONLY, SideEffect.IDEMPOTENT_WRITE}

    def transition(self, target: ToolPhase, result: Any = None) -> None:
        if target not in _ALLOWED[self.phase]:
            raise ValueError(f"invalid tool transition: {self.phase} -> {target}")
        self.phase, self.result = target, result


class ToolLedger:
    def __init__(self) -> None: self._by_key: dict[str, ToolTransaction] = {}
    def begin(self, transaction: ToolTransaction) -> ToolTransaction:
        existing = self._by_key.get(transaction.idempotency_key)
        if existing: return existing
        self._by_key[transaction.idempotency_key] = transaction
        return transaction
    def recover(self, key: str) -> ToolTransaction:
        transaction = self._by_key[key]
        if transaction.phase is ToolPhase.DISPATCHED and not transaction.retry_safe:
            transaction.transition(ToolPhase.INDETERMINATE)
        return transaction
