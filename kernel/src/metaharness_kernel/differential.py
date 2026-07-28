from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class NormalizedOutcome:
    events: tuple[str, ...]
    tools: tuple[tuple[str, str], ...]
    result: str
    side_effects: tuple[str, ...]


@dataclass(frozen=True)
class Divergence:
    events: float
    tools: float
    result: float
    side_effects: float
    score: float


def _distance(left: Iterable[object], right: Iterable[object]) -> float:
    a, b = set(left), set(right)
    return 0.0 if not a and not b else 1 - len(a & b) / len(a | b)


def compare(left: NormalizedOutcome, right: NormalizedOutcome, weights: tuple[float, float, float, float] = (0.2, 0.2, 0.15, 0.45)) -> Divergence:
    values = (_distance(left.events, right.events), _distance(left.tools, right.tools), float(left.result != right.result), _distance(left.side_effects, right.side_effects))
    return Divergence(*values, score=sum(v * w for v, w in zip(values, weights)))
