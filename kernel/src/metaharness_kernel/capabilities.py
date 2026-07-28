from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Mapping


class CapabilityMatch(IntEnum):
    UNSUPPORTED = 0
    EMULATED = 1
    NATIVE = 2


@dataclass(frozen=True)
class CapabilityContract:
    """A requirement/advertisement contract; never reduce semantics to a boolean."""
    name: str
    support: CapabilityMatch = CapabilityMatch.NATIVE
    version: int = 1
    scope: frozenset[str] = frozenset()
    guarantees: Mapping[str, bool] = field(default_factory=dict)
    limits: Mapping[str, float] = field(default_factory=dict)
    excludes: frozenset[str] = frozenset()

    def satisfies(self, required: "CapabilityContract") -> tuple[bool, tuple[str, ...]]:
        failures: list[str] = []
        if self.name != required.name:
            failures.append("different capability")
        if self.support < required.support:
            failures.append(f"support is {self.support.name.lower()}, requires {required.support.name.lower()}")
        if self.version < required.version:
            failures.append("version too old")
        if not required.scope.issubset(self.scope):
            failures.append("scope incomplete")
        if self.excludes & required.scope:
            failures.append("required scope explicitly excluded")
        for key, expected in required.guarantees.items():
            if expected and not self.guarantees.get(key, False):
                failures.append(f"missing guarantee: {key}")
        for key, maximum in required.limits.items():
            actual = self.limits.get(key)
            if actual is None or actual > maximum:
                failures.append(f"limit not met: {key}")
        return not failures, tuple(failures)


@dataclass(frozen=True)
class RuntimeManifest:
    runtime: str
    runtime_version: str
    driver_version: str
    protocol_min: int
    protocol_max: int
    capabilities: Mapping[str, CapabilityContract]
    known_deviations: tuple[str, ...] = ()

    def supports_protocol(self, protocol: int) -> bool:
        return self.protocol_min <= protocol <= self.protocol_max


def negotiate(requirements: list[CapabilityContract], manifest: RuntimeManifest, protocol: int = 1) -> dict[str, tuple[bool, tuple[str, ...]]]:
    if not manifest.supports_protocol(protocol):
        return {r.name: (False, ("protocol version unsupported",)) for r in requirements}
    return {r.name: manifest.capabilities.get(r.name, CapabilityContract(r.name, CapabilityMatch.UNSUPPORTED)).satisfies(r) for r in requirements}
