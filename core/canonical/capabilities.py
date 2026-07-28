"""Capability graph — runtime capabilities with constraints, confidence, and provenance.

A static boolean capability object is not enough.
Capabilities need constraints, confidence, provenance, and observed performance.
The MetaHarness updates these values from actual executions.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from metaharness.core.canonical.session import RuntimeId


class CapabilityRecord(BaseModel):
    """A single capability with confidence and observed performance."""
    capability: str
    supported: bool
    confidence: float = 1.0
    source: str = "declared"  # "declared" | "probed" | "observed"
    constraints: Dict[str, Any] = Field(default_factory=dict)

    success_rate: Optional[float] = None
    average_latency_ms: Optional[float] = None
    last_verified_at: Optional[str] = None
    sample_count: int = 0


class RuntimeCapabilities(BaseModel):
    """Complete capability set for a runtime."""
    runtime: RuntimeId
    schema_version: str = "vanta.hir.v1"
    records: List[CapabilityRecord] = Field(default_factory=list)

    def get(self, capability: str) -> Optional[CapabilityRecord]:
        for r in self.records:
            if r.capability == capability:
                return r
        return None

    def update_from_observation(
        self,
        capability: str,
        success: bool,
        latency_ms: Optional[float] = None,
        constraints: Optional[Dict[str, Any]] = None,
    ) -> CapabilityRecord:
        """Update a capability record from an observed execution."""
        record = self.get(capability)
        if record is None:
            record = CapabilityRecord(
                capability=capability,
                supported=success,
                source="observed",
            )
            self.records.append(record)

        record.source = "observed"
        record.sample_count += 1
        record.last_verified_at = datetime.now(timezone.utc).isoformat()

        if success:
            record.supported = True
            if record.success_rate is None:
                record.success_rate = 1.0
            else:
                record.success_rate = (
                    (record.success_rate * (record.sample_count - 1) + 1.0)
                    / record.sample_count
                )
        else:
            if record.success_rate is None:
                record.success_rate = 0.0
            else:
                record.success_rate = (
                    (record.success_rate * (record.sample_count - 1) + 0.0)
                    / record.sample_count
                )

        if latency_ms is not None:
            if record.average_latency_ms is None:
                record.average_latency_ms = latency_ms
            else:
                record.average_latency_ms = (
                    (record.average_latency_ms * (record.sample_count - 1) + latency_ms)
                    / record.sample_count
                )

        if constraints:
            record.constraints.update(constraints)

        return record

    def set(
        self,
        capability: str,
        supported: bool,
        confidence: float = 1.0,
        source: str = "declared",
    ) -> CapabilityRecord:
        record = self.get(capability)
        if record is None:
            record = CapabilityRecord(
                capability=capability,
                supported=supported,
                confidence=confidence,
                source=source,
            )
            self.records.append(record)
        else:
            record.supported = supported
            record.confidence = confidence
            record.source = source
        return record


# ─── Standard capability names ────────────────────────────────────────────────

CAPABILITY_SESSIONS = "sessions"
CAPABILITY_RESUME = "resume"
CAPABILITY_STREAMING = "streaming"
CAPABILITY_TOOL_CALLS = "tool-calls"
CAPABILITY_APPROVALS = "approvals"
CAPABILITY_SANDBOX = "sandbox"
CAPABILITY_SUBAGENTS = "subagents"
CAPABILITY_ATTACHMENTS = "attachments"
CAPABILITY_STRUCTURED_OUTPUT = "structured-output"
CAPABILITY_MEMORY_HOOKS = "memory-hooks"
CAPABILITY_PLANNING = "planning"
CAPABILITY_CODE_EXECUTION = "code-execution"
CAPABILITY_MULTI_TURN = "multi-turn"
CAPABILITY_CONCURRENT_TOOLS = "concurrent-tools"


class CapabilityGraph(BaseModel):
    """The full capability graph — a collection of runtime capability sets."""

    runtimes: Dict[str, RuntimeCapabilities] = Field(default_factory=dict)
    last_updated: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def register(self, capabilities: RuntimeCapabilities) -> None:
        self.runtimes[capabilities.runtime.value] = capabilities
        self.last_updated = datetime.now(timezone.utc).isoformat()

    def get_capabilities(self, runtime: RuntimeId) -> Optional[RuntimeCapabilities]:
        return self.runtimes.get(runtime.value)

    def query(self, runtime: RuntimeId, capability: str) -> Optional[CapabilityRecord]:
        rc = self.get_capabilities(runtime)
        if rc is None:
            return None
        return rc.get(capability)

    def supports(self, runtime: RuntimeId, capability: str) -> bool:
        """Quick check if a runtime supports a capability with sufficient confidence."""
        record = self.query(runtime, capability)
        if record is None:
            return False
        return record.supported and record.confidence >= 0.5

    def best_runtime(self, capability: str) -> Optional[RuntimeId]:
        """Find the runtime with the best success rate for a capability."""
        best = None
        best_rate = -1.0
        for rid, rc in self.runtimes.items():
            record = rc.get(capability)
            if record and record.supported and record.supported:
                rate = record.success_rate if record.success_rate is not None else 0.5
                if rate > best_rate:
                    best_rate = rate
                    best = rid
        if best:
            return RuntimeId(best)
        return None

    def update_observation(
        self,
        runtime: RuntimeId,
        capability: str,
        success: bool,
        latency_ms: Optional[float] = None,
    ) -> None:
        """Record an observation and update capability performance metrics."""
        rc = self.get_capabilities(runtime)
        if rc is None:
            rc = RuntimeCapabilities(runtime=runtime)
            self.runtimes[runtime.value] = rc
        rc.update_from_observation(capability, success, latency_ms)
        self.last_updated = datetime.now(timezone.utc).isoformat()
