"""Schema registry — HIR schema versioning, migration, and loss reporting.

Every schema requires:
  schema name, semantic version, required fields, optional fields,
  default values, migration functions, compatibility tests, deprecation date

Any lossy down-conversion must produce an explicit LossReport.
No silent field dropping for policy, tenant, approvals, tool IDs, or memory provenance.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field


class SchemaVersion(BaseModel):
    """Semantic version identifier for a schema."""
    major: int
    minor: int
    patch: int = 0

    def __str__(self) -> str:
        return f"v{self.major}.{self.minor}.{self.patch}"

    @classmethod
    def parse(cls, s: str) -> "SchemaVersion":
        parts = s.lstrip("v").split(".")
        return cls(
            major=int(parts[0]),
            minor=int(parts[1]) if len(parts) > 1 else 0,
            patch=int(parts[2]) if len(parts) > 2 else 0,
        )


class LossSeverity(str, Enum):
    """Severity of data loss during schema migration."""
    SAFE = "safe"            # Cosmetic or metadata, no semantic impact
    WARNING = "warning"      # Some information lost, but operation continues
    UNSAFE = "unsafe"        # Policy, tenant, or security data lost
    CRITICAL = "critical"    # Schema incompatibility, migration rejected


CRITICAL_FIELDS = {"policy", "tenant", "approvals", "tool_ids", "memory_provenance"}


class LossReport(BaseModel):
    """Report of fields lost during a schema down-conversion."""
    schema_from: str
    schema_to: str
    lost_fields: List[str] = Field(default_factory=list)
    severity: LossSeverity = LossSeverity.SAFE
    action: str = "accept"  # "accept" | "reject"
    details: Dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def empty(cls, from_v: str, to_v: str) -> "LossReport":
        return cls(schema_from=from_v, schema_to=to_v)

    def is_safe(self) -> bool:
        return self.severity in (LossSeverity.SAFE, LossSeverity.WARNING)

    def add_loss(self, field: str, severity: LossSeverity = LossSeverity.WARNING) -> None:
        self.lost_fields.append(field)
        if self._ordinal(severity) > self._ordinal(self.severity):
            self.severity = severity
        if field.lower() in CRITICAL_FIELDS or any(c in field.lower() for c in CRITICAL_FIELDS):
            self.severity = LossSeverity.CRITICAL
            self.action = "reject"

    @staticmethod
    def _ordinal(s: LossSeverity) -> int:
        order = [LossSeverity.SAFE, LossSeverity.WARNING, LossSeverity.UNSAFE, LossSeverity.CRITICAL]
        return order.index(s)


# ─── Schema descriptor ────────────────────────────────────────────────────────


class SchemaDescriptor(BaseModel):
    """Describes a schema version with metadata."""
    name: str
    version: SchemaVersion
    required_fields: List[str] = Field(default_factory=list)
    optional_fields: List[str] = Field(default_factory=list)
    default_values: Dict[str, Any] = Field(default_factory=dict)
    deprecation_date: Optional[str] = None
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


MigrationFn = Callable[[Dict[str, Any]], Dict[str, Any]]


class SchemaRegistry:
    """Registry of HIR schema versions with migration functions.

    Handles:
    - Registration of schema versions
    - Forward and backward migration between versions
    - Loss reporting for down-conversions
    - Compatibility checking
    """

    def __init__(self):
        self._schemas: Dict[str, SchemaDescriptor] = {}
        self._migrations_forward: Dict[Tuple[str, str], MigrationFn] = {}
        self._migrations_backward: Dict[Tuple[str, str], MigrationFn] = {}

    def register(
        self,
        descriptor: SchemaDescriptor,
        migrate_to: Optional[MigrationFn] = None,
        migrate_from: Optional[MigrationFn] = None,
    ) -> None:
        """Register a schema version with optional migration functions."""
        key = str(descriptor.version)
        self._schemas[key] = descriptor

        # Record migration from previous version
        previous = self._find_previous(key)
        if previous and migrate_to:
            self._migrations_forward[(previous, key)] = migrate_to
        if previous and migrate_from:
            self._migrations_backward[(key, previous)] = migrate_from

    def _find_previous(self, current_key: str) -> Optional[str]:
        """Find the most recent schema version before current_key."""
        current = SchemaVersion.parse(current_key)
        best: Optional[Tuple[str, int]] = None
        for key in self._schemas:
            if key == current_key:
                continue
            v = SchemaVersion.parse(key)
            # Same major, lower minor
            if v.major == current.major and v.minor < current.minor:
                score = v.minor * 1000 + v.patch
                if best is None or score > best[1]:
                    best = (key, score)
        return best[0] if best else None

    def migrate(
        self,
        data: Dict[str, Any],
        from_version: str,
        to_version: str,
    ) -> Tuple[Dict[str, Any], LossReport]:
        """Migrate data from one schema version to another.

        Returns (migrated_data, loss_report).
        If loss_report.action == "reject", the migration is considered unsafe.
        """
        if from_version == to_version:
            return data, LossReport.empty(from_version, to_version)

        loss = LossReport(schema_from=from_version, schema_to=to_version)
        current = data

        # Walk forward or backward through versions
        from_v = SchemaVersion.parse(from_version)
        to_v = SchemaVersion.parse(to_version)
        direction = "forward" if (to_v.major, to_v.minor) >= (from_v.major, from_v.minor) else "backward"

        if direction == "forward":
            key = (from_version, to_version)
            fn = self._migrations_forward.get(key)
            if fn:
                current = fn(current)
        else:
            key = (from_version, to_version)
            fn = self._migrations_backward.get(key)
            if fn:
                current = fn(current)
            else:
                # Detect dropped fields for loss report
                from_desc = self._schemas.get(from_version)
                to_desc = self._schemas.get(to_version)
                if from_desc and to_desc:
                    from_fields = set(from_desc.required_fields + from_desc.optional_fields)
                    to_fields = set(to_desc.required_fields + to_desc.optional_fields)
                    dropped = from_fields - to_fields
                    for field in dropped:
                        if field in current and current[field] is not None:
                            sev = LossSeverity.CRITICAL if field.lower() in CRITICAL_FIELDS else LossSeverity.WARNING
                            loss.add_loss(field, sev)
                            current.pop(field, None)

        return current, loss

    def get_descriptor(self, version: str) -> Optional[SchemaDescriptor]:
        """Get schema descriptor by version string."""
        return self._schemas.get(version)

    def list_versions(self) -> List[str]:
        """List all registered schema versions."""
        return sorted(self._schemas.keys())

    def check_compatibility(
        self,
        from_version: str,
        to_version: str,
        data: Dict[str, Any],
    ) -> LossReport:
        """Check if migration is lossless between versions."""
        _, loss = self.migrate(data, from_version, to_version)
        return loss
