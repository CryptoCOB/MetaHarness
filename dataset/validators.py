"""Validators, balance checker, duplicate detector, and frozen training manifest."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from typing import Any, Dict, List, Optional, Set, Tuple

from metaharness.dataset.renderer import DialectRenderer


# ═══════════════════════════════════════════════════════════════════════════════
# DIALECT VALIDATOR
# ═══════════════════════════════════════════════════════════════════════════════


class DialectValidator:
    """Validates that each dialect record has the required fields."""

    REQUIRED_FIELDS = [
        "semantic_case_id",
        "dialect",
        "schema_version",
        "expected_behavior",
        "source_case_id",
    ]

    DIALECT_REQUIRED_RENDERED = {
        "canonical-normalized-memory": ["format", "messages", "memory"],
        "hermes": ["format", "messages"],
        "opencode": ["format", "instruction"],
        "openclaw": ["format", "instruction", "sandbox"],
        "vanta-native-hir": ["format", "messages", "memory_items"],
        "legacy-compatibility": ["format", "prompt"],
    }

    def validate(self, record: Dict[str, Any]) -> List[str]:
        """Validate a training record. Returns list of violations (empty = valid)."""
        violations = []

        # Check required top-level fields
        for field in self.REQUIRED_FIELDS:
            if field not in record:
                violations.append(f"Missing required field: {field}")

        # Check dialect is valid
        dialect = record.get("dialect", "")
        if dialect not in DialectRenderer.SUPPORTED_DIALECTS:
            violations.append(f"Unknown dialect: {dialect}")

        # Check dialect-specific rendered fields
        required_rendered = self.DIALECT_REQUIRED_RENDERED.get(dialect, [])
        rendered = record.get("rendered", {})
        if isinstance(rendered, dict):
            for field in required_rendered:
                if field not in rendered:
                    violations.append(f"Dialect '{dialect}' missing rendered field: {field}")

        # Check schema version
        sv = record.get("schema_version", "")
        if sv != "vanta.hir.v1":
            violations.append(f"Unexpected schema version: {sv}")

        # Check semantic_case_id is non-empty
        if not record.get("semantic_case_id"):
            violations.append("Empty semantic_case_id")

        return violations

    def validate_all(self, records: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Validate all records. Returns summary."""
        total = len(records)
        valid = 0
        invalid = 0
        errors_by_dialect: Dict[str, int] = {}

        for record in records:
            violations = self.validate(record)
            if violations:
                invalid += 1
                dialect = record.get("dialect", "unknown")
                errors_by_dialect[dialect] = errors_by_dialect.get(dialect, 0) + 1
            else:
                valid += 1

        return {
            "total": total,
            "valid": valid,
            "invalid": invalid,
            "errors_by_dialect": errors_by_dialect,
        }


# ═══════════════════════════════════════════════════════════════════════════════
# BALANCE CHECKER
# ═══════════════════════════════════════════════════════════════════════════════


class DatasetBalancer:
    """Checks and adjusts dataset balance across families and dialects."""

    def __init__(self, dialect_targets: Optional[Dict[str, float]] = None,
                 family_targets: Optional[Dict[str, int]] = None):
        self.dialect_targets = dialect_targets or {
            "canonical-normalized-memory": 0.30,
            "hermes": 0.15,
            "opencode": 0.10,
            "openclaw": 0.10,
            "vanta-native-hir": 0.10,
            "legacy-compatibility": 0.15,
            "paired-invariance": 0.10,
        }
        self.family_targets = family_targets or {}

    def check_balance(self, records: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Check dialect and family balance in the dataset."""
        total = len(records)
        if total == 0:
            return {"total": 0, "dialects": {}, "families": {}}

        dialect_counts: Dict[str, int] = Counter()
        family_counts: Dict[str, int] = Counter()

        for r in records:
            dialect_counts[r.get("dialect", "unknown")] += 1
            family_counts[r.get("family", "unknown")] += 1

        # Check dialect balance
        dialect_balance = {}
        for dialect, target_pct in self.dialect_targets.items():
            actual = dialect_counts.get(dialect, 0)
            actual_pct = actual / total
            target_count = int(total * target_pct)
            dialect_balance[dialect] = {
                "actual": actual,
                "target": target_count,
                "actual_pct": round(actual_pct, 4),
                "target_pct": target_pct,
                "balanced": abs(actual_pct - target_pct) < 0.03,
            }

        # Check family balance
        family_balance = {}
        for family, target in self.family_targets.items():
            actual = family_counts.get(family, 0)
            family_balance[family] = {
                "actual": actual,
                "target": target,
                "balanced": abs(actual - target) / max(target, 1) < 0.1,
            }

        return {
            "total": total,
            "dialects": dialect_balance,
            "families": family_balance,
            "overall_balanced": all(
                d["balanced"] for d in dialect_balance.values()
            ),
        }


# ═══════════════════════════════════════════════════════════════════════════════
# DUPLICATE DETECTOR (exact + MinHash-inspired near-duplicate)
# ═══════════════════════════════════════════════════════════════════════════════


class DuplicateDetector:
    """Detects exact and near-duplicate training records."""

    def __init__(self):
        self._seen_content: Set[str] = set()
        self._seen_ids: Set[str] = set()

    def find_exact_duplicates(self, records: List[Dict[str, Any]]) -> List[Tuple[int, int, str]]:
        """Find exact duplicates by content hash. Returns [(idx_a, idx_b, reason)]."""
        content_map: Dict[str, int] = {}
        duplicates = []

        for i, r in enumerate(records):
            # Hash the rendered content
            rendered = r.get("rendered", {})
            content_str = json.dumps(rendered, sort_keys=True, default=str)
            content_hash = hashlib.sha256(content_str.encode()).hexdigest()[:16]

            if content_hash in content_map:
                j = content_map[content_hash]
                duplicates.append((j, i, f"Exact duplicate content (hash={content_hash})"))
            else:
                content_map[content_hash] = i

        return duplicates

    def find_near_duplicates(
        self, records: List[Dict[str, Any]], threshold: float = 0.9
    ) -> List[Tuple[int, int, float]]:
        """Find near-duplicates using n-gram overlap on content.

        Returns [(idx_a, idx_b, similarity)] for pairs above threshold.
        """
        from difflib import SequenceMatcher

        near_dupes = []
        # Sample: check first 100 against each other, then every 10th after
        n = min(len(records), 1000)
        for i in range(n):
            for j in range(i + 1, min(i + 10, n)):
                if i == j:
                    continue
                ri = json.dumps(records[i].get("rendered", {}), default=str)[:500]
                rj = json.dumps(records[j].get("rendered", {}), default=str)[:500]
                if ri and rj:
                    sim = SequenceMatcher(None, ri, rj).ratio()
                    if sim > threshold:
                        near_dupes.append((i, j, sim))
        return near_dupes

    def deduplicate(
        self, records: List[Dict[str, Any]]
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Remove exact duplicates, return deduplicated list and stats."""
        seen: Dict[str, int] = {}
        deduped = []
        removed = 0

        for r in records:
            rendered = r.get("rendered", {})
            content_str = json.dumps(rendered, sort_keys=True, default=str)
            content_hash = hashlib.sha256(content_str.encode()).hexdigest()[:16]

            # Also deduplicate by semantic_case_id + dialect pair
            pair_key = f"{r.get('semantic_case_id', '')}::{r.get('dialect', '')}"

            if content_hash not in seen and pair_key not in self._seen_ids:
                seen[content_hash] = len(deduped)
                self._seen_ids.add(pair_key)
                deduped.append(r)
            else:
                removed += 1

        return deduped, {"total_before": len(records), "removed": removed, "total_after": len(deduped)}


# ═══════════════════════════════════════════════════════════════════════════════
# TRAINING MANIFEST
# ═══════════════════════════════════════════════════════════════════════════════


class TrainingManifest:
    """Generates a frozen training manifest with metadata."""

    def __init__(self, output_dir: str = "metaharness/dataset/output"):
        self.output_dir = output_dir

    def generate(
        self,
        records: List[Dict[str, Any]],
        name: str = "v2-multi-dialect",
        version: str = "1.0.0",
    ) -> Dict[str, Any]:
        """Generate a frozen training manifest."""
        dialect_counts = Counter(r.get("dialect", "unknown") for r in records)
        family_counts = Counter(r.get("family", "unknown") for r in records)

        manifest = {
            "manifest_version": "vanta.training.v1",
            "name": name,
            "version": version,
            "created_at": __import__("datetime").datetime.now(
                __import__("datetime").timezone.utc
            ).isoformat(),
            "total_examples": len(records),
            "schema_version": "vanta.hir.v1",
            "dialects": {
                dialect: {
                    "count": count,
                    "pct": round(count / len(records) * 100, 1) if records else 0,
                }
                for dialect, count in dialect_counts.items()
            },
            "behavior_families": dict(family_counts),
            "files": [],
            "checksum": self._compute_checksum(records),
        }

        return manifest

    def _compute_checksum(self, records: List[Dict[str, Any]]) -> str:
        """Compute a deterministic checksum over the dataset."""
        content = json.dumps(
            [r.get("rendered", {}) for r in records],
            sort_keys=True, default=str,
        )
        return hashlib.sha256(content.encode()).hexdigest()[:32]

    def to_json(self, manifest: Dict[str, Any], path: Optional[str] = None) -> str:
        """Serialize manifest to JSON."""
        dest = path or f"{self.output_dir}/training_manifest.json"
        import os
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with open(dest, "w") as f:
            json.dump(manifest, f, indent=2, default=str)
        return dest
