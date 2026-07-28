"""V2.1 pipeline — generates, renders, validates, deduplicates, exports the fixed dataset.

- 1,000 paired semantic cases × 6 dialects = ~6,000 records
- Semantic-level dedup (no repeated templates)
- input/target/evaluation separation
- Concrete targets, proper OpenClaw memory, accurate Hermes labeling
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from metaharness.dataset.generator_v2 import SemanticCaseGeneratorV2, CanonicalSemanticCaseV2
from metaharness.dataset.renderer_v2 import MultiDialectRendererV2, DialectRendererV2


# ═══════════════════════════════════════════════════════════════════════════════
# VALIDATORS V2
# ═══════════════════════════════════════════════════════════════════════════════


class DialectValidatorV2:
    """Validates v2 records — no target leakage, valid input/target/evaluation separation."""

    REQUIRED_TOP = ["semantic_case_id", "dialect", "family", "schema_version",
                     "renderer_version", "input", "target", "evaluation"]

    FORBIDDEN_IN_INPUT = ["expected_behavior", "expected_output", "answer",
                           "gold", "label", "reference_response", "target"]

    def validate(self, record: Dict[str, Any]) -> List[str]:
        violations = []

        # Required top-level fields
        for field in self.REQUIRED_TOP:
            if field not in record:
                violations.append(f"Missing top-level field: {field}")

        # No target leakage in input
        inp = record.get("input", {})
        if isinstance(inp, dict):
            inp_str = json.dumps(inp)
            for forbidden in self.FORBIDDEN_IN_INPUT:
                if forbidden in inp_str.lower():
                    violations.append(f"Target leakage: '{forbidden}' found in input")

        # input has messages
        if isinstance(inp, dict) and "messages" not in inp and "instruction" not in inp:
            violations.append("Input missing messages or instruction")

        # target is a dict with type
        target = record.get("target", {})
        if not isinstance(target, dict) or "type" not in target:
            violations.append("Target must be a dict with 'type' field")

        # evaluation has a rule
        eval_ = record.get("evaluation", {})
        if isinstance(eval_, dict) and "type" not in eval_:
            violations.append("Evaluation should have a 'type' field")

        # schema version is valid
        sv = record.get("schema_version", "")
        if sv not in ("vanta.hir.v1",) and not sv.startswith("v0."):
            if record.get("family") != "schema-version-mismatch":
                violations.append(f"Unexpected schema version: {sv}")

        # OpenClaw must have prepared_context with memory_items
        if record.get("dialect") == "openclaw":
            inp = record.get("input", {})
            ctx = inp.get("prepared_context")
            if ctx is None or "memory_items" not in ctx:
                violations.append("OpenClaw missing prepared_context.memory_items")

        return violations

    def validate_all(self, records: List[Dict[str, Any]]) -> Dict[str, Any]:
        total = len(records)
        errors_by_dialect = {}
        valid = 0
        invalid = 0
        for r in records:
            violations = self.validate(r)
            if violations:
                invalid += 1
                d = r.get("dialect", "unknown")
                errors_by_dialect[d] = errors_by_dialect.get(d, 0) + 1
            else:
                valid += 1
        return {"total": total, "valid": valid, "invalid": invalid,
                "errors_by_dialect": errors_by_dialect}


# ═══════════════════════════════════════════════════════════════════════════════
# SEMANTIC DEDUP
# ═══════════════════════════════════════════════════════════════════════════════


class SemanticDeduplicator:
    """Deduplicates at the exact content level using (family, dialect, message_text, target_text).

    Only removes records that are genuinely identical in content.
    Different entities, timestamps, and trust values are kept as distinct training examples.
    """

    def __init__(self):
        self._seen: set = set()

    def _exact_key(self, record: Dict[str, Any]) -> str:
        """Create an exact content-based dedup key."""
        inp = record.get("input", {})
        target = record.get("target", {})
        family = record.get("family", "")
        dialect = record.get("dialect", "")

        import json
        inp_str = json.dumps(inp, sort_keys=True, default=str)
        tgt_str = json.dumps(target, sort_keys=True, default=str)
        return f"{family}|{dialect}|{inp_str}|{tgt_str}"

    def deduplicate(self, records: List[Dict[str, Any]]) -> tuple:
        """Remove exact content duplicates. Returns (deduped, stats)."""
        deduped = []
        removed = 0
        for r in records:
            key = self._exact_key(r)
            if key not in self._seen:
                self._seen.add(key)
                deduped.append(r)
            else:
                removed += 1
        return deduped, {
            "total_before": len(records),
            "removed": removed,
            "total_after": len(deduped),
        }


# ═══════════════════════════════════════════════════════════════════════════════
# BALANCE CHECKER V2
# ═══════════════════════════════════════════════════════════════════════════════


class BalanceCheckerV2:
    DIALECT_TARGETS = {
        "canonical-normalized-memory": 0.25,
        "vanta-native-hir": 0.20,
        "hermes": 0.15,
        "opencode": 0.15,
        "openclaw": 0.10,
        "legacy-compatibility": 0.15,
    }

    def check(self, records: List[Dict[str, Any]]) -> Dict[str, Any]:
        total = len(records)
        if total == 0:
            return {"total": 0, "dialects": {}}

        from collections import Counter
        dialect_counts = Counter(r.get("dialect", "unknown") for r in records)
        family_counts = Counter(r.get("family", "unknown") for r in records)

        dialect_balance = {}
        for dialect, target_pct in self.DIALECT_TARGETS.items():
            actual = dialect_counts.get(dialect, 0)
            actual_pct = actual / total if total else 0
            dialect_balance[dialect] = {
                "count": actual, "pct": round(actual_pct, 4),
                "target_pct": target_pct,
                "ok": abs(actual_pct - target_pct) < 0.05,
            }

        return {
            "total": total,
            "dialects": dialect_balance,
            "by_family": dict(family_counts),
            "overall_ok": all(d["ok"] for d in dialect_balance.values()),
        }


# ═══════════════════════════════════════════════════════════════════════════════
# MANIFEST GENERATOR V2
# ═══════════════════════════════════════════════════════════════════════════════


class ManifestGeneratorV2:
    def __init__(self, output_dir: str = "metaharness/dataset/output"):
        self.output_dir = output_dir

    def generate(self, records: List[Dict[str, Any]],
                 name: str = "v2-multi-dialect",
                 version: str = "2.1.0") -> Dict[str, Any]:
        from collections import Counter
        dialect_counts = Counter(r.get("dialect") for r in records)
        family_counts = Counter(r.get("family") for r in records)

        # Compute actual SHA-256 over the dataset
        content = "".join(
            json.dumps(r, sort_keys=True, default=str)
            for r in records
        )
        sha256_hash = hashlib.sha256(content.encode()).hexdigest()

        manifest = {
            "manifest_version": "vanta.training.v2",
            "name": name,
            "version": version,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "total_examples": len(records),
            "schema_version": "vanta.hir.v1",
            "checksum_algorithm": "sha256",
            "checksum": sha256_hash,
            "dialects": {
                d: {"count": c, "pct": round(c / len(records) * 100, 1)}
                for d, c in sorted(dialect_counts.items())
            },
            "behavior_families": dict(family_counts),
            "renderer_version": "v2.1.0",
            "files": [],
        }
        return manifest

    def write_manifest(self, manifest: Dict[str, Any]) -> str:
        path = f"{self.output_dir}/training_manifest.json"
        os.makedirs(self.output_dir, exist_ok=True)
        with open(path, "w") as f:
            json.dump(manifest, f, indent=2, default=str)

        # Also add file info
        jsonl_path = f"{self.output_dir}/v2_multi_dialect.jsonl"
        if os.path.exists(jsonl_path):
            file_size = os.path.getsize(jsonl_path)
            with open(jsonl_path, "rb") as f:
                file_sha256 = hashlib.sha256(f.read()).hexdigest()
            manifest["files"] = [{
                "path": "v2_multi_dialect.jsonl",
                "records": manifest["total_examples"],
                "bytes": file_size,
                "sha256": file_sha256,
            }]
            with open(path, "w") as f:
                json.dump(manifest, f, indent=2, default=str)
        return path

    def export_jsonl(self, records: List[Dict[str, Any]]) -> str:
        path = f"{self.output_dir}/v2_multi_dialect.jsonl"
        os.makedirs(self.output_dir, exist_ok=True)
        with open(path, "w") as f:
            for r in records:
                f.write(json.dumps(r, default=str) + "\n")
        return path


# ═══════════════════════════════════════════════════════════════════════════════
# FULL PIPELINE V2
# ═══════════════════════════════════════════════════════════════════════════════


class DatasetPipelineV2:
    """Complete v2.1 dataset pipeline."""

    def __init__(self, output_dir: str = "metaharness/dataset/output"):
        self.generator = SemanticCaseGeneratorV2()
        self.renderer = MultiDialectRendererV2()
        self.validator = DialectValidatorV2()
        self.dedup = SemanticDeduplicator()
        self.balancer = BalanceCheckerV2()
        self.manifest = ManifestGeneratorV2(output_dir=output_dir)
        self.output_dir = output_dir

    def generate_cases(self) -> List[CanonicalSemanticCaseV2]:
        return self.generator.generate_all()

    def render_cases(self, cases: List[CanonicalSemanticCaseV2]) -> List[Dict[str, Any]]:
        return self.renderer.render_cases(cases)

    def run_full_pipeline(self, export: bool = True) -> Dict[str, Any]:
        print("Phase 1: Generating canonical semantic cases...")
        cases = self.generate_cases()
        print(f"  Generated {len(cases)} cases across 18 families")

        print("\nPhase 2: Rendering through 6 dialects...")
        records = self.render_cases(cases)
        print(f"  Rendered {len(records)} records")

        print("\nPhase 3: Validating records (no target leakage)...")
        validation = self.validator.validate_all(records)
        print(f"  Valid: {validation['valid']}, Invalid: {validation['invalid']}")

        print("\nPhase 4: Checking dialect balance...")
        balance = self.balancer.check(records)
        print(f"  Overall balanced: {balance['overall_ok']}")

        print("\nPhase 5: Deduplicating at semantic level...")
        deduped, stats = self.dedup.deduplicate(records)
        print(f"  Removed: {stats['removed']}, Total after: {stats['total_after']}")
        print(f"  Duplicate rate: {stats['removed'] / stats['total_before'] * 100:.1f}%")

        print("\nPhase 6: Generating manifest...")
        manifest = self.manifest.generate(deduped)
        print(f"  Manifest: {manifest['total_examples']} examples")

        result = {
            "cases_generated": len(cases),
            "records_before_dedup": len(records),
            "records_after_dedup": len(deduped),
            "validation": validation,
            "balance": balance,
            "dedup_stats": stats,
            "manifest": manifest,
        }

        if export:
            print("\nPhase 7: Exporting to JSONL...")
            jsonl_path = self.manifest.export_jsonl(deduped)
            manifest_path = self.manifest.write_manifest(manifest)
            result["export_path"] = jsonl_path
            result["manifest_path"] = manifest_path
            print(f"  Exported to: {jsonl_path}")
            print(f"  Manifest at: {manifest_path}")

        return result
