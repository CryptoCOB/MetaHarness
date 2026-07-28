"""Dataset pipeline — orchestrates full V2 multi-dialect dataset generation.

Pipeline:
1. Generate 5,000 canonical semantic cases (18 behavior families)
2. Render each case through all dialects (6+ formats)
3. Validate all records
4. Check and report balance
5. Deduplicate
6. Generate frozen training manifest
7. Export to JSONL
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from metaharness.dataset.generator import (
    SemanticCaseGenerator,
    CanonicalSemanticCase,
    BehaviorFamily,
    FAMILY_TARGETS,
    DIALECT_TARGETS,
)
from metaharness.dataset.renderer import MultiDialectRenderer, DialectRenderer
from metaharness.dataset.validators import (
    DialectValidator,
    DatasetBalancer,
    DuplicateDetector,
    TrainingManifest,
)


class DatasetPipeline:
    """Full V2 multi-dialect dataset generation pipeline."""

    def __init__(self, output_dir: str = "metaharness/dataset/output"):
        self.generator = SemanticCaseGenerator()
        self.renderer = MultiDialectRenderer()
        self.validator = DialectValidator()
        self.balancer = DatasetBalancer(
            dialect_targets=DIALECT_TARGETS,
            family_targets=FAMILY_TARGETS,
        )
        self.dedup = DuplicateDetector()
        self.manifest = TrainingManifest(output_dir=output_dir)
        self.output_dir = output_dir

    def generate_cases(self) -> List[CanonicalSemanticCase]:
        """Phase 1: Generate all canonical semantic cases."""
        cases = self.generator.generate_all()
        return cases

    def render_cases(
        self,
        cases: List[CanonicalSemanticCase],
        dialects: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Phase 2: Render cases through all dialects."""
        if dialects is None:
            dialects = DialectRenderer.SUPPORTED_DIALECTS
        return self.renderer.render_cases(cases, dialects)

    def validate(self, records: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Phase 3: Validate all records."""
        return self.validator.validate_all(records)

    def check_balance(self, records: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Phase 4: Check balance."""
        return self.balancer.check_balance(records)

    def deduplicate(self, records: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Phase 5: Deduplicate."""
        deduped, stats = self.dedup.deduplicate(records)
        return {"deduped": deduped, "stats": stats}

    def generate_manifest(self, records: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Phase 6: Generate frozen manifest."""
        return self.manifest.generate(records)

    def export_jsonl(
        self, records: List[Dict[str, Any]], path: Optional[str] = None
    ) -> str:
        """Phase 7: Export to JSONL file."""
        dest = path or f"{self.output_dir}/v2_multi_dialect.jsonl"
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with open(dest, "w") as f:
            for record in records:
                f.write(json.dumps(record, default=str) + "\n")
        return dest

    def run_full_pipeline(
        self,
        export: bool = True,
    ) -> Dict[str, Any]:
        """Run the complete pipeline and return results."""
        print("Phase 1: Generating canonical semantic cases...")
        cases = self.generate_cases()
        print(f"  Generated {len(cases)} cases across {len(BehaviorFamily)} families")

        print("\nPhase 2: Rendering through dialects...")
        records = self.render_cases(cases)
        print(f"  Rendered {len(records)} records")

        print("\nPhase 3: Validating records...")
        validation = self.validate(records)
        print(f"  Valid: {validation['valid']}, Invalid: {validation['invalid']}")

        print("\nPhase 4: Checking balance...")
        balance = self.check_balance(records)
        print(f"  Overall balanced: {balance['overall_balanced']}")

        print("\nPhase 5: Deduplicating...")
        dedup_result = self.deduplicate(records)
        deduped = dedup_result["deduped"]
        stats = dedup_result["stats"]
        print(f"  Removed: {stats['removed']}, Total after: {stats['total_after']}")

        print("\nPhase 6: Generating manifest...")
        manifest = self.generate_manifest(deduped)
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
            print("\nPhase 7: Exporting...")
            jsonl_path = self.export_jsonl(deduped)
            manifest_path = self.manifest.to_json(manifest)
            result["export_path"] = jsonl_path
            result["manifest_path"] = manifest_path
            print(f"  Exported to: {jsonl_path}")
            print(f"  Manifest at: {manifest_path}")

        return result
