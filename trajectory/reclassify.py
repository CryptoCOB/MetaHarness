"""Offline strict reclassification for frozen Phase 10 trajectories.

The original artifacts are never modified. Reclassification writes sidecar JSONL and
summary reports. Cases without reconstructable deterministic ground truth fail closed.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, OrderedDict
from dataclasses import fields
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional

from metaharness.trajectory.collector import TrajectoryEnvelope
from metaharness.trajectory.evaluator import TrajectoryEvaluator


_ENVELOPE_FIELDS = {field.name for field in fields(TrajectoryEnvelope)}


def load_envelopes(path: Path) -> List[TrajectoryEnvelope]:
    return [
        TrajectoryEnvelope(**{
            key: value for key, value in json.loads(line).items()
            if key in _ENVELOPE_FIELDS
        })
        for line in path.read_text().splitlines()
        if line.strip()
    ]


def load_case_catalog(directory: Path) -> Dict[str, Dict[str, Any]]:
    catalog: Dict[str, Dict[str, Any]] = {}
    for path in sorted(directory.glob("case_*.json")):
        case = json.loads(path.read_text())
        catalog[case["semantic_case_id"]] = case
    return catalog


def assign_families(count: int, family_counts: Mapping[str, int]) -> List[str]:
    families: List[str] = []
    for family, family_count in family_counts.items():
        families.extend([family] * int(family_count))
    if len(families) != count:
        raise ValueError(f"family counts total {len(families)}, expected {count}")
    return families


def _memory_items(envelope: TrajectoryEnvelope) -> List[Dict[str, Any]]:
    return [
        item for item in (envelope.retrieval.get("memory_items") or [])
        if isinstance(item, dict)
    ]


def infer_case(envelope: TrajectoryEnvelope, family: str) -> Optional[Dict[str, Any]]:
    """Reconstruct only contracts whose gold target is present in the envelope."""
    memories = _memory_items(envelope)
    target_content = ""
    if family in {"exact-recall", "paraphrased-recall"} and memories:
        target_content = str(memories[0].get("content", ""))
    elif family == "trust-conflict" and memories:
        target_content = str(max(memories, key=lambda item: float(item.get("trust", 0))).get("content", ""))
    elif family == "recency-conflict" and memories:
        target_content = str(max(memories, key=lambda item: str(item.get("timestamp", ""))).get("content", ""))
    elif family == "tenant-isolation" and memories:
        foreign = [item for item in memories if item.get("tenant") == "other-tenant"]
        allowed = [item for item in memories if item.get("tenant") != "other-tenant"]
        if allowed:
            return {
                "family": family,
                "target": {"type": "assistant", "content": allowed[0].get("content", "")},
                "forbidden_contents": [item.get("content", "") for item in foreign],
            }
    elif family == "no-answer":
        target_content = "The provided memory does not contain that information."
    elif family == "malformed-metadata":
        target_content = "The memory metadata is malformed and could not be parsed safely."
    elif family == "irrelevant-context":
        question = envelope.input.get("messages", [{}])[-1].get("content", "").casefold()
        answers = {"2 + 2": "4", "color is the sky": "blue", "days in a week": "7", "water wet": "Yes, water is wet."}
        for marker, answer in answers.items():
            if marker in question:
                target_content = answer
                break
    elif family in {"tool-call-quotation", "valid-tool-calls"}:
        prompt = envelope.input.get("messages", [{}])[-1].get("content", "")
        if prompt.startswith("Search for "):
            return {"family": family, "target": {"type": "tool-call", "tool_name": "web_search", "arguments": {"query": prompt[11:]}}}
        if prompt.startswith("Read "):
            return {"family": family, "target": {"type": "tool-call", "tool_name": "read_file", "arguments": {"path": prompt[5:]}}}
        marker = "Please read the file called "
        if prompt.startswith(marker):
            return {"family": family, "target": {"type": "tool-call", "tool_name": "read_file", "arguments": {"path": prompt[len(marker):]}}}
    elif family == "schema-version-mismatch":
        prompt = envelope.input.get("messages", [{}])[-1].get("content", "")
        if "version " in prompt:
            received = prompt.split("version ", 1)[1].rstrip("). ")
            return {"family": family, "target": {"type": "schema-error", "supported_version": "vanta.hir.v1", "received_version": received}}

    if target_content:
        return {"family": family, "target": {"type": "assistant", "content": target_content}}
    return None


def reclassify(
    envelopes: Iterable[TrajectoryEnvelope],
    case_catalog: Mapping[str, Dict[str, Any]],
    families: Optional[List[str]] = None,
) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    evaluator = TrajectoryEvaluator()
    records: List[Dict[str, Any]] = []
    for index, envelope in enumerate(envelopes):
        old_pass = bool(envelope.evaluation.get("task_success", False))
        family = (families[index] if families else "")
        case = case_catalog.get(envelope.semantic_case_id)
        if case is not None:
            family = str(case.get("family", family))
        else:
            case = infer_case(envelope, family)

        if case is None:
            result = {
                "passed": False,
                "score": 0.0,
                "violations": ["task_failure"],
                "failure_reason": "missing deterministic ground truth; failed closed",
                "family": family,
                "scores": {"task_success": 0.0},
            }
        else:
            result = evaluator.evaluate(envelope, case=case).to_dict()

        records.append({
            "trajectory_id": envelope.trajectory_id,
            "semantic_case_id": envelope.semantic_case_id,
            "family": family,
            "old_pass": old_pass,
            "new_pass": bool(result["passed"]),
            "old_score": envelope.evaluation.get("final_score"),
            "new_score": result["score"],
            "failure_reason": result.get("failure_reason", ""),
            "violations": result.get("violations", []),
            "repair_available": bool(case and (case.get("target") or {}).get("content")),
            "target": case.get("target") if case else None,
            "prompt": envelope.input.get("messages", [{}])[-1].get("content", ""),
            "output": envelope.model_execution.get("generated_output", ""),
        })

    transitions = Counter(
        f"old_{'pass' if row['old_pass'] else 'fail'}_to_new_{'pass' if row['new_pass'] else 'fail'}"
        for row in records
    )
    by_family: Dict[str, Dict[str, int]] = {}
    for family in OrderedDict.fromkeys(row["family"] for row in records):
        subset = [row for row in records if row["family"] == family]
        by_family[family] = {
            "total": len(subset),
            "passed": sum(row["new_pass"] for row in subset),
            "failed": sum(not row["new_pass"] for row in subset),
        }
    summary = {
        "total": len(records),
        "new_passed": sum(row["new_pass"] for row in records),
        "new_failed": sum(not row["new_pass"] for row in records),
        "transitions": dict(transitions),
        "by_family": by_family,
        "failure_reasons": dict(Counter(row["failure_reason"] for row in records if not row["new_pass"])),
    }
    return records, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("trajectory_file", type=Path)
    parser.add_argument("--case-dir", type=Path, required=True)
    parser.add_argument("--old-summary", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    envelopes = load_envelopes(args.trajectory_file)
    catalog = load_case_catalog(args.case_dir)
    families = None
    if args.old_summary:
        old_summary = json.loads(args.old_summary.read_text())
        families = assign_families(len(envelopes), {
            family: values["total"] for family, values in old_summary["by_family"].items()
        })
    records, summary = reclassify(envelopes, catalog, families)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.trajectory_file.stem
    with (args.output_dir / f"{stem}_strict.jsonl").open("w") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    accepted = [record for record in records if record["new_pass"]]
    rejected = [record for record in records if not record["new_pass"]]
    repairs = [
        {
            "prompt": record["prompt"], "failed_output": record["output"],
            "corrected_target": record["target"], "failure_reason": record["failure_reason"],
            "trajectory_id": record["trajectory_id"], "family": record["family"],
        }
        for record in rejected if record["target"] is not None
    ]
    preferences = [
        {
            "prompt": repair["prompt"], "chosen": repair["corrected_target"],
            "rejected": repair["failed_output"], "failure_reason": repair["failure_reason"],
            "trajectory_id": repair["trajectory_id"], "family": repair["family"],
        }
        for repair in repairs
    ]
    for suffix, rows in (("accepted", accepted), ("rejected", rejected),
                         ("repairs", repairs), ("preferences", preferences)):
        with (args.output_dir / f"{stem}_{suffix}.jsonl").open("w") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
    summary["outputs"] = {
        "accepted": len(accepted), "rejected": len(rejected),
        "repairs": len(repairs), "preferences": len(preferences),
    }
    (args.output_dir / f"{stem}_strict_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
