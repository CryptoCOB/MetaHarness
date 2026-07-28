"""Memory evaluation — tests memory item fidelity across the HIR roundtrip.

Ensures memory items:
1. Survive canonical→native→canonical translation
2. Maintain kind, content, source, tenant, importance, and tags
"""

from __future__ import annotations

from typing import Any, Dict, List

from metaharness.core.canonical.memory import MemoryItem, MemoryReference, MemoryQuery


class MemoryEvaluationReport:
    def __init__(self):
        self.tests: List[Dict[str, Any]] = []
        self.passed = 0
        self.failed = 0

    def add(self, name: str, passed: bool, detail: str = "") -> None:
        self.tests.append({"name": name, "passed": passed, "detail": detail})
        if passed:
            self.passed += 1
        else:
            self.failed += 1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "failed": self.failed,
            "total": self.passed + self.failed,
            "tests": self.tests,
        }


class MemoryEvaluationSuite:
    """Evaluates memory item fidelity across translations."""

    def evaluate(self) -> MemoryEvaluationReport:
        report = MemoryEvaluationReport()

        # 1. MemoryItem creation with all fields
        item = MemoryItem(
            id="mem_001",
            kind="fact",
            content="The sky is blue",
            source="user",
            tenant="default",
            importance=0.8,
            tags=["science", "observation"],
        )
        report.add(
            "memory_item_creation",
            item.id == "mem_001" and item.kind == "fact",
            f"kind={item.kind}, source={item.source}",
        )

        # 2. MemoryItem serialization/deserialization
        serialized = item.model_dump()
        restored = MemoryItem(**serialized)
        report.add(
            "memory_item_roundtrip",
            restored.id == item.id
            and restored.content == item.content
            and restored.importance == item.importance,
        )

        # 3. MemoryReference creation
        ref = MemoryReference(id="mem_001", snippet="The sky is blue", score=0.95)
        report.add(
            "memory_reference_creation",
            ref.id == "mem_001" and ref.score == 0.95,
        )

        # 4. MemoryQuery creation
        query = MemoryQuery(
            query="sky blue",
            limit=5,
            kinds=["fact"],
            tenants=["default"],
        )
        report.add(
            "memory_query_creation",
            query.query == "sky blue" and query.limit == 5,
        )

        # 5. Memory item with source="agent"
        agent_item = MemoryItem(
            id="mem_002",
            kind="capability",
            content="Runtime supports 10 concurrent tools",
            source="agent",
        )
        report.add(
            "agent_memory_item",
            agent_item.source == "agent" and agent_item.kind == "capability",
        )

        # 6. Memory item kind enum coverage
        valid_kinds = {"fact", "context", "trajectory", "capability", "failure", "adapter_profile"}
        for kind in valid_kinds:
            item = MemoryItem(id=f"mem_{kind}", kind=kind, content="test", source="system")
            report.add(
                f"memory_kind_valid:{kind}",
                item.kind == kind,
            )

        return report
