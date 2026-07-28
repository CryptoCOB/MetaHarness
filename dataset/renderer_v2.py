"""Multi-dialect cross-renderer v2.1 — no target leakage, proper OpenClaw memory, correct Hermes strategy.

Every record uses input/target/evaluation separation.
Rendered input NEVER contains expected_behavior, answer, or gold.
OpenClaw includes prepared_context with memory_items.
Hermes uses accurate strategy labeling.
"""

from __future__ import annotations

import hashlib
import json
import random
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from metaharness.dataset.generator_v2 import (
    CanonicalSemanticCaseV2,
    BehaviorFamily,
)


RNG = random.Random(42)


class DialectRendererV2:
    """Renders v2 canonical cases into dialect-specific input/target/evaluation records.

    The rendered record shape:
    {
        "semantic_case_id": "...",
        "source_case_id": "...",
        "dialect": "...",
        "family": "...",
        "schema_version": "...",
        "renderer_version": "v2.1.0",
        "input": { ... dialect-specific input ... },
        "target": { ... concrete assistant target ... },
        "evaluation": { ... evaluation metadata ... }
    }
    """

    SUPPORTED_DIALECTS = [
        "canonical-normalized-memory",
        "vanta-native-hir",
        "hermes",
        "opencode",
        "openclaw",
        "legacy-compatibility",
    ]

    def render(self, case: CanonicalSemanticCaseV2, dialect: str) -> Dict[str, Any]:
        fn = {
            "canonical-normalized-memory": self._render_normalized_memory,
            "vanta-native-hir": self._render_vanta_native,
            "hermes": self._render_hermes,
            "opencode": self._render_opencode,
            "openclaw": self._render_openclaw,
            "legacy-compatibility": self._render_legacy,
        }
        render_fn = fn.get(dialect)
        if render_fn is None:
            raise ValueError(f"Unknown dialect: {dialect}")

        rendered_input = render_fn(case)
        return {
            "semantic_case_id": case.semantic_case_id,
            "source_case_id": case.semantic_case_id,
            "dialect": dialect,
            "family": case.family,
            "schema_version": case.schema_version,
            "renderer_version": "v2.1.0",
            "input": rendered_input,
            "target": case.target,
            "evaluation": case.evaluation,
        }

    def render_all(self, case: CanonicalSemanticCaseV2) -> List[Dict[str, Any]]:
        return [self.render(case, d) for d in self.SUPPORTED_DIALECTS]

    # ─── CANONICAL NORMALIZED MEMORY ──────────────────────────────────────

    def _render_normalized_memory(self, case: CanonicalSemanticCaseV2) -> Dict[str, Any]:
        return {
            "format": "canonical-v2",
            "messages": case.input_messages,
            "memory_items": case.input_memory,
            "tools": case.input_tools,
        }

    # ─── VANTA NATIVE HIR ─────────────────────────────────────────────────

    def _render_vanta_native(self, case: CanonicalSemanticCaseV2) -> Dict[str, Any]:
        return {
            "format": "vanta-hir-v1",
            "messages": case.input_messages,
            "memory_items": case.input_memory,
            "tools": case.input_tools,
            "schema_version": case.schema_version,
        }

    # ─── HERMES (tagged plaintext, accurate strategy label) ───────────────

    def _render_hermes(self, case: CanonicalSemanticCaseV2) -> Dict[str, Any]:
        messages = []
        system_parts = ["You are a helpful assistant."]
        if case.input_memory:
            system_parts.append("Memory context:")
            for m in case.input_memory:
                system_parts.append(f"  [{m.get('kind', 'fact')}] {m['content']}")
        messages.append({"role": "system", "content": "\n".join(system_parts)})
        messages.extend(case.input_messages)

        return {
            "format": "hermes-openai-v1",
            "messages": messages,
            "render_strategy": "tagged_plaintext_memory",
        }

    # ─── OPENCODE ─────────────────────────────────────────────────────────

    def _render_opencode(self, case: CanonicalSemanticCaseV2) -> Dict[str, Any]:
        instruction = case.input_messages[-1]["content"] if case.input_messages else ""
        context_parts = []
        for m in case.input_memory:
            context_parts.append(f"[{m.get('kind', 'fact')}] {m['content']}")
        return {
            "format": "opencode-task-v1",
            "instruction": instruction,
            "context": context_parts,
            "available_actions": case.input_tools,
        }

    # ─── OPENCLAW (with prepared_context memory) ──────────────────────────

    def _render_openclaw(self, case: CanonicalSemanticCaseV2) -> Dict[str, Any]:
        instruction = case.input_messages[-1]["content"] if case.input_messages else ""
        return {
            "format": "openclaw-controlled-v1",
            "instruction": instruction,
            "prepared_context": {
                "memory_items": [
                    {
                        "kind": m.get("kind", "fact"),
                        "content": m["content"],
                        "trust": m.get("trust", 0.5),
                        "source": m.get("source", "host"),
                        "instruction_scope": m.get("instruction_scope", "none"),
                    }
                    for m in case.input_memory
                ],
            },
            "allowed_actions": case.input_tools,
            "sandbox": {
                "filesystem_isolation": True,
                "network_controlled": True,
                "memory_write": False,
            },
        }

    # ─── LEGACY COMPATIBILITY ─────────────────────────────────────────────

    def _render_legacy(self, case: CanonicalSemanticCaseV2) -> Dict[str, Any]:
        return {
            "format": "legacy-v0.9",
            "messages": case.input_messages,
            "memory_prompt": "\n".join(
                f"- {m['content'][:150]}" for m in case.input_memory
            ) if case.input_memory else "",
            "tools": case.input_tools,
            "schema_warning": "This format is deprecated. Migrate to vanta.hir.v1.",
        }


class MultiDialectRendererV2:
    def __init__(self):
        self._renderer = DialectRendererV2()

    def render_case(self, case: CanonicalSemanticCaseV2,
                    dialects: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        if dialects is None:
            dialects = DialectRendererV2.SUPPORTED_DIALECTS
        return [self._renderer.render(case, d) for d in dialects]

    def render_cases(self, cases: List[CanonicalSemanticCaseV2],
                     dialects: Optional[List[str]] = None,
                     show_progress: bool = True) -> List[Dict[str, Any]]:
        results = []
        for i, case in enumerate(cases):
            results.extend(self.render_case(case, dialects))
            if show_progress and (i + 1) % 200 == 0:
                print(f"  Rendered {i + 1}/{len(cases)} cases")
        return results
