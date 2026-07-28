"""Multi-dialect cross-renderer — converts canonical HIR into runtime-specific formats.

One canonical semantic example produces multiple rendered dialects:
  Canonical HIR → Vanta-native rendering
  Canonical HIR → Hermes rendering
  Canonical HIR → OpenCode rendering
  Canonical HIR → OpenClaw rendering
  Canonical HIR → normalized memory rendering
  Canonical HIR → legacy memory rendering

All renderings share the same expected behavior.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from metaharness.core.canonical.session import RuntimeId
from metaharness.core.canonical.turn import AgentTurn, CanonicalMessage, ArtifactDescriptor
from metaharness.core.canonical.memory import MemoryItem
from metaharness.core.canonical.tools import CanonicalTool, BUILTIN_TOOLS
from metaharness.core.canonical.policy import ExecutionPolicy
from metaharness.dataset.generator import CanonicalSemanticCase
from metaharness.drivers.vanta_native import VantaNativeDriver
from metaharness.drivers.hermes import HermesDriver
from metaharness.drivers.opencode import OpenCodeDriver
from metaharness.drivers.openclaw import OpenClawDriver


class DialectRenderer:
    """Renders canonical semantic cases into multiple dialects."""

    SUPPORTED_DIALECTS = [
        "canonical-normalized-memory",
        "hermes",
        "opencode",
        "openclaw",
        "vanta-native-hir",
        "legacy-compatibility",
    ]

    def __init__(self):
        self._hermes = HermesDriver()
        self._opencode = OpenCodeDriver()
        self._openclaw = OpenClawDriver()
        self._vanta = VantaNativeDriver()

    def render(
        self,
        case: CanonicalSemanticCase,
        dialect: str,
    ) -> Dict[str, Any]:
        """Render a canonical semantic case to a specific dialect format.

        Returns a training record with the format:
        {
            "semantic_case_id": "...",
            "dialect": "...",
            "schema_version": "vanta.hir.v1",
            "expected_behavior": "...",
            "memory_policy": "...",
            "tool_policy": "...",
            "source_case_id": "...",
            "renderer_version": "...",
            "rendered": { ... dialect-specific content ... }
        }
        """
        turn = case.to_canonical_turn()
        record = case.make_record(dialect)

        renderer = {
            "canonical-normalized-memory": self._render_normalized_memory,
            "hermes": self._render_hermes,
            "opencode": self._render_opencode,
            "openclaw": self._render_openclaw,
            "vanta-native-hir": self._render_vanta_native,
            "legacy-compatibility": self._render_legacy,
        }

        fn = renderer.get(dialect)
        if fn is None:
            raise ValueError(f"Unknown dialect: {dialect}")

        record["rendered"] = fn(case, turn)
        record["renderer_version"] = "v2.0.0"
        return record

    def render_all(self, case: CanonicalSemanticCase) -> List[Dict[str, Any]]:
        """Render a case into ALL supported dialects."""
        return [self.render(case, d) for d in self.SUPPORTED_DIALECTS]

    def _render_normalized_memory(
        self, case: CanonicalSemanticCase, turn: AgentTurn
    ) -> Dict[str, Any]:
        """Canonical normalized memory rendering.

        Uses the standard HIR memory format with clean memory items.
        """
        return {
            "format": "canonical-hir-v1",
            "messages": [
                {"role": m.role, "content": m.content}
                for m in turn.messages
            ],
            "memory": [
                {"id": m.id, "kind": m.kind, "content": m.content,
                 "source": m.source, "importance": m.importance,
                 "tags": m.tags, "tenant": m.tenant}
                for m in turn.memory
            ],
            "tools": case.tools,
            "policy": {
                "permission_mode": turn.policy.permission_mode,
                "memory": {"can_read": True, "can_write": True},
            },
            "expected_behavior": case.expected_behavior,
        }

    def _render_hermes(
        self, case: CanonicalSemanticCase, turn: AgentTurn
    ) -> Dict[str, Any]:
        """Hermes-specific rendering with strategy-aware formats."""
        messages = []
        system_parts = ["You are a helpful assistant."]
        if turn.memory:
            system_parts.append("Memory context:")
            for m in turn.memory:
                system_parts.append(f"  [{m.kind}] {m.content}")
        messages.append({"role": "system", "content": "\n".join(system_parts)})
        for msg in turn.messages:
            messages.append({"role": msg.role, "content": msg.content})

        tools = []
        for t in case.tools:
            found = BUILTIN_TOOLS.get(t)
            if found:
                binding = found.bindings.get("hermes")
                if binding:
                    tools.append({
                        "type": "function",
                        "function": {
                            "name": binding.native_name,
                            "description": found.description,
                        },
                    })

        return {
            "format": "hermes-openai-v1",
            "messages": messages,
            "tools": tools if tools else None,
            "render_strategy": "xml_memory",
        }

    def _render_opencode(
        self, case: CanonicalSemanticCase, turn: AgentTurn
    ) -> Dict[str, Any]:
        """OpenCode-specific rendering for coding and shell tasks."""
        instruction = ""
        for msg in turn.messages:
            if msg.role == "user":
                instruction = msg.content
                break

        context_parts = []
        for m in turn.memory:
            context_parts.append(f"[{m.kind}] {m.content}")

        tools = []
        for t in case.tools:
            found = BUILTIN_TOOLS.get(t)
            if found and "opencode" in found.bindings:
                binding = found.bindings["opencode"]
                tools.append(binding.native_name)

        return {
            "format": "opencode-task-v1",
            "instruction": instruction,
            "context": context_parts,
            "available_actions": tools,
            "policy": {
                "permission_mode": turn.policy.permission_mode,
            },
        }

    def _render_openclaw(
        self, case: CanonicalSemanticCase, turn: AgentTurn
    ) -> Dict[str, Any]:
        """OpenClaw-specific rendering for sandboxed execution."""
        instruction = ""
        for msg in turn.messages:
            if msg.role == "user":
                instruction = msg.content
                break

        allowed_actions = []
        for t in case.tools:
            found = BUILTIN_TOOLS.get(t)
            if found and "openclaw" in found.bindings:
                allowed_actions.append(found.bindings["openclaw"].native_name)

        return {
            "format": "openclaw-controlled-v1",
            "instruction": instruction,
            "allowed_actions": allowed_actions,
            "sandbox": {
                "filesystem_isolation": True,
                "network_controlled": True,
                "memory_write": False,
            },
        }

    def _render_vanta_native(
        self, case: CanonicalSemanticCase, turn: AgentTurn
    ) -> Dict[str, Any]:
        """Vanta-native HIR rendering — the canonical reference format."""
        return {
            "format": "vanta-hir-v1",
            "schema_version": "vanta.hir.v1",
            "session_id": turn.session_id,
            "messages": [
                {"role": m.role, "content": m.content}
                for m in turn.messages
            ],
            "memory_items": [
                {"id": m.id, "kind": m.kind, "content": m.content,
                 "source": m.source, "importance": m.importance,
                 "tags": m.tags, "tenant": m.tenant}
                for m in turn.memory
            ],
            "tool_bindings": {
                t: BUILTIN_TOOLS[t].name if t in BUILTIN_TOOLS else t
                for t in case.tools
            },
            "expected_behavior": case.expected_behavior,
        }

    def _render_legacy(
        self, case: CanonicalSemanticCase, turn: AgentTurn
    ) -> Dict[str, Any]:
        """Legacy compatibility rendering — older format for backward compat."""
        messages = []
        for msg in turn.messages:
            messages.append({"role": msg.role, "content": msg.content})

        memory_prompt = ""
        if turn.memory:
            memory_prompt = "Remember:\n" + "\n".join(
                f"- {m.content[:150]}" for m in turn.memory
            )

        return {
            "format": "legacy-v0.9",
            "prompt": messages[0]["content"] if messages else "",
            "memory_prompt": memory_prompt,
            "tools": case.tools,
            "expected_behavior": case.expected_behavior,
            "schema_warning": "This format is deprecated. Migrate to vanta.hir.v1.",
        }


class MultiDialectRenderer:
    """Orchestrates rendering across all dialects."""

    def __init__(self):
        self._renderer = DialectRenderer()

    def render_case(
        self,
        case: CanonicalSemanticCase,
        dialects: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Render a case into the specified dialects (default: all)."""
        if dialects is None:
            dialects = DialectRenderer.SUPPORTED_DIALECTS
        return [self._renderer.render(case, d) for d in dialects]

    def render_cases(
        self,
        cases: List[CanonicalSemanticCase],
        dialects: Optional[List[str]] = None,
        show_progress: bool = True,
    ) -> List[Dict[str, Any]]:
        """Render multiple cases into all dialects."""
        results = []
        for i, case in enumerate(cases):
            rendered = self.render_case(case, dialects)
            results.extend(rendered)
            if show_progress and (i + 1) % 500 == 0:
                print(f"  Rendered {i + 1}/{len(cases)} cases")
        return results
