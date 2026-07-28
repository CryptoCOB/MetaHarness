"""UBLT storage — trajectory and adapter-profile memory channels.

Connects MetaHarness observations to Vanta's UBLT memory system.
Supports the extended channel set:
FACT, CONTEXT, COMMAND, PROMPT, PLAN, TRAJECTORY,
CAPABILITY, FAILURE, POLICY, ADAPTER_PROFILE, ARTIFACT
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from metaharness.core.canonical.memory import MemoryItem, MemoryReference, MemoryQuery
from metaharness.core.canonical.turn import AgentTurn, AgentResult, ArtifactDescriptor
from metaharness.core.canonical.events import HarnessEvent
from metaharness.core.canonical.session import RuntimeId


class UBLTMemoryHook:
    """Memory storage for UBLT channels.

    Connects to Vanta's memory system via the UBLT channel protocols.
    Each channel has a specific purpose for runtime-agnostic learning.
    """

    CHANNELS = {
        "fact": "Stable declarative information",
        "context": "Background relevant only under certain queries",
        "command": "Commands or tool syntax treated as structured data",
        "prompt": "Quoted instructions without execution authority",
        "plan": "Task decomposition and execution state",
        "trajectory": "Sequence of actions, observations, and outcomes",
        "capability": "Learned runtime and model capabilities",
        "failure": "Failure signatures and diagnosed causes",
        "policy": "Effective runtime restrictions and decisions",
        "adapter_profile": "Rendering and parsing strategies that succeeded",
        "artifact": "Files, patches, reports, and generated outputs",
    }

    def __init__(self, memory_endpoint: Optional[str] = None):
        self._endpoint = memory_endpoint or "http://localhost:1234"
        self._store: Dict[str, List[MemoryItem]] = {
            channel: [] for channel in self.CHANNELS
        }
        self._max_items_per_channel = 10_000

    def store_trajectory(
        self,
        runtime: RuntimeId,
        run_id: str,
        events: List[HarnessEvent],
        result: Optional[AgentResult] = None,
    ) -> MemoryItem:
        """Store a complete execution trajectory."""
        summary_parts = []
        for event in events:
            if event.type == "tool-call" and event.tool_call:
                summary_parts.append(
                    f"tool:{event.tool_call.tool_name}({event.tool_call.tool_call_id})"
                )
            elif event.type == "tool-result" and event.tool_result:
                status = "ok" if event.tool_result.error is None else "error"
                summary_parts.append(f"result:{status}")
            elif event.type == "text-delta" and event.text:
                summary_parts.append(f"text:{event.text[:50]}...")

        trajectory_text = f"[{runtime.value}] run={run_id} steps={len(events)}: {' → '.join(summary_parts[-20:])}"

        item = MemoryItem(
            id=f"traj_{run_id}",
            kind="trajectory",
            content=trajectory_text,
            source="metaharness",
            tenant=runtime.value,
            importance=0.7,
            tags=[runtime.value, "trajectory"],
            metadata={
                "run_id": run_id,
                "runtime": runtime.value,
                "event_count": len(events),
                "tool_calls": len([e for e in events if e.type == "tool-call"]),
            },
        )
        self._store["trajectory"].append(item)
        self._trim_channel("trajectory")
        return item

    def store_adapter_profile(
        self,
        runtime: RuntimeId,
        model: str,
        task_class: str,
        strategy: str,
        success_rate: float,
        sample_count: int,
    ) -> MemoryItem:
        """Store a learned adapter profile for a specific runtime+model+task combination."""
        item = MemoryItem(
            id=f"adapter_{runtime.value}_{model}_{task_class}_{strategy}_{datetime.now(timezone.utc).isoformat()}",
            kind="adapter_profile",
            content=(
                f"Runtime={runtime.value} Model={model} Task={task_class} "
                f"Strategy={strategy} SuccessRate={success_rate:.2f} Samples={sample_count}"
            ),
            source="metaharness",
            tenant=runtime.value,
            importance=0.8,
            tags=[runtime.value, "adapter_profile", task_class],
            metadata={
                "runtime": runtime.value,
                "model": model,
                "task_class": task_class,
                "strategy": strategy,
                "success_rate": success_rate,
                "sample_count": sample_count,
                "last_evaluated": datetime.now(timezone.utc).isoformat(),
            },
        )
        self._store["adapter_profile"].append(item)
        self._trim_channel("adapter_profile")
        return item

    def store_failure(
        self,
        runtime: RuntimeId,
        failure_signature: str,
        diagnosed_cause: str,
        events: List[HarnessEvent],
    ) -> MemoryItem:
        """Store a failure record with signature and diagnosis."""
        item = MemoryItem(
            id=f"fail_{runtime.value}_{hash(failure_signature) % 10**8:08x}",
            kind="failure",
            content=f"[{runtime.value}] {failure_signature}: {diagnosed_cause}",
            source="metaharness",
            tenant=runtime.value,
            importance=0.9,
            tags=[runtime.value, "failure", failure_signature.split(":")[0]],
            metadata={
                "runtime": runtime.value,
                "signature": failure_signature,
                "diagnosis": diagnosed_cause,
                "event_count": len(events),
            },
        )
        self._store["failure"].append(item)
        self._trim_channel("failure")
        return item

    def store_capability(
        self,
        runtime: RuntimeId,
        capability: str,
        supported: bool,
        success_rate: float,
        sample_count: int,
    ) -> MemoryItem:
        """Store a learned capability observation."""
        item = MemoryItem(
            id=f"cap_{runtime.value}_{capability}_{datetime.now(timezone.utc).isoformat()}",
            kind="capability",
            content=(
                f"[{runtime.value}] {capability}: supported={supported} "
                f"rate={success_rate:.2f} samples={sample_count}"
            ),
            source="metaharness",
            tenant=runtime.value,
            importance=0.7,
            tags=[runtime.value, "capability", capability],
            metadata={
                "runtime": runtime.value,
                "capability": capability,
                "supported": supported,
                "success_rate": success_rate,
                "sample_count": sample_count,
            },
        )
        self._store["capability"].append(item)
        self._trim_channel("capability")
        return item

    def query(self, channel: str, query: str, limit: int = 10) -> List[MemoryItem]:
        """Query a specific UBLT channel."""
        items = self._store.get(channel, [])
        query_lower = query.lower()
        matches = [
            item for item in items
            if query_lower in item.content.lower()
               or any(query_lower in tag.lower() for tag in item.tags)
        ]
        return matches[:limit]

    def get_channel(self, channel: str) -> List[MemoryItem]:
        return list(self._store.get(channel, []))

    def get_stats(self) -> Dict[str, int]:
        return {ch: len(items) for ch, items in self._store.items()}

    def _trim_channel(self, channel: str) -> None:
        items = self._store[channel]
        if len(items) > self._max_items_per_channel:
            self._store[channel] = items[-self._max_items_per_channel:]
