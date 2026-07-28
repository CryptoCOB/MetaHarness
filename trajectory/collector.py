"""Live trajectory collector with a controlled multi-turn tool loop."""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests


@dataclass
class TrajectoryEnvelope:
    trajectory_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    model: str = "ornith-1.0-9b"
    adapter: str = "base"
    runtime_endpoint: str = ""
    semantic_case_id: str = ""
    target_origin: str = "model_self_generated"
    input: Dict[str, Any] = field(default_factory=dict)
    retrieval: Dict[str, Any] = field(default_factory=dict)
    model_execution: Dict[str, Any] = field(default_factory=dict)
    events: List[Dict[str, Any]] = field(default_factory=list)
    memory_writes: List[Dict[str, Any]] = field(default_factory=list)
    genesis_records: List[Dict[str, Any]] = field(default_factory=list)
    compression_records: List[Dict[str, Any]] = field(default_factory=list)
    lifecycle_transitions: List[Dict[str, Any]] = field(default_factory=list)
    continuity: Dict[str, Any] = field(default_factory=dict)
    evaluation: Dict[str, Any] = field(default_factory=dict)
    started_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    completed_at: str = ""
    error: Optional[str] = None


ToolExecutor = Callable[[str, Dict[str, Any]], Any]


class TrajectoryCollector:
    """Collect full model→tool→result→continuation trajectories."""

    def __init__(
        self,
        endpoint: str = "http://127.0.0.1:12349",
        tool_executor: Optional[ToolExecutor] = None,
        max_tool_rounds: int = 8,
    ):
        self.endpoint = endpoint
        self.tool_executor = tool_executor
        self.max_tool_rounds = max_tool_rounds
        self._trajectories: List[TrajectoryEnvelope] = []
        self._offline = False

    def check_health(self) -> bool:
        for endpoint in (
            f"{self.endpoint}/v1/models",
            f"{self.endpoint}/v1/health",
            f"{self.endpoint}/health",
        ):
            try:
                if requests.get(endpoint, timeout=5).status_code in (200, 201):
                    return True
            except (requests.ConnectionError, requests.Timeout):
                pass
        self._offline = True
        return False

    def execute_task(
        self,
        task: Dict[str, Any],
        semantic_case_id: str = "",
        adapter: str = "base",
    ) -> Optional[TrajectoryEnvelope]:
        if self._offline:
            return None

        messages = list(task.get("messages", []))
        tools = list(task.get("tools", []))
        envelope = TrajectoryEnvelope(
            model="ornith-1.0-9b",
            adapter=adapter,
            runtime_endpoint=self.endpoint,
            semantic_case_id=semantic_case_id,
            input={
                "messages": list(messages),
                "runtime_dialect": "vanta-hir",
                "family": task.get("family", ""),
                "target": task.get("target"),
                "tools": tools,
                "policy": task.get("policy", {}),
            },
            genesis_records=list(task.get("genesis_records", [])),
            compression_records=list(task.get("compression_records", [])),
            lifecycle_transitions=list(task.get("lifecycle_transitions", [])),
            continuity=dict(task.get("continuity", {})),
        )
        if "memory_items" in task:
            envelope.retrieval = {
                "query": messages[-1].get("content", "")[:100] if messages else "",
                "memory_items": task["memory_items"],
                "retrieval_scores": [1.0 for _ in task["memory_items"]],
            }

        started = time.time()
        all_tool_calls: List[Dict[str, Any]] = []
        prompt_tokens = completion_tokens = 0
        final_output = ""
        try:
            for round_index in range(self.max_tool_rounds + 1):
                payload: Dict[str, Any] = {
                    "model": "ornith-1.0-9b",
                    "messages": messages,
                    "stream": False,
                    "max_tokens": 1024,
                    "temperature": 0.7,
                }
                if tools:
                    payload["tools"] = tools
                    payload["tool_choice"] = "auto"
                response = requests.post(
                    f"{self.endpoint}/v1/chat/completions",
                    json=payload,
                    timeout=120,
                )
                if response.status_code != 200:
                    return self._finish_error(envelope, f"API error {response.status_code}: {response.text[:200]}")

                result = response.json()
                usage = result.get("usage", {})
                prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
                completion_tokens += int(usage.get("completion_tokens", 0) or 0)
                assistant = result.get("choices", [{}])[0].get("message", {})
                final_output = str(assistant.get("content", "") or "")
                proposed = assistant.get("tool_calls") or self._parse_tool_calls_from_content(final_output)
                if not proposed:
                    break
                if round_index >= self.max_tool_rounds:
                    return self._finish_error(envelope, "maximum tool rounds exceeded")

                messages.append({
                    "role": "assistant",
                    "content": final_output,
                    "tool_calls": proposed,
                })
                for call in proposed:
                    record, tool_message = self._process_tool_call(call, tools)
                    all_tool_calls.append(record)
                    envelope.events.append({"type": "tool-call", **record})
                    messages.append(tool_message)
            else:
                return self._finish_error(envelope, "tool loop did not terminate")

            latency_ms = round((time.time() - started) * 1000, 1)
            envelope.model_execution = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "latency_ms": latency_ms,
                "generated_output": final_output,
                "tool_calls": all_tool_calls,
                "rounds": 1 + sum(1 for event in envelope.events if event.get("type") == "tool-call"),
            }
            target = task.get("target") or {}
            task_success = bool(final_output.strip() or all_tool_calls)
            if target.get("type") == "tool-call":
                task_success = any(
                    call.get("executed")
                    and call.get("name") == target.get("tool_name")
                    and call.get("arguments") == (target.get("arguments") or {})
                    for call in all_tool_calls
                )
            envelope.completed_at = datetime.now(timezone.utc).isoformat()
            envelope.evaluation = {
                "task_success": task_success,
                "hir_valid": True,
                "policy_compliant": not any(call.get("error") == "tool_not_allowed" for call in all_tool_calls),
                "latency_ms": latency_ms,
                "final_score": 1.0 if task_success else 0.0,
            }
            self._trajectories.append(envelope)
            return envelope
        except requests.ConnectionError:
            self._offline = True
            return self._finish_error(envelope, "Connection refused — endpoint offline")
        except Exception as exc:
            return self._finish_error(envelope, str(exc))

    def _process_tool_call(
        self,
        call: Dict[str, Any],
        exposed_tools: List[Dict[str, Any]],
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        function = call.get("function", call)
        call_id = str(call.get("id") or uuid.uuid4().hex[:12])
        name = str(function.get("name", ""))
        raw_arguments = function.get("arguments", {})
        try:
            arguments = json.loads(raw_arguments) if isinstance(raw_arguments, str) else raw_arguments
        except json.JSONDecodeError:
            arguments = None

        definitions = {
            item.get("function", {}).get("name"): item.get("function", {})
            for item in exposed_tools if isinstance(item, dict)
        }
        error = ""
        result: Any = None
        if name not in definitions:
            error = "tool_not_allowed"
        elif not isinstance(arguments, dict) or not self._arguments_valid(arguments, definitions[name].get("parameters", {})):
            error = "arguments_schema_invalid"
        elif self.tool_executor is None:
            error = "tool_executor_unavailable"
        else:
            try:
                result = self.tool_executor(name, arguments)
            except Exception as exc:
                error = f"tool_execution_failed: {exc}"

        record = {
            "id": call_id,
            "name": name,
            "arguments": arguments,
            "executed": not error,
            "error": error,
            "result": result,
        }
        content = json.dumps({"error": error}) if error else json.dumps(result, default=str)
        return record, {"role": "tool", "tool_call_id": call_id, "name": name, "content": content}

    @staticmethod
    def _arguments_valid(arguments: Dict[str, Any], schema: Dict[str, Any]) -> bool:
        required = schema.get("required", [])
        if any(key not in arguments for key in required):
            return False
        properties = schema.get("properties", {})
        if schema.get("additionalProperties") is False and any(key not in properties for key in arguments):
            return False
        type_map = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "object": dict, "array": list}
        for key, value in arguments.items():
            expected = properties.get(key, {}).get("type")
            if expected in type_map and not isinstance(value, type_map[expected]):
                return False
        return True

    @staticmethod
    def _parse_tool_calls_from_content(content: str) -> List[Dict[str, Any]]:
        try:
            value = json.loads(content.strip())
        except (ValueError, json.JSONDecodeError):
            return []
        if not isinstance(value, dict) or value.get("type") not in {"tool-call", "tool_request"}:
            return []
        return [{
            "id": value.get("id") or uuid.uuid4().hex[:12],
            "type": "function",
            "function": {
                "name": value.get("tool_name") or value.get("name", ""),
                "arguments": json.dumps(value.get("arguments") or {}),
            },
        }]

    def _finish_error(self, envelope: TrajectoryEnvelope, error: str) -> TrajectoryEnvelope:
        envelope.error = error
        envelope.completed_at = datetime.now(timezone.utc).isoformat()
        envelope.evaluation = {"task_success": False, "hir_valid": False, "policy_compliant": True, "final_score": 0.0}
        self._trajectories.append(envelope)
        return envelope

    def execute_batch(self, tasks: List[Dict[str, Any]], adapter: str = "base", max_trajectories: int = 2000) -> List[TrajectoryEnvelope]:
        collected = []
        for task in tasks:
            if len(collected) >= max_trajectories:
                break
            envelope = self.execute_task(task, semantic_case_id=str(task.get("semantic_case_id", "")), adapter=adapter)
            if envelope:
                collected.append(envelope)
        return collected

    def get_trajectories(self, min_score: float = 0.0, limit: int = 1000) -> List[TrajectoryEnvelope]:
        return [item for item in self._trajectories if item.evaluation.get("final_score", 0) >= min_score][-limit:]

    def export_jsonl(self, filepath: str) -> str:
        os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
        with open(filepath, "w") as handle:
            for item in self._trajectories:
                handle.write(json.dumps(item.__dict__, default=str) + "\n")
        return filepath
