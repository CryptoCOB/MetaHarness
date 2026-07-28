"""Runtime router — selects the best runtime for a task.

The router chooses the runtime based on the task rather than a fixed configuration.

R(h,t) = w_c * C(h,t) + w_s * S(h,t) + w_q * Q(h,t) - w_l * L(h) - w_f * F(h,t)

Where:
  C: capability match
  S: security-policy compatibility
  Q: historical quality
  L: latency or resource cost
  F: historical failure probability
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from metaharness.core.canonical.session import RuntimeId
from metaharness.core.canonical.capabilities import CapabilityGraph


class RoutingDecision(BaseModel):
    """The result of a routing decision."""
    runtime: RuntimeId
    score: float
    confidence: float
    reasoning: str = ""
    runner_up: Optional[RuntimeId] = None
    runner_up_score: Optional[float] = None
    scores: Dict[str, float] = Field(default_factory=dict)


class RouterWeights(BaseModel):
    """Weights for the routing scoring function."""
    capability_match: float = 3.0
    security_policy: float = 2.0
    historical_quality: float = 1.5
    latency_cost: float = -1.0
    failure_probability: float = -2.0


# ─── Known routes for common task classes ─────────────────────────────────────

TASK_ROUTES: Dict[str, RuntimeId] = {
    # Coding task + shell required → OpenCode
    "code-edit": RuntimeId.OPENCODE,
    "code-review": RuntimeId.OPENCODE,
    "repo-refactor": RuntimeId.OPENCODE,
    "debug-execution": RuntimeId.OPENCODE,

    # Long-running autonomous workflow → Hermes
    "autonomous-agent": RuntimeId.HERMES,
    "research-synthesis": RuntimeId.HERMES,
    "data-collection": RuntimeId.HERMES,
    "multi-step-plan": RuntimeId.HERMES,
    "scheduled-task": RuntimeId.HERMES,
    "web-automation": RuntimeId.HERMES,
    "browser-task": RuntimeId.HERMES,
    "file-organization": RuntimeId.HERMES,

    # Controlled execution → OpenClaw
    "controlled-execution": RuntimeId.OPENCLAW,
    "sandboxed-test": RuntimeId.OPENCLAW,
    "security-sensitive": RuntimeId.OPENCLAW,

    # Memory-intensive cross-model → Vanta-native
    "memory-recall": RuntimeId.VANTA,
    "cross-model-reasoning": RuntimeId.VANTA,
    "cognitive-pipeline": RuntimeId.VANTA,
    "tool-crafting": RuntimeId.VANTA,
    "dataset-generation": RuntimeId.VANTA,
    "training": RuntimeId.VANTA,
}

# Task classes that can infer route from content
TASK_CLASS_HEURISTICS: List[tuple[str, str, RuntimeId]] = [
    ("run code", "execute", RuntimeId.OPENCODE),
    ("bash command", "shell", RuntimeId.OPENCODE),
    ("git commit", "git", RuntimeId.OPENCODE),
    ("file edit", "filesystem", RuntimeId.OPENCODE),
    ("browser", "automation", RuntimeId.HERMES),
    ("web search", "research", RuntimeId.HERMES),
    ("memory store", "cognitive", RuntimeId.VANTA),
    ("cognition", "cognitive", RuntimeId.VANTA),
]


class RuntimeRouter:
    """Selects the best runtime for a task based on capabilities and history."""

    def __init__(self, weights: Optional[RouterWeights] = None):
        self.weights = weights or RouterWeights()

    def classify_task(self, task_description: str) -> Optional[str]:
        """Classify a task description into a known task class."""
        task_lower = task_description.lower()
        best_match = None
        best_len = 0

        for task_class, route in TASK_ROUTES.items():
            # Check if any key terms match
            for keyword in task_class.replace("-", " ").split():
                if keyword in task_lower and len(keyword) > best_len:
                    best_match = task_class
                    best_len = len(keyword)

        return best_match

    def route_by_heuristic(
        self, task_description: str
    ) -> Optional[RuntimeId]:
        """Route based on content heuristics."""
        task_lower = task_description.lower()
        for context, action, runtime in TASK_CLASS_HEURISTICS:
            if context in task_lower or action in task_lower:
                return runtime
        return None

    def route_by_class(
        self, task_class: Optional[str]
    ) -> Optional[RuntimeId]:
        """Route based on explicit task class."""
        if task_class and task_class in TASK_ROUTES:
            return TASK_ROUTES[task_class]
        return None

    def score_runtime(
        self,
        runtime: RuntimeId,
        task_class: Optional[str],
        capabilities: CapabilityGraph,
    ) -> float:
        """Compute R(h, t) = w_c*C + w_s*S + w_q*Q - w_l*L - w_f*F"""
        rc = capabilities.get_capabilities(runtime)

        # C: capability match
        c_score = 0.0
        if rc:
            supported_count = sum(1 for r in rc.records if r.supported)
            if rc.records:
                c_score = supported_count / len(rc.records)

        # S: security-policy compatibility (default neutral)
        s_score = 1.0

        # Q: historical quality — average success rate across all capabilities
        q_score = 0.5
        if rc and rc.records:
            rates = [r.success_rate for r in rc.records if r.success_rate is not None]
            if rates:
                q_score = sum(rates) / len(rates)

        # F: failure probability — inverse of quality
        f_score = 1.0 - q_score

        # Compute weighted sum
        total = (
            self.weights.capability_match * c_score
            + self.weights.security_policy * s_score
            + self.weights.historical_quality * q_score
            + self.weights.latency_cost * 0.0  # L: default neutral
            + self.weights.failure_probability * f_score
        )

        return total

    def route(
        self,
        task_description: str,
        capabilities: CapabilityGraph,
        available_runtimes: Optional[List[RuntimeId]] = None,
    ) -> RoutingDecision:
        """Route a task to the best runtime."""
        available = available_runtimes or [
            RuntimeId.VANTA,
            RuntimeId.HERMES,
            RuntimeId.OPENCODE,
            RuntimeId.OPENCLAW,
        ]

        task_class = self.classify_task(task_description)

        # 1. Try explicit task class route
        explicit = self.route_by_class(task_class)
        if explicit and explicit in available:
            return RoutingDecision(
                runtime=explicit,
                score=1.0,
                confidence=0.9,
                reasoning=f"Explicit route: task class '{task_class}' → {explicit.value}",
            )

        # 2. Try heuristic route
        heuristic = self.route_by_heuristic(task_description)
        if heuristic and heuristic in available:
            return RoutingDecision(
                runtime=heuristic,
                score=0.85,
                confidence=0.7,
                reasoning=f"Heuristic route: content match → {heuristic.value}",
            )

        # 3. Score all runtimes and pick best
        scored: List[tuple[float, RuntimeId]] = []
        for rid in available:
            score = self.score_runtime(rid, task_class, capabilities)
            scored.append((score, rid))

        scored.sort(key=lambda x: x[0], reverse=True)

        if scored:
            best_score, best_runtime = scored[0]
            runner_up = scored[1] if len(scored) > 1 else None
            return RoutingDecision(
                runtime=best_runtime,
                score=best_score,
                confidence=min(0.5 + best_score * 0.3, 0.95),
                reasoning=(
                    f"Scored routing: {best_runtime.value}={best_score:.2f}"
                    + (f", runner-up={runner_up[1].value}={runner_up[0]:.2f}" if runner_up else "")
                ),
                runner_up=runner_up[1] if runner_up else None,
                runner_up_score=runner_up[0] if runner_up else None,
                scores={rid.value: s for s, rid in scored},
            )

        return RoutingDecision(
            runtime=RuntimeId.VANTA,
            score=0.0,
            confidence=0.1,
            reasoning="No available runtimes, defaulting to Vanta",
        )
