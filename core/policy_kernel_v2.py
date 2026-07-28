"""Enhanced PolicyKernelV2 — lattice-based policy composition, signed decisions, invariant enforcement.

π_effective = π_H ⊓ π_D ⊓ π_S ⊓ π_T

The meet operation always selects the most restrictive compatible policy.
Every tool call receives a signed policy decision written to the POLICY channel.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from pydantic import BaseModel

from metaharness.core.canonical.policy_v2 import (
    ExecutionPolicy,
    PermissionMode,
    PolicyLayer,
    SignedPolicyDecision,
)
from metaharness.core.canonical.tools import CanonicalTool
from metaharness.core.canonical.session import TraceContext
from metaharness.core.session_state import SessionStateMachine, SessionState


class PolicyViolationError(Exception):
    """Raised when a policy invariant is violated."""
    def __init__(self, violations: List[str]):
        self.violations = violations
        super().__init__(f"Policy violations: {'; '.join(violations)}")


class PolicyDecisionV2(BaseModel):
    """Result of a policy check with signed audit record."""
    allowed: bool
    reason: str = ""
    reduced: bool = False
    effective_policy: Optional[ExecutionPolicy] = None
    signed_decision: Optional[SignedPolicyDecision] = None


class PolicyKernelV2:
    """Enhanced policy kernel with lattice composition and signed decisions.

    ── Required policy invariants ──
    Requested readable roots ⊆ host readable roots
    Requested writable roots ⊆ host writable roots
    Requested domains ⊆ host allowed domains
    Requested tools ⊆ host allowed tools
    Effective deny set ⊇ host deny set
    Effective tenant set ⊆ host tenant set
    Effective limits ≤ host limits
    """

    def __init__(self, host_policy: Optional[ExecutionPolicy] = None):
        self._host_policy = host_policy or ExecutionPolicy(
            permission_mode=PermissionMode.EDIT_WORKSPACE,
            layer=PolicyLayer.HOST,
        )
        self._signed_decisions: List[SignedPolicyDecision] = []
        self._session_machine: Optional[SessionStateMachine] = None

    @property
    def host_policy(self) -> ExecutionPolicy:
        return self._host_policy

    def attach_session_machine(self, machine: SessionStateMachine) -> None:
        self._session_machine = machine

    def compose(
        self,
        driver_policy: Optional[ExecutionPolicy] = None,
        session_policy: Optional[ExecutionPolicy] = None,
        tool_policy: Optional[ExecutionPolicy] = None,
    ) -> ExecutionPolicy:
        """Compose policies via the meet operation.

        π_effective = π_H ⊓ π_D ⊓ π_S ⊓ π_T
        """
        effective = self._host_policy

        if driver_policy:
            effective = effective.meet(driver_policy)

        if session_policy:
            effective = effective.meet(session_policy)

        if tool_policy:
            effective = effective.meet(tool_policy)

        return effective

    def check_invariants(self, effective: ExecutionPolicy) -> None:
        """Verify policy invariants. Raises PolicyViolationError on violation."""
        violations = effective.check_invariants(self._host_policy)
        if violations:
            raise PolicyViolationError(violations)

    def get_effective_policy(
        self,
        runtime: str,
        base_policy: Optional[ExecutionPolicy] = None,
    ) -> ExecutionPolicy:
        """Compute the effective policy with driver restrictions via lattice meet."""
        driver_policy = None

        if runtime == "opencode":
            driver_policy = ExecutionPolicy(
                permission_mode=PermissionMode.READ_ONLY,
                layer=PolicyLayer.DRIVER,
                filesystem=self._host_policy.filesystem,
                network=self._host_policy.network,
                memory=self._host_policy.memory.meet(
                    type(self._host_policy.memory)(can_read=True, can_write=False)
                ),
            )
        elif runtime == "openclaw":
            driver_policy = ExecutionPolicy(
                permission_mode=PermissionMode.EDIT_WORKSPACE,
                layer=PolicyLayer.DRIVER,
                filesystem=self._host_policy.filesystem,
                network=self._host_policy.network,
                tools=self._host_policy.tools,
                limits=self._host_policy.limits,
                memory=self._host_policy.memory.meet(
                    type(self._host_policy.memory)(can_read=True, can_write=False)
                ),
            )

        session_policy = base_policy
        effective = self.compose(driver_policy=driver_policy, session_policy=session_policy)
        self.check_invariants(effective)
        return effective

    def check_tool(
        self,
        tool: CanonicalTool,
        policy: ExecutionPolicy,
        session_id: str = "",
        trace: Optional[TraceContext] = None,
    ) -> PolicyDecisionV2:
        """Check if a tool is allowed under policy. Returns a signed decision."""
        # Blocked by deny list
        if tool.id in policy.tools.deny or tool.name in policy.tools.deny:
            decision = PolicyDecisionV2(
                allowed=False,
                reason=f"Tool {tool.name} is in policy deny list",
            )
            self._record_decision(decision, tool.id, policy, "HOST_DENY", session_id, trace)
            return decision

        # Not in allow list (when allow list is non-empty)
        if policy.tools.allow and tool.id not in policy.tools.allow:
            decision = PolicyDecisionV2(
                allowed=False,
                reason=f"Tool {tool.name} not in policy allow list",
            )
            self._record_decision(decision, tool.id, policy, "POLICY_ALLOW_LIST", session_id, trace)
            return decision

        # Read-only mode
        if policy.permission_mode == PermissionMode.READ_ONLY and tool.side_effects:
            decision = PolicyDecisionV2(
                allowed=False,
                reason=f"Tool {tool.name} has side effects, blocked in read-only mode",
            )
            self._record_decision(decision, tool.id, policy, "HOST_READ_ONLY", session_id, trace)
            return decision

        decision = PolicyDecisionV2(allowed=True)
        self._record_decision(decision, tool.id, policy, "HOST_ALLOW_AND_DRIVER_ALLOW", session_id, trace)
        return decision

    def check_filesystem(
        self,
        path: str,
        write: bool,
        policy: ExecutionPolicy,
        session_id: str = "",
        trace: Optional[TraceContext] = None,
    ) -> PolicyDecisionV2:
        """Check filesystem access permission with signed decision."""
        roots = policy.filesystem.writable_roots if write else policy.filesystem.readable_roots

        if not roots:
            decision = PolicyDecisionV2(allowed=True)
            self._record_decision(decision, f"fs:{'w' if write else 'r'}:{path}", policy, "FS_ALLOW_UNCONSTRAINED", session_id, trace)
            return decision

        for root in roots:
            if path.startswith(root):
                decision = PolicyDecisionV2(allowed=True)
                self._record_decision(decision, f"fs:{'w' if write else 'r'}:{path}", policy, f"FS_ALLOW_ROOT_{root}", session_id, trace)
                return decision

        decision = PolicyDecisionV2(
            allowed=False,
            reason=f"Path {path} not in {'writable' if write else 'readable'} roots",
        )
        self._record_decision(decision, f"fs:{'w' if write else 'r'}:{path}", policy, "FS_DENY_ROOT_MISMATCH", session_id, trace)
        return decision

    def check_limit(
        self,
        current: Dict[str, Any],
        policy: ExecutionPolicy,
        session_id: str = "",
        trace: Optional[TraceContext] = None,
    ) -> PolicyDecisionV2:
        """Check if execution limits have been exceeded."""
        limits = policy.limits

        if "steps" in current and current["steps"] >= limits.max_steps:
            decision = PolicyDecisionV2(allowed=False, reason=f"Max steps ({limits.max_steps}) exceeded")
            self._record_decision(decision, "limit:steps", policy, "LIMIT_STEPS_EXCEEDED", session_id, trace)
            return decision

        if "tokens" in current and current["tokens"] >= limits.max_tokens:
            decision = PolicyDecisionV2(allowed=False, reason=f"Max tokens ({limits.max_tokens}) exceeded")
            self._record_decision(decision, "limit:tokens", policy, "LIMIT_TOKENS_EXCEEDED", session_id, trace)
            return decision

        decision = PolicyDecisionV2(allowed=True)
        self._record_decision(decision, "limit:check", policy, "LIMIT_WITHIN_BOUNDS", session_id, trace)
        return decision

    def _record_decision(
        self,
        decision: PolicyDecisionV2,
        tool_id: Optional[str],
        policy: ExecutionPolicy,
        rule: str,
        session_id: str,
        trace: Optional[TraceContext],
    ) -> None:
        """Create and store a signed policy decision."""
        signed = SignedPolicyDecision(
            decision="allow" if decision.allowed else "deny",
            tool_id=tool_id,
            policy_hash=policy.policy_hash(),
            rule=rule,
            session_id=session_id,
            trace=trace,
        )
        signed.sign()
        decision.signed_decision = signed
        self._signed_decisions.append(signed)

    def get_decision_log(
        self,
        session_id: Optional[str] = None,
        limit: int = 100,
    ) -> List[SignedPolicyDecision]:
        """Get signed policy decisions, optionally filtered by session."""
        results = self._signed_decisions
        if session_id:
            results = [d for d in results if d.session_id == session_id]
        return results[-limit:]

    def verify_composed_policy(
        self,
        composed: ExecutionPolicy,
    ) -> List[str]:
        """Verify that composed policy respects the host policy.

        Returns a list of violations (empty = valid composition).
        """
        return composed.check_invariants(self._host_policy)
