"""Policy kernel — host-authoritative permission enforcement.

The host—not the backend harness—must remain authoritative for all
permission decisions. Drivers may reduce permissions but must never
silently expand them.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from pydantic import BaseModel

from metaharness.core.canonical.policy import ExecutionPolicy, FilesystemPolicy, MemoryPolicy
from metaharness.core.canonical.tools import CanonicalTool


class PolicyDecision(BaseModel):
    """Result of a policy check."""
    allowed: bool
    reason: str = ""
    reduced: bool = False  # True if permissions were reduced from request
    effective_policy: Optional[ExecutionPolicy] = None


class PolicyKernel:
    """Enforces execution policy across all runtimes.

    The policy kernel is the single authority for permission decisions.
    Drivers receive reduced policies — they must never observe the full policy.
    """

    def __init__(self, default_policy: Optional[ExecutionPolicy] = None):
        self._default_policy = default_policy or ExecutionPolicy(
            permission_mode="edit-workspace",
        )

    def get_effective_policy(
        self,
        runtime: str,
        base_policy: Optional[ExecutionPolicy] = None,
    ) -> ExecutionPolicy:
        """Compute the effective policy for a runtime.

        A driver may reduce permissions, but never silently expand them.
        """
        policy = base_policy or self._default_policy

        # OpenCode in read-only mode
        if runtime == "opencode" and policy.permission_mode == "read-only":
            return ExecutionPolicy(
                permission_mode="read-only",
                filesystem=FilesystemPolicy(readable_roots=["/home"]),
                network=self._default_policy.network,
                memory=MemoryPolicy(can_read=True, can_write=False),
            )

        # OpenClaw always runs sandboxed
        if runtime == "openclaw":
            return ExecutionPolicy(
                permission_mode="edit-workspace",
                filesystem=policy.filesystem,
                network=policy.network,
                tools=policy.tools,
                limits=policy.limits,
                memory=MemoryPolicy(can_read=True, can_write=False),
            )

        return policy

    def check_tool(
        self,
        tool: CanonicalTool,
        policy: ExecutionPolicy,
    ) -> PolicyDecision:
        """Check if a tool is allowed under policy."""
        # Blocked by deny list
        if tool.id in policy.tools.deny or tool.name in policy.tools.deny:
            return PolicyDecision(
                allowed=False,
                reason=f"Tool {tool.name} is in policy deny list",
            )

        # Not in allow list (when allow list is non-empty)
        if policy.tools.allow and tool.id not in policy.tools.allow:
            return PolicyDecision(
                allowed=False,
                reason=f"Tool {tool.name} not in policy allow list",
            )

        # Read-only mode
        if policy.permission_mode == "read-only" and tool.side_effects:
            return PolicyDecision(
                allowed=False,
                reason=f"Tool {tool.name} has side effects, blocked in read-only mode",
            )

        return PolicyDecision(allowed=True)

    def check_filesystem(
        self,
        path: str,
        write: bool,
        policy: ExecutionPolicy,
    ) -> PolicyDecision:
        """Check filesystem access permission."""
        roots = policy.filesystem.writable_roots if write else policy.filesystem.readable_roots

        if not roots:
            # No roots configured = no restriction
            return PolicyDecision(allowed=True)

        for root in roots:
            if path.startswith(root):
                return PolicyDecision(allowed=True)

        return PolicyDecision(
            allowed=False,
            reason=f"Path {path} not in {'writable' if write else 'readable'} roots",
        )

    def check_limit(
        self,
        current: Dict[str, Any],
        policy: ExecutionPolicy,
    ) -> PolicyDecision:
        """Check if execution limits have been exceeded."""
        limits = policy.limits

        if "steps" in current and current["steps"] >= limits.max_steps:
            return PolicyDecision(
                allowed=False,
                reason=f"Max steps ({limits.max_steps}) exceeded",
            )

        if "tokens" in current and current["tokens"] >= limits.max_tokens:
            return PolicyDecision(
                allowed=False,
                reason=f"Max tokens ({limits.max_tokens}) exceeded",
            )

        return PolicyDecision(allowed=True)
