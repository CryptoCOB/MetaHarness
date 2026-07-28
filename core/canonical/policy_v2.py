"""Enhanced ExecutionPolicy with policy lattice composition.

The policy lattice formalizes how host, driver, session, and tool policies compose.

π_effective = π_H ⊓ π_D ⊓ π_S ⊓ π_T

The meet operation always selects the most restrictive compatible policy.
A driver may reduce permissions but must never silently expand them.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from metaharness.core.canonical.session import TraceContext


class PermissionMode(str, Enum):
    READ_ONLY = "read-only"
    EDIT_WORKSPACE = "edit-workspace"
    FULL = "full"


# ─── Permission mode lattice ──────────────────────────────────────────────────

# Order: READ_ONLY ⊑ EDIT_WORKSPACE ⊑ FULL
# Meet (⊓) = most restrictive
# Join (⊔) = least restrictive
PERMISSION_LATTICE = [
    PermissionMode.READ_ONLY,
    PermissionMode.EDIT_WORKSPACE,
    PermissionMode.FULL,
]

PERMISSION_ORDER = {mode: i for i, mode in enumerate(PERMISSION_LATTICE)}


def meet_permission(a: PermissionMode, b: PermissionMode) -> PermissionMode:
    """Meet (⊓): always the most restrictive."""
    if PERMISSION_ORDER[a] <= PERMISSION_ORDER[b]:
        return a
    return b


def join_permission(a: PermissionMode, b: PermissionMode) -> PermissionMode:
    """Join (⊔): always the least restrictive."""
    if PERMISSION_ORDER[a] >= PERMISSION_ORDER[b]:
        return a
    return b


def implies_permission(sub: PermissionMode, sup: PermissionMode) -> bool:
    """Does sub imply sup? (sub ⊑ sup)"""
    return PERMISSION_ORDER[sub] <= PERMISSION_ORDER[sup]


# ─── Policy types ─────────────────────────────────────────────────────────────


class PolicyLayer(str, Enum):
    HOST = "host"
    DRIVER = "driver"
    SESSION = "session"
    TOOL = "tool"


class FilesystemPolicy(BaseModel):
    """Filesystem access constraints."""
    readable_roots: List[str] = Field(default_factory=list)
    writable_roots: List[str] = Field(default_factory=list)
    allow_symlinks: bool = False
    max_file_size_mb: Optional[float] = None
    block_patterns: List[str] = Field(default_factory=list)

    def meet(self, other: "FilesystemPolicy") -> "FilesystemPolicy":
        """Meet operation for filesystem policies (most restrictive wins)."""
        r_roots = self._intersect_prefix_lists(self.readable_roots, other.readable_roots)
        w_roots = self._intersect_prefix_lists(self.writable_roots, other.writable_roots)
        return FilesystemPolicy(
            readable_roots=r_roots,
            writable_roots=w_roots,
            allow_symlinks=self.allow_symlinks and other.allow_symlinks,
            max_file_size_mb=(
                min(self.max_file_size_mb, other.max_file_size_mb)
                if self.max_file_size_mb is not None and other.max_file_size_mb is not None
                else self.max_file_size_mb or other.max_file_size_mb
            ),
            block_patterns=list(set(self.block_patterns + other.block_patterns)),
        )

    @staticmethod
    def _intersect_prefix_lists(a: List[str], b: List[str]) -> List[str]:
        """Intersect two prefix lists: keep only common prefixes."""
        result = []
        for pa in a:
            for pb in b:
                if pa.startswith(pb) or pb.startswith(pa):
                    result.append(pa if len(pa) <= len(pb) else pb)
        # Remove duplicates and return
        return list(set(result))


class NetworkPolicy(BaseModel):
    """Network access constraints."""
    enabled: bool = True
    allowed_domains: List[str] = Field(default_factory=list)
    blocked_domains: List[str] = Field(default_factory=list)
    allowed_ports: List[int] = Field(default_factory=list)
    max_requests_per_min: Optional[int] = None

    def meet(self, other: "NetworkPolicy") -> "NetworkPolicy":
        """Meet operation: most restrictive of both."""
        # Intersect allowed domains, union blocked domains
        allowed = list(set(self.allowed_domains) & set(other.allowed_domains)) if self.allowed_domains and other.allowed_domains else (self.allowed_domains or other.allowed_domains)
        blocked = list(set(self.blocked_domains) | set(other.blocked_domains))
        ports = list(set(self.allowed_ports) & set(other.allowed_ports)) if self.allowed_ports and other.allowed_ports else (self.allowed_ports or other.allowed_ports)
        return NetworkPolicy(
            enabled=self.enabled and other.enabled,
            allowed_domains=allowed,
            blocked_domains=blocked,
            allowed_ports=ports,
            max_requests_per_min=(
                min(self.max_requests_per_min, other.max_requests_per_min)
                if self.max_requests_per_min is not None and other.max_requests_per_min is not None
                else self.max_requests_per_min or other.max_requests_per_min
            ),
        )


class ToolsPolicy(BaseModel):
    """Tool-level constraints."""
    allow: List[str] = Field(default_factory=list)
    deny: List[str] = Field(default_factory=list)
    approval_required: List[str] = Field(default_factory=list)
    max_tool_calls_per_turn: int = 50
    tool_timeout_ms: int = 120_000

    def meet(self, other: "ToolsPolicy") -> "ToolsPolicy":
        """Meet operation: union of deny/approval, intersection of allow."""
        allowed = list(set(self.allow) & set(other.allow)) if self.allow and other.allow else (self.allow or other.allow)
        denied = list(set(self.deny) | set(other.deny))
        approval = list(set(self.approval_required) | set(other.approval_required))
        return ToolsPolicy(
            allow=allowed,
            deny=denied,
            approval_required=approval,
            max_tool_calls_per_turn=min(self.max_tool_calls_per_turn, other.max_tool_calls_per_turn),
            tool_timeout_ms=min(self.tool_timeout_ms, other.tool_timeout_ms),
        )


class LimitsPolicy(BaseModel):
    """Hard limits on agent execution."""
    max_steps: int = 100
    timeout_ms: int = 600_000
    max_tokens: int = 128_000
    max_cost: Optional[float] = None
    max_input_chars: Optional[int] = None

    def meet(self, other: "LimitsPolicy") -> "LimitsPolicy":
        """Meet operation: most restrictive of each limit."""
        return LimitsPolicy(
            max_steps=min(self.max_steps, other.max_steps),
            timeout_ms=min(self.timeout_ms, other.timeout_ms),
            max_tokens=min(self.max_tokens, other.max_tokens),
            max_cost=(
                min(self.max_cost, other.max_cost)
                if self.max_cost is not None and other.max_cost is not None
                else self.max_cost or other.max_cost
            ),
            max_input_chars=(
                min(self.max_input_chars, other.max_input_chars)
                if self.max_input_chars is not None and other.max_input_chars is not None
                else self.max_input_chars or other.max_input_chars
            ),
        )


class MemoryPolicy(BaseModel):
    """Memory access constraints."""
    can_read: bool = True
    can_write: bool = True
    allowed_tenants: List[str] = Field(default_factory=list)

    def meet(self, other: "MemoryPolicy") -> "MemoryPolicy":
        """Meet operation: most restrictive."""
        tenants = list(set(self.allowed_tenants) & set(other.allowed_tenants)) if self.allowed_tenants and other.allowed_tenants else (self.allowed_tenants or other.allowed_tenants)
        return MemoryPolicy(
            can_read=self.can_read and other.can_read,
            can_write=self.can_write and other.can_write,
            allowed_tenants=tenants,
        )


# ─── ExecutionPolicy with lattice composition ─────────────────────────────────


class SignedPolicyDecision(BaseModel):
    """Signed record of a policy decision, written to the POLICY channel."""
    decision: str  # "allow" | "deny"
    tool_id: Optional[str] = None
    policy_hash: str = ""
    rule: str = ""  # e.g. "HOST_ALLOW_AND_DRIVER_ALLOW"
    session_id: str = ""
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    trace: Optional[TraceContext] = None
    signature: str = ""

    def sign(self) -> str:
        """Return and persist a deterministic hash of this decision for audit."""
        raw = f"{self.decision}|{self.tool_id}|{self.policy_hash}|{self.rule}|{self.session_id}|{self.timestamp}"
        self.signature = hashlib.sha256(raw.encode()).hexdigest()[:16]
        return self.signature


class ExecutionPolicy(BaseModel):
    """Complete host-authoritative execution policy with lattice composition.

    π_effective = π_H ⊓ π_D ⊓ π_S ⊓ π_T
    """
    permission_mode: PermissionMode = PermissionMode.EDIT_WORKSPACE
    layer: PolicyLayer = PolicyLayer.HOST

    filesystem: FilesystemPolicy = Field(default_factory=FilesystemPolicy)
    network: NetworkPolicy = Field(default_factory=NetworkPolicy)
    tools: ToolsPolicy = Field(default_factory=ToolsPolicy)
    limits: LimitsPolicy = Field(default_factory=LimitsPolicy)
    memory: MemoryPolicy = Field(default_factory=MemoryPolicy)

    labels: Dict[str, str] = Field(default_factory=dict)

    def effective_tool_approval(self, tool_id: str) -> bool:
        """Check if a tool requires approval under this policy."""
        if tool_id in self.tools.approval_required:
            return True
        if self.permission_mode == PermissionMode.READ_ONLY:
            return True
        return False

    def meet(self, other: "ExecutionPolicy") -> "ExecutionPolicy":
        """Meet (⊓): compose two policies, keeping the most restrictive.

        π_H ⊓ π_D
        """
        return ExecutionPolicy(
            permission_mode=meet_permission(self.permission_mode, other.permission_mode),
            layer=self.layer,  # Keep the layer identifier of the left policy
            filesystem=self.filesystem.meet(other.filesystem),
            network=self.network.meet(other.network),
            tools=self.tools.meet(other.tools),
            limits=self.limits.meet(other.limits),
            memory=self.memory.meet(other.memory),
            labels={**self.labels, **other.labels},
        )

    def is_subset_of(self, other: "ExecutionPolicy") -> bool:
        """Check if this policy is a subset (more restrictive or equal) of other.

        self ⊑ other
        """
        # Permission mode must be more or equally restrictive
        if not implies_permission(self.permission_mode, other.permission_mode):
            return False

        # Readable roots: self must be subset of other
        for root in self.filesystem.readable_roots:
            if not any(root.startswith(or_) or or_.startswith(root) for or_ in other.filesystem.readable_roots if other.filesystem.readable_roots):
                if other.filesystem.readable_roots:
                    return False

        # Writable roots similarly
        for root in self.filesystem.writable_roots:
            if not any(root.startswith(ow) or ow.startswith(root) for ow in other.filesystem.writable_roots if other.filesystem.writable_roots):
                if other.filesystem.writable_roots:
                    return False

        # Deny list: self must include all of other's denies
        for denied in other.tools.deny:
            if denied not in self.tools.deny:
                return False

        # Limits must be <= other's limits
        if self.limits.max_steps > other.limits.max_steps:
            return False
        if self.limits.max_tokens > other.limits.max_tokens:
            return False
        if self.limits.timeout_ms > other.limits.timeout_ms:
            return False

        return True

    def policy_hash(self) -> str:
        """Deterministic hash of the policy for signing decisions."""
        data = json.dumps(self.model_dump(mode="json"), sort_keys=True, default=str)
        return hashlib.sha256(data.encode()).hexdigest()[:16]

    def check_invariants(self, host: "ExecutionPolicy") -> List[str]:
        """Check required policy invariants. Returns list of violations."""
        violations = []

        if host.filesystem.readable_roots:
            for root in self.filesystem.readable_roots:
                if not any(root.startswith(hr) or hr.startswith(root) for hr in host.filesystem.readable_roots):
                    violations.append(f"readable root {root} not within host roots {host.filesystem.readable_roots}")

        if host.filesystem.writable_roots:
            for root in self.filesystem.writable_roots:
                if not any(root.startswith(hw) or hw.startswith(root) for hw in host.filesystem.writable_roots):
                    violations.append(f"writable root {root} not within host roots {host.filesystem.writable_roots}")

        host_deny = set(host.tools.deny)
        self_deny = set(self.tools.deny)
        missing_denies = host_deny - self_deny
        if missing_denies:
            violations.append(f"effective deny set missing host denies: {missing_denies}")

        if self.permission_mode != PermissionMode.READ_ONLY and host.permission_mode == PermissionMode.READ_ONLY:
            violations.append("effective policy expanded permissions from host read-only")

        return violations
