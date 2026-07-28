"""Canonical VoxSigil Genesis, Rolling BLT, continuity, and Fermi contracts."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Dict, List, Optional

from pydantic import BaseModel, Field, model_validator


class AgentLifecycleState(str, Enum):
    CREATED = "created"
    VALIDATED = "validated"
    ACTIVE = "active"
    CHECKPOINTED = "checkpointed"
    EVALUATING = "evaluating"
    PROMOTED = "promoted"
    DEGRADED = "degraded"
    SUSPENDED = "suspended"
    FORKED = "forked"
    MERGED = "merged"
    RETIRED = "retired"
    TRANSFORMED = "transformed"


class FermiDecision(str, Enum):
    CONTINUE = "continue"
    PROMOTE = "promote"
    MODIFY_CAPABILITIES = "modify-capabilities"
    CHANGE_ADAPTER = "change-adapter"
    CHANGE_MEMORY_POLICY = "change-memory-policy"
    FORK = "fork"
    MERGE = "merge"
    SUSPEND = "suspend"
    RETIRE = "retire"
    RECOVER = "recover"
    TRANSFORM = "transform"


class CompressionOperation(str, Enum):
    COMPRESS = "compress"
    CREATE_KEY = "create-key"
    RECALL_KEY = "recall-key"
    EDIT_KEY = "edit-key"
    FOLD_SEGMENT = "fold-segment"
    REHYDRATE = "rehydrate"
    VERIFY_CONTINUITY = "verify-continuity"


class GenesisLineage(BaseModel):
    protocol: str = "voxsigil-genesis"
    protocol_version: str = "2.0"
    parent_agents: List[str] = Field(default_factory=list)
    creator: str
    generation: int = Field(default=0, ge=0)


class GenesisIdentity(BaseModel):
    role: str
    purpose: str
    principles: List[str] = Field(default_factory=list)
    boundaries: List[str] = Field(default_factory=list)


class ToolPolicyContract(BaseModel):
    allowed: List[str] = Field(default_factory=list)
    approval_required: List[str] = Field(default_factory=list)
    forbidden: List[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def disjoint_permissions(self) -> "ToolPolicyContract":
        conflict = set(self.allowed) & set(self.forbidden)
        conflict |= set(self.approval_required) & set(self.forbidden)
        if conflict:
            raise ValueError(f"Tools cannot be both granted and forbidden: {sorted(conflict)}")
        return self


class MemoryContract(BaseModel):
    ublt_channels: List[str] = Field(default_factory=list)
    compression_codec: str = "rolling_blt"
    sigil_anchors: List[str] = Field(default_factory=list)
    tenant: str = "default"
    rehydration_required: bool = True


class GenesisLifecycle(BaseModel):
    state: AgentLifecycleState = AgentLifecycleState.CREATED
    promotion_policy: str = "fermi-v1"
    retirement_policy: str = "fermi-v1"
    activated_at: Optional[str] = None


class GenesisRecord(BaseModel):
    genesis_id: str
    sigil: str
    agent_id: str
    name: str
    version: str
    lineage: GenesisLineage
    identity: GenesisIdentity
    capabilities: List[str] = Field(default_factory=list)
    tool_policy: ToolPolicyContract = Field(default_factory=ToolPolicyContract)
    memory_contract: MemoryContract = Field(default_factory=MemoryContract)
    lifecycle: GenesisLifecycle = Field(default_factory=GenesisLifecycle)
    runtime_bindings: Dict[str, str] = Field(default_factory=dict)
    adapter_profile: Optional[str] = None
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: Dict[str, object] = Field(default_factory=dict)


class CompressionMetrics(BaseModel):
    original_tokens: int = Field(ge=1)
    compressed_tokens: int = Field(ge=0)
    ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    semantic_fidelity: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    goal_retention: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    entity_retention: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    compression_loss: Optional[float] = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def derive_ratio(self) -> "CompressionMetrics":
        calculated = self.compressed_tokens / self.original_tokens
        if self.ratio == 0.0:
            self.ratio = calculated
        return self


class CompressionRecord(BaseModel):
    compression_id: str
    codec: str
    codec_version: str = "1.0"
    operation: CompressionOperation
    trigger: str
    session_id: str
    message_start: int = Field(ge=0)
    message_end: int = Field(ge=0)
    blt_key: str
    pyramid_level: int = Field(default=0, ge=0)
    parent_keys: List[str] = Field(default_factory=list)
    segment_hash: Optional[str] = None
    anchor_sigils: List[str] = Field(default_factory=list)
    voxsigil_schema_version: str = "2.0-omega"
    identity_refs: List[str] = Field(default_factory=list)
    metrics: CompressionMetrics
    rehydratable: bool = True
    verification_hash: Optional[str] = None
    continuity_verified: Optional[bool] = None
    retained_goals: List[str] = Field(default_factory=list)
    retained_blockers: List[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @model_validator(mode="after")
    def valid_scope(self) -> "CompressionRecord":
        if self.message_end < self.message_start:
            raise ValueError("message_end must not precede message_start")
        if self.rehydratable and not self.blt_key:
            raise ValueError("rehydratable compression requires a BLT key")
        return self


class LifecycleTransition(BaseModel):
    agent_id: str
    from_state: AgentLifecycleState
    to_state: AgentLifecycleState
    decision: FermiDecision
    evidence_ids: List[str] = Field(default_factory=list)
    reason: str
    capability_updates: Dict[str, float] = Field(default_factory=dict)
    tool_policy_updates: Optional[ToolPolicyContract] = None
    adapter_update: Optional[str] = None
    memory_policy_update: Optional[MemoryContract] = None
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
