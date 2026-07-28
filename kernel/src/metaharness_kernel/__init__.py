"""Standalone primitives for reliable, runtime-neutral agent harnesses."""

from .capabilities import CapabilityContract, CapabilityMatch, RuntimeManifest, negotiate
from .events import CanonicalEvent, EventStore, SessionState
from .policy import Decision, PolicyKernel, PolicyRule
from .tools import SideEffect, ToolLedger, ToolPhase, ToolTransaction
from .validation import ValidationClaim, ValidationTier
from .web_evidence import SearchAdapter, SearchHit, SourceTier, WebEvidence, WebRetrievalPolicy, collect_web_evidence, evidence_event_payload

__all__ = [
    "CapabilityContract", "CapabilityMatch", "RuntimeManifest", "negotiate",
    "CanonicalEvent", "EventStore", "SessionState", "Decision", "PolicyKernel",
    "PolicyRule", "SideEffect", "ToolLedger", "ToolPhase", "ToolTransaction",
    "ValidationClaim", "ValidationTier",
    "SearchAdapter", "SearchHit", "SourceTier", "WebEvidence", "WebRetrievalPolicy",
    "collect_web_evidence", "evidence_event_payload",
]
