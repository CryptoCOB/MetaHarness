"""Provider-neutral, evidence-first boundary for Internet retrieval.

This module intentionally does *not* fetch URLs.  A host-owned adapter performs
network I/O, while this boundary normalizes its results into immutable evidence.
That keeps pages, snippets, and search results as untrusted data rather than a
second instruction channel.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
import hashlib
import json
from typing import Protocol
from urllib.parse import urlparse, urlunparse


class SourceTier(StrEnum):
    PRIMARY = "primary"          # standards body, official documentation, original paper/data
    REPUTABLE_SECONDARY = "reputable_secondary"
    COMMUNITY = "community"
    UNKNOWN = "unknown"


_TIER_RANK = {
    SourceTier.UNKNOWN: 0,
    SourceTier.COMMUNITY: 1,
    SourceTier.REPUTABLE_SECONDARY: 2,
    SourceTier.PRIMARY: 3,
}


@dataclass(frozen=True)
class SearchHit:
    url: str
    title: str
    snippet: str = ""
    published_at: str | None = None
    source_tier: SourceTier = SourceTier.UNKNOWN


class SearchAdapter(Protocol):
    """Host port. Implement with a paid API, local index, browser, or MCP client."""
    provider_id: str

    def search(self, query: str, *, max_results: int) -> list[SearchHit]: ...


@dataclass(frozen=True)
class WebRetrievalPolicy:
    allowed_schemes: frozenset[str] = frozenset({"https"})
    allowed_domains: frozenset[str] = frozenset()
    denied_domains: frozenset[str] = frozenset()
    max_query_chars: int = 512
    max_results: int = 10
    min_source_tier: SourceTier = SourceTier.UNKNOWN

    def permits_url(self, url: str) -> bool:
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()
        if parsed.scheme.lower() not in self.allowed_schemes or not host:
            return False
        if host in self.denied_domains:
            return False
        return not self.allowed_domains or host in self.allowed_domains


@dataclass(frozen=True)
class WebEvidence:
    evidence_id: str
    query: str
    retrieved_at: str
    provider_id: str
    url: str
    title: str
    snippet: str
    source_tier: SourceTier
    content_hash: str
    published_at: str | None = None
    instruction_authority: str = "none"
    untrusted: bool = True
    provenance: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_hit(cls, query: str, provider_id: str, hit: SearchHit) -> "WebEvidence":
        parsed = urlparse(hit.url)
        canonical_url = urlunparse((parsed.scheme.lower(), parsed.netloc.lower(), parsed.path, "", parsed.query, ""))
        material = {"url": canonical_url, "title": hit.title, "snippet": hit.snippet, "published_at": hit.published_at}
        digest = hashlib.sha256(json.dumps(material, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        return cls(
            evidence_id=f"web_{digest[:24]}", query=query,
            retrieved_at=datetime.now(timezone.utc).isoformat(), provider_id=provider_id,
            url=canonical_url, title=hit.title, snippet=hit.snippet,
            source_tier=hit.source_tier, content_hash=digest, published_at=hit.published_at,
            provenance={"origin": "internet_search", "content_mode": "untrusted_data"},
        )


def collect_web_evidence(adapter: SearchAdapter, query: str, policy: WebRetrievalPolicy) -> tuple[WebEvidence, ...]:
    """Collect policy-filtered evidence. Network/action authorization stays with the host."""
    normalized_query = " ".join(query.split())
    if not normalized_query or len(normalized_query) > policy.max_query_chars:
        raise ValueError("query is empty or exceeds retrieval policy limit")
    hits = adapter.search(normalized_query, max_results=policy.max_results)
    evidence = [WebEvidence.from_hit(normalized_query, adapter.provider_id, hit) for hit in hits]
    return tuple(
        item for item in evidence
        if policy.permits_url(item.url) and _TIER_RANK[item.source_tier] >= _TIER_RANK[policy.min_source_tier]
    )


def evidence_event_payload(items: tuple[WebEvidence, ...]) -> dict[str, object]:
    """Safe canonical-event payload: hashes and provenance, never implied authority."""
    return {"kind": "web.retrieval", "items": [asdict(item) for item in items], "instruction_authority": "none"}
