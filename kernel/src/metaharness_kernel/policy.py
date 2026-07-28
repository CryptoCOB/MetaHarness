from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import StrEnum
import hashlib
import json
from typing import Any


class Decision(StrEnum):
    ALLOW = "allow"
    DENY = "deny"
    REQUIRE_APPROVAL = "require_approval"


@dataclass(frozen=True)
class PolicyRule:
    rule_id: str
    operation: str
    decision: Decision
    side_effect: str | None = None


class PolicyKernel:
    def __init__(self, rules: list[PolicyRule]) -> None:
        self.rules = tuple(rules)
        self.bundle_hash = hashlib.sha256(json.dumps([r.__dict__ for r in rules], sort_keys=True).encode()).hexdigest()

    def decide(self, operation: str, side_effect: str, principal: str, scope: str) -> dict[str, Any]:
        matches = [r for r in self.rules if r.operation == operation and (r.side_effect is None or r.side_effect == side_effect)]
        rule = next((r for r in matches if r.decision is Decision.DENY), matches[0] if matches else None)
        decision = rule.decision if rule else Decision.DENY
        return {"policy_bundle_hash": self.bundle_hash, "decision": decision, "rule_ids": [rule.rule_id] if rule else [], "principal": principal, "scope": scope, "evaluated_at": datetime.now(timezone.utc).isoformat()}
