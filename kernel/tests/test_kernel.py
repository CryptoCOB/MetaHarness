from metaharness_kernel.capabilities import CapabilityContract, CapabilityMatch, RuntimeManifest, negotiate
from metaharness_kernel.differential import NormalizedOutcome, compare
from metaharness_kernel.events import CanonicalEvent, EventStore
from metaharness_kernel.policy import Decision, PolicyKernel, PolicyRule
from metaharness_kernel.tools import SideEffect, ToolLedger, ToolPhase, ToolTransaction
from metaharness_kernel.validation import ValidationClaim, ValidationTier
from metaharness_kernel.web_evidence import SearchHit, SourceTier, WebRetrievalPolicy, collect_web_evidence, evidence_event_payload


def test_capability_negotiation_rejects_semantic_lie():
    required = CapabilityContract("resume", CapabilityMatch.NATIVE, scope=frozenset({"pending_tools"}), guarantees={"idempotent": True})
    advertised = CapabilityContract("resume", CapabilityMatch.EMULATED, scope=frozenset({"conversation"}))
    manifest = RuntimeManifest("demo", "1", "1", 1, 1, {"resume": advertised})
    allowed, reasons = negotiate([required], manifest)["resume"]
    assert not allowed and "support" in reasons[0]


def test_event_log_is_tamper_evident_and_replayable():
    store = EventStore()
    store.append(CanonicalEvent(1, "s", None, "session.started", {}, 0))
    store.append(CanonicalEvent(1, "s", "t", "turn.started", {}, 1))
    store.append(CanonicalEvent(1, "s", "t", "text.final", {"text": "alive"}, 2))
    assert store.verify()
    state = store.replay()
    assert (state.status, state.turns, state.final_text) == ("active", 1, "alive")


def test_event_sequence_cannot_be_gapped():
    store = EventStore()
    try: store.append(CanonicalEvent(1, "s", None, "x", {}, 2))
    except ValueError: pass
    else: raise AssertionError("gapped event should fail")


def test_policy_is_explicit_and_defaults_deny():
    kernel = PolicyKernel([PolicyRule("email.approval", "email.send", Decision.REQUIRE_APPROVAL)])
    assert kernel.decide("email.send", "non_idempotent_write", "u", "tenant")["decision"] == Decision.REQUIRE_APPROVAL
    assert kernel.decide("shell.exec", "irreversible", "u", "tenant")["decision"] == Decision.DENY


def test_non_idempotent_crash_becomes_indeterminate_not_retried():
    ledger = ToolLedger()
    tx = ledger.begin(ToolTransaction("unique", "email.send", SideEffect.NON_IDEMPOTENT_WRITE))
    tx.transition(ToolPhase.AUTHORIZED); tx.transition(ToolPhase.DISPATCHED)
    assert ledger.recover("unique").phase is ToolPhase.INDETERMINATE
    assert ledger.begin(ToolTransaction("unique", "email.send", SideEffect.NON_IDEMPOTENT_WRITE)) is tx


def test_differential_comparison_prioritizes_side_effects():
    left = NormalizedOutcome(("final",), (("search", "{}"),), "ok", ("none",))
    right = NormalizedOutcome(("final",), (("search", "{}"),), "ok", ("email_sent",))
    divergence = compare(left, right)
    assert divergence.side_effects == 1.0 and divergence.score == 0.45


def test_validation_claim_cannot_be_ambiguous():
    claim = ValidationClaim("probe", ValidationTier.SIMULATION_VALIDATED, "hash", ("simulator-v2",), 100, 20, {"ece": .03}, ("artifact.json",), ("no production shadow",))
    assert "SIMULATION_VALIDATED" in claim.display()


def test_web_evidence_is_untrusted_hashed_and_domain_filtered():
    class FakeSearch:
        provider_id = "fixture-search"
        def search(self, query, *, max_results):
            assert query == "MCP security" and max_results == 3
            return [
                SearchHit("https://spec.example.org/mcp?x=1#ignore", "Spec", "facts", source_tier=SourceTier.PRIMARY),
                SearchHit("http://evil.example.org/no", "No", source_tier=SourceTier.PRIMARY),
            ]
    items = collect_web_evidence(FakeSearch(), " MCP   security ", WebRetrievalPolicy(allowed_domains=frozenset({"spec.example.org"}), max_results=3))
    assert len(items) == 1 and items[0].untrusted and items[0].instruction_authority == "none"
    assert items[0].url == "https://spec.example.org/mcp?x=1" and len(items[0].content_hash) == 64
    assert evidence_event_payload(items)["instruction_authority"] == "none"
