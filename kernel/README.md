# MetaHarness Kernel

**A standalone, runtime-neutral control-plane kernel for agent systems.** It can integrate with Vanta, Hermes, OpenCode, or any other runtime, but imports none of them and owns no model-specific behaviour.

This is the hardened foundation extracted from the MetaHarness assessment: a versioned event protocol, capability contracts instead of Boolean feature flags, policy evidence, transactional tool state, evidence-tiered validation claims, and differential outcomes.

## What is deliberately real now

| Primitive | Guarantee |
|---|---|
| Canonical events | Append-only, versioned, causally linkable, hash-chained, deterministic replay |
| Capability negotiation | A runtime must meet the required support, scope, version, guarantees, and limits |
| Policy | Deterministic, default-deny decision evidence with a reproducible bundle hash |
| Tools | Explicit lifecycle; non-idempotent work after a crash becomes `INDETERMINATE`, never blind-retried |
| Validation | Typed tier prevents simulation from being marketed as production or scientific proof |
| Differential testing | Normalized outcome comparison weights side-effect divergence highest |
| Web evidence | Provider-neutral search port, allow-list policy, immutable content hashes, and data-only provenance |

## Quick start

```bash
python -m pip install -e .
PYTHONPATH=src python tests/run_tests.py
```

```python
from metaharness_kernel import CapabilityContract, CapabilityMatch, RuntimeManifest, negotiate

required = CapabilityContract(
    "resume", CapabilityMatch.NATIVE,
    scope=frozenset({"conversation", "pending_tool_calls"}),
    guarantees={"idempotent": True},
)
manifest = RuntimeManifest("my-runtime", "2.1", "0.1", 1, 1, capabilities={...})
ok, reasons = negotiate([required], manifest)["resume"]
```

## Integration boundary

Drivers belong outside this package. A driver translates native events to `CanonicalEvent`, exposes a `RuntimeManifest`, and returns `NormalizedOutcome` from conformance runs. The host supplies durable event/tool stores, identity, policy rules, executors, secrets, metrics, and approval UI.

## Internet integration: evidence, not authority

Add a host-owned `SearchAdapter` (commercial search API, internal crawler, browser, or MCP client) and pass it through `collect_web_evidence`. Results are normalized into `WebEvidence`, are hash-addressed, have `instruction_authority="none"`, and can be recorded as a `web.retrieval` canonical event. They cannot create a tool call or alter the policy decision.

Start with `https` only and a domain allow-list for high-stakes work. Prefer primary sources, use two independent sources for material claims, retain retrieval timestamps and content hashes, and expire time-sensitive evidence. The host must separately authorize network access, page fetches, credentials, and every side-effecting action.

The kernel does **not** claim to solve model quality, actual runtime correctness, causal efficacy of interventions, sandboxing, or durable storage by itself. Those require pinned real-runtime conformance, shadow traffic, and interventional trials.

## Next build increments

1. File/SQLite/Postgres `EventStore` ports and snapshots.
2. JSON Schema / Protobuf wire format and compatibility fixtures.
3. Driver conformance lab: lifecycle, streaming, tools, memory, and chaos suite against pinned real runtime versions.
4. Approval broker, tenant identity port, and signed runtime manifests.
5. Stratified shadow sampler and immutable artifact registry for promotion gates.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/ROADMAP.md](docs/ROADMAP.md).
