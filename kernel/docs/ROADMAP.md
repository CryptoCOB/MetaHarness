# Evidence-first roadmap

| Phase | Deliverable | Exit evidence |
|---|---|---|
| 0 | Typed validation claims | No dashboard can emit an un-tiered “passed” claim |
| 1 | Wire protocol | Cross-language serialization + backward/forward fixtures |
| 2 | Capability negotiation | Native/emulated/unsupported matrix passes per driver |
| 3 | Durable session store | Crash/replay and tamper tests against SQLite/Postgres |
| 4 | Transaction broker | At-most-once / indeterminate recovery tests for every side-effect class |
| 5 | Conformance laboratory | Pinned driver × runtime × OS matrix run against real versions |
| 6 | Differential + chaos suite | Divergences are classified, triaged, and regression-covered |
| 7 | Stratified shadow collection | Immutable, contamination-controlled trajectory artifacts |
| 8 | Causal intervention trials | Paired randomized trials with holdouts and negative controls |
| 9 | Adaptive routing | Exploration is bounded; no runtime monopoly from confounded historical success |

“Capable” is measured by these gates. “100% proven across every future runtime” is intentionally not a claim this project makes.
