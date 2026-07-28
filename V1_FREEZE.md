# MetaHarness v1.0.0-rc1 — Freeze Declaration

**Date:** 2026-07-12
**Status:** Engineering complete, awaiting scientific validation.

## Freeze scope

Everything below is frozen. Bug fixes only. No feature work until Phase 10 produces real activation evidence.

```
metaharness/
├── core/                    ✓ Frozen (HIR schemas, policy lattice, session state,
│                              schema registry, Bayesian capabilities)
├── dataset/                 ✓ Frozen (generator v2, renderer v2, validators,
│                              pipeline v2, 6,806-record output)
├── trajectory/              ✓ Frozen (collector, evaluator, compiler, mixer,
│                              adapter manager)
├── trajectory/shadow/       ✓ Frozen (runner, sampler, coordinator, calibration,
│                              advisory engine, probes, hooks, storage)
├── experiments/             ✓ Frozen (A–E experiments, registry, base framework)
├── ublt/                    ✓ Frozen (memory hooks, effectiveness analyzer)
├── tests/                   ✓ Frozen (231 tests, all passing)
├── docs/wiki/               ✓ Frozen (architecture docs)
├── SYSTEM_STATUS.md         ✓ Frozen (validated status)
├── PHASE10_README.md        ✓ Frozen (Phase 10 plan)
└── PHASE10_BLOCKING.md      ✓ Frozen (blocking state)
```

## Immutable version record

| Component | Hash |
|---|---|
| HIR schema | `vanta.hir.v1` |
| Dataset (6,806 records) | SHA-256: `50b3aad77d0eeb6d8e1d5eb20b57019bbcb18ac513c65d2b8bb9e3985955ab2b` |
| Experiment framework | 5/5 passing (simulated) |
| Smoke corpus (100 cases) | 100/100 passed on :12349 |
| Tests | 231/231 passing |
| Generator seed | 42 |
| Sampler seed | 42 |

## Technology Readiness

| Layer | Status |
|---|---|
| Core architecture | ✅ Complete |
| Dataset generation | ✅ Complete |
| Trajectory learning | ✅ Complete |
| QLoRA pipeline | ✅ Complete |
| Hidden-state capture infrastructure | ✅ Complete |
| Shadow runtime framework | ✅ Complete |
| Scientific methodology | ✅ Defined |
| Live instrumented validation | ⏳ Waiting on BF16 runtime |

**Status:** Scientifically validation-ready. Not yet scientifically validated.

## What changes now

The work transitions from software engineering to systems research.

| Before | After |
|---|---|
| "Can we build it?" | "Does it actually work?" |
| Simulated validation | Real activation evidence |
| Feature development | Hypothesis testing |
| Infrastructure decisions | Evidence-driven decisions |
| Adding capabilities | Analyzing measurements |

## What opens after Phase 10

- Phase 9D — Advisory intervention (requires scientific validation)
- Phase 10.5 — Representation stability analysis (requires baseline activations)
- Phase 11 — NAS against real scored trajectories
- Phase 12 — Cross-model trajectory sharing

All blocked on the BF16 instrumented runtime.

## Immediate next action

Bring up :12350 with the instrumented Ornith BF16 runner.
Run the 100-case smoke corpus through teacher-forced replay.
Collect the first real hidden-state artifacts.
Spend several days analyzing results before any architectural changes.
