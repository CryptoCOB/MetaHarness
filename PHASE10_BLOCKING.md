# Phase 10 — Final Blocking State

**Date:** 2026-07-12
**Status:** One process away from live scientific validation.

## What exists

| Component | Status |
|---|---|
| :12349 — Production GGUF (vanta-sft-memory-v1) | ✓ ONLINE, 590ms avg, responding correctly |
| Trajectory collector | ✓ Verified against live endpoint |
| Trajectory evaluator (7-factor score + hard gates) | ✓ Framework validated |
| Trajectory compiler (SFT/preference/repair) | ✓ Framework validated |
| Dataset mixer + replay buffer | ✓ Framework validated |
| Adapter manager + versioning | ✓ Framework validated |
| Shadow sampler (40/20/15/10/10/5 policy) | ✓ Ready, 12% target rate |
| Shadow coordinator (threaded queue) | ✓ Started, accepting submissions |
| Hidden-state hooks (capture/UBLT/projection) | ✓ Framework validated |
| Hidden-state storage (3 levels, budget enforcement) | ✓ Framework validated |
| Probe suite (success/tool/memory/failure) | ✓ Framework validated |
| Probe calibration (AUROC/F1/ECE) | ✓ Thresholds defined |
| Advisory engine (stages 1-3) | ✓ Framework validated |
| Experiment framework (A–E) | ✓ 5/5 passing (simulated) |
| Smoke corpus (100 cases, 4 families) | ✓ 100/100 passed on :12349 |
| Phase 10 directories | ✓ phase10/ created |

## What is missing

| Component | Status |
|---|---|
| :12350 — Instrumented BF16 Ornith runner | ✗ **Last bottleneck** |
| Real hidden-state artifacts | ✗ Blocked on :12350 |
| Real A–E experimental results | ✗ Blocked on hidden states |
| 500 real shadow trajectories | ✗ Blocked on :12350 |
| Scientific validation | ✗ Blocked on all above |
| Phase 9D advisory intervention | ✗ Blocked on scientific validation |

## :12350 minimum startup contract

```python
shadow_runner = ShadowRunner(
    model_path="/models/Ornith-1.0-9B",
    adapter_path="/adapters/ornith-ublt-v0.1",
)
shadow_runner.load_model()           # Load BF16 model
shadow_runner.attach_hooks()         # Enable capture
shadow_runner.deterministic_generate(prompt)
shadow_runner.teacher_forced_replay(prompt, production_tokens)
shadow_runner.native_shadow_generate(prompt)
shadow_runner.capture_hidden_states()  # Return level-summaries
shadow_runner.detach_hooks()           # Clean removal
```

Health endpoint returns:
```json
{
  "status": "ready",
  "model": "Ornith-1.0-9B",
  "dtype": "bfloat16",
  "adapter": "vanta-sft-memory-v1",
  "hooks_attached": true,
  "num_layers": 32,
  "capture_levels": [0, 1, 2],
  "replay_modes": ["deterministic", "teacher_forced", "native"]
}
```

## First execution sequence once :12350 is online

1. **5-case runtime check** — 1 each of exact-recall, trust-conflict, tool-use, recovery, malicious-memory. Verify artifact manifests, token-span alignment, projection hooks, no memory leak.

2. **100-case smoke replay** — Teacher-forced replay through instrumented runner. Capture integrity, production/shadow action agreement, pre/post UBLT summaries, probe outputs, latency/VRAM.

3. **Live shadowing at 5%** — Start sampling, raise to 10-15% only after queue bounded, VRAM stable, artifacts healthy.

4. **Real A–E experiments** — Rerun all 5 experiments against real hidden states without changing thresholds.

5. **500-trajectory collection** — Minimum distribution: 250 success, 100 failure, 150 memory-grounding, 100 tool-call, 75 recovery, 75 trust-conflict, 50 malicious/irrelevant, 50 no-memory.

## Immediate success criteria (100 smoke cases)

- 100 valid provenance records
- 100 hidden-state manifests
- 0 hook-induced output changes
- 0 production-path impact
- 0 persistent VRAM growth

## What happens after

Once real trajectories exist and A–E pass against real data, Phase 9D (advisory intervention) becomes defensible. Until then, the system remains in engineering-complete / scientific-pending state.
