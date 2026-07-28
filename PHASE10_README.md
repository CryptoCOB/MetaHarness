# Phase 10 — Live Cognitive Validation

**Status:** Ready to begin (infrastructure complete)
**Prerequisite:** Instrumented Ornith shadow runtime (port :12350 or in-process)
**Production:** GGUF on :12349 (unchanged)

## Port Architecture

```
:12349 — production GGUF (Q4_K_M, stable)
    │
    ├── normal response
    └── sampled trajectory (10-15%)
              │
              ▼
:12350 — instrumented shadow runtime (BF16, Transformers/Unsloth)
              │
              ├── hooks → hidden states
              ├── probes → advisory signals
              └── artifacts → storage
```

The instrumented runner is a **separate process**, not a replacement for :12349. It may run in-process (Python model) or as a separate internal endpoint. :12349 remains the stable production source.

## Equivalence Tiers

Do not require identical output between Q4 GGUF and BF16 Unsloth. Quantization and runtime differences legitimately change token selection.

| Comparison | Gate |
|---|---|
| Instrumented disabled vs instrumented enabled | 100% deterministic token agreement |
| Repeated instrumented deterministic runs | 100% agreement |
| GGUF production vs BF16 shadow | Semantic + action agreement only (not token identity) |

For production-vs-shadow, measure:
- retrieval identity
- prompt identity before runtime formatting
- memory-item identity
- tool choice agreement
- tool-argument agreement
- final-answer semantic agreement
- task-success agreement

## Trajectory Provenance Contract

Every real experiment record must include:

```json
{
  "production": {
    "runtime": "llama.cpp",
    "endpoint": "127.0.0.1:12349",
    "model_hash": "...",
    "quantization": "Q4_K_M"
  },
  "shadow": {
    "runtime": "transformers-unsloth",
    "model_hash": "...",
    "dtype": "bfloat16",
    "adapter_hash": "...",
    "tokenizer_hash": "...",
    "chat_template_hash": "..."
  },
  "cognitive_context": {
    "prompt_hash": "...",
    "retrieval_hash": "...",
    "ublt_config_hash": "...",
    "projection_hash": "...",
    "generation_config_hash": "..."
  }
}
```

This prevents wrongly attributing activation differences to UBLT when they actually came from model revision, tokenizer, prompt template, adapter, or generation settings.

## Replay Modes

| Mode | Use |
|---|---|
| Deterministic | Reproducibility, adapter comparison (temperature=0, fixed seed) |
| Teacher-forced | **Highest value for Phase 10.** Feed production token sequence through instrumented model. Minimizes divergence, gives activations corresponding to actual production behavior. |
| Native shadow | Runtime comparison (GGUF vs BF16 behavior, adapter consistency, tool selection divergence) |

## Startup Shape

```python
from metaharness.trajectory.shadow.shadow_runner import ShadowRunner
from metaharness.trajectory.shadow.shadow_coordinator import ShadowCoordinator
from metaharness.experiments.registry import ExperimentRunner

# Separate objects — do not reuse variable names
shadow_runner = ShadowRunner(
    model_path="/models/Ornith-1.0-9B",
    adapter_path="/adapters/ornith-ublt-v0.1",
)
shadow_runner.load_model()
shadow_runner.attach_hooks(num_layers=32)

coordinator = ShadowCoordinator(runner=shadow_runner)
coordinator.start()

experiment_runner = ExperimentRunner()
results = experiment_runner.run_all({
    "data_source": "real-shadow",
    "coordinator": coordinator,
})
```

## Milestones

### 1. Smoke validation corpus (100 cases)
- 25 exact-recall (counterfactual facts only)
- 25 trust-conflict
- 25 tool-use
- 25 recovery

Run through production GGUF, instrumented Unsloth, and deterministic replay.
Verify: retrieval identity, prompt identity, tool agreement, hidden-state artifacts.

### 2. Shadow trajectory collection (500+)
Sampled at 10-15% of production volume. Track distribution quality.

| Category | Minimum |
|---|---|
| Total shadow trajectories | 500 |
| Successful trajectories | 250 |
| Failed trajectories | 100 |
| Memory-grounding cases | 150 |
| Tool-call cases | 100 |
| Recovery cases | 75 |
| Trust-conflict cases | 75 |
| Malicious/irrelevant-memory cases | 50 |
| No-memory controls | 50 |
| Each major failure class | ≥20 where possible |

A collection of 500 mostly exact-recall cases would not adequately validate the system.

### 3. Real A–E experiments
Rerun all 5 experiments against real hidden states **without changing thresholds**.

### 4. Probe recalibration
Split real trajectory corpus:
- 60% probe training
- 20% calibration
- 20% untouched evaluation

Split by `semantic_case_id`, repository, and trajectory family — not randomly by row.
Related branches from the same trajectory must stay in the same split.

### 5. Phase 9D — Advisory validation
Only after A–E pass against real data with ≥500 valid trajectories.

## Data Contamination Prevention

Keep these separate:

```
phase10/frozen_corpus/         # Smoke corpus, immutable
phase10/real_shadow_validation/ # Calibration + evaluation holdout
trajectory/training_candidates/ # QLoRA training candidates
```

Do not allow smoke cases, frozen A–E cases, calibration holdout, or adapter-comparison cases to enter the training mixer.

## Phase 10 Completion Gates

All of the following must pass against **untouched real holdout data**:

| Gate | Requirement |
|---|---|
| Instrumented capture integrity | PASS |
| Real UBLT alignment gain | Positive |
| Memory-grounding AUROC | ≥0.85 |
| Memory-grounding ECE | ≤0.08 |
| Counterfactual consistency | ≥0.90 |
| Early failure prediction | Before execution |
| Adapter promotion rule | PASS |
| Valid shadow trajectories | ≥500 |
| Validation case leakage | 0 |
| Distribution quality | All categories meet minimums |

## Current Maturity

| Layer | Status |
|---|---|
| Architecture | Complete |
| Dataset pipeline | Complete |
| Trajectory learning loop | Complete |
| Hidden-state infrastructure | Complete |
| Shadow runtime | Complete |
| Experiment framework | Complete |
| Framework validation | Complete |
| Scientific validation with real Ornith activations | **Pending** |
| Phase 9D runtime intervention | **Blocked** |

## What exists

```
metaharness/
├── trajectory/shadow/       # Shadow runner, sampler, coordinator, calibration, advisory
├── experiments/             # A–E experiments + registry + framework (validated with sim data)
├── tests/                   # 231 tests (all passing)
├── dataset/output/          # 6,806 V2 dataset records
├── SYSTEM_STATUS.md         # Validated status report
└── PHASE10_README.md        # This file
```
