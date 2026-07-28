# MetaHarness — Runtime-Neutral Agent Operating System

**Orchestrate any agent runtime through a unified interface.**

MetaHarness is a persistent control layer that sits above any LLM agent runtime (Vanta, Hermes, OpenCode, OpenClaw, etc.), learning how each backend behaves so you can operate any runtime through a single canonical interface.

```
Vanta owns cognition and memory.
MetaHarness owns orchestration and translation.
Drivers own runtime-specific mechanics.
Backends execute turns.
Policy remains host-controlled.
```

## Quick Start

```python
from metaharness import MetaHarness

harness = MetaHarness()
session = await harness.create_session()
```

## Architecture

```
Application / UI
       │
       ▼
┌──────────────────┐
│   MetaHarness     │
│  ┌──────────────┐ │
│  │Capability    │ │
│  │Graph         │ │
│  └──────┬───────┘ │
│  ┌──────▼───────┐ │
│  │Runtime       │ │
│  │Router         │ │
│  └──────┬───────┘ │
│  ┌──────▼───────┐ │
│  │Driver        │ │
│  └──────────────┘ │
└──────┬───────────┘
       │
       ▼
 Backend Runtime
```

## Drivers

| Driver | Runtime | Status |
|--------|---------|--------|
| Vanta Native | Vanta cognitive pipeline | Alpha |
| Hermes | Hermes agent framework | Alpha |
| OpenCode | OpenCode CLI | Alpha |
| OpenClaw | OpenClaw skill system | Alpha |

## Capabilities

Sessions, resume, streaming, tool calls (parallel), approvals, memory hooks, planning, code execution, and multi-turn — all through a canonical schema.

## License

MIT
