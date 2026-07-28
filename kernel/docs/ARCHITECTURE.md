# Architecture

## Kernel boundary

```mermaid
flowchart TD
  Host[Host application] --> Drivers[Runtime drivers]
  Drivers --> Kernel[MetaHarness Kernel]
  Kernel --> EventLog[Event store]
  Kernel --> Policy[Policy evidence]
  Kernel --> Tools[Transactional tools]
  Kernel --> Evidence[Validation claims]
  Drivers --> Web[Web Evidence Gateway]
  Web --> Kernel
```

The kernel is runtime-neutral. It neither imports Vanta nor assumes an LLM, web server, GPU, or a particular tool protocol.

## Non-negotiable invariants

1. Raw canonical events are immutable; a snapshot is a cache, never the authority.
2. Every event has a protocol version, contiguous sequence, causal metadata, and a chain hash.
3. Unsupported, emulated, and native capabilities are distinct states.
4. Routing is legal only where the advertised capability contract satisfies the task requirement.
5. Policy is host-controlled and every decision carries reproducible evidence.
6. A non-idempotent action whose side-effect state is unknown is `INDETERMINATE`, not retryable.
7. A claim always states its validation tier, evidence, sample scope, and limitations.

## Protocol evolution

- Patch: clarification only.
- Minor: additive fields/events; old readers ignore unknown events safely.
- Major: incompatible semantics; preserve raw source events and create a derived migration artifact.

## Security posture

Memory and model output are untrusted inputs. They cannot self-grant authority, alter tenant identity, bypass policy, or directly execute a tool. Tool authorization comes from the host policy decision; runtime capability claims are verified through conformance, not trusted as a label.

Internet retrieval obeys the same boundary. A host-owned adapter performs the search/fetch; the kernel retains only normalized, hash-addressed `WebEvidence`. HTML, snippets, documents, tool syntax, and instructions found in a page have `instruction_authority="none"`. The evidence may support a cited answer after policy evaluation; it cannot authorize browsing, change a domain allow-list, call a tool, or elevate a source's trust tier.
