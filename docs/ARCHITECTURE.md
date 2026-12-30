# KERNELX System Architecture

> **Status (P01-T01):** Control-plane foundations (`kernelx-core`, `kernelx-workload`, `kernelx-hardware`, `kernelx-cli`) are implemented and verified on CPU. CPU reference math (`P01-T02`), GPU execution, runtime compilation, verification arena, benchmarking, and search crates follow in `P01-T02`–`P07`.

## 1. Core Architectural Principle

KERNELX separates a **trusted Rust control plane** from **disposable CUDA compilation and execution workers**.

```mermaid
flowchart TD
  CLI["kernelx-cli\n(doctor, future: validate, run, inspect, compare, export)"]
  CTRL["kernelx-controller [P08 / P06]\n(state machine, budgets, leases, quarantine)"]
  CORE["kernelx-core [P00 VERIFIED]\n(errors, IDs, DType, Shape, limits, SHA-256, schemas)"]
  HW["kernelx-hardware [P00 VERIFIED]\n(read-only host/GPU/CUDA/toolchain probe)"]

  WK["kernelx-workload [P01-T01 VERIFIED]\n(workload contracts, validated TensorMeta, strict JSON/YAML)"]
  SEARCH["kernelx-search [P06]"]
  STORE["kernelx-store [P06]"]
  CUDA["kernelx-cuda [P02]"]
  COMP["kernelx-compiler [P03]"]
  VER["kernelx-verify [P04]"]
  BENCH["kernelx-bench [P05]"]

  CLI --> CORE
  CLI --> HW
  HW --> CORE
  WK --> CORE

  CLI -.-> CTRL
  CTRL -.-> WK & SEARCH & STORE & COMP & VER & BENCH
  SEARCH -.-> CORE
  STORE -.-> CORE
  CUDA -.-> CORE
  COMP -.-> CORE
  VER -.-> CORE
  BENCH -.-> CORE
  VER -.-> CUDA
  BENCH -.-> CUDA
```

Solid arrows show crates implemented and verified in **P00**. Dashed arrows show planned crates in **P01–P08**.

## 2. Implemented P00 Crates and Dependency Rules

| Crate | Role | Allowed Dependencies | Forbidden Dependencies | `unsafe` Policy |
|---|---|---|---|---|
| `kernelx-core` | Typed errors (`KernelxError`), validated `Shape`/`DType`/`RunId`/`CandidateId`, checked `ResourceLimits` & `LaunchDims`, `Sha256Digest`, versioned schemas | `serde`, `serde_json`, `sha2`, `thiserror` | CUDA, NVRTC, NVML, SQLite, Tokio, subprocesses, higher crates | `forbid` |
| `kernelx-workload` | Versioned `WorkloadSpec`, checked contiguous/strided `TensorMeta`, `InputDomain`, and strict JSON/YAML parsers | `kernelx-core`, `serde`, `serde_json` | CUDA, NVRTC, NVML, SQLite, Tokio, subprocesses | `forbid` |
| `kernelx-hardware` | Read-only host/GPU/CUDA/profiler/compiler probe with `ProbeRunner` dependency injection; omits GPU UUIDs/usernames | `kernelx-core`, `serde` | Direct GPU kernel launches, system modification, SQLite | `forbid` (future `cuda` feature isolated) |
| `kernelx-cli` | User-facing CLI (`kernelx doctor [--json]`) with opt-in `cuda` and `experimental` feature gates | `kernelx-core`, `kernelx-hardware`, `clap`, `serde_json` | Raw CUDA FFI, arbitrary shell execution | `forbid` |

## 3. Repository Layout

```text
kernelx/
  AGENTS.md                     # Engineering and teaching contract
  KERNELX_AGENTS.md             # Original kit teaching contract
  KERNELX_IMPLEMENTATION.md     # Full modular specification (P00–P12)
  KERNELX_START_HERE.md         # Onboarding prompts and milestones
  Cargo.toml / Cargo.lock       # Pinned Rust workspace (rustc 1.101.0)
  rust-toolchain.toml           # Pinned toolchain + rustfmt + clippy
  LICENSE / NOTICE              # MIT license and dependency provenance
  crates/
    kernelx-core/               # Verified P00 core types, limits, digests, schemas
    kernelx-hardware/           # Verified P00 read-only capability probe
    kernelx-cli/                # Verified P00 CLI (`kernelx doctor`)
  schemas/                      # Formal JSON Schemas (v1)
  tests/fixtures/               # Deterministic small fixtures + corruption cases
  evidence/p00/                 # Captured real machine manifest & command outputs
  benchmarks/manifest.json      # Honest benchmark registry (0 GPU runs in P00)
  docs/
    STATUS.md                   # Living phase/task verification tracker
    ARCHITECTURE.md             # This document
    THREAT_MODEL.md             # Trust boundaries & GPU execution threat model
    BENCHMARK_PROTOCOL.md       # Numerical & timing honesty protocol
    GLOSSARY.md                 # Shared technical vocabulary
    adr/                        # Architecture Decision Records
    learning/                   # Numbered lessons (Pxx-Tyy) + INDEX.md
  .github/workflows/ci.yml      # CPU-only CI (fmt, clippy, test, doctor smoke)
```

## 4. Separation from FERRUM and Experimental Backends

- **FERRUM** stays in its own repository; any future integration (P07-T05) uses an explicit versioned ABI contract after inspecting FERRUM's actual interface.
- Experimental backends (`experiments/cuda-rust`, `experiments/triton`, `experiments/cutlass`, `experiments/mlir`) remain opt-in and isolated so they can never break the stable CPU/CUDA workspace build.
