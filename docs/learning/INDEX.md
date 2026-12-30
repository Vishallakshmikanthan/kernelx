# KERNELX Learning Index

Every numbered engineering task has a 14-section lesson written *before* coding (`PLANNED`) and updated with real symbols, command evidence, trade-offs, interview questions, and hands-on exercises after verification (`VERIFIED` or `BLOCKED`).

## Phase P00 | Environment and Engineering Foundations

| Task | Topic | Status | Lesson File |
|---|---|---|---|
| **P00-T01** | Environment Probe, GPU Execution Model, and CPU-Safe Doctor | **VERIFIED** (CPU probe; live GPU execution `BLOCKED`) | `docs/learning/P00-T01-environment-and-doctor.md` |
| **P00-T02** | Modular Cargo Workspace, Typed Errors, Checked Limits, and CI | **VERIFIED** | `docs/learning/P00-T02-workspace-errors-and-ci.md` |
| **P00-T03** | Benchmark Schemas, Evidence Tracking, Threat Model, and Deterministic Fixtures | **VERIFIED** | `docs/learning/P00-T03-schemas-threat-model-and-fixtures.md` |

## Phase P01 | Workload Contract and Reference Mathematics

| Task | Topic | Status | Lesson File |
|---|---|---|---|
| **P01-T01** | Workload Schema and Validated Tensor Metadata | **VERIFIED** | `docs/learning/P01-T01-workload-schema-and-tensor-metadata.md` |
| **P01-T02** | Independent CPU Reference Mathematics & Oracle Cross-Check | **VERIFIED** | `docs/learning/P01-T02-cpu-reference-mathematics.md` |
| **P01-T03** | Workload Registry, Deterministic Fixture Generator & Tolerance Policy | **VERIFIED** | `docs/learning/P01-T03-registry-fixtures-and-tolerances.md` |

## Upcoming Phases

| Phase | Focus | Priority | Status |
|---|---|---|---|
| **P02** | Rust CUDA host runtime, vector-add, elementwise, softmax, RMSNorm baselines, sanitizer | Mandatory | `BLOCKED` (requires P01 + GPU driver/toolkit verification) |
| **P03** | NVRTC runtime compiler, typed templates, content-addressed cache, compile workers | Mandatory | `BLOCKED` |
| **P04** | Independent correctness arena, randomized/adversarial tests, PyTorch oracle, sanitizer gate | Mandatory | `BLOCKED` |
| **P05** | Trusted CUDA-event benchmark harness, baseline comparison, Nsight/roofline analysis | Mandatory | `BLOCKED` |
| **P06** | Deterministic offline search (grid, random, evolutionary) with SQLite lineage & resume | Mandatory | `PLANNED` |
| **P07** | Fused ops, vectorization/warp reductions, developer CLI, export manifest, FERRUM ABI test | Mandatory (Flagship) | `PLANNED` |
| **P08–P11** | Optional LLM proposals, Tensor Cores/low-precision, native Rust GPU, FlashAttention/KernelBench | Optional Research | `PLANNED` |
| **P12** | Release engineering, reproducible benchmark report, case study, interview guide & textbook | Mandatory | `PLANNED` |

## Reference Documents

- `AGENTS.md` — Engineering and teaching contract
- `docs/STATUS.md` — Living phase status, verified facts, and blocked capabilities
- `docs/ARCHITECTURE.md` — System architecture and strict crate dependency DAG
- `docs/THREAT_MODEL.md` — Trust boundaries, untrusted candidate risks, and quarantine policy
- `docs/BENCHMARK_PROTOCOL.md` — Numerical and timing honesty standards
- `docs/GLOSSARY.md` — Definitions of all acronyms and GPU/Rust terms
- `docs/adr/` — Architecture Decision Records (`ADR-0001` through `ADR-0003`)
