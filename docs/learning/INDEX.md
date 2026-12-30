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

## Phase P02 | Rust CUDA Host Runtime and Baseline Kernels

| Task | Topic | Status | Lesson File |
|---|---|---|---|
| **P02-T01** | Rust CUDA Driver Host Runtime and Reviewed Vector-Add Kernel | **VERIFIED (LIVE GPU)** | `docs/learning/P02-T01-cuda-driver-runtime-and-vector-add.md` |
| **P02-T02** | Reviewed CUDA Baselines: Elementwise, Softmax, RMSNorm, and SwiGLU | **VERIFIED (LIVE GPU)** | `docs/learning/P02-T02-baseline-kernels-warp-reductions.md` |
| **P02-T03** | Trusted cuBLAS GEMM Baseline and Row-Major vs Column-Major Layouts | **VERIFIED (LIVE GPU)** | `docs/learning/P02-T03-cublas-gemm-and-layouts.md` |
| **P02-T04** | Device Memory Lifecycle, Driver Error Mapping, and Compute Sanitizer Gate | **VERIFIED (LIVE GPU)** | `docs/learning/P02-T04-memory-lifecycle-and-compute-sanitizer.md` |

## Phase P03 | Runtime Compiler and Experiment Artifacts

| Task | Topic | Status | Lesson File |
|---|---|---|---|
| **P03-T01..T04** | Runtime NVRTC Compiler, Typed Templates, Content-Addressed Cache, and Worker Protocol | **VERIFIED (LIVE GPU)** | `docs/learning/P03-T01-nvrtc-compiler-and-ptx-cubin.md` |

## Phase P04 | Independent Correctness Arena

| Task | Topic | Status | Lesson File |
|---|---|---|---|
| **P04-T01..T04** | Independent Correctness Arena, Adversarial Tests, and Negative Fixtures | **VERIFIED (LIVE GPU)** | `docs/learning/P04-T01-independent-correctness-arena.md` |

## Phase P05 | Benchmark Laboratory and Profiler

| Task | Topic | Status | Lesson File |
|---|---|---|---|
| **P05-T01..T04** | Trusted CUDA-Event Microbenchmark Harness and Roofline Profiler | **VERIFIED (LIVE GPU)** | `docs/learning/P05-T01-benchmark-harness-and-roofline.md` |

## Phase P06 | Deterministic Offline Search and Experiment Store

| Task | Topic | Status | Lesson File |
|---|---|---|---|
| **P06-T01** | Deterministic Offline Search (Grid, Random, Evolutionary, Pareto) and Crash-Safe Experiment Store | **VERIFIED (LIVE GPU)** | `docs/learning/P06-T01-offline-search-and-experiment-store.md` |

## Phase P07 | Flagship Fused Ops, Portable Export, FERRUM ABI, and Developer CLI

| Task | Topic | Status | Lesson File |
|---|---|---|---|
| **P07-T01** | Flagship Fused Residual+RMSNorm (`float4`), `kernelx-export` FERRUM ABI, and Full CLI | **VERIFIED (LIVE GPU)** | `docs/learning/P07-T01-fused-ops-cli-and-export.md` |

## Phase P08 | Schema-Checked Proposals, Worker Lease, and Fault-Tolerant Controller

| Task | Topic | Status | Lesson File |
|---|---|---|---|
| **P08-T01** | `kernelx-propose` (Offline + Fail-Closed LLM Schema), `kernelx-worker` Lease, and `kernelx-controller` State Machine | **VERIFIED** | `docs/learning/P08-T01-proposals-worker-and-controller.md` |

## Phase P09 | Tiled GEMM vs cuBLAS, Group-Quantized INT8/INT4 Dequantization, and CUDA Graphs

| Task | Topic | Status | Lesson File |
|---|---|---|---|
| **P09-T01** | `16×16` Tiled SGEMM vs cuBLAS 13, Bit-Exact INT8/INT4 Dequantization, and CUDA Graph Scope | **VERIFIED (LIVE GPU)** | `docs/learning/P09-T01-tiled-gemm-dequant-and-graphs.md` |

## Phase P10 | Tiny SSA IR Lowering and Native Rust GPU Study

| Task | Topic | Status | Lesson File |
|---|---|---|---|
| **P10-T01** | Isolated SSA Elementwise IR (`experiments/mlir/`) & Native Rust GPU Assessment (`experiments/cuda-rust/`) | **VERIFIED (CPU IR) / BLOCKED (Nightly NVPTX)** | `docs/learning/P10-T01-ir-lowering-and-rust-gpu-study.md` |

## Phase P11 | FlashAttention-Style Online Softmax, KernelBench Adapter, and Pareto Study

| Task | Topic | Status | Lesson File |
|---|---|---|---|
| **P11-T01** | FlashAttention Online Softmax (Live RTX 5070), KernelBench Declarative Adapter, and Pareto Trade-Offs | **VERIFIED (LIVE GPU)** | `docs/learning/P11-T01-online-softmax-attention-and-pareto.md` |

## Upcoming Phases

| Phase | Focus | Priority | Status |
|---|---|---|---|
| **P12** | Release engineering, reproducible benchmark report, case study, interview guide & textbook | Mandatory | `IN PROGRESS` |

## Reference Documents

- `AGENTS.md` — Engineering and teaching contract
- `docs/STATUS.md` — Living phase status, verified facts, and blocked capabilities
- `docs/ARCHITECTURE.md` — System architecture and strict crate dependency DAG
- `docs/THREAT_MODEL.md` — Trust boundaries, untrusted candidate risks, and quarantine policy
- `docs/BENCHMARK_PROTOCOL.md` — Numerical and timing honesty standards
- `docs/GLOSSARY.md` — Definitions of all acronyms and GPU/Rust terms
- `docs/adr/` — Architecture Decision Records (`ADR-0001` through `ADR-0003`)
