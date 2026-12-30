# KERNELX Learning Index

Every numbered engineering task has a 14-section lesson written *before* coding (`PLANNED`) and updated with real symbols, command evidence, trade-offs, interview questions, and hands-on exercises after verification (`VERIFIED` or `BLOCKED`).

> **Master Syntheses (Phase P12):**
> - **Complete 12-Chapter Engineering Handbook:** `docs/TEXTBOOK.md`
> - **Systems & GPU Interview Guide (Pitches + 25 Q&As):** `docs/INTERVIEW_GUIDE.md`
> - **Reproducible Benchmark Report & 4 Case Studies:** `docs/BENCHMARK_REPORT.md`

## Phase P00 | Environment and Engineering Foundations

| Task | Topic | Status | Lesson File |
|---|---|---|---|
| **P00-T01** | Environment Probe, GPU Execution Model, and CPU-Safe Doctor | **VERIFIED** (CPU probe) | `docs/learning/P00-T01-environment-and-doctor.md` |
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

## Phase P03–P05 | Runtime Compiler, Correctness Arena, Benchmarks & Profiler

| Task | Topic | Status | Lesson File |
|---|---|---|---|
| **P03-T01..T04** | Runtime NVRTC Compiler, Typed Templates, Content-Addressed Cache, and Worker Protocol | **VERIFIED (LIVE GPU)** | `docs/learning/P03-T01-nvrtc-compiler-and-ptx-cubin.md` |
| **P04-T01..T04** | Independent Correctness Arena, Adversarial Tests, and Negative Fixtures | **VERIFIED (LIVE GPU)** | `docs/learning/P04-T01-independent-correctness-arena.md` |
| **P05-T01..T04** | Trusted CUDA-Event Microbenchmark Harness and Roofline Profiler | **VERIFIED (LIVE GPU)** | `docs/learning/P05-T01-benchmark-harness-and-roofline.md` |

## Phase P06–P08 | Offline Search, Flagship Fusion & Export, Proposals & Controller

| Task | Topic | Status | Lesson File |
|---|---|---|---|
| **P06-T01** | Deterministic Offline Search (Grid, Random, Evolutionary, Pareto) and Crash-Safe Experiment Store | **VERIFIED (LIVE GPU)** | `docs/learning/P06-T01-offline-search-and-experiment-store.md` |
| **P07-T01** | Flagship Fused Residual+RMSNorm (`float4`), `kernelx-export` FERRUM ABI, and Full CLI | **VERIFIED (LIVE GPU)** | `docs/learning/P07-T01-fused-ops-cli-and-export.md` |
| **P08-T01** | `kernelx-propose` (Offline + Fail-Closed LLM Schema), `kernelx-worker` Lease, and `kernelx-controller` State Machine | **VERIFIED** | `docs/learning/P08-T01-proposals-worker-and-controller.md` |

## Phase P09–P11 | Research Extensions (GEMM, Dequant, SSA IR, FlashAttention, KernelBench)

| Task | Topic | Status | Lesson File |
|---|---|---|---|
| **P09-T01** | `16×16` Tiled SGEMM vs cuBLAS 13, Bit-Exact INT8/INT4 Dequantization, and CUDA Graph Scope | **VERIFIED (LIVE GPU)** | `docs/learning/P09-T01-tiled-gemm-dequant-and-graphs.md` |
| **P10-T01** | Isolated SSA Elementwise IR (`experiments/mlir/`) & Native Rust GPU Assessment (`experiments/cuda-rust/`) | **VERIFIED (IR) / BLOCKED (NVPTX)** | `docs/learning/P10-T01-ir-lowering-and-rust-gpu-study.md` |
| **P11-T01** | FlashAttention Online Softmax (Live RTX 5070), KernelBench Declarative Adapter, and Pareto Trade-Offs | **VERIFIED (LIVE GPU)** | `docs/learning/P11-T01-online-softmax-attention-and-pareto.md` |

## Phase P12 | Release Engineering, Reproducible Report & Textbook

| Task | Topic | Status | Lesson File |
|---|---|---|---|
| **P12-T01** | Hardened CI, Fresh-Checkout Demo Scripts, Reproducible Benchmark Report, Interview Guide & Textbook | **VERIFIED (ALL 12 PHASES COMPLETE)** | `docs/learning/P12-T01-release-engineering-and-case-study.md` |

## Reference Documents

- `AGENTS.md` — Engineering and teaching contract
- `docs/STATUS.md` — Complete phase/task verification tracker and blocked items
- `docs/ARCHITECTURE.md` — Complete 15-crate DAG and trust boundaries
- `docs/BENCHMARK_REPORT.md` — Full RTX 5070 measurements and 4 engineering case studies
- `docs/INTERVIEW_GUIDE.md` — Project pitches + 25 technical Q&As
- `docs/TEXTBOOK.md` — Consolidated 12-chapter GPU/Rust engineering textbook
- `docs/THREAT_MODEL.md` — Trust boundaries, untrusted candidate risks, and quarantine policy
- `docs/BENCHMARK_PROTOCOL.md` — Numerical and timing honesty standards
- `docs/GLOSSARY.md` — Definitions of all acronyms and GPU/Rust terms
- `docs/adr/` — Architecture Decision Records (`ADR-0001` through `ADR-0003`)
