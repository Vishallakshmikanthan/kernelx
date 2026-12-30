# KERNELX System Architecture

> **Status (P00–P12 COMPLETE):** All **15 core workspace crates** plus isolated **`experiments/mlir`** SSA IR optimizer are implemented, linted (`clippy -D warnings`), tested (`72` workspace tests + `1` isolated IR test), and verified live on **NVIDIA GeForce RTX 5070 Laptop GPU (`sm_120`)**.

## 1. Core Architectural Principle

KERNELX strictly separates a **trusted, memory-safe Rust control plane** (`unsafe_code = "forbid"` in **14 of 15 crates**) from a **narrow audited CUDA Driver/NVRTC/cuBLAS runtime** (`kernelx-cuda`) and **isolated experimental compiler/language research** (`experiments/`).

```mermaid
flowchart TD
  CLI["kernelx-cli\n(doctor, workloads, validate, run, status, inspect, compare, export, report)"]
  CTRL["kernelx-controller\n(state machine, budgets, quarantine halt)"]
  WORK["kernelx-worker\n(IPC schemas, RAII exclusive GPU lease)"]
  PROP["kernelx-propose\n(offline proposer, redacted fail-closed LLM JSON schema)"]
  SEARCH["kernelx-search\n(Grid/Random/Evolutionary, deduplication, Pareto; ZERO CUDA)"]
  STORE["kernelx-store\n(atomic run/ckpt, checksummed WAL, blobs, SQLite SQL export)"]
  EXP["kernelx-export\n(kernelx_ferrum_abi_v1 bundle & consumer fallback)"]
  PROF["kernelx-profile\n(Roofline classifier & NCU CSV importer)"]
  BENCH["kernelx-bench\n(CUDA-event harness, interleaved A/B, thermal telemetry)"]
  VER["kernelx-verify\n(f64 reference arena, sentinels, immutability, negative fixtures)"]
  COMP["kernelx-compiler\n(typed CUDA templates, 6-flag allowlist, SHA-256 cache)"]
  CUDA["kernelx-cuda\n(narrow audited FFI, Rc<CudaContext>, RAII buffers, cuBLAS)"]
  WK["kernelx-workload\n(TensorMeta, f64 references, fixtures, KernelBench adapter)"]
  HW["kernelx-hardware\n(read-only host/GPU/CUDA/toolchain probe)"]
  CORE["kernelx-core\n(errors, IDs, DType, Shape, limits, SHA-256, schemas; ZERO CUDA/SQL)"]

  CLI --> CORE & HW & WK & CUDA & COMP & VER & BENCH & SEARCH & STORE & EXP
  CTRL --> CORE & PROP & SEARCH & STORE & WORK
  WORK --> CORE & SEARCH
  PROP --> CORE & SEARCH
  BENCH --> CORE & CUDA
  VER --> CORE & CUDA & WK
  COMP --> CORE & CUDA
  PROF --> CORE
  EXP --> CORE
  SEARCH --> CORE
  STORE --> CORE
  CUDA --> CORE
  WK --> CORE
  HW --> CORE
```

## 2. Complete 15-Crate DAG and Safety Boundaries

| Crate | Phase | Role | `unsafe` Policy | CUDA Dep? |
|---|---|---|---|---|
| `kernelx-core` | P00 | Errors, `Shape`/`DType`/`RunId`/`CandidateId`, limits, SHA-256, schemas | `forbid` | **No** (DAG-tested) |
| `kernelx-hardware` | P00 | Read-only host/GPU/CUDA/profiler probe (omits GPU UUIDs/paths) | `forbid` | Optional feature |
| `kernelx-workload` | P01, P11 | Validated `TensorMeta`, strict YAML/JSON, `f64` references, registry, KernelBench adapter | `forbid` | **No** |
| `kernelx-cuda` | P02, P09, P11 | Dynamic `libloading` FFI (`nvcuda`, `nvrtc`, `cublas`), `Rc<CudaContext>`, RAII buffers/events | `deny` (narrow audited FFI with `// SAFETY:` proofs) | **Yes** |
| `kernelx-compiler` | P03, P07 | Typed CUDA templates (`WarpShuffle`/`SharedTree`/`float4`), 6-flag allowlist, SHA-256 cache | `forbid` | Via `kernelx-cuda` |
| `kernelx-verify` | P04, P07 | `OUTPUT_SENTINEL` guards, input immutability, adversarial distributions, negative fixtures | `forbid` | Via `kernelx-cuda` |
| `kernelx-bench` | P05–P11 | CUDA-event timing, median/IQR/p95 stats, interleaved A/B, thermal telemetry | `forbid` | Via `kernelx-cuda` |
| `kernelx-profile` | P05 | Roofline bottleneck classifier & Nsight Compute CSV importer | `forbid` | **No** |
| `kernelx-search` | P06, P11 | Grid/Random/Evolutionary search, deduplication, checkpoints, 2D Pareto archive | `forbid` | **No** (DAG-tested) |
| `kernelx-store` | P06 | Atomic `run.json`/`checkpoint.json`, checksummed WAL with crash recovery, blobs, SQLite SQL | `forbid` | **No** |
| `kernelx-export` | P07 | `kernelx_ferrum_abi_v1` portable bundle exporter & consumer fallback validator | `forbid` | **No** |
| `kernelx-propose` | P08 | Redacted proposal schemas, deterministic offline proposer, fail-closed LLM JSON parser | `forbid` | **No** |
| `kernelx-worker` | P08 | Versioned worker IPC schemas & atomic `create_new` RAII `ExclusiveGpuLease` | `forbid` | **No** |
| `kernelx-controller` | P08 | Candidate lifecycle state machine, budgets, fatal GPU quarantine halt | `forbid` | **No** |
| `kernelx-cli` | P00–P07 | Full developer CLI (`doctor`, `workloads`, `validate`, `run`, `status`, `inspect`, `compare`, `export`, `report`) | `forbid` | Via runtime crates |

## 3. Isolated Experimental Research (`experiments/`)

- `experiments/mlir/`: Standalone zero-dependency Rust crate (`kernelx-tiny-ir`) implementing SSA constant folding, algebraic simplification, `Mul + Add → FMA` fusion, backward-reachability DCE, `f64` semantic verification, and CUDA C++ lowering.
- `experiments/cuda-rust/README.md`: Honest `BLOCKED_PINNED_TOOLCHAIN` evaluation of `nvptx64` / `rustc_codegen_nvvm` vs NVRTC native `sm_120` CUBIN.

## 4. FERRUM Separation Contract

**KERNELX** optimizes and verifies individual GPU operators; **FERRUM** executes language models. Integration flows strictly through versioned, tamper-evident `kernelx_ferrum_abi_v1` bundles (`kernels/abi/README.md`, `crates/kernelx-export/`), failing closed on SHA-256 mismatch and falling back cleanly on architecture/dtype/shape mismatch.
