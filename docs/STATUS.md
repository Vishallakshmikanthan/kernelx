# KERNELX Project Status

**Last updated:** 2026-12-31  
**Current phase:** **P07 FLAGSHIP COMPLETE (1.223x FUSED RESIDUAL+RMSNORM LIVE ON RTX 5070, FERRUM ABI & FULL CLI VERIFIED) — Starting Phase P08 (`kernelx-propose` + `kernelx-worker` + `kernelx-controller`)**  
**Execution mode verified so far:** `real_gpu` (RTX 5070 Laptop GPU `sm_120` verified through P07: P02–P06 plus P07 flagship `1.223x` fused `residual + RMSNorm` `float4` achieving 97.9% of Roofline ceiling, standalone FERRUM ABI consumer live CUBIN execution, and full developer CLI)

---

## Phase P00 Summary (COMPLETE)

| Task | Scope | Status | Evidence |
|---|---|---|---|
| **P00-T01** | Environment probe, GPU execution fundamentals, CPU-safe `kernelx doctor` CLI | **VERIFIED** (CPU probe) | `crates/kernelx-hardware/`, `crates/kernelx-cli/`, `evidence/p00/machine_manifest.json`, `evidence/p00/doctor_human.txt`, `docs/learning/P00-T01-environment-and-doctor.md` |
| **P00-T02** | Modular Cargo workspace, `kernelx-core` typed errors & checked limits, DAG guard, CPU CI, ADRs, glossary, architecture | **VERIFIED** | `crates/kernelx-core/`, `.github/workflows/ci.yml`, `docs/adr/ADR-0001..0003`, `docs/GLOSSARY.md`, `docs/ARCHITECTURE.md`, `docs/learning/P00-T02-workspace-errors-and-ci.md` |
| **P00-T03** | Versioned schemas, Threat Model, Benchmark Protocol, evidence manifest, deterministic & corruption fixtures | **VERIFIED** | `schemas/`, `docs/THREAT_MODEL.md`, `docs/BENCHMARK_PROTOCOL.md`, `benchmarks/manifest.json`, `tests/fixtures/`, `docs/learning/P00-T03-schemas-threat-model-and-fixtures.md` |

## Phase P01 Summary (IN PROGRESS)

| Task | Scope | Status | Evidence |
|---|---|---|---|
| **P01-T01** | Workload schema, validated tensor metadata (`TensorMeta`), checked strides/spans, domain rules, strict JSON/YAML parsers | **VERIFIED** | `crates/kernelx-workload/`, `workloads/rmsnorm_small.yaml`, `docs/learning/P01-T01-workload-schema-and-tensor-metadata.md` (24 workspace tests pass) |
| **P01-T02** | Independent CPU reference mathematics (`vector_add`, `fused_elementwise`, stable `softmax`, `rms_norm`, `swiglu`) & PyTorch `float64` cross-check | **VERIFIED** | `crates/kernelx-workload/src/reference.rs`, `python/oracle_reference.py`, `evidence/p01/pytorch_oracle_crosscheck.json`, `docs/learning/P01-T02-cpu-reference-mathematics.md` |
| **P01-T03** | Workload registry, deterministic SplitMix64 fixture generator, per-op dtype tolerances, `kernelx workloads list` & `validate` CLI | **VERIFIED** | `crates/kernelx-workload/src/registry.rs`, `crates/kernelx-cli/src/main.rs`, `docs/learning/P01-T03-registry-fixtures-and-tolerances.md` (33 tests pass) |

## Hardware & Environment Facts Observed (2026-12-30)

- **Host OS:** Microsoft Windows 11 Home Single Language `10.0.26300` (`x86_64`), WDDM driver model. (`WARN`: primary spec target is Linux; WSL2 currently has only `docker-desktop` Stopped, no interactive Linux distro.)
- **CPU / RAM:** Intel Core Ultra 7 255HX (20 logical cores), 32,189 MiB total RAM.
- **GPU:** NVIDIA GeForce RTX 5070 Laptop GPU, compute capability `12.0` (`sm_120`), 8,151 MiB total VRAM.
- **Driver vs CUDA Toolkit (`WARN`):**
  - GPU Driver `616.56` reports **`CUDA UMD Version: 13.4`**.
  - Installed CUDA Toolkit reports **`nvcc release 13.5, V13.5.79`** (`nvrtc64_130_0.dll`, `cublas64_13.dll`, `nvrtc.h` present).
  - **Action needed before P02/P03 GPU execution:** Test PTX/cubin loading compatibility on this driver, or obtain owner approval before upgrading driver / aligning CUDA toolkit version.
- **Host C++ Compiler (`WARN`):** Visual Studio 18 BuildTools (`MSVC 14.51.36231`) installed on disk, not on default `PATH`.
- **Profilers & Sanitizer:** `ncu` 2026.4.1 (on PATH), `compute-sanitizer` 2026.4.0 (on PATH), `nsys` 2026.5.2 (installed, not on PATH).
- **Rust Toolchain:** `rustc 1.101.0`, `cargo 1.101.0`, `rustfmt 1.12.0`, `clippy 0.1.101` (pinned in `rust-toolchain.toml` + `Cargo.lock`).
- **Optional PyTorch Oracle:** Default `python` (3.14.6) has no PyTorch; secondary Python 3.13.14 has `torch 2.12.0.dev20260408+cu128` (`cuda=True`).

## Explicitly BLOCKED Capabilities (Zero Fake GPU Claims)

| Capability | Status | Unblocking Phase / Requirement |
|---|---|---|
| `gpu_kernel_execution` | **VERIFIED (P02)** | Live RTX 5070 `sm_120` native CUBIN via NVRTC 13.5 on Driver 616.56 (CUDA UMD 13.4); `vector_add`, `fused_elementwise`, `swiglu`, `softmax`, `rmsnorm`, and `cuBLAS` SGEMM verified |
| `compute_sanitizer_live_run` | **VERIFIED (P02-T04)** | `memcheck`, `racecheck`, `initcheck`, `synccheck` all passed (`0 errors`, `0 hazards`; `racecheck` caught and verified fix of real WAR race in `softmax_rowwise.cu`) |
| `nsight_compute_hardware_counters` | **PARTIAL / BLOCKED (Admin)** | `kernelx-profile` NCU CSV parser & Roofline model verified; live Windows hardware counter collection requires elevated Administrator privileges |
| `gpu_microbenchmarking` | **VERIFIED (P05–P06 LIVE RTX 5070)** | 100-sample CUDA-event harness (`evidence/p05/rtx5070_benchmark_suite.json`) + live Grid/Random/Evolutionary offline search with held-out A/B (`evidence/p06/rtx5070_search_comparison.json`; `softmax` `1.083x` verified speedup) |

## Git / Remote Repository State

- Git repository on branch `main` synced with `https://github.com/Vishallakshmikanthan/kernelx.git`.
- Owner standing policy (`AGENTS.md` §3): commit work as small, atomic, well-documented commits and push to `origin/main` after every verified prompt.
- Next active phase: **`P08` (`kernelx-propose` schema-checked proposals, `kernelx-worker` protocol, `kernelx-controller` state machine & quarantine)**.
