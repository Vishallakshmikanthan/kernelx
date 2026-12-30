# KERNELX Project Status

**Last updated:** 2026-12-31  
**Current phase:** **ALL 12 PHASES (`P00`–`P12`) COMPLETE & VERIFIED**  
**Execution mode verified:** `real_gpu` (NVIDIA GeForce RTX 5070 Laptop GPU, `sm_120`, Driver `616.56` / CUDA UMD `13.4`, NVRTC/cuBLAS `13.5`, Compute Sanitizer `2026.4.0`)

---

## Complete Phase Verification Matrix (`P00`–`P12`)

| Phase | Scope | Status | Primary Evidence & Artifacts |
|---|---|---|---|
| **P00** | Read-only `doctor`, 15-crate foundation (`kernelx-core`, `kernelx-hardware`), schemas, threat model, fixtures, CI | **VERIFIED** | `crates/kernelx-{core,hardware,cli}/`, `schemas/`, `tests/fixtures/`, `evidence/p00/`, `docs/learning/P00-T01..T03` |
| **P01** | Workload contracts (`TensorMeta`, strict YAML/JSON), `f64` CPU references, PyTorch `float64` cross-check, registry & fixtures | **VERIFIED** | `crates/kernelx-workload/`, `python/oracle_reference.py`, `evidence/p01/pytorch_oracle_crosscheck.json`, `docs/learning/P01-T01..T03` |
| **P02** | Audited Rust CUDA runtime, native `sm_120` CUBIN, 5 baseline kernels, cuBLAS 13 SGEMM, 4-tool Compute Sanitizer gate | **VERIFIED (LIVE GPU)** | `crates/kernelx-cuda/`, `kernels/cuda/`, `evidence/p02/` (`0 errors / 0 hazards` after fixing 140 `racecheck` WAR hazards), `docs/learning/P02-T01..T04` |
| **P03** | NVRTC runtime compiler, typed templates (`WarpShuffle`/`SharedTree`/`float4`), 6-flag allowlist, SHA-256 atomic cache | **VERIFIED (LIVE GPU)** | `crates/kernelx-compiler/`, `evidence/p03/p03_compiler_gpu.txt`, `docs/learning/P03-T01-nvrtc-compiler-and-ptx-cubin.md` |
| **P04** | Independent correctness arena (`OUTPUT_SENTINEL`, immutability, adversarial cases, 5 negative broken-kernel fixtures) | **VERIFIED (LIVE GPU)** | `crates/kernelx-verify/`, `evidence/p04/p04_verify_arena.txt`, `docs/learning/P04-T01-independent-correctness-arena.md` |
| **P05** | Trusted CUDA-event microbenchmark harness (100 samples, interleaved A/B, thermal telemetry) & Roofline/NCU profiler | **VERIFIED (LIVE GPU)** | `crates/kernelx-bench/`, `crates/kernelx-profile/`, `evidence/p05/rtx5070_benchmark_suite.json`, `docs/learning/P05-T01-benchmark-harness-and-roofline.md` |
| **P06** | CUDA-free deterministic offline search (`Grid`/`Random`/`Evolutionary`/Pareto) & crash-safe WAL/SQLite-export store | **VERIFIED (LIVE GPU)** | `crates/kernelx-{search,store}/`, `evidence/p06/rtx5070_search_comparison.json` (`softmax 1.083×` held-out win; DVFS DRAM proof), `docs/learning/P06-T01` |
| **P07** | **Flagship** fused `residual+RMSNorm` (`float4`), `kernelx-export` FERRUM ABI v1, full developer CLI (`run`/`status`/`inspect`/`compare`/`export`/`report`) | **VERIFIED (LIVE GPU)** | `crates/kernelx-{export,cli}/`, `kernels/abi/README.md`, `evidence/p07/` (**`1.223×–1.228×`** = 97.9% Roofline ceiling; live CUBIN ABI verified), `docs/learning/P07-T01` |
| **P08** | Provider-independent proposal schemas (`kernelx-propose`), RAII exclusive GPU lease (`kernelx-worker`), state machine & quarantine (`kernelx-controller`) | **VERIFIED** | `crates/kernelx-{propose,worker,controller}/` (all 15 core DAG crates complete), `docs/learning/P08-T01` |
| **P09** | `16×16` tiled SGEMM vs cuBLAS 13 (`1.87` vs `8.17 TFLOP/s`), bit-exact INT8/INT4 dequantization (`298 GB/s`), CUDA Graph scope | **VERIFIED (LIVE GPU)** | `kernels/cuda/{tiled_gemm,dequant_int8_int4}.cu`, `evidence/p09/rtx5070_gemm_dequant_study.json`, `docs/learning/P09-T01` |
| **P10** | Isolated SSA elementwise IR optimizer/CUDA lowering (`experiments/mlir/`) & honest native Rust GPU assessment | **VERIFIED (IR) / BLOCKED (NVPTX)** | `experiments/mlir/` (`12→5` nodes, `f64` equivalence), `experiments/cuda-rust/README.md`, `docs/learning/P10-T01` |
| **P11** | FlashAttention-style online softmax (`max_err = 1.19e-7`, `2 MB` HBM avoided), declarative KernelBench adapter, 2D Pareto archive | **VERIFIED (LIVE GPU)** | `kernels/cuda/flash_attention_small.cu`, `workloads/kernelbench_rmsnorm_l1.json`, `evidence/p11/rtx5070_attention_and_pareto.json`, `docs/learning/P11-T01` |
| **P12** | Hardened dual-OS CI, reproducible `demo.ps1`/`demo.sh`, `BENCHMARK_REPORT.md`, `INTERVIEW_GUIDE.md`, `TEXTBOOK.md` | **VERIFIED** | `.github/workflows/ci.yml`, `scripts/demo.{ps1,sh}`, `benchmarks/rtx5070_release_results.json`, `docs/{BENCHMARK_REPORT,INTERVIEW_GUIDE,TEXTBOOK}.md`, `docs/learning/P12-T01` |

---

## Explicitly Blocked / Out-of-Scope Capabilities (Honest Disclosure)

| Capability | Status | Reason |
|---|---|---|
| `nsight_compute_hardware_counters` | **BLOCKED (Admin)** | Windows GPU performance counters require elevated Administrator privileges; NCU CSV parser & Roofline classifier are verified offline. |
| `cutlass_fp8_sdk` | **BLOCKED (External SDK)** | CUTLASS C++ headers are not installed in this offline workspace; dense Tensor Core/FP32 GEMM baseline verified via cuBLAS 13. |
| `native_rust_gpu_nvptx64` | **BLOCKED (Pinned Toolchain)** | Workspace pins stable `rustc 1.101.0`; nightly NVPTX/NVVM backends intentionally kept out of the stable path (`experiments/cuda-rust/README.md`). |
| `paid_external_llm_api_calls` | **DISABLED BY GUARDRAIL** | Default offline deterministic proposer + fail-closed mock LLM JSON schema validation verified in `kernelx-propose` with zero spending. |

## Hardware Probed Live

- **Host:** Windows 11 x86_64 (WDDM), Intel Core Ultra 7 255HX (20 logical cores), 32,189 MiB RAM.
- **GPU:** NVIDIA GeForce RTX 5070 Laptop GPU, compute capability `12.0` (`sm_120`), 36 SMs, warp size 32, 8,151 MiB VRAM, Driver `616.56` (CUDA UMD `13.4`), Toolkit `13.5`.
- **Rust Toolchain:** `rustc 1.101.0`, `cargo 1.101.0`, `rustfmt 1.12.0`, `clippy 0.1.101` (pinned in `rust-toolchain.toml` + `Cargo.lock`).
