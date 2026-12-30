# KERNELX Engineering Textbook

**From GPU Hardware Physics to Verified, Self-Tuning CUDA Systems in Rust**

This handbook synthesizes all 12 verified engineering phases (`P00`–`P12`) of KERNELX into one cohesive study guide. Every chapter pairs first-principles hardware/math foundations with exact source files and real RTX 5070 (`sm_120`) measurements from this repository.

---

## Chapter 1 | Host-to-GPU Reality & Read-Only Hardware Probing (`P00`)
- **Core lesson:** Never assume hardware capabilities, driver versions, or tool availability — probe dynamically and separate verified facts from blocked capabilities.
- **Key concepts:** WDDM vs TCC driver models, CUDA Driver UMD vs Toolkit version skew (`13.4` vs `13.5`), UTF-16LE `wsl.exe` output decoding, SHA-256 content integrity, and privacy redaction (never commit GPU UUIDs or usernames).
- **Code & Lessons:** `crates/kernelx-core/`, `crates/kernelx-hardware/`, `docs/learning/P00-T01..T03`.

## Chapter 2 | Workload Contracts, Checked Strides & `f64` Reference Math (`P01`)
- **Core lesson:** Fix the mathematical contract (shape, injective strides, dtype, accumulation precision, non-finite policy, tolerances) *before* touching a GPU.
- **Key concepts:** Checked byte-span arithmetic (`1 + sum((d_i - 1) * stride_i)`), `f32` accumulation catastrophic loss at $2^{24}$, numerically stable max-shifted softmax, pure-Rust SplitMix64 deterministic fixture generation, and independent PyTorch `float64` cross-checks (`max_abs_err <= 1.83e-8`).
- **Code & Lessons:** `crates/kernelx-workload/`, `python/oracle_reference.py`, `docs/learning/P01-T01..T03`.

## Chapter 3 | Narrow Audited Rust CUDA FFI, Warp Reductions & Compute Sanitizer (`P02`)
- **Core lesson:** Confine `unsafe` CUDA Driver/NVRTC/cuBLAS FFI to one tiny audited crate (`kernelx-cuda`) and enforce ownership, single-thread context confinement (`Rc<CudaContext>`), and event-fenced VRAM lifetime via Rust's type system.
- **Key concepts:** Native `sm_120` CUBIN compilation via `nvrtcGetCUBIN` bypassing PTX JIT skew; zero-copy row-major cuBLAS SGEMM (`C^T = B^T A^T`); warp-shuffle reductions (`__shfl_down_sync`); **why `compute-sanitizer --tool racecheck` caught 140 real WAR shared-memory hazards** that passed all functional accuracy tests.
- **Code & Lessons:** `crates/kernelx-cuda/`, `kernels/cuda/`, `evidence/p02/`, `docs/learning/P02-T01..T04`.

## Chapter 4 | Runtime NVRTC Compilation, Typed Templates & Content-Addressed Caching (`P03`)
- **Core lesson:** Search a bounded, strongly typed parameter space rendered through reviewed templates — never interpolate untrusted free-form strings into CUDA source or compiler flags.
- **Key concepts:** 6-flag NVRTC allowlist, SHA-256 build cache keys over `(source, template_version, arch, nvrtc_version, flags)`, atomic temp+rename cache writes, fail-closed `DigestMismatch` on 1-byte binary corruption, and race-free trailing `__syncthreads()` in every reduction helper.
- **Code & Lessons:** `crates/kernelx-compiler/`, `evidence/p03/`, `docs/learning/P03-T01-nvrtc-compiler-and-ptx-cubin.md`.

## Chapter 5 | Independent Verification Arena & Adversarial Guards (`P04`)
- **Core lesson:** A fast wrong kernel has **no** rankable performance score.
- **Key concepts:** Pre-filling device output buffers with `OUTPUT_SENTINEL = -9.876543e19` to expose silent partial writes, SHA-256 input immutability checks, softmax probability-sum & `[0, 1]` invariants, adversarial distributions (all-zeros, tiny scales, extreme logits `±80`, odd widths like `127` and `8193`), and negative broken-kernel fixtures proving the arena catches every defect class.
- **Code & Lessons:** `crates/kernelx-verify/`, `evidence/p04/`, `docs/learning/P04-T01-independent-correctness-arena.md`.

## Chapter 6 | Trusted CUDA-Event Microbenchmarking & Roofline Analysis (`P05`)
- **Core lesson:** Report kernel-only CUDA-event timing separately from wall-clock and compile time, inspect sample distributions (median, IQR, p95), and never mistake L2-resident bandwidth (`1410 GB/s` at 12 MB) for DRAM bandwidth (`~320–345 GB/s` at 64–168 MB).
- **Key concepts:** Warmup outside timed loop, batched launches amortizing Windows WDDM overhead, interleaved `A, B, B, A` scheduling neutralizing DVFS/thermal drift, `nvidia-smi` thermal/clock snapshots, Roofline ridge point ($\text{AI} = \text{FLOP/byte}$), and Nsight Compute CSV ingestion.
- **Code & Lessons:** `crates/kernelx-bench/`, `crates/kernelx-profile/`, `evidence/p05/`, `docs/learning/P05-T01-benchmark-harness-and-roofline.md`.

## Chapter 7 | Deterministic Offline Search & Crash-Safe Experiment Lineage (`P06`)
- **Core lesson:** Effective autotuning requires deduplication, noise-floor gating, held-out confirmation, and crash-safe persistence — and needs zero CUDA dependencies inside the search engine itself.
- **Key concepts:** Legal space enumeration, canonical SHA-256 genome deduplication, Grid vs Random vs Evolutionary (tournament selection + crossover + elitism), bit-identical SplitMix64 checkpointing, checksummed append-only WAL (`evaluations.jsonl`) with torn-tail crash recovery, SQLite SQL export, and live proof of DVFS DRAM physics (`11001/9001 MHz = 1.222×` vs `1.219×` latency; `softmax 1.083×` held-out win).
- **Code & Lessons:** `crates/kernelx-search/`, `crates/kernelx-store/`, `evidence/p06/`, `docs/learning/P06-T01-offline-search-and-experiment-store.md`.

## Chapter 8 | Flagship Kernel Fusion, Portable FERRUM ABI & Developer CLI (`P07`)
- **Core lesson:** When a kernel already saturates DRAM bandwidth, only **reducing memory traffic via kernel fusion** breaks the hardware ceiling.
- **Key concepts:** Fusing `residual + RMSNorm` eliminates `33.55 MB` of intermediate DRAM traffic (`167.8 → 134.2 MB`, `1.250×` theoretical ceiling) and achieved **`1.223×–1.228×` (`97.9%` of Roofline!)** live on RTX 5070 with runtime-checked 128-bit `float4` loads/stores; versioned `kernelx_ferrum_abi_v1` bundles with fail-closed SHA-256 integrity + clean architecture fallback; complete CLI (`doctor`, `workloads`, `validate`, `run`, `status`, `inspect`, `compare`, `export`, `report`).
- **Code & Lessons:** `crates/kernelx-export/`, `crates/kernelx-cli/`, `kernels/abi/README.md`, `evidence/p07/`, `docs/learning/P07-T01-fused-ops-cli-and-export.md`.

## Chapter 9 | Schema-Checked Proposals, Exclusive GPU Leases & Quarantine Control (`P08`)
- **Core lesson:** Treat every external proposal and untrusted execution outcome as potentially hostile or unstable.
- **Key concepts:** Privacy redaction (`RedactedHardwareContext`), fail-closed `#[serde(deny_unknown_fields)]` JSON parsing (`<= 32 KiB`), kernel-atomic `create_new(true)` cross-process `ExclusiveGpuLease`, strict candidate lifecycle state machine (impossible to skip `Verifying → Benchmarking`), and immediate fatal GPU quarantine halting.
- **Code & Lessons:** `crates/kernelx-propose/`, `crates/kernelx-worker/`, `crates/kernelx-controller/`, `docs/learning/P08-T01-proposals-worker-and-controller.md`.

## Chapter 10 | Compute-Bound Tiled GEMM vs Decode-Bound Quantized Weights (`P09`)
- **Core lesson:** Know which side of the Roofline ridge point you live on — and measure honestly against vendor baselines like cuBLAS 13.
- **Key concepts:** `16×16` shared-memory tiled SGEMM (`1.87 TFLOP/s`) vs cuBLAS 13 (`8.17 TFLOP/s`, `4.37×` gap explained by register micro-tiling and async prefetch), group-quantized INT8 (`4×`) and packed INT4 (`8×`) dequantization (`0.0` bit-exact error at `298 GB/s`), and grid-stride loops preventing `grid_dim_x > 65535` faults.
- **Code & Lessons:** `kernels/cuda/{tiled_gemm,dequant_int8_int4}.cu`, `evidence/p09/`, `docs/learning/P09-T01-tiled-gemm-dequant-and-graphs.md`.

## Chapter 11 | Compiler SSA IR Lowering & Native Rust GPU Trade-Offs (`P10`)
- **Core lesson:** Isolate compiler and toolchain experiments so the production path stays rock-solid while you master compiler internals.
- **Key concepts:** Static Single Assignment (SSA) DAG representation, constant folding, algebraic simplification, `Mul + Add → FMA` fusion, backward-reachability Dead Code Elimination (`12 → 5` nodes with `< 1e-12` `f64` semantic equivalence), CUDA C++ lowering, and honest `BLOCKED_PINNED_TOOLCHAIN` analysis of `nvptx64` vs NVRTC native CUBIN.
- **Code & Lessons:** `experiments/mlir/`, `experiments/cuda-rust/README.md`, `docs/learning/P10-T01-ir-lowering-and-rust-gpu-study.md`.

## Chapter 12 | FlashAttention Online Softmax, KernelBench & Release Engineering (`P11`–`P12`)
- **Core lesson:** Algorithmic reformulation (online softmax) beats hardware memory walls, and reproducible release engineering turns a lab into trustworthy infrastructure.
- **Key concepts:** Single-pass online softmax recurrence eliminating $O(N^2)$ HBM score matrices (`max_err = 1.19e-7`, `2 MB` saved at `N=512`, finite zero all-masked policy), declarative no-Python KernelBench spec adapter, 2D Pareto frontiers, hardened dual-OS CPU CI, fresh-checkout demo scripts, and evidence-backed reporting.
- **Code & Lessons:** `kernels/cuda/flash_attention_small.cu`, `crates/kernelx-workload/src/kernelbench.rs`, `evidence/p11/`, `docs/BENCHMARK_REPORT.md`, `docs/INTERVIEW_GUIDE.md`, `docs/learning/P11-T01..P12-T01`.
