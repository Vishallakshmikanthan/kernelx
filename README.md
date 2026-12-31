<div align="center">

<a href="https://kernelx-rust.netlify.app/">
  <img src="docs/media/kernelx-hero-banner.svg" alt="KERNELX — Rust-Native GPU Kernel Discovery, Verification & Optimization Laboratory" width="100%" />
</a>

<br />

[![Launch Website](https://img.shields.io/badge/Launch%20Website-kernelx--rust.netlify.app-D94E1F?style=for-the-badge&logo=netlify&logoColor=white)](https://kernelx-rust.netlify.app/)
[![Companion Project](https://img.shields.io/badge/Project%2001%20%7C%20FERRUM-Vishallakshmikanthan%2Fferrum-0B0D12?style=for-the-badge&logo=github&logoColor=white)](https://github.com/Vishallakshmikanthan/ferrum)
[![Watch Launch Film](https://img.shields.io/badge/Launch%20Film-Watch%20720p%20Showcase-16A34A?style=for-the-badge&logo=youtube&logoColor=white)](#-launch-film)

[![Rust](https://img.shields.io/badge/Rust-1.101.0%20pinned-0B0D12?style=flat-square&logo=rust&logoColor=F7F6F3)](rust-toolchain.toml)
[![CUDA](https://img.shields.io/badge/CUDA-13.5%20%7C%20RTX%205070%20sm__120-76B900?style=flat-square&logo=nvidia&logoColor=white)](docs/BENCHMARK_REPORT.md)
[![Safety](https://img.shields.io/badge/unsafe__code-forbid%20(14%2F15%20crates)-D94E1F?style=flat-square)](docs/ARCHITECTURE.md)
[![Tests](https://img.shields.io/badge/Tests-73%20passed%20%7C%200%20Clippy%20warns-16A34A?style=flat-square)](docs/STATUS.md)
[![Sanitizer](https://img.shields.io/badge/Compute%20Sanitizer-0%20errors%20%7C%200%20hazards-16A34A?style=flat-square)](docs/BENCHMARK_REPORT.md)
[![License](https://img.shields.io/badge/License-MIT-525866?style=flat-square)](LICENSE)

**Rust-native GPU kernel discovery, verification, and optimization laboratory** *(Project 02 in the [FERRUM](https://github.com/Vishallakshmikanthan/ferrum) ecosystem)*

*Zero cloud LLM dependency in core search · `#![forbid(unsafe_code)]` across 14/15 Rust crates · Native `sm_120` NVRTC CUBIN · `1.228×` verified fused speedup (`98.2%` Roofline ceiling)*

[Live Launch Site](https://kernelx-rust.netlify.app/) · [Launch Film](#-launch-film) · [FERRUM Ecosystem](#-how-kernelx--ferrum-work-together) · [Phases P00–P12](#-complete-phase-by-phase-journey-p00p12) · [RTX 5070 Benchmarks](#-live-rtx-5070-sm_120-benchmarks--case-studies) · [Architecture](#-system-architecture--15-crate-dag) · [Laptop Setup](#-step-by-step-laptop-setup) · [CLI Reference](#-developer-cli-reference)

</div>

---

> **Honest Engineering Scope (`P00`–`P12` Complete):** KERNELX is an offline, verification-first GPU kernel optimization laboratory built from first principles in **Rust** and **CUDA C++**. Every latency and error number in this repository was measured live on an **NVIDIA GeForce RTX 5070 Laptop GPU (`sm_120`)** with committed raw JSON evidence in [`evidence/`](evidence/). Where external SDKs or hardware privileges are unavailable (Nsight Compute admin counters, CUTLASS headers, nightly `nvptx64`), those items are explicitly marked **`BLOCKED`** rather than simulated or hidden.

---

## 🎬 Launch Film

KERNELX ships with its own **80.5-second, 13-scene product launch film** built programmatically in **HyperFrames + GSAP** ([`launch-video/`](launch-video/)), featuring alternating architectural-light and obsidian-dark visual worlds, GPU bottleneck radar sweeps, an interactive cursor-driven evolutionary search walkthrough, real RTX 5070 engineering discoveries, and a 3-branch Bezier pipeline reveal.

<div align="center">

[![KERNELX Launch Film — Click to Watch Full 80.5s 720p Showcase Video](docs/media/kernelx-launch-preview.gif)](docs/media/kernelx-launch-showcase.mp4)

**[▶ Click to Watch Full 80.5-Second 720p Showcase Film (`docs/media/kernelx-launch-showcase.mp4`)](docs/media/kernelx-launch-showcase.mp4)** · **[🌐 Open Live Interactive Launch Website (`kernelx-rust.netlify.app`)](https://kernelx-rust.netlify.app/)**

</div>

| Deliverable | Format & Details | Location |
| :--- | :--- | :--- |
| **Live Interactive Launch Website** | Single-file standalone HTML (`index.html`), live GPU memory-wall simulator, animated 6-step laptop setup | [**kernelx-rust.netlify.app**](https://kernelx-rust.netlify.app/) · [`index.html`](index.html) |
| **GitHub Showcase Film (Tracked)** | `1280×720` · `30 fps` · H.264 (`+faststart`, silent web showcase, `3.0 MB`) | [`docs/media/kernelx-launch-showcase.mp4`](docs/media/kernelx-launch-showcase.mp4) |
| **Auto-Playing README Reel** | `760×428` · 12-scene highlight GIF (`2.1 MB`) | [`docs/media/kernelx-launch-preview.gif`](docs/media/kernelx-launch-preview.gif) |
| **Editable HyperFrames Source** | 13 modular HTML/GSAP scenes + Director's `SPEC.md` + `REVIEW.md` (`0` check errors) | [`launch-video/`](launch-video/) |

---

## 🔗 How KERNELX & FERRUM Work Together

To prevent any confusion between the two repositories in this systems ecosystem, **KERNELX** and **FERRUM** have a strict, clean separation of responsibility:

| Project | GitHub Repository | Live Website | What It Owns |
| :--- | :--- | :--- | :--- |
| **Project 01 — FERRUM** | [**`Vishallakshmikanthan/ferrum`**](https://github.com/Vishallakshmikanthan/ferrum) | [vishallakshmikanthan.github.io/ferrum](https://vishallakshmikanthan.github.io/ferrum/) | **Local LLM Inference Runtime** (`v0.1.0`, Rust + CUDA C++, `243` tests, `8/9` crates `#![forbid(unsafe_code)]`, OpenAI-compatible SSE API). Loads weights, tokenizes prompts, manages KV caches, and executes full transformer forward passes end-to-end. |
| **Project 02 — KERNELX** *(this repo)* | [**`Vishallakshmikanthan/kernelx`**](https://github.com/Vishallakshmikanthan/kernelx) | [kernelx-rust.netlify.app](https://kernelx-rust.netlify.app/) | **GPU Kernel Discovery & Verification Lab** (`15` Rust crates, `14/15` `unsafe_code = "forbid"`, `73` tests). Searches, compiles, sanitizes, and benchmarks **individual GPU math operators** (`RMSNorm`, `Softmax`, `Fused Residual+RMSNorm`, `FlashAttention`, `INT4/INT8 Dequant`) and exports verified binary bundles. |

```mermaid
flowchart LR
  subgraph KX["KERNELX (Project 02) · github.com/Vishallakshmikanthan/kernelx"]
    SPEC["Workload Contract\n(YAML/JSON + f64 Oracle)"] --> SRCH["Offline Search\n(Grid / Random / Evolutionary)"]
    SRCH --> COMP["NVRTC Compiler\n(Native sm_120 CUBIN)"]
    COMP --> VER["Verification Arena\n(f64 + Sentinels + 4 Sanitizer Tools)"]
    VER --> BENCH["CUDA-Event A/B Bench\n(100 samples, Median/IQR)"]
    BENCH --> EXP["kernelx-export"]
  end

  EXP -->|"kernelx_ferrum_abi_v1\nmanifest.json + kernel.cu + kernel.cubin + SHA-256"| GATE

  subgraph FM["FERRUM (Project 01) · github.com/Vishallakshmikanthan/ferrum"]
    GATE{"Fail-Closed Check\n1. Verify SHA-256 digests\n2. Check arch / dtype / shape"}
    GATE -->|"Valid & Compatible"| FAST["cuModuleLoadData()\nDispatch Optimized CUBIN"]
    GATE -->|"Arch/Shape Mismatch"| FALL["ConsumerDispatch::FallbackRequired\nRun Trusted FERRUM Baseline"]
    GATE -->|"SHA-256 Tampered"| ERR["Hard Error\nKernelxError::DigestMismatch"]
  end
```

### Why This Separation Matters
1. **Zero implicit coupling:** KERNELX never guesses FERRUM's internal structs or memory layouts. Integration happens strictly over the frozen **`kernelx_ferrum_abi_v1`** C-ABI contract ([`kernels/abi/README.md`](kernels/abi/README.md), [`crates/kernelx-export/`](crates/kernelx-export/)).
2. **Fail-closed security:** Any tampered `.cu` or `.cubin` digest triggers `KernelxError::DigestMismatch` before `cuModuleLoadData` is ever called.
3. **Graceful portability:** If a `sm_120` bundle is handed to an older GPU (e.g., `sm_86`) or an unsupported tensor shape, `kernelx_export::load_and_verify_bundle` returns `ConsumerDispatch::FallbackRequired` so FERRUM seamlessly runs its trusted baseline.
4. **Independent usability:** You can clone and run **KERNELX** completely standalone without FERRUM, and **FERRUM** runs completely standalone without KERNELX.

---

## ⚡ Flagship Result: Breaking the GPU Memory Wall (`1.228×` Live Speedup)

On modern GPUs, elementwise and normalization layers are **DRAM-bandwidth bound**—compute units sit idle waiting on off-chip video memory. Fusing `residual + RMSNorm` with aligned 128-bit `float4` loads keeps the `33.55 MB` intermediate sum tensor inside fast Streaming Multiprocessor (SM) registers instead of writing it to DRAM and immediately re-reading it:

<div align="center">
  <img src="docs/media/kernelx-fusion-animated.svg" alt="Animated comparison of Unfused Baseline (167.8 MB) vs KERNELX Fused float4 (134.2 MB, 1.228x speedup)" width="100%" />
</div>

- **Unfused baseline (`vector_add` + `rms_norm`, `[2048×4096]` FP32):** `167.79 MB` DRAM traffic → **`486.18 µs`** median.
- **KERNELX fused `float4` + evolutionary search:** `134.23 MB` DRAM traffic (`33.55 MB` saved) → **`395.83 µs`** median (**`1.228×` speedup**, `339.1 GB/s`, **`98.2%` of the `1.250×` physical Roofline ceiling**, max error **`1.43e-6`** vs `f64`).

---

## 🗺️ Complete Phase-by-Phase Journey (`P00`–`P12`)

Every phase followed an 8-step engineering and learning discipline: inspect hardware first → write a 14-section technical lesson before coding → write failing TDD tests → implement & explain → run real GPU/CPU checks & record raw evidence → update lesson with interview Q&As and hands-on exercises.

| Phase | Milestone | Status | Key Deliverables & Verified Evidence | Lesson |
| :---: | :--- | :---: | :--- | :--- |
| **P00** | Environment Probe, 15-Crate Foundation & Threat Model | **VERIFIED** | Read-only `kernelx doctor`, `kernelx-core` DAG root, JSON schemas, `THREAT_MODEL.md`, deterministic fixtures, CI | [`P00-T01..T03`](docs/learning/INDEX.md#phase-p00--environment-and-engineering-foundations) |
| **P01** | Workload Contracts, `f64` CPU Math & PyTorch Oracle | **VERIFIED** | `TensorMeta` checked strides, strict YAML/JSON specs, `f64` refs, `python/oracle_reference.py` (`<= 1.83e-8`) | [`P01-T01..T03`](docs/learning/INDEX.md#phase-p01--workload-contract-and-reference-mathematics) |
| **P02** | Audited Rust CUDA Runtime, 5 Baselines & Sanitizer Gate | **LIVE GPU** | `libloading` Driver/cuBLAS FFI, native `sm_120` CUBIN, 5 baselines, 4-tool Compute Sanitizer (`0 errors / 0 hazards`) | [`P02-T01..T04`](docs/learning/INDEX.md#phase-p02--rust-cuda-host-runtime-and-baseline-kernels) |
| **P03** | NVRTC Runtime Compiler, Typed Templates & SHA-256 Cache | **LIVE GPU** | `WarpShuffle`/`SharedTree`/`float4` templates, 6-flag allowlist, atomic content-addressed CUBIN cache | [`P03-T01`](docs/learning/P03-T01-nvrtc-compiler-and-ptx-cubin.md) |
| **P04** | Independent Correctness Arena & Negative Bug Traps | **LIVE GPU** | `OUTPUT_SENTINEL` guards, input immutability, adversarial inputs, 5/5 broken-kernel negative fixtures caught | [`P04-T01`](docs/learning/P04-T01-independent-correctness-arena.md) |
| **P05** | Trusted CUDA-Event Benchmark Harness & Roofline Profiler | **LIVE GPU** | 100-sample interleaved `A, B, B, A` timing, median/IQR/p95, `nvidia-smi` telemetry, Roofline & NCU CSV importer | [`P05-T01`](docs/learning/P05-T01-benchmark-harness-and-roofline.md) |
| **P06** | Deterministic Offline Search & Crash-Safe WAL Store | **LIVE GPU** | CUDA-free Grid/Random/Evolutionary/Pareto search (`softmax 1.083×` win), checksummed WAL + SQLite SQL export | [`P06-T01`](docs/learning/P06-T01-offline-search-and-experiment-store.md) |
| **P07** | **Flagship** Fused `residual+RMSNorm`, FERRUM ABI v1 & CLI | **LIVE GPU** | **`1.223×–1.228×`** (`98.2%` Roofline), `kernelx-export` ABI v1 (`4.77e-7` consumer err), full developer CLI | [`P07-T01`](docs/learning/P07-T01-fused-ops-cli-and-export.md) |
| **P08** | Offline Proposals, RAII GPU Lease & Controller Quarantine | **VERIFIED** | Redacted `kernelx-propose` (+ fail-closed mock LLM schema), atomic `ExclusiveGpuLease`, fatal-error quarantine | [`P08-T01`](docs/learning/P08-T01-proposals-worker-and-controller.md) |
| **P09** | `16×16` Tiled SGEMM vs cuBLAS 13 & Bit-Exact INT8/INT4 | **LIVE GPU** | Honest cuBLAS `4.37×` gap study (`1.87` vs `8.17 TFLOP/s`), bit-exact `0.0` err INT8 (`4×`) & INT4 (`8×`) at `298 GB/s` | [`P09-T01`](docs/learning/P09-T01-tiled-gemm-dequant-and-graphs.md) |
| **P10** | Isolated SSA Elementwise IR & Native Rust GPU Assessment | **IR / BLOCKED** | `experiments/mlir/` (`12→5` nodes, `Mul+Add→FMA`, DCE, CUDA lowering); honest `nvptx64` toolchain block report | [`P10-T01`](docs/learning/P10-T01-ir-lowering-and-rust-gpu-study.md) |
| **P11** | FlashAttention Online Softmax, KernelBench & 2D Pareto | **LIVE GPU** | Single-pass causal FlashAttention (`1.19e-7` err, `2 MB/head` HBM avoided), declarative KernelBench adapter | [`P11-T01`](docs/learning/P11-T01-online-softmax-attention-and-pareto.md) |
| **P12** | Release Engineering, Launch Film, Launch Site & Textbook | **VERIFIED** | Dual-OS CI, `demo.ps1`/`demo.sh`, Benchmark Report, Interview Guide, 12-chapter Textbook, Launch Film & Site | [`P12-T01`](docs/learning/P12-T01-release-engineering-and-case-study.md) |

<details>
<summary><strong>📖 Expand Detailed Breakdown of Every Phase (Phase 00 through Phase 12)</strong></summary>

#### Phase P00 — Environment Probe, Workspace Foundation & Threat Model
- Built read-only `kernelx doctor [--json]` in [`crates/kernelx-hardware/`](crates/kernelx-hardware/) probing CPU, RAM, NVIDIA GPU compute capability, VRAM, CUDA Driver/Toolkit skew, and sanitizer tools while stripping private GPU UUIDs and personal paths.
- Established the 15-crate workspace DAG rooted at [`crates/kernelx-core/`](crates/kernelx-core/) (`unsafe_code = "forbid"`, zero CUDA/SQL deps), JSON schemas in [`schemas/`](schemas/), [`docs/THREAT_MODEL.md`](docs/THREAT_MODEL.md), [`docs/BENCHMARK_PROTOCOL.md`](docs/BENCHMARK_PROTOCOL.md), and deterministic fixtures in [`tests/fixtures/`](tests/fixtures/).

#### Phase P01 — Workload Contracts, Pure-Rust `f64` References & PyTorch Oracle
- Implemented checked `TensorMeta` stride/offset arithmetic and strict YAML/JSON contract parsing in [`crates/kernelx-workload/`](crates/kernelx-workload/) (rejecting unknown fields, zero/overlapping strides, and arithmetic wraparound).
- Built independent pure-Rust `f64`-accumulating reference math (`vector_add`, `fused_elementwise`, max-shifted `softmax`, `rms_norm`, `swiglu`) in [`crates/kernelx-workload/src/reference.rs`](crates/kernelx-workload/src/reference.rs) and cross-checked all fixtures against PyTorch `float64` via [`python/oracle_reference.py`](python/oracle_reference.py) (`max_abs_err <= 1.83e-8`, evidence in [`evidence/p01/pytorch_oracle_crosscheck.json`](evidence/p01/pytorch_oracle_crosscheck.json)).

#### Phase P02 — Audited Rust CUDA Host Runtime, 5 Baselines & 4-Tool Compute Sanitizer
- Built the single narrow audited GPU FFI layer in [`crates/kernelx-cuda/`](crates/kernelx-cuda/) using dynamic `libloading` (`nvcuda`, `nvrtc`, `cublas`), `Rc<CudaContext>`, and RAII device buffers/streams/events with explicit `// SAFETY:` proofs.
- Solved real Driver `13.4` vs Toolkit `13.5` PTX skew by compiling directly to native `sm_120` CUBIN.
- Verified 5 reviewed CUDA baselines in [`kernels/cuda/`](kernels/cuda/) plus cuBLAS 13 SGEMM, and fixed **140 real Write-After-Read (WAR) shared-memory hazards** caught by `compute-sanitizer --tool racecheck` to achieve **`0 errors / 0 hazards`** across `memcheck`, `racecheck`, `initcheck`, and `synccheck`.

#### Phase P03 — NVRTC Runtime Compiler, Typed Templates & Content-Addressed Cache
- Implemented [`crates/kernelx-compiler/`](crates/kernelx-compiler/) rendering audited CUDA C++ templates (`WarpShuffle`, `SharedTree`, scalar vs `float4`, loop unrolling) under a strict 6-flag compiler allowlist.
- Added atomic content-addressed disk caching keyed by SHA-256 of `(source, flags, arch)` with corruption detection.

#### Phase P04 — Independent Correctness Arena & Negative Bug Fixtures
- Built [`crates/kernelx-verify/`](crates/kernelx-verify/) enforcing that no kernel can receive a benchmark score before passing randomized + adversarial inputs (`±1000` extreme logits, subnormals, non-power-of-2 shapes).
- Added `OUTPUT_SENTINEL` unwritten-lane detection, host-side input immutability checks, and **5 intentionally broken negative-test kernels** (wrong math, skipped tail, NaN leak, input mutation, unwritten output) proving the arena rejects every failure class.

#### Phase P05 — Trusted CUDA-Event Benchmark Harness & Roofline Profiler
- Built [`crates/kernelx-bench/`](crates/kernelx-bench/) running 100 hardware CUDA-event samples in interleaved `A, B, B, A` order with median, IQR, p95, noise-floor classification, and live `nvidia-smi` clock/thermal telemetry.
- Built [`crates/kernelx-profile/`](crates/kernelx-profile/) for Roofline memory-vs-compute classification and offline Nsight Compute CSV ingestion.

#### Phase P06 — Deterministic Offline Search & Crash-Safe WAL Experiment Store
- Built CUDA-free [`crates/kernelx-search/`](crates/kernelx-search/) supporting Grid, seeded Random, and Evolutionary strategies with candidate deduplication, checkpoints, and Pareto tracking (delivering a held-out **`1.083×` speedup on `softmax [1024×4096]`** at `794.9 GB/s`).
- Built [`crates/kernelx-store/`](crates/kernelx-store/) with atomic `run.json`/`checkpoint.json`, checksummed Write-Ahead Log (WAL) crash recovery, tamper-detecting blobs, and SQLite SQL export.

#### Phase P07 — Flagship Fused `residual + RMSNorm`, `kernelx_ferrum_abi_v1` & Developer CLI
- Fused `residual + RMSNorm` with aligned `float4` loads, cutting DRAM traffic `167.8 MB → 134.2 MB` for a live **`1.223×–1.228×` speedup (`98.2%` of Roofline ceiling)** verified in [`evidence/p07/rtx5070_flagship_fusion.json`](evidence/p07/rtx5070_flagship_fusion.json).
- Built [`crates/kernelx-export/`](crates/kernelx-export/) and [`kernels/abi/README.md`](kernels/abi/README.md) defining `kernelx_ferrum_abi_v1`, plus the full developer CLI (`doctor`, `workloads`, `validate`, `run`, `status`, `inspect`, `compare`, `export`, `report`) in [`crates/kernelx-cli/`](crates/kernelx-cli/).

#### Phase P08 — Proposals, Exclusive GPU Lease & Controller State Machine
- Completed the remaining 3 workspace crates: [`kernelx-propose`](crates/kernelx-propose/) (deterministic offline proposer + redacted fail-closed LLM JSON schema validator), [`kernelx-worker`](crates/kernelx-worker/) (versioned IPC schemas + atomic `create_new` RAII `ExclusiveGpuLease`), and [`kernelx-controller`](crates/kernelx-controller/) (strict verify-before-bench state machine + fatal GPU quarantine halt).

#### Phase P09 — `16×16` Tiled SGEMM vs cuBLAS 13 & Bit-Exact INT8/INT4 Dequantization
- Benchmarked [`kernels/cuda/tiled_gemm.cu`](kernels/cuda/tiled_gemm.cu) (`1.87 TFLOP/s`) transparently against cuBLAS 13 (`8.17 TFLOP/s`, `4.37×` gap) to document register micro-tiling & prefetching physics.
- Verified bit-exact (`0.0` max error) group-wise (`g=128`) INT8 (`4×`) and packed INT4 (`8×`) dequantization in [`kernels/cuda/dequant_int8_int4.cu`](kernels/cuda/dequant_int8_int4.cu) saturating `298.3 GB/s` DRAM write bandwidth.

#### Phase P10 — Isolated SSA Elementwise IR & Native Rust GPU Assessment
- Implemented zero-dependency [`experiments/mlir/`](experiments/mlir/) (`kernelx-tiny-ir`) performing SSA constant folding, algebraic simplification, `Mul + Add → FMA` fusion (`12 → 5` nodes), dead-code elimination, `f64` semantic verification, and CUDA C++ lowering.
- Documented honest `BLOCKED_PINNED_TOOLCHAIN` evaluation of `nvptx64` / `rustc_codegen_nvvm` in [`experiments/cuda-rust/README.md`](experiments/cuda-rust/README.md).

#### Phase P11 — FlashAttention Online Softmax, KernelBench Adapter & 2D Pareto Archive
- Implemented single-pass causal online softmax attention ([`kernels/cuda/flash_attention_small.cu`](kernels/cuda/flash_attention_small.cu)) verified live on RTX 5070 to **`1.19e-7`** max error vs exact `f64` while avoiding `2 MB/head` of $O(N^2)$ score HBM at `N=512`.
- Added declarative JSON KernelBench adapter ([`workloads/kernelbench_rmsnorm_l1.json`](workloads/kernelbench_rmsnorm_l1.json)) rejecting arbitrary Python execution, plus 2D Pareto trade-off frontier archiving.

#### Phase P12 — Release Engineering, Reproducible Report, Textbook, Launch Film & Launch Site
- Hardened dual-OS GitHub Actions CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)), fresh-checkout demo scripts ([`scripts/demo.ps1`](scripts/demo.ps1) / [`scripts/demo.sh`](scripts/demo.sh)), [`docs/BENCHMARK_REPORT.md`](docs/BENCHMARK_REPORT.md), [`docs/INTERVIEW_GUIDE.md`](docs/INTERVIEW_GUIDE.md), [`docs/TEXTBOOK.md`](docs/TEXTBOOK.md), the 13-scene HyperFrames launch film ([`launch-video/`](launch-video/)), and the standalone hosted launch website ([`index.html`](index.html) → [kernelx-rust.netlify.app](https://kernelx-rust.netlify.app/)).

</details>

---

## 📊 Live RTX 5070 (`sm_120`) Benchmarks & Case Studies

**Probed Hardware:** NVIDIA GeForce RTX 5070 Laptop GPU (`sm_120`, 36 SMs, warp size 32, 8,151 MiB VRAM), Driver `616.56` (CUDA UMD `13.4`), Toolkit `13.5`, Compute Sanitizer `2026.4.0`, Intel Core Ultra 7 255HX, Windows 11 x86_64.

| Phase | Operator & Shape | Baseline / Reference | KERNELX Candidate | Verified Result | Effective BW / Compute | Max Error vs `f64` | Raw Evidence |
| :---: | :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| **P02** | 5 Baselines + cuBLAS 13 | `f64` CPU & PyTorch `float64` | Native `sm_120` CUBIN | **`0` hazards** (4/4 tools) | — | `<= 1.91e-6` | [`evidence/p02/`](evidence/p02/) |
| **P05** | `vector_add [1M]` (L2) | `12.6 MB` traffic | `float4` coalesced | `8.92 µs` median | `1410.4 GB/s` (L2) | `0.00e0` | [`evidence/p05/`](evidence/p05/) |
| **P06** | `softmax [1024×4096]` | `(bt=256, warp, u=1)` `45.71 µs` | Evo `(bt=512, warp, u=4)` `42.21 µs` | **`1.083×`** (`CandidateFaster`) | `794.9 GB/s` | verified | [`evidence/p06/`](evidence/p06/) |
| **P07** | **`fused_residual_rmsnorm [2048×4096]`** | Unfused (`167.8 MB`) `486.18 µs` | **Fused `float4`** (`134.2 MB`) `395.83 µs` | **`1.228×`** (**`98.2%` Roofline**) | `339.1 GB/s` | **`1.43e-6`** (`4.77e-7` ABI) | [`evidence/p07/`](evidence/p07/) |
| **P09** | `SGEMM [1024×1024×1024]` | `16×16` Tiled `1148.0 µs` | cuBLAS 13 `262.8 µs` | cuBLAS **`4.37×` faster** *(honest gap)* | `1.87` vs `8.17 TFLOP/s` | `6.87e-5` | [`evidence/p09/`](evidence/p09/) |
| **P09** | `Dequant [16.78M, g=128]` | INT8 (`4×`, `84.4 MB`) `287.4 µs` | Packed INT4 (`8×`, `76.0 MB`) `254.8 µs` | **`1.128×`** (`1.111×` byte ratio) | `298.3 GB/s` | **`0.00e0`** *(bit-exact)* | [`evidence/p09/`](evidence/p09/) |
| **P11** | `FlashAttention [512×64]` | Standard $O(N^2)$ (`2 MB` HBM) | Single-pass Online Softmax | `244.5 µs` (`O(N)` HBM) | `137.5 GFLOP/s` | **`1.19e-7`** | [`evidence/p11/`](evidence/p11/) |

### Four Real Bugs & Hardware Discoveries Caught Live
1. **Driver `13.4` vs Toolkit `13.5` PTX skew (`P00`/`P02`):** Standard PTX JIT fails with `CUDA_ERROR_UNSUPPORTED_PTX_VERSION`; compiling natively via NVRTC to `sm_120` CUBIN solved it with zero driver changes.
2. **140 hidden shared-memory WAR race hazards (`P02`):** `softmax_rowwise.cu` passed every math test (`<= 1.91e-6`), yet `compute-sanitizer --tool racecheck` caught 140 Write-After-Read hazards where Warp 0 raced ahead before slower warps read `shared[0]`. Adding the missing `__syncthreads()` brought all 4 tools to `0 errors / 0 hazards`.
3. **Laptop DVFS physics (`P06`):** Mid-run telemetry captured memory clock stepping `11001 → 9001 MHz` (exact `1.222×` ratio), matching the `1.219×` latency jump in `rms_norm` and proving DRAM saturation.
4. **Honest compute vs decode physics (`P09`/`P11`):** Documented why cuBLAS 13 beats naive `16×16` tiled SGEMM by `4.37×`, why packed INT4 dequant saturates `298 GB/s` DRAM write speed with `0.0` error, and how online softmax eliminates $O(N^2)$ attention score traffic.

### Explicitly Blocked / Disabled Items (Full Transparency)
- **Live Nsight Compute (`ncu`) hardware counters:** Blocked on non-Administrator Windows accounts (offline NCU CSV parser & Roofline classifier verified in `kernelx-profile`).
- **CUTLASS / FP8 SDK:** Headers not installed in this offline workspace (cuBLAS 13 serves as the dense GEMM baseline).
- **Native Rust GPU (`nvptx64`):** Kept out of the stable pinned `rustc 1.101.0` path ([`experiments/cuda-rust/README.md`](experiments/cuda-rust/README.md)).
- **Paid cloud LLM API calls:** Disabled by project guardrail; core search runs 100% offline.

---

## 🏗️ System Architecture & 15-Crate DAG

KERNELX enforces a strict Directed Acyclic Graph (DAG) separating a **memory-safe Rust control plane** (`unsafe_code = "forbid"` in **14 of 15 crates**) from **one narrow audited CUDA FFI bridge** (`kernelx-cuda`):

```mermaid
flowchart TD
  CLI["kernelx-cli\n(doctor, workloads, validate, run, status, inspect, compare, export, report)"]
  CTRL["kernelx-controller\n(state machine, budgets, quarantine)"]
  WORK["kernelx-worker\n(IPC schemas, RAII ExclusiveGpuLease)"]
  PROP["kernelx-propose\n(offline proposer, fail-closed schema)"]
  SEARCH["kernelx-search\n(Grid/Random/Evolutionary/Pareto · ZERO CUDA)"]
  STORE["kernelx-store\n(atomic JSON, checksummed WAL, SQLite SQL)"]
  EXP["kernelx-export\n(kernelx_ferrum_abi_v1 bundle & fallback)"]
  PROF["kernelx-profile\n(Roofline classifier & NCU CSV)"]
  BENCH["kernelx-bench\n(CUDA-event A/B timing & telemetry)"]
  VER["kernelx-verify\n(f64 arena, sentinels, negative traps)"]
  COMP["kernelx-compiler\n(typed CUDA templates, 6-flag allowlist, SHA-256 cache)"]
  CUDA["kernelx-cuda\n(narrow audited FFI, RAII buffers/streams/events, cuBLAS)"]
  WK["kernelx-workload\n(TensorMeta, f64 refs, fixtures, KernelBench)"]
  HW["kernelx-hardware\n(read-only host/GPU/CUDA probe)"]
  CORE["kernelx-core\n(errors, Shape, DType, limits, SHA-256 · ZERO CUDA/SQL)"]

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

| Layer | Crates | `unsafe` Policy | CUDA Dependency |
| :--- | :--- | :---: | :---: |
| **1. Foundation & Math** | `kernelx-core`, `kernelx-hardware`, `kernelx-workload` | `forbid` | None / optional probe |
| **2. GPU Runtime & Compiler** | `kernelx-cuda`, `kernelx-compiler` | `deny` (audited FFI) / `forbid` | Dynamic `libloading` |
| **3. Trust & Measurement** | `kernelx-verify`, `kernelx-bench`, `kernelx-profile` | `forbid` | Via `kernelx-cuda` / None |
| **4. Discovery & Control** | `kernelx-search`, `kernelx-propose`, `kernelx-store`, `kernelx-worker`, `kernelx-controller` | `forbid` | **Zero CUDA** |
| **5. Delivery & UX** | `kernelx-export`, `kernelx-cli` | `forbid` | Via runtime crates |
| **Isolated Research** | `experiments/mlir` (`kernelx-tiny-ir`), `experiments/cuda-rust` | `forbid` | Isolated workspace |

---

## 💻 Step-by-Step Laptop Setup

Works on **any CPU-only laptop** (Windows, Linux, macOS) for building, testing, and simulated runs—and unlocks **live NVRTC compilation, verification, benchmarking, and FERRUM ABI export** automatically on an NVIDIA CUDA laptop. *(Prefer an interactive walkthrough? Use the animated 6-step setup guide at [**kernelx-rust.netlify.app/#setup**](https://kernelx-rust.netlify.app/#setup).)*

### Step 1 — Prerequisites
- **Git** and **Rust via `rustup`** (the repo's [`rust-toolchain.toml`](rust-toolchain.toml) automatically selects pinned `rustc 1.101.0`).
- *(Optional, for live GPU runs)* **NVIDIA GPU Driver + CUDA Toolkit 12.x / 13.x** (`nvrtc` + `cublas`).

### Step 2 — Clone & Verify All 73 Tests (CPU-Safe)
```powershell
git clone https://github.com/Vishallakshmikanthan/kernelx.git
cd kernelx

cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --locked
cargo test --manifest-path experiments/mlir/Cargo.toml
```

### Step 3 — Run the Read-Only Hardware Probe
```powershell
cargo run --locked -p kernelx-cli -- doctor
```

### Step 4 — Run the One-Command Reproducible Demo
```powershell
# Windows (PowerShell) — CPU-safe simulated demo (tagged `cpu_simulation`)
powershell -ExecutionPolicy Bypass -File scripts\demo.ps1

# Windows (PowerShell) — Live CUDA GPU search + verification + FERRUM ABI export + HTML report
powershell -ExecutionPolicy Bypass -File scripts\demo.ps1 -Gpu
```
```bash
# Linux / macOS — CPU-safe demo (or add --gpu on a CUDA host)
bash scripts/demo.sh
bash scripts/demo.sh --gpu
```

---

## 🛠️ Developer CLI Reference

```powershell
# Hardware & toolchain probe (human or JSON)
kernelx doctor [--json]

# Inspect & validate workload contracts
kernelx workloads list [--json]
kernelx validate workloads/rmsnorm_small.yaml

# Run offline kernel discovery (add --simulate on CPU-only laptops)
kernelx run --op fused_residual_rmsnorm --rows 2048 --cols 4096 \
  --strategy evolutionary --budget 12 --seed 42 --store .kernelx_store

# Inspect stored runs, compare strategies, export FERRUM ABI v1 bundle & HTML report
kernelx status --store .kernelx_store
kernelx inspect --store .kernelx_store --run-id <RUN_ID>
kernelx compare --store .kernelx_store --run-a <ID1> --run-b <ID2>
kernelx export --store .kernelx_store --run-id <RUN_ID> --out exported_bundle
kernelx report --store .kernelx_store --run-id <RUN_ID> --out report.html
```

---

## 📚 Documentation & Learning Curriculum

| Document | Purpose |
| :--- | :--- |
| [**Live Launch Website**](https://kernelx-rust.netlify.app/) · [`index.html`](index.html) | Interactive single-page launch site with GPU fusion simulator & laptop setup |
| [**`docs/BENCHMARK_REPORT.md`**](docs/BENCHMARK_REPORT.md) | Master RTX 5070 measurements, 4 engineering case studies, and honest blockers |
| [**`docs/TEXTBOOK.md`**](docs/TEXTBOOK.md) | Consolidated 12-chapter GPU architecture & Rust CUDA engineering textbook |
| [**`docs/INTERVIEW_GUIDE.md`**](docs/INTERVIEW_GUIDE.md) | 60s / 3m pitch scripts + 25 technical systems & GPU interview Q&As |
| [**`docs/learning/INDEX.md`**](docs/learning/INDEX.md) | Complete per-task lesson archive (`P00-T01` through `P12-T01`) |
| [**`docs/ARCHITECTURE.md`**](docs/ARCHITECTURE.md) | 15-crate DAG, `unsafe` boundaries, and FERRUM separation contract |
| [**`kernels/abi/README.md`**](kernels/abi/README.md) | Frozen `kernelx_ferrum_abi_v1` C-ABI signatures and fail-closed verification flow |
| [**`docs/THREAT_MODEL.md`**](docs/THREAT_MODEL.md) & [**`docs/BENCHMARK_PROTOCOL.md`**](docs/BENCHMARK_PROTOCOL.md) | Security boundaries, quarantine policy, and numerical/timing honesty standards |
| [**`docs/STATUS.md`**](docs/STATUS.md) & [**`docs/GLOSSARY.md`**](docs/GLOSSARY.md) | Living verification matrix and acronym/concept glossary |

---

## License

MIT — see [LICENSE](LICENSE) and [NOTICE](NOTICE). Built by [Vishal Lakshmikanthan](https://github.com/Vishallakshmikanthan) as **Project 02** alongside [**FERRUM**](https://github.com/Vishallakshmikanthan/ferrum).
