# KERNELX

**Rust-native GPU kernel discovery, verification, and optimization laboratory** (Project 02 in the FERRUM ecosystem).

KERNELX takes a mathematical GPU workload, searches a typed space of legal kernel configurations, compiles candidate CUDA kernels natively via NVRTC, verifies numerical correctness against independent `f64`/PyTorch references with sentinel & immutability guards, measures real hardware latency with interleaved CUDA-event A/B trials, and exports reproducible, tamper-evident `kernelx_ferrum_abi_v1` binary bundles. Core optimization runs **100% offline** with zero LLM dependency.

> **Release Status (`P00`–`P12` COMPLETE):** All **15 core Rust crates** (`unsafe_code = "forbid"` in 14/15 crates) + isolated **`experiments/mlir`** SSA IR crate verified with **`73` passing tests** (`0` Clippy warnings under `-D warnings`) and live **NVIDIA GeForce RTX 5070 Laptop GPU (`sm_120`)** evidence across all phases — highlighted by a **`1.223×–1.228×` verified fused `residual + RMSNorm` `float4` speedup (97.9% of theoretical Roofline DRAM ceiling)**, **`0 errors / 0 hazards`** across all 4 Compute Sanitizer tools, and FlashAttention online softmax verified to **`1.19e-7`** max error vs `f64`.

---

## Verified Capability Matrix (`P00`–`P12`)

| Capability | Phase | Status | Evidence / Notes |
|---|---|---|---|
| Read-only host/GPU/CUDA/toolchain probe (`kernelx doctor [--json]`) | P00 | **VERIFIED** | `crates/kernelx-hardware/`, `evidence/p00/machine_manifest.json` |
| 15-crate DAG root (`kernelx-core`), schemas, threat model, fixtures | P00 | **VERIFIED** | `crates/kernelx-core/`, `schemas/`, `tests/fixtures/` |
| Workload contracts (`TensorMeta`, YAML/JSON), `f64` math & PyTorch cross-check | P01 | **VERIFIED** | `crates/kernelx-workload/`, `python/oracle_reference.py`, `evidence/p01/` (`<= 1.83e-8`) |
| Audited CUDA Driver/NVRTC/cuBLAS runtime, 5 baselines, 4-tool Compute Sanitizer | P02 | **VERIFIED (LIVE RTX 5070)** | `crates/kernelx-cuda/`, `kernels/cuda/`, `evidence/p02/` (`0 errors / 0 hazards` after fixing 140 `racecheck` WAR hazards) |
| NVRTC runtime compiler (`sm_120` CUBIN), typed templates, SHA-256 atomic cache | P03 | **VERIFIED (LIVE RTX 5070)** | `crates/kernelx-compiler/`, `evidence/p03/p03_compiler_gpu.txt` |
| Independent correctness arena (`OUTPUT_SENTINEL`, immutability, 5 negative fixtures) | P04 | **VERIFIED (LIVE RTX 5070)** | `crates/kernelx-verify/`, `evidence/p04/p04_verify_arena.txt` |
| Trusted CUDA-event microbenchmarking (100 samples, interleaved A/B) & Roofline/NCU | P05 | **VERIFIED (LIVE RTX 5070)** | `crates/kernelx-bench/`, `crates/kernelx-profile/`, `evidence/p05/rtx5070_benchmark_suite.json` |
| CUDA-free offline search (Grid/Random/Evolutionary/Pareto) & crash-safe WAL/SQLite store | P06 | **VERIFIED (LIVE RTX 5070)** | `crates/kernelx-{search,store}/`, `evidence/p06/` (`softmax 1.083×` held-out win; DVFS DRAM proof) |
| **Flagship** fused `residual+RMSNorm` (`float4`), `kernelx-export` FERRUM ABI, full CLI | P07 | **VERIFIED (LIVE RTX 5070)** | `crates/kernelx-{export,cli}/`, `kernels/abi/README.md`, `evidence/p07/` (**`1.223×–1.228×`**, 97.9% Roofline) |
| Schema-checked proposals (`kernelx-propose`), RAII GPU lease (`kernelx-worker`), controller quarantine | P08 | **VERIFIED** | `crates/kernelx-{propose,worker,controller}/` |
| `16×16` tiled SGEMM vs cuBLAS 13 & bit-exact INT8 (`4×`) / INT4 (`8×`) dequantization | P09 | **VERIFIED (LIVE RTX 5070)** | `kernels/cuda/{tiled_gemm,dequant_int8_int4}.cu`, `evidence/p09/` (`4.37×` honest cuBLAS gap; `0.0` err dequant at `298 GB/s`) |
| Isolated SSA elementwise IR optimizer/CUDA lowering & native Rust GPU assessment | P10 | **VERIFIED (IR) / BLOCKED (NVPTX)** | `experiments/mlir/` (`12→5` nodes), `experiments/cuda-rust/README.md` |
| FlashAttention online softmax (`O(N)` HBM), declarative KernelBench adapter, 2D Pareto | P11 | **VERIFIED (LIVE RTX 5070)** | `kernels/cuda/flash_attention_small.cu`, `evidence/p11/` (`1.19e-7` err, `2 MB` HBM saved at `N=512`) |
| Hardened CI, fresh-checkout demo scripts, Benchmark Report, Interview Guide & Textbook | P12 | **VERIFIED** | `.github/workflows/ci.yml`, `scripts/demo.{ps1,sh}`, `docs/{BENCHMARK_REPORT,INTERVIEW_GUIDE,TEXTBOOK}.md` |

---

## Quick Start

### 1. Run Full Verification Suite (CPU-Safe on Windows or Linux)
```powershell
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --locked
cargo test --manifest-path experiments/mlir/Cargo.toml
```

### 2. Run One-Command Reproducible Demo
```powershell
# CPU-safe simulated demo (no GPU required; explicitly tagged `cpu_simulation`)
powershell -ExecutionPolicy Bypass -File scripts\demo.ps1

# Live CUDA GPU demo (compiles sm_XY CUBIN, verifies, benchmarks, exports FERRUM ABI bundle + HTML report)
powershell -ExecutionPolicy Bypass -File scripts\demo.ps1 -Gpu
```
*(Linux/macOS: `./scripts/demo.sh` or `./scripts/demo.sh --gpu`)*

### 3. Developer CLI Overview
```powershell
kernelx doctor [--json]
kernelx workloads list [--json]
kernelx validate workloads/rmsnorm_small.yaml
kernelx run --op fused_residual_rmsnorm --rows 2048 --cols 4096 --strategy evolutionary --budget 12 --seed 42 --store .kernelx_store
kernelx status --store .kernelx_store
kernelx inspect --store .kernelx_store --run-id <RUN_ID>
kernelx compare --store .kernelx_store --run-a <ID1> --run-b <ID2>
kernelx export --store .kernelx_store --run-id <RUN_ID> --out exported_bundle
kernelx report --store .kernelx_store --run-id <RUN_ID> --out report.html
```

---

## Key Documentation & Learning Artifacts

- **[docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md)** — Full live RTX 5070 measurements, 4 real engineering case studies, and honest blocked items
- **[docs/TEXTBOOK.md](docs/TEXTBOOK.md)** — Consolidated 12-chapter GPU architecture & Rust CUDA engineering textbook
- **[docs/INTERVIEW_GUIDE.md](docs/INTERVIEW_GUIDE.md)** — 60s/3m pitch scripts + 25 technical interview Q&As with model answers
- **[docs/learning/INDEX.md](docs/learning/INDEX.md)** — Complete per-task lesson index (`P00-T01` through `P12-T01`)
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — 15-crate DAG, safety policies, and FERRUM separation contract
- **[docs/STATUS.md](docs/STATUS.md)** — Living verification ledger
- **[docs/THREAT_MODEL.md](docs/THREAT_MODEL.md)** & **[docs/BENCHMARK_PROTOCOL.md](docs/BENCHMARK_PROTOCOL.md)** — Security & numerical/timing honesty standards
- **[kernels/abi/README.md](kernels/abi/README.md)** — Frozen `kernelx_ferrum_abi_v1` dispatch contract

## License

MIT — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
