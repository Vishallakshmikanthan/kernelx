# KERNELX

**Rust-native GPU kernel discovery, verification, and optimization laboratory** (Project 02 in the FERRUM ecosystem).

KERNELX takes a mathematical GPU workload, searches a typed space of legal kernel configurations, compiles candidate CUDA kernels, verifies numerical correctness against an independent reference, measures real hardware latency under a fixed protocol, and exports a reproducible verified artifact. Core optimization runs completely offline without an LLM.

> **Current Phase:** `P11` complete live on **NVIDIA GeForce RTX 5070 Laptop GPU (`sm_120`)** — 15 core crates + isolated IR crate, 72 tests passing, FlashAttention online softmax verified to `1.19e-7` vs `f64`, declarative KernelBench adapter, and 2D Pareto archive! Starting final phase `P12`.

---

## Verified Capability Matrix

| Capability | Phase | Status | Evidence / Notes |
|---|---|---|---|
| Read-only host/GPU/CUDA/toolchain probe (`kernelx doctor [--json]`) | P00-T01 | **VERIFIED (CPU)** | Probed RTX 5070 Laptop GPU (`cc 12.0`), flagged CUDA 13.5 vs driver 13.4 mismatch; see `evidence/p00/machine_manifest.json` |
| Modular Cargo workspace, typed errors, checked limits, SHA-256 digests, DAG check | P00-T02 | **VERIFIED (CPU)** | `cargo fmt`, `cargo clippy -D warnings`, `cargo test --workspace` pass offline |
| Versioned JSON schemas, threat model, benchmark protocol, deterministic & corruption fixtures | P00-T03 | **VERIFIED (CPU)** | SHA-256 manifest + corruption fail-closed integration tests pass |
| Workload schema, validated `TensorMeta`, checked strides/spans, strict YAML/JSON parser | P01-T01 | **VERIFIED (CPU)** | `crates/kernelx-workload/`, `workloads/rmsnorm_small.yaml`; 24 workspace tests pass |
| Independent CPU reference math, PyTorch `float64` oracle cross-check, registry, fixture generator, CLI `workloads`/`validate` | P01-T02..T03 | **VERIFIED (CPU)** | `crates/kernelx-workload/`, `python/oracle_reference.py`, `evidence/p01/pytorch_oracle_crosscheck.json`; 33 tests pass |
| CUDA Driver API host runtime, 5 reviewed baseline kernels, cuBLAS SGEMM, Compute Sanitizer gate | P02-T01..T04 | **VERIFIED (LIVE RTX 5070)** | `crates/kernelx-cuda/`, `kernels/cuda/`, `evidence/p02/`; native `sm_120` CUBIN bypasses 13.5/13.4 PTX skew; 0 errors/hazards across `memcheck`/`racecheck`/`initcheck`/`synccheck` |
| NVRTC runtime compiler, typed templates (`WarpShuffle`/`SharedTree`/`float4`), SHA-256 atomic cache | P03-T01..T04 | **VERIFIED (LIVE RTX 5070)** | `crates/kernelx-compiler/`, `evidence/p03/p03_compiler_gpu.txt`; cache hit/miss + 1-byte corruption rejection verified |
| Independent correctness arena, sentinel guards, adversarial & negative GPU fixtures | P04-T01..T04 | **VERIFIED (LIVE RTX 5070)** | `crates/kernelx-verify/`, `evidence/p04/p04_verify_arena.txt`; rejects partial-write, NaN, bias, input mutation, and softmax invariant bugs |
| Trusted CUDA-event microbenchmark harness (100 samples, interleaved A/B) & Roofline/NCU profiler | P05-T01..T04 | **VERIFIED (LIVE RTX 5070)** | `crates/kernelx-bench/`, `crates/kernelx-profile/`, `evidence/p05/rtx5070_benchmark_suite.json` |
| Deterministic offline search (grid, random, evolutionary, Pareto) + crash-safe WAL/SQLite-export lineage store | P06 | **VERIFIED (LIVE RTX 5070)** | `crates/kernelx-search/`, `crates/kernelx-store/`, `evidence/p06/rtx5070_search_comparison.json`; `softmax` `1.083x` held-out A/B speedup |
| Flagship fused `residual+RMSNorm` (`float4`), `kernelx-export`, FERRUM ABI consumer, full CLI (`run`/`status`/`inspect`/`compare`/`export`/`report`) | P07 | **VERIFIED (LIVE RTX 5070)** | `crates/kernelx-export/`, `crates/kernelx-cli/`, `kernels/abi/README.md`, `evidence/p07/`; **`1.223x`** (`486.2 -> 397.4 µs`, `337.8 GB/s`) + live CUBIN ABI verification |
| Provider-independent proposals (`kernelx-propose`), exclusive GPU lease (`kernelx-worker`), state machine & quarantine (`kernelx-controller`) | P08 | **VERIFIED (CPU)** | All 15 core DAG crates built; fail-closed LLM JSON validation, atomic GPU lease, fatal quarantine halt verified |
| Tiled shared-memory SGEMM vs cuBLAS 13 & group-quantized INT8 (`4×`) / INT4 (`8×`) dequantization | P09 | **VERIFIED (LIVE RTX 5070)** | `kernels/cuda/{tiled_gemm,dequant_int8_int4}.cu`, `evidence/p09/rtx5070_gemm_dequant_study.json`; honest `4.37×` cuBLAS gap + `0.0` error dequant |
| Isolated SSA elementwise IR optimizer/CUDA lowering (`experiments/mlir/`) & native Rust GPU assessment | P10 | **VERIFIED (IR) / BLOCKED (NVPTX)** | Constant folding, Mul+Add→FMA, DCE (12→5 nodes), `f64` equivalence verified; nightly NVPTX honestly `BLOCKED_PINNED_TOOLCHAIN` |
| FlashAttention online softmax (`O(N)` HBM), declarative KernelBench adapter, 2D Pareto frontier | P11 | **VERIFIED (LIVE RTX 5070)** | `kernels/cuda/flash_attention_small.cu`, `evidence/p11/rtx5070_attention_and_pareto.json`; `max_err = 1.19e-7`, `2 MB` HBM saved at `N=512` |

---

## Quick Start (CPU-Safe in P00)

```powershell
# Verify formatting, lints, and all CPU tests
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

# Inspect host, GPU, CUDA, and toolchain capabilities (strictly read-only)
cargo run -p kernelx-cli -- doctor
cargo run -p kernelx-cli -- doctor --json
```

## Key Documentation

- [AGENTS.md](AGENTS.md) — Engineering and teaching contract
- [docs/STATUS.md](docs/STATUS.md) — Living task status, verified outputs, and blocked gates
- [docs/learning/INDEX.md](docs/learning/INDEX.md) — Engineering textbook index (lessons `P00-T01` through `P01-T03`)
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Workspace crate DAG and module boundaries
- [docs/THREAT_MODEL.md](docs/THREAT_MODEL.md) — Trust boundaries and untrusted candidate GPU risks
- [docs/BENCHMARK_PROTOCOL.md](docs/BENCHMARK_PROTOCOL.md) — Numerical verification and timing honesty rules
- [docs/GLOSSARY.md](docs/GLOSSARY.md) — Technical definitions and acronyms

## License

MIT — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
