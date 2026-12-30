# P05-T01..T04 | Trusted CUDA-Event Microbenchmark Harness and Roofline Profiler

Status: VERIFIED (Phase P05 gate passed live on RTX 5070 sm_120 with real 100-sample CUDA-event raw distributions, thermal telemetry, L2-residency & WDDM-noise analysis, and roofline diagnostics)

## 1. Problem and industry context

Naive CPU wall-clock timing measures queue submission (~5 µs) rather than GPU compute, while un-warmed or single-launch measurements mix library init and clock ramp-up into latency. Phase **P05** delivers two zero-`unsafe` crates:
- **`crates/kernelx-bench`:** Trusted CUDA-event microbenchmarking (`warmup_iterations=20`, `measured_iterations=100`, `launches_per_sample=5`, separate kernel-only vs wall-clock scopes, median/IQR/p95/p99 statistics, interleaved A/B comparison with statistical noise floor, and live `nvidia-smi` thermal/clock telemetry).
- **`crates/kernelx-profile`:** Algorithmic Roofline bottleneck analyzer (`MemoryBandwidthBound` vs `ComputeBound`) and Nsight Compute (`ncu --csv`) metric parser.

## 2. Prerequisites and glossary

- **CUDA Event Timing (`cuEventElapsedTime`):** Hardware GPU timestamps bracketing only device work on a dedicated stream.
- **L2 Cache Residency Effect:** Repeating a kernel on a small (4–12 MB) resident buffer keeps data inside the GPU's on-chip L2 cache, yielding effective bandwidth far above off-chip GDDR7 DRAM bandwidth!
- **Interleaved A/B Ordering:** Alternating `A, B, B, A, ...` trials so thermal/clock drift affects both implementations equally.
- **Noise-Floor Honesty (`InconclusiveNoise`):** Refusing to claim a winner when `|baseline - candidate| <= max(1% * baseline, 0.5 * combined_IQR)`.

## 3. Worked example with small values

### Two real hardware discoveries on Vishal's RTX 5070 (`sm_120`)
1. `vector_add_1M_float4` (12 MB total) achieved median **`8.92 µs`** = **`1410.4 GB/s`** effective algorithmic bandwidth — far higher than GDDR7 DRAM peak because 12 MB stays hot in Blackwell's L2 cache across batched launches! Always distinguish algorithmic effective bandwidth from hardware DRAM bandwidth (`KERNELX_IMPLEMENTATION.md` §7).
2. Interleaved A/B `rmsnorm 128x4096` (4.21 MB) measured scalar **`9.64 µs`** (`436.7 GB/s`) vs `float4` **`7.48 µs`** (`563.3 GB/s`) — `1.29x` median speedup, yet honestly classified **`InconclusiveNoise`** because Windows WDDM sub-10µs jitter produced a wide IQR! Larger DRAM-exceeding shapes (`2048x4096` = 32 MB) in P06/P07 eliminate both L2-only residency and WDDM sub-10µs noise!

## 4. Architecture and data flow

```mermaid
flowchart LR
  P04["P04 Verified Kernel"] --> WARM["Warmup 20 iters"]
  WARM --> AB["Interleaved A/B CUDA-Event Timing (100 samples x 5 launches)"]
  AB --> STAT["TimingStats (median, IQR, p95, p99)"]
  AB --> TELEM["sample_gpu_telemetry (temp, clocks, power, pstate)"]
  STAT --> PROF["kernelx-profile (analyze_roofline + parse_ncu_csv_report)"]
  STAT & TELEM --> JSON["evidence/p05/rtx5070_benchmark_suite.json"]
```

## 5. Implementation plan and acceptance conditions

- **Implemented files:** `crates/kernelx-bench/src/{lib.rs,stats.rs,telemetry.rs,harness.rs}`, `crates/kernelx-bench/tests/bench_tests.rs`, `crates/kernelx-profile/src/lib.rs`, `crates/kernelx-profile/tests/profile_tests.rs`, `evidence/p05/rtx5070_benchmark_suite.json`.
- **Acceptance verified:** 100-sample raw JSON measurements captured live on RTX 5070 (`sm_120`) after P04 verification; Roofline and NCU CSV tests pass; **49 workspace tests** passing with 0 warnings.

## 6. Code walkthrough (real paths and symbols)

- `crates/kernelx-bench/src/stats.rs`: `TimingStats`, `summarize_samples_us`, `ComparisonOutcome`, `AbComparison`, `compare_ab`, `effective_bandwidth_gbs`, `achieved_gflops`.
- `crates/kernelx-bench/src/telemetry.rs`: `ThermalTelemetry`, `sample_gpu_telemetry`.
- `crates/kernelx-bench/src/harness.rs`: `BenchmarkConfig`, `KernelBenchmarkResult`, `benchmark_cuda_kernel`, `benchmark_interleaved_ab`.
- `crates/kernelx-profile/src/lib.rs`: `BottleneckKind`, `RooflineCeiling`, `RooflineDiagnostic`, `analyze_roofline`, `NcuMetricRow`, `parse_ncu_csv_report`.

## 7. Rust/CUDA concepts, complexity and memory costs

- Statistics sorting is $O(S \log S)$ for $S = 100$ samples (< 5 µs on CPU). Zero `unsafe` code in both `kernelx-bench` and `kernelx-profile`.

## 8. Safety invariants, alternatives and trade-offs

- **Invariant:** Candidates are verified through `kernelx-verify` BEFORE entering `benchmark_interleaved_ab`. Thermal telemetry never queries GPU UUIDs.
- **Note on Nsight Compute live counters:** `ncu` CLI (`2026.4.1`) is installed, while Windows GPU performance counter access typically requires elevated Admin permissions; `kernelx-profile` parses real `ncu --csv` exports cleanly without requiring privilege escalation during automated tests.

## 9. Commands, actual results and evidence

Captured live on RTX 5070 (`sm_120`, WDDM) in `evidence/p05/rtx5070_benchmark_suite.json`:
- `vector_add_1M_float4`: median `8.92 µs`, IQR `6.04 µs`, `1410.4 GB/s` (L2-resident!)
- `rmsnorm 128x4096` A/B: scalar `9.64 µs` vs `float4` `7.48 µs` (`1.290x`, `InconclusiveNoise` due to WDDM IQR)
- `softmax 128x4096`: median `10.37 µs`, IQR `2.81 µs`, `404.3 GB/s`
- `cargo fmt`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` (**49 passed**, 0 failed): exit `0`.

## 10. Errors, debugging and fixes

Zero compiler or Clippy errors on first run; statistical noise floor functioned exactly as designed on sub-10µs WDDM latencies.

## 11. Interview questions

1. Why did `vector_add` on 1M `fp32` elements (12 MB) measure `1410 GB/s`, exceeding GDDR7 off-chip DRAM bandwidth?
2. Why does `benchmark_interleaved_ab` alternate `A, B, B, A, ...` instead of running 100 iterations of `A` followed by 100 iterations of `B`?
3. Why does `compare_ab` label a `1.29x` median improvement `InconclusiveNoise` when the IQR is large?
4. What is the Roofline ridge point, and why is `RMSNorm` (`AI ~ 0.50 FLOP/B`) memory-bandwidth bound while `2048^3 GEMM` (`AI ~ 341 FLOP/B`) is compute-bound?
5. Why are kernel-only CUDA-event timings reported separately from end-to-end wall-clock and NVRTC compile times?

## 12. Answers (read after attempting)

1. A 12 MB working set stays hot inside the GPU's on-chip L2 cache across repeated launches, measuring L2 cache bandwidth rather than off-chip DRAM bandwidth.
2. On a laptop GPU, temperature rises and boost clocks throttle over seconds; running all `A` before all `B` unfairly penalizes `B` with lower clocks. Interleaving equalizes thermal state across both.
3. On tiny 8 µs kernels under Windows WDDM, OS scheduling jitter creates a multi-microsecond IQR; claiming a statistically noisy speedup as a guaranteed win is scientifically dishonest.
4. Ridge point = `Peak FLOP/s / Peak Bandwidth`. Any operator with arithmetic intensity below the ridge point stalls waiting for memory bytes before compute ALUs saturate (`RMSNorm` touches memory for only ~4 FLOPs per element).
5. Combining compile time (tens of milliseconds) or H2D/D2H transfers with steady-state kernel latency hides the actual device bottleneck and prevents fair apples-to-apples comparisons.

## 13. Hands-on exercise and expected behavior

1. Inspect `evidence/p05/rtx5070_benchmark_suite.json` and check `telemetry_before`, `telemetry_after`, `p95_us`, and `p99_us`.
2. Run `cargo test -p kernelx-bench -- --nocapture` twice and compare how WDDM IQR varies between runs.

## 14. References, limitations and next step

- **Phase P05 Gate:** PASSED LIVE ON RTX 5070 (`sm_120`).
- **Next step:** Begin **Phase P06 (`crates/kernelx-search` + `crates/kernelx-store`)** — deterministic offline design-space search (grid, random, evolutionary with tournament selection, elitism, mutation, duplicate suppression, checkpoint/resume) + durable lineage store running REAL end-to-end optimization on RTX 5070!
