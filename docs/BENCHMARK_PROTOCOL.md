# KERNELX Verification and Benchmark Protocol

> **Status:** Active scientific protocol established in P00-T03. Applies to all verification (P01/P04) and GPU benchmarking (P05–P12).

## 1. Scientific Honesty Rules

1. **No fabricated or extrapolated metrics:** Never report CPU timings, mock runs, or estimates as real GPU latency or speedup. Every manifest tags `execution_mode` (`cpu_probe_only`, `cpu_simulation`, `real_gpu`).
2. **Fixed contract before search:** Fix operator math, dtype, accumulation precision, shape, layout, epsilon/mask semantics, numerical tolerances, and baseline *before* launching any optimization run.
3. **Correctness gates performance:** Any candidate that fails even one element, invariant, guard-buffer, input-immutability, or sanitizer check receives **no** rankable performance score.
4. **Negative results are valid results:** If no searched variant beats the fixed baseline beyond measurement noise, KERNELX retains the baseline and reports the evidence truthfully.

## 2. Numerical Verification Gate (P01 / P04)

For finite reference value $r$ and candidate output $c$:
- Per-element check: $|c - r| \le \text{atol} + \text{rtol} \cdot |r|$.
- Tolerances (`atol`, `rtol`) are declared per operator, dtype, and accumulation precision—never silently relaxed to accept a faster kernel.
- Explicit checks required beyond aggregate MSE:
  - Maximum absolute error, maximum relative error (with documented denominator handling near zero), and exact failing flat/multi-D index.
  - Non-finite policy (`NaN`, `±Inf`) matching the workload contract.
  - Operator invariants (for example, softmax outputs $\ge 0$ and row sum $\approx 1.0$).
  - Input immutability (verify input buffers unchanged after kernel return).
  - Boundary / odd-alignment / non-multiple-of-warp shapes and fresh held-out seeds unseen during search.

## 3. Timing and Profiling Separation (P05+)

Never mix correctness checks, Compute Sanitizer runs, Nsight Compute profiling, and latency microbenchmarks in the same run:

- **Kernel-only latency:** Device-resident buffers, fixed CUDA stream, trusted launch wrapper, CUDA events bracketing only the complete operator computation, explicit stream synchronization, warmup iterations (default 20), repeated measured samples (default $\ge 100$; batching for sub-microsecond kernels divided by exact verified launch count).
- **End-to-end latency:** Wall-clock time including required H2D/D2H copies and host synchronization, reported **separately** from kernel-only latency and compile/load cold-start cost.
- **Interleaved A/B comparison:** Alternate or randomize baseline and candidate execution order to reduce thermal drift bias; record GPU temperature, power draw, and clocks where accessible.
- **Statistics reported:** Raw sample artifacts, median, mean, spread (IQR / std), sample count, and percentiles (`p95`/`p99`) only when sample count supports them.
- **Derived metrics:**
  - $\text{Speedup} = \frac{\text{Baseline Median Latency}}{\text{Candidate Median Latency}}$ under identical protocol ($> 1.0$ means faster).
  - $\text{Effective Bandwidth} = \frac{\text{Declared Algorithmic Bytes}}{\text{Measured Seconds}}$ (explicitly distinguished from profiler-measured DRAM bytes).
  - $\text{GFLOP/s} = \frac{\text{Declared FLOPs}}{\text{Measured Seconds} \times 10^9}$.
- **Windows WDDM disclosure:** Benchmarks gathered on Windows WDDM must explicitly note WDDM driver scheduling overhead in the report and compare against Linux runs when available.

## 4. Minimum Experiment Suite (Planned P02–P07)

| Workload | Example Shapes (validated vs VRAM) | Primary Metrics | Baselines |
|---|---|---|---|
| `vector_add` | `1023`, `65536`, `1048576` | latency, effective bandwidth, max error | Reviewed CUDA |
| `fused_elementwise` | `1023`, `65536`, `1048576` | latency, global traffic hypothesis | Unfused + fused trusted CUDA |
| `softmax` | `32x127`, `128x1024`, `128x4096`, `4x8193` | latency, row sum invariant, max error | Reviewed CUDA + optional PyTorch |
| `rms_norm` | `32x127`, `128x1024`, `128x4096` | latency, max error | Reviewed CUDA + optional PyTorch |
| `swiglu` | `128x1024`, `128x4096` | latency, max error | Reference + reviewed CUDA |
| Optional `gemm` | `127x129x65` (M,N,K) + large balanced | GFLOP/s, latency, max error | cuBLAS / cuBLASLt |
