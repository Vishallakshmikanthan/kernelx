# P11-T01 | FlashAttention-Style Online Softmax, KernelBench Spec Adapter, and Pareto Frontier Study

Status: VERIFIED (LIVE GPU)

## 1. Problem and industry context

Standard self-attention materializes the $N \times N$ score matrix $S = Q K^T / \sqrt{d}$ and probability matrix $P = \text{softmax}(S)$ in global GPU memory (HBM), creating an **$O(N^2)$ memory-bandwidth and VRAM wall** (`2 MB` traffic per head at $N = 512$, `128 MB` per head at $N = 4096$).

**FlashAttention** removes $O(N^2)$ HBM materialization by fusing $Q K^T$, numerically stable **online softmax**, and $P V$ into one pass that keeps running statistics $(m, l, o)$ strictly in registers and shared memory (`O(N)` HBM footprint).

Phase P11 delivers and verifies:
1. Reviewed `kernels/cuda/flash_attention_small.cu` (single-pass online softmax attention with causal mask and finite zero all-masked-row policy) verified live on RTX 5070 (`sm_120`) to **`1.19e-7`** max error vs exact `f64` attention.
2. Declarative, fail-closed **KernelBench spec adapter** (`crates/kernelx-workload/src/kernelbench.rs`) that converts reviewed JSON task descriptors into `WorkloadSpec` while rejecting any injected Python code fields.
3. Multi-objective **2D Pareto frontier** validation (`latency_us` vs `shared_mem_bytes`).

## 2. Prerequisites and glossary

- **Online softmax**: Single-pass numerically stable softmax maintaining running max $m$ and denominator $l$; each new score $s$ rescales prior accumulators by $\alpha = e^{m - m_{\text{new}}}$ before adding $e^{s - m_{\text{new}}}$.
- **Causal mask**: Restricting query $i$ to keys $j \le i$ so autoregressive tokens cannot attend to future positions.
- **Pareto optimality**: Non-dominated trade-off frontier where improving one metric (latency) requires accepting higher cost in another (shared memory or compile time).

## 3. Worked example with small values

Single query $q = [1, 0]$ ($d = 2$, $\text{scale} = 1/\sqrt{2} \approx 0.7071$), keys $k_0 = [1, 0], k_1 = [2, 0]$, values $v_0 = [10, 0], v_1 = [0, 20]$:
- $j=0$: $s_0 = 0.7071$, $m_0 = 0.7071$, $l_0 = 1.0$, $o_0 = [10, 0]$.
- $j=1$: $s_1 = 1.4142$, $m_1 = 1.4142$, $\alpha = e^{-0.7071} \approx 0.4931$, $l_1 = 1.4931$, $o_1 = [4.931, 20.0]$.
- Finalize: $O = o_1 / l_1 \approx [3.3024, 13.3952]$ (verified in `reference_attention_and_kernelbench_adapter_work_and_reject_python_injection` alongside causal row 0 = `[10.0, 0.0]`).

## 4. Architecture and data flow

```mermaid
flowchart LR
    QKV["Q, K, V [N, d] in VRAM"] --> FA["flash_attention_small_f32 (Online Softmax, O(N) HBM)"]
    FA --> Ver["Exact f64 CPU Reference (Non-Causal + Causal)"]
    KB["KernelBench JSON Spec (No Python Exec)"] --> Adapter["kernelx_workload::kernelbench"]
    Adapter --> Spec["Validated WorkloadSpec"]
    FA --> Ev["evidence/p11/rtx5070_attention_and_pareto.json"]
```

## 5. Implementation plan and acceptance conditions

1. Implement `kernels/cuda/flash_attention_small.cu`, `ref_scaled_dot_product_attention_f32` in `kernelx-workload`, and `launch_flash_attention_small_raw` in `kernelx-cuda`.
2. Implement `crates/kernelx-workload/src/kernelbench.rs` + `workloads/kernelbench_rmsnorm_l1.json` (fail-closed schema adapter rejecting `python_code`).
3. Verify live on RTX 5070 across `N = 64, 256, 512` (`d = 64`, non-causal & causal) and record evidence in `evidence/p11/rtx5070_attention_and_pareto.json`.

## 6. Code walkthrough (real paths and symbols)

- `kernels/cuda/flash_attention_small.cu`: `flash_attention_small_f32` (uses warp-shuffle dot-product reduction, race-free `__syncthreads()` around shared `s_score`, online rescaling `alpha = expf(running_max - new_max)`, and finite `0.0f` all-masked guard).
- `crates/kernelx-workload/src/reference.rs`: `ref_scaled_dot_product_attention_f32` (exact `f64` two-pass reference).
- `crates/kernelx-workload/src/kernelbench.rs`: `KernelBenchTaskSpec::{parse_json, to_workload_spec}` (`#[serde(deny_unknown_fields)]`).
- `crates/kernelx-cuda/src/baselines.rs`: `launch_flash_attention_small_raw` (validates `head_dim <= 128` and rounds `block_threads` up to warp multiple).
- `crates/kernelx-bench/tests/p11_flash_attention_and_pareto_gpu.rs`: live RTX 5070 verification + scaling benchmark + Pareto archive check.

## 7. Rust/CUDA concepts, complexity and memory costs

- **Memory complexity:** Standard attention allocates $O(N^2)$ workspace (`4 * N^2` bytes for $S$ + `4 * N^2` bytes for $P$); `flash_attention_small_f32` allocates **`0 bytes`** of $N \times N$ global workspace and uses only **`132 bytes`** of shared memory per block (`smem_reduce[32]` + `s_score`)!
- **Compute vs load balance under causal masking:** Causal row `qi = 0` performs 1 key step while `qi = 511` performs 512 steps (load imbalance across blocks). Production FlashAttention-2/3 balances blocks by pairing early and late query tiles and blocking across $B_r \times B_c$ tiles using Tensor Cores.

## 8. Safety invariants, alternatives and trade-offs

- **Invariant 1 (Zero `NaN` on empty/all-masked rows):** Final normalization checks `(running_sum > 0.0f) ? (acc_o / running_sum) : 0.0f`, guaranteeing finite output even if an entire row is masked out.
- **Invariant 2 (Zero untrusted Python execution for KernelBench):** `KernelBenchTaskSpec` parses strictly declarative JSON with `deny_unknown_fields`, rejecting any `"python_code"` field rather than executing arbitrary benchmark scripts.
- **Trade-off (One-query-row-per-block vs 2D `Br×Bc` tiled FlashAttention-2):** One-row-per-block online softmax cleanly demonstrates exact online softmax recurrence and $O(N)$ HBM savings in ~60 lines of readable CUDA; production throughput (multi-TFLOP/s) requires 2D $Q/K/V$ shared-memory blocking with Tensor Core `mma` instructions.

## 9. Commands, actual results and evidence

```powershell
cargo test --offline -p kernelx-bench --test p11_flash_attention_and_pareto_gpu -- --ignored --nocapture
```

Live RTX 5070 (`sm_120`) results recorded in `evidence/p11/rtx5070_attention_and_pareto.json`:

| Sequence Length $N$ | Head Dim $d$ | Causal | Median Latency | Achieved GFLOP/s | HBM Score Traffic Avoided | Max Abs Error vs `f64` |
|---:|---:|---|---:|---:|---:|---:|
| `64` | `64` | `false` | `33.4 µs` | `31.4` | `32 KB` | **`1.04e-7`** |
| `64` | `64` | `true` | `32.7 µs` | `16.3` | `32 KB` | **`1.19e-7`** |
| `256` | `64` | `true` | `120.1 µs` | `70.1` | `512 KB` | **`1.19e-7`** |
| `512` | `64` | `true` | `244.5 µs` | `137.5` | **`2048 KB` (`2 MB`)** | **`1.19e-7`** |

- **KernelBench adapter:** Validated `workloads/kernelbench_rmsnorm_l1.json` (`kb_l1_40_rmsnorm_2048x4096_fp32`) and rejected injected `"python_code"` fail-closed.
- **2D Pareto frontier:** Verified non-dominated trade-off between `WarpShuffle` (`397.4 µs`, `128 B` shared memory) and `SharedTree` (`395.8 µs`, `512 B` shared memory).

## 10. Errors, debugging and fixes

- Matched `MemoryLayout::ContiguousRowMajor` and explicit `InputDomain` fields in `KernelBenchTaskSpec::to_workload_spec`; zero runtime or numerical errors on live GPU (`max_abs_err <= 1.19e-7`).

## 11. Interview questions

1. Why does online softmax rescale the previous accumulator `acc_o` and `running_sum` by $\alpha = e^{m_{\text{old}} - m_{\text{new}}}$ whenever a larger score $s > m_{\text{old}}$ is seen?
2. Why is $\alpha = e^{m_{\text{old}} - m_{\text{new}}}$ guaranteed to stay in $(0, 1]$ without overflowing?
3. What causes severe SM load imbalance when launching causal FlashAttention with one block per query row, and how does FlashAttention-2 fix it?
4. Why does KERNELX's KernelBench adapter forbid `"python_code"` fields instead of calling `exec()` on benchmark tasks?
5. When two verified kernels form a 2D Pareto frontier (one faster by `1.6 µs`, the other using `4×` less shared memory), how should a deployment team choose between them?

## 12. Answers (read after attempting)

1. Previous terms were scaled by $e^{s_k - m_{\text{old}}}$. Multiplying by $e^{m_{\text{old}} - m_{\text{new}}}$ algebraically updates every prior term to $e^{s_k - m_{\text{new}}}$ in $O(1)$ without re-reading earlier keys or values!
2. Because $m_{\text{new}} = \max(m_{\text{old}}, s) \ge m_{\text{old}}$, the exponent $m_{\text{old}} - m_{\text{new}}$ is always $\le 0$, so $\alpha = e^{\le 0} \in (0, 1]$ can never overflow FP32!
3. Early query rows ($i \approx 0$) finish in a handful of iterations while late query rows ($i \approx N-1$) run $N$ iterations, leaving SMs idle during the tail wave. FlashAttention-2 schedules query tiles in reverse or balanced pairs so heavy tiles launch first and overlap with light tiles.
4. Executing arbitrary downloaded Python scripts violates KERNELX's threat model (`docs/THREAT_MODEL.md`) and breaks reproducibility; converting declarative JSON specs into typed `WorkloadSpec` contracts keeps evaluation auditable and safe.
5. If occupancy is not limited by shared memory on the target GPU, pick the lowest latency; if the kernel runs inside a larger fused block or smaller-SRAM GPU where `512 B` vs `128 B` drops active blocks per SM, pick the low-shared-memory Pareto point.

## 13. Hands-on exercise and expected behavior

**Exercise:** Extend `p11_live_rtx5070_flash_attention_kernelbench_and_pareto` locally to test `seq_len = 1024, head_dim = 64, causal = true` (`8 MB` of materialized score matrix avoided!). Verify `max_abs_err < 1e-5` against `ref_scaled_dot_product_attention_f32` and measure how latency scales relative to `seq_len = 512` (`244.5 µs`).

## 14. References, limitations and next step

- **Artifacts:** `kernels/cuda/flash_attention_small.cu`, `crates/kernelx-workload/src/kernelbench.rs`, `workloads/kernelbench_rmsnorm_l1.json`, `evidence/p11/rtx5070_attention_and_pareto.json`.
- **Limitation:** `flash_attention_small_f32` targets educational single-row online softmax (`head_dim <= 128`, FP32 scalar dot products); production FP16/BF16 Tensor Core `Br×Bc` tiled FlashAttention-2/3 uses matrix-multiply tiles.
- **Next step (`Phase P12 — Mandatory Release Engineering & Textbook`):** Harden CI for all 15 crates + `experiments/mlir`, add fresh-checkout demo scripts (`scripts/demo.ps1`, `scripts/demo.sh`), publish the complete reproducible Benchmark Report & Case Study (`docs/BENCHMARK_REPORT.md` + `benchmarks/rtx5070_release_results.json`), and synthesize **`docs/INTERVIEW_GUIDE.md`** and **`docs/TEXTBOOK.md`** from all P00–P12 lessons!
