# P09-T01 | Tiled Shared-Memory GEMM vs cuBLAS, Group-Quantized INT8/INT4 Dequantization, and CUDA Graphs

Status: VERIFIED (LIVE GPU)

## 1. Problem and industry context

Modern LLM inference splits into two distinct GPU hardware regimes:
1. **Prefill (compute-bound GEMM):** Large matrix multiplications ($C = A B$) with high arithmetic intensity. Hand-written `16×16` shared-memory tiled SGEMM teaches on-chip data reuse, while production vendor libraries (**cuBLAS 13**) stack register tiling (e.g., `8×8` thread micro-tiles), vectorized 128-bit loads, double-buffered async prefetching, and Tensor Core / TF32 pipelines to reach multi-TFLOP/s throughput.
2. **Decode (memory-bound quantized weights):** Token generation reads huge weight matrices at tiny batch sizes. Compressing weights to **INT8** (`4×` smaller) or **packed INT4** (`8×` smaller) with per-group FP32 scales slashes DRAM weight traffic.

Phase P09 builds and verifies `16×16` tiled SGEMM, group-quantized INT8 dequantization, and packed INT4 dequantization live on **NVIDIA GeForce RTX 5070 Laptop GPU (`sm_120`)**, measures the honest performance gap vs cuBLAS 13, proves bit-exact dequantization bandwidth scaling, and explicitly bounds CUTLASS / FP8 / CUDA Graph capture scope.

## 2. Prerequisites and glossary

- **Shared-memory tiled GEMM**: Loading $T \times T$ sub-matrices of $A$ and $B$ into `__shared__` memory so each global element is reused $T$ times across inner-product `fmaf` operations, cutting global memory traffic by $T\times$.
- **Group quantization (`group_size = 128`)**: Sharing one FP32 scale $s_g$ per 128 quantized weights: $w_i = q_i \cdot s_{\lfloor i / 128 \rfloor}$.
- **Packed INT4 (`[-8, 7]` offset nibble packing)**: Storing two 4-bit weights per `uint8` byte (`lo = (b & 0x0F) - 8`, `hi = (b >> 4) - 8`), achieving `8×` storage compression vs FP32.
- **Grid-stride loop**: Looping `idx += gridDim.x * blockDim.x` so any tensor length $N$ executes safely inside bounded `grid_dim_x <= 65535` limits.

## 3. Worked example with small values

**A. Shared-memory tiling reuse (`512×512×512`, $T = 16$):**
- FLOPs = $2 \times 512^3 = 268.4\text{ MFLOPs}$.
- Naive GEMM reads $2 \times 512^3$ floats (`1.07 GB`).
- $16 \times 16$ tiled GEMM cuts global loads by **`16×`** to `67.1 MB`.

**B. Packed INT4 dequantization (`group_size = 4`, `scale = 0.25`):**
- Packed byte `0xA6`: low nibble `0x6 = 6` → `6 - 8 = -2` → `-0.50`; high nibble `0xA = 10` → `10 - 8 = +2` → `+0.50` (verified in CPU unit test `reference_dequant_int8_int4_and_fused_residual_rmsnorm_match_worked_examples`).

## 4. Architecture and data flow

```mermaid
flowchart LR
    A["kernels/cuda/tiled_gemm.cu"] --> C1["NVRTC sm_120 CUBIN"]
    B["kernels/cuda/dequant_int8_int4.cu"] --> C2["NVRTC sm_120 CUBIN"]
    C1 --> Bench1["Live RTX 5070: Tiled SGEMM vs cuBLAS 13 (512 & 1024)"]
    C2 --> Bench2["Live RTX 5070: INT8 (4x) & Packed INT4 (8x) Dequant (16.78M weights)"]
    Bench1 --> Ev["evidence/p09/rtx5070_gemm_dequant_study.json"]
    Bench2 --> Ev
```

## 5. Implementation plan and acceptance conditions

1. Add reviewed `kernels/cuda/tiled_gemm.cu` (`16×16` shared-memory tiled SGEMM with bounds guards) and `kernels/cuda/dequant_int8_int4.cu` (grid-stride INT8 & packed INT4 dequantization).
2. Add CPU references `ref_dequant_group_int8_f32` and `ref_dequant_packed_int4_f32` in `kernelx-workload`, safe launchers in `kernelx-cuda`, and live RTX 5070 research benchmark in `kernelx-bench`.
3. Verify odd-shape correctness (`127×129×65` GEMM vs `f64`, `n=1029, g=32` INT8/INT4 vs `f64`), benchmark live on RTX 5070, and save evidence to `evidence/p09/rtx5070_gemm_dequant_study.json`.

## 6. Code walkthrough (real paths and symbols)

- `kernels/cuda/tiled_gemm.cu`: `tiled_sgemm_f32` (uses two `__syncthreads()` per tile iteration — one after loading `tile_a`/`tile_b`, one after finishing FMA before overwriting shared tiles on the next iteration).
- `kernels/cuda/dequant_int8_int4.cu`: `dequant_group_int8_f32`, `dequant_packed_int4_f32` (grid-stride loops bounded safely within `grid_dim_x <= 65535`).
- `crates/kernelx-workload/src/reference.rs`: `ref_dequant_group_int8_f32`, `ref_dequant_packed_int4_f32`.
- `crates/kernelx-cuda/src/baselines.rs`: `launch_tiled_sgemm_raw`, `launch_dequant_int8_raw`, `launch_dequant_int4_raw`.
- `crates/kernelx-bench/tests/p09_gemm_dequant_and_graphs_gpu.rs`: live RTX 5070 comparison + evidence writer.

## 7. Rust/CUDA concepts, complexity and memory costs

- **GEMM arithmetic intensity:** At `1024×1024×1024`, $\text{FLOPs} = 2.147 \times 10^9$ and matrix traffic $= 12.58\text{ MB}$ → $\text{AI} = 170.7\text{ FLOP/byte}$ (deeply compute-bound!).
- **Why cuBLAS 13 beats `16×16` tiled SGEMM by `4.37×` at `1024³`:** Our `16×16` tile performs only 1 FMA per thread per shared-memory load pair (`2` shared loads per `2` FLOPs → shared-memory bandwidth bottleneck!), whereas cuBLAS uses register-level `8×8` / `16×8` thread micro-tiling (16× fewer shared loads per FMA), double-buffered async prefetch, and architecture-tuned SASS scheduling.
- **Dequantization bandwidth scaling (`16.78M` weights, `group_size = 128`):**
  - INT8 total DRAM traffic = `16.78 MB` (q) + `0.52 MB` (scales) + `67.11 MB` (FP32 out) = **`84.41 MB`**.
  - INT4 total DRAM traffic = `8.39 MB` (packed) + `0.52 MB` (scales) + `67.11 MB` (FP32 out) = **`76.02 MB`**.
  - Standalone dequant is dominated by writing the `67.11 MB` FP32 output (`84.41 / 76.02 = 1.111×`), matching our measured `287.4 / 254.8 = 1.128×` ratio! When fused on-the-fly inside quantized GEMV (never writing FP32 weights to DRAM), INT4 reduces DRAM traffic by **`~7.5×`**!

## 8. Safety invariants, alternatives and trade-offs

- **Invariant 1 (Double `__syncthreads()` in tiled GEMM):** Omitting the second `__syncthreads()` after the FMA loop creates a WAR race where fast warps overwrite `tile_a`/`tile_b` for tile `t+1` while slow warps still read tile `t`.
- **Invariant 2 (Honest status for blocked external SDKs):** CUTLASS headers are not installed (`BLOCKED_EXTERNAL_SDK`), and CUDA Graph Driver API capture (`cuStreamBeginCapture` / `cuGraphLaunch`) is explicitly documented as separate optional research scope rather than claiming unimplemented graph capture.

## 9. Commands, actual results and evidence

Commands executed on `NVIDIA GeForce RTX 5070 Laptop GPU` (`sm_120`):

```powershell
cargo test --offline -p kernelx-bench --test p09_gemm_dequant_and_graphs_gpu -- --ignored --nocapture
```

Raw evidence saved in `evidence/p09/rtx5070_gemm_dequant_study.json` (`execution_mode = "real_gpu"`):

| Study | Metric | Measured Result | Honest Analysis |
|---|---|---:|---|
| GEMM `[512×512×512]` | `16×16` Tiled vs cuBLAS 13 | `152.4 µs` (`1.76 TFLOP/s`) vs `88.6 µs` (`3.03 TFLOP/s`) | cuBLAS is **`1.72×` faster** (`max_err = 3.43e-5`) |
| GEMM `[1024×1024×1024]` | `16×16` Tiled vs cuBLAS 13 | `1148.0 µs` (`1.87 TFLOP/s`) vs `262.8 µs` (`8.17 TFLOP/s`) | cuBLAS is **`4.37×` faster** (`max_err = 6.87e-5`); proves register-blocking gap |
| Dequant INT8 (`16.78M`, `g=128`) | `4×` storage compression | **`287.4 µs`** (`293.7 GB/s`) | **`max_abs_err = 0.0`** (bit-exact vs `f64`) |
| Dequant INT4 (`16.78M`, `g=128`) | `8×` storage compression | **`254.8 µs`** (`298.3 GB/s`) | **`max_abs_err = 0.0`** (bit-exact vs `f64`, `1.128×` faster than INT8 standalone) |

## 10. Errors, debugging and fixes

1. **KERNELX `ResourceLimits` caught `grid_dim_x = 65536 > 65535` on 16M INT8 weights:** Launching `16,777,216 / 256 = 65,536` blocks exceeded our `65,535` `grid_dim_x` cap and failed closed before invoking CUDA. Fixed properly by converting both dequantization kernels to **grid-stride loops** with `block = 512` and `grid.min(65_535)`.

## 11. Interview questions

1. Why does `tiled_sgemm_f32` require **two** `__syncthreads()` barriers inside the `for (t = 0..num_tiles)` loop instead of one?
2. Why did cuBLAS 13 beat our `16×16` shared-memory tiled SGEMM by `4.37×` (`8.17 TFLOP/s` vs `1.87 TFLOP/s`) at `1024³` even though both use on-chip tiling?
3. Why was standalone packed INT4 dequantization only `1.128×` faster than INT8 dequantization even though INT4 weights are `2×` smaller in memory?
4. How does a grid-stride loop protect GPU kernels against `grid_dim_x` launch caps and irregular input sizes?
5. When do CUDA Graphs deliver large speedups on Windows WDDM, and when do they provide almost zero benefit?

## 12. Answers (read after attempting)

1. The first `__syncthreads()` ensures all threads finish loading `tile_a`/`tile_b` from global memory before any thread reads them (preventing RAW races). The second `__syncthreads()` ensures all threads finish computing FMAs on tile `t` before any thread overwrites `tile_a`/`tile_b` with tile `t+1` (preventing WAR races).
2. In a `16×16` tile where each thread computes only 1 output element, every FMA executes 2 shared-memory loads (`tile_a` + `tile_b`), saturating shared-memory load throughput and instruction issue. Production cuBLAS kernels compute an `8×8` (or Tensor Core `mma`) output patch per thread/warp in registers (reusing each loaded value 8× from registers) plus asynchronous double buffering.
3. Standalone dequantization still writes `67.1 MB` of FP32 outputs to global DRAM (`84.4 MB` INT8 total vs `76.0 MB` INT4 total → `1.111×` ratio). To unlock the full `4×–8×` decode speedup, dequantization must be fused directly inside the GEMV/MatMul kernel so FP32 weights stay in registers and are never materialized to DRAM.
4. A grid-stride loop decouples total problem size `N` from launch grid size `gridDim.x * blockDim.x`: the host clamps `gridDim.x` safely under `ResourceLimits` (or `2×SM_count`), and every thread strides through remaining elements until `idx >= N`.
5. CUDA Graphs dramatically reduce CPU/driver submission latency for long chains of tiny sub-10 µs kernels (common in batch-1 LLM decode on Windows WDDM). They give negligible benefit for large, multi-hundred-microsecond DRAM/compute-bound kernels like `[2048, 4096]` RMSNorm or `1024³` GEMM where GPU execution time already hides launch latency.

## 13. Hands-on exercise and expected behavior

**Exercise:** Extend `kernels/cuda/tiled_gemm.cu` locally to `2×2` thread register coarsening (each thread computes 4 output elements `c00, c01, c10, c11` inside a `32×32` tile using a `16×16` thread block) and re-run `p09_live_rtx5070_tiled_gemm_vs_cublas_and_dequant`. Observe shared-memory load instructions drop by `2×` and achieved GFLOP/s rise toward `3.0+ TFLOP/s` while `max_err` stays `< 1e-4`.

## 14. References, limitations and next step

- **Artifacts:** `kernels/cuda/tiled_gemm.cu`, `kernels/cuda/dequant_int8_int4.cu`, `evidence/p09/rtx5070_gemm_dequant_study.json`.
- **Limitations:** CUTLASS/FP8 SDK headers (`BLOCKED_EXTERNAL_SDK`) and CUDA Graph Driver capture remain explicitly scoped out of the minimal core runtime.
- **Next step (`Phase P10`):** Build an isolated tiny typed SSA elementwise IR + optimization passes (constant folding, dead code elimination, elementwise fusion lowering into KERNELX genomes) in `experiments/mlir/` and document our honest native Rust GPU (`cuda-rust` / `cutile-rs`) assessment in `experiments/cuda-rust/`.
