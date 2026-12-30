# P02-T02 | Reviewed CUDA Baselines: Elementwise, Softmax, RMSNorm, and SwiGLU

Status: VERIFIED (All 4 reviewed CUDA baselines passed live on NVIDIA GeForce RTX 5070 Laptop GPU sm_120 across odd, wide, and non-multiple block sizes)

## 1. Problem and industry context

Modern AI operators rely on fused elementwise activations (`SiLU`, `SwiGLU`) and row-wise reductions (`softmax`, `RMSNorm`). Implementing reductions correctly on NVIDIA GPUs requires coordinating 32-thread warps via `__shfl_down_sync`, combining warp partials through fast on-chip `__shared__` memory with non-divergent `__syncthreads()` barriers, and supporting arbitrary non-power-of-two shapes (`127`, `8193`) and non-power-of-two warp-multiple block sizes (`96`).

## 2. Prerequisites and glossary

- **Warp Shuffle (`__shfl_down_sync(0xffffffffu, val, offset)`):** Register-to-register lane reduction within a 32-thread warp without shared-memory transactions.
- **Shared Memory (`__shared__ float shared[32]`):** Per-block on-chip SRAM storing one partial sum/max per warp (up to 32 warps = 1024 threads).
- **Barrier Uniformity (`__syncthreads()`):** Every thread in a block must reach every `__syncthreads()`; early returns before a barrier cause deadlocks unless all threads in the block take the same branch (`row >= rows` is uniform across the block).
- **Block-Stride Row Loop (`for (j = tid; j < cols; j += blockDim.x)`):** Allows any row length (`4`, `127`, `4096`, `8193`) to run safely on a fixed block size.

## 3. Worked example with small values

For `blockDim.x = 96` (3 warps) on `32x127` softmax:
- Warp 0 (`tid 0..31`), Warp 1 (`tid 32..63`), Warp 2 (`tid 64..95`) stride across `cols = 127`.
- Each warp reduces its 32 lanes via 5 shuffle steps (`offset = 16, 8, 4, 2, 1`), writing 3 values into `shared[0..3]`.
- After `__syncthreads()`, Warp 0 loads `shared[0..3]` (lanes `3..31` load identity `-FLT_MAX` or `0.0f`), reduces to `shared[0]`, and broadcasts after `__syncthreads()`.

## 4. Architecture and data flow

```mermaid
flowchart LR
  CU["kernels/cuda/{fused_elementwise,swiglu,softmax_rowwise,rmsnorm}.cu"] --> NVRTC["compile_cuda_for_device (sm_120 CUBIN)"]
  NVRTC --> HOST["kernelx_cuda::baselines launchers"]
  HOST --> GPU["RTX 5070 Laptop GPU (1 block/row for reductions)"]
  GPU --> VER["Elementwise & Row-Sum Check vs kernelx_workload::reference (f64)"]
```

## 5. Implementation plan and acceptance conditions

- **Implemented files:** `kernels/cuda/{fused_elementwise.cu,swiglu.cu,softmax_rowwise.cu,rmsnorm.cu}`, `crates/kernelx-cuda/src/baselines.rs`, `crates/kernelx-cuda/src/lib.rs`, `crates/kernelx-cuda/tests/baseline_kernels_gpu_tests.rs`, `evidence/p02/p02_t02_baselines_gpu.txt`.
- **Acceptance conditions verified:** All 11 shape/operator combinations (`1023`, `65536`, `131072`, `1x4`, `32x127` with `block=96`, `128x4096`, `4x8193`) passed live on RTX 5070 with `max_abs_err <= 1.91e-6`, softmax row sums within `1e-4` of `1.0`, and `allocated_bytes == 0`.

## 6. Code walkthrough (real paths and symbols)

- `kernels/cuda/fused_elementwise.cu` (`fused_elementwise_f32`) & `kernels/cuda/swiglu.cu` (`swiglu_f32`): branch-stabilized `silu_stable_f32` using `fmaf` and `expf`.
- `kernels/cuda/softmax_rowwise.cu` (`softmax_rowwise_f32`): 3-pass max-shifted stable row-wise softmax using `warp_reduce_max`, `warp_reduce_sum`, and `shared[32]`.
- `kernels/cuda/rmsnorm.cu` (`rmsnorm_rowwise_f32`): `fmaf(v, v, local_sq)` sum-of-squares reduction + `rsqrtf(block_sq / cols + eps)`.
- `crates/kernelx-cuda/src/baselines.rs`: `RmsNormLaunchConfig`, `validate_warp_multiple`, `run_fused_elementwise_f32`, `run_swiglu_f32`, `run_softmax_rowwise_f32`, `run_rmsnorm_rowwise_f32`.

## 7. Rust/CUDA concepts, complexity and memory costs

- **Time complexity:** $O(\text{rows} \times \text{cols})$ work; softmax reads each row 3 times (max, sum, normalize) in this simple baseline (fused/online softmax optimization studied in P07/P11).
- **Shared memory:** Constant `32 * 4 = 128` bytes per block regardless of row length `cols`, enabling arbitrarily wide rows (`8193+`) without exceeding the 48 KiB shared-memory limit.

## 8. Safety invariants, alternatives and trade-offs

- **Safety invariants:** `validate_warp_multiple` enforces `block_threads % 32 == 0 && block_threads <= 1024` so `0xffffffffu` full-warp shuffle masks are always valid for every active warp and `shared[32]` never overflows!
- **Trade-offs:** 3-pass global-memory softmax is simple, numerically rock-solid, and handles huge `cols`, while P07 will explore register/shared caching and vectorized `float4` variants for speed.

## 9. Commands, actual results and evidence

Live RTX 5070 (`sm_120`) evidence in `evidence/p02/p02_t02_baselines_gpu.txt`:
- `fused_elementwise` (`1023`, `65536`, `block=192`): `max_abs_err = 9.537e-7`
- `swiglu` (`1023`, `131072`, `block=256`): `max_abs_err <= 1.907e-6`
- `softmax` (`1x4`, `32x127` `block=96`, `128x4096`, `4x8193`): `max_abs_err <= 5.960e-8`, every row sum within `1e-4` of `1.0`
- `rmsnorm` (`1x4`, `32x127` `block=96`, `128x4096`): `max_abs_err <= 4.768e-7`

## 10. Errors, debugging and fixes

1. **Clippy `too_many_arguments` (8/7) on `run_rmsnorm_rowwise_f32`:** Refactored `(rows, cols, eps, block_threads)` into typed `RmsNormLaunchConfig`, improving readability and clearing `-D warnings`.

## 11. Interview questions

1. Why does `softmax_rowwise_f32` require `blockDim.x` to be a multiple of 32 when calling `__shfl_down_sync(0xffffffffu, ...)`?
2. Why is `if (row >= rows) return;` safe before `__syncthreads()`, whereas `if (tid >= cols) return;` before `__syncthreads()` would deadlock?
3. Why does `shared[32]` suffice for any `blockDim.x <= 1024` and any row width `cols` (even `cols = 8193`)?
4. Why does `rmsnorm_rowwise_f32` compute `rsqrtf` once in lane 0 and broadcast via `shared[0]` instead of calling `rsqrtf` in every thread?
5. Why is `fused_elementwise_f32` expected to outperform three separate kernels (`mul`, `add`, `silu`) on large vectors?

## 12. Answers (read after attempting)

1. `__shfl_down_sync(0xffffffffu, ...)` requires all 32 lanes of the warp to participate; a partial warp with inactive lanes violates the full-mask contract.
2. `row = blockIdx.x` is identical for every thread in a block, so either all threads return or none do. `tid >= cols` differs across threads inside a block, causing active threads to stall forever at `__syncthreads()`.
3. A CUDA block has at most 1024 threads = 32 warps, so after warp-level reduction each warp produces exactly 1 float (`32` floats total), while the block-stride loop handles arbitrarily large `cols`.
4. `rsqrtf` is an SFU transcendental instruction; computing it once per row avoids redundant SFU traffic and guarantees every element in the row uses the exact same `inv_rms` scalar.
5. Unfused execution writes and re-reads intermediate buffers to global VRAM twice (extra $16N$ bytes of traffic); fusion keeps intermediates in per-thread registers.

## 13. Hands-on exercise and expected behavior

1. Run `cargo test -p kernelx-cuda --test baseline_kernels_gpu_tests -- --nocapture`.
2. Add a test shape `(7, 513, 128)` for `softmax` and verify `max_abs_err <= 1e-5` and every row sums to `1.0`.

## 14. References, limitations and next step

- **References:** CUDA C++ Best Practices Guide; Triton Fused Softmax Tutorial; `evidence/p02/p02_t02_baselines_gpu.txt`.
- **Next step:** Execute **`P02-T03`** (trusted dynamic cuBLAS GEMM adapter + row-major/column-major leading-dimension lesson) and **`P02-T04`** (memory lifecycle tests + live Compute Sanitizer `memcheck`/`racecheck`/`initcheck`/`synccheck` gate!).
