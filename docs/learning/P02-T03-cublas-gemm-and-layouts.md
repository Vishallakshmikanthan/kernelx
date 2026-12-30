# P02-T03 | Trusted cuBLAS GEMM Baseline and Row-Major vs Column-Major Layouts

Status: VERIFIED (Live cuBLAS 13 SGEMM passed on RTX 5070 sm_120 for exact 2x2x3, odd 127x129x65, and 256x256x256; max_abs_err <= 4.77e-6)

## 1. Problem and industry context

Dense matrix multiplication ($C_{M \times N} = A_{M \times K} \cdot B_{K \times N}$, shape tuple `(M, N, K)`) dominates linear layers and attention projections. Before attempting custom tiled GEMM kernels (Phase P09), KERNELX integrates a dynamically loaded **cuBLAS** baseline (`crates/kernelx-cuda/src/cublas.rs`) so all future GEMM experiments compare against vendor-tuned math under exact matching layouts.

## 2. Prerequisites and glossary

- **cuBLAS (`cublas64_13.dll` / `libcublas.so`):** NVIDIA's vendor-optimized BLAS library using **column-major** storage.
- **Zero-Copy Row-Major Trick ($C^T = B^T A^T$):** Row-major bytes of $A_{M \times K}$ represent column-major $A^T_{K \times M}$ (`lda = K`). Calling `cublasSgemm_v2(OP_N, OP_N, N, M, K, 1.0, B, N, A, K, 0.0, C, N)` writes row-major $C_{M \times N}$ directly with zero extra transpose copies.
- **Cold-Start Library Initialization:** The very first cuBLAS call lazily loads internal SASS kernels for the active architecture (`sm_120`), adding ~100 ms of one-time latency that must never be mixed into steady-state kernel benchmarks.

## 3. Worked example with small values

$M = 2, N = 2, K = 3$: $A = [[1,2,3],[4,5,6]]$, $B = [[7,8],[9,10],[11,12]] \implies C = [[58, 64], [139, 154]]$. Live RTX 5070 cuBLAS output matched `[58.0, 64.0, 139.0, 154.0]` bit-for-bit!

## 4. Architecture and data flow

```mermaid
flowchart LR
  HOST["Row-Major A (M*K), B (K*N)"] --> BUF["CudaBuffer<f32>"]
  BUF --> BLAS["CublasHandle::sgemm_row_major (cublas64_13.dll)"]
  BLAS --> OUT["Row-Major C (M*N)"]
  OUT --> REF["Verify vs CPU f64 GEMM"]
```

## 5. Implementation plan and acceptance conditions

- **Implemented files:** `crates/kernelx-cuda/src/cublas.rs`, `crates/kernelx-cuda/src/lib.rs`, `crates/kernelx-cuda/tests/cublas_gemm_gpu_tests.rs`, `evidence/p02/p02_t03_cublas_gpu.txt`.
- **Acceptance verified:** Exact `2x2x3`, odd `127x129x65` (`max_abs_err = 1.907e-6`), and `256x256x256` (`max_abs_err = 4.768e-6`) all passed live on RTX 5070 with zero VRAM leaks.

## 6. Code walkthrough (real paths and symbols)

- `crates/kernelx-cuda/src/cublas.rs`: `CublasApi::load` (discovers `cublas64_*.dll`/`libcublas.so*` dynamically), `GemmDims`, `CublasHandle::new`, `CublasHandle::sgemm_row_major` (checked dimension products, `cublasSetStream_v2`, `cublasSgemm_v2`, event sync, `release_after_event`), and RAII `Drop`.

## 7. Rust/CUDA concepts, complexity and memory costs

- **FLOP count:** $2MNK$ floating-point operations; algorithmic minimum memory traffic is $4(MK + KN + MN)$ bytes.
- **Memory cost:** Allocates `A`, `B`, `C` in VRAM under `AllocationBudget`; returns to `0` bytes upon completion.

## 8. Safety invariants, alternatives and trade-offs

- **Safety invariants:** Checked `m.checked_mul(k)`, `k.checked_mul(n)`, `m.checked_mul(n)` and `c_int::try_from` prevent integer truncation before passing leading dimensions to C `cublasSgemm_v2`; `CublasHandle::Drop` synchronizes before `cublasDestroy_v2`.
- **Trade-off:** Dynamic loading avoids compile-time `cublas.lib` linkage on CPU-only CI runners while keeping real GPU execution intact.

## 9. Commands, actual results and evidence

Live evidence in `evidence/p02/p02_t03_cublas_gpu.txt`:
- `2x2x3`: exact `[58, 64, 139, 154]` (`99.88 ms` first-call cuBLAS cold init!)
- `127x129x65`: `max_abs_err = 1.907e-6` (`20.85 ms` un-warmed)
- `256x256x256`: `max_abs_err = 4.768e-6` (`3.13 ms` un-warmed)

## 10. Errors, debugging and fixes

1. **Clippy `missing_fields_in_debug`:** Updated `Debug for CublasHandle` to call `.finish_non_exhaustive()`.

## 11. Interview questions

1. Why does passing `(B, A)` with swapped `(N, M)` to column-major `cublasSgemm_v2` compute row-major $C = A B$ without copying memory?
2. Why did the tiny `2x2x3` cuBLAS call take `99.88 ms` while `256x256x256` took `3.13 ms`?
3. What happens if `lda` (leading dimension) is set to `M` instead of `K` for row-major $A_{M \times K}$ when $M \ne K$?
4. Why does `sgemm_row_major` use `c_int::try_from(m)` instead of `m as i32`?
5. Why is the arithmetic intensity of dense GEMM proportional to $O(\min(M, N, K))$ rather than constant like `vector_add`?

## 12. Answers (read after attempting)

1. Because row-major storage of $X$ is identical in memory to column-major storage of $X^T$, and $(AB)^T = B^T A^T$.
2. The first cuBLAS launch initializes internal library heuristics and loads SASS kernels for `sm_120`; this cold-start overhead is why P05 requires warmup iterations before timing.
3. cuBLAS strides across columns by the wrong step, reading wrong elements or reading past the end of `d_A` (out-of-bounds VRAM read).
4. `as i32` silently wraps or turns huge `usize` values negative; `try_from` fails closed with `ArithmeticOverflow`.
5. GEMM does $2MNK$ FLOPs on $4(MK + KN + MN)$ bytes of data, so each loaded element is reused $O(N)$ or $O(M)$ times (enabling compute-bound tiled execution).

## 13. Hands-on exercise and expected behavior

1. Run `cargo test -p kernelx-cuda --test cublas_gemm_gpu_tests -- --nocapture`.
2. Add a rectangular shape `GemmDims { m: 64, n: 192, k: 33 }` and verify it matches `cpu_gemm_f64` within `1e-3`.

## 14. References, limitations and next step

- **References:** NVIDIA cuBLAS API (`cublas_api.h`); `evidence/p02/p02_t03_cublas_gpu.txt`.
- **Next step:** Execute **`P02-T04`** (memory lifecycle & error tests + live **Compute Sanitizer** `memcheck`, `racecheck`, `initcheck`, `synccheck` gate on RTX 5070!).
