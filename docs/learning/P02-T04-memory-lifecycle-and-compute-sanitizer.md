# P02-T04 | Device Memory Lifecycle, Driver Error Mapping, and Compute Sanitizer Gate

Status: VERIFIED (Phase P02 gate passed live on RTX 5070 sm_120: all 4 Compute Sanitizer tools — memcheck, racecheck, initcheck, synccheck — passed with 0 errors & 0 hazards after catching and fixing a real shared-memory WAR race in softmax_rowwise.cu!)

## 1. Problem and industry context

Passing numerical tests does not guarantee a CUDA kernel is free of out-of-bounds reads, uninitialized VRAM reads, barrier divergence, or shared-memory race conditions. During P02-T04, NVIDIA's **Compute Sanitizer** proved its exact real-world value: `memcheck`, `initcheck`, and `synccheck` all passed, while **`racecheck` caught a real Write-After-Read (WAR) shared-memory hazard in `kernels/cuda/softmax_rowwise.cu`** even though all 11 numerical tests had already passed!

## 2. Prerequisites and glossary

- **`memcheck`:** Out-of-bounds global/shared memory accesses and memory leaks.
- **`racecheck`:** Shared-memory RAW, WAR, and WAW data hazards caused by missing `__syncthreads()`.
- **`initcheck`:** Reads from uninitialized device VRAM allocations.
- **`synccheck`:** Barrier divergence (`__syncthreads()` called by a subset of threads in a block).
- **Honest Limit:** Passing all 4 sanitizer tools verifies the tested code paths and shapes only—it is **not** a formal proof or hostile GPU security sandbox (`docs/THREAT_MODEL.md`).

## 3. Worked example with small values

### The real WAR shared-memory hazard caught by `racecheck` in `softmax_rowwise.cu`
In Pass 1, thread 0 wrote `shared[0] = block_max`, followed by `__syncthreads()`, and then every warp executed `float row_max = shared[0];`. Immediately afterward in Pass 2, Warp 0 computed `local_sum` and wrote `shared[0] = local_sum;` **without** a barrier after `row_max = shared[0]`. If Warp 0 ran faster than Warp 2, Warp 0 could overwrite `shared[0]` before Warp 2 finished reading `row_max`! Adding `__syncthreads();` immediately after `float row_max = shared[0];` eliminated all **140 WAR hazards** (`0 errors, 0 warnings`).

## 4. Architecture and data flow

```mermaid
flowchart LR
  BIN["kernelx-cuda baseline_kernels_gpu_tests.exe"] --> MC["compute-sanitizer --tool memcheck (0 errors)"]
  BIN --> RC["compute-sanitizer --tool racecheck (0 hazards after WAR fix)"]
  BIN --> IC["compute-sanitizer --tool initcheck (0 errors)"]
  BIN --> SC["compute-sanitizer --tool synccheck (0 errors)"]
  MC & RC & IC & SC --> EVID["evidence/p02/compute_sanitizer_report.txt"]
```

## 5. Implementation plan and acceptance conditions

- **Implemented files:** `crates/kernelx-cuda/tests/lifecycle_and_errors_gpu_tests.rs`, `kernels/cuda/softmax_rowwise.cu` (WAR race fix), `evidence/p02/compute_sanitizer_report.txt`.
- **Acceptance conditions verified:** Allocation budget exhaustion + RAII recovery, NVRTC syntax diagnostic capture, `CUDA_ERROR_NOT_FOUND` mapping, `LaunchDims` pre-launch rejection, 5 event-fenced cycles with 0 leaked bytes, and all 4 Compute Sanitizer tools exiting `0` with `0 errors / 0 hazards`.

## 6. Code walkthrough (real paths and symbols)

- `kernels/cuda/softmax_rowwise.cu`: added `__syncthreads();` immediately after `float row_max = shared[0];` before Pass 2 reuses `shared[]`.
- `crates/kernelx-cuda/tests/lifecycle_and_errors_gpu_tests.rs`:
  - `gpu_allocation_budget_enforces_cap_and_recovers_on_raii_drop`
  - `gpu_driver_error_mapping_nvrtc_diagnostics_and_event_reclamation`

## 7. Rust/CUDA concepts, complexity and memory costs

- **Cost of the extra `__syncthreads()`:** ~10–20 clock cycles per row (negligible compared to global memory reads across `cols`), completely eliminating non-deterministic shared-memory corruption.
- **Zero `unsafe` in tests:** Enforced by `unsafe_code = "deny"` in `crates/kernelx-cuda/Cargo.toml`.

## 8. Safety invariants, alternatives and trade-offs

- **Alternative to `__syncthreads()`:** Allocate two separate arrays (`__shared__ float shared_max[32]; __shared__ float shared_sum[32];`). Both work; explicit `__syncthreads()` keeps shared memory usage minimal (128 bytes) and teaches barrier discipline clearly.

## 9. Commands, actual results and evidence

Captured live on RTX 5070 (`sm_120`, Compute Sanitizer `2026.4.0.0`) in `evidence/p02/compute_sanitizer_report.txt`:
- `memcheck`: `EXIT_CODE=0`, `ERROR SUMMARY: 0 errors`
- `racecheck` (before fix): `EXIT_CODE=1`, `140 hazards (1 error, 1 warning)` in `softmax_rowwise_f32`
- `racecheck` (after fix): `EXIT_CODE=0`, `RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)`
- `initcheck`: `EXIT_CODE=0`, `ERROR SUMMARY: 0 errors`
- `synccheck`: `EXIT_CODE=0`, `ERROR SUMMARY: 0 errors`
- Workspace checks: `cargo fmt` (`0`), `cargo clippy --workspace --all-targets -- -D warnings` (`0`), `cargo test --workspace` (**40 passed**, 0 failed).

## 10. Errors, debugging and fixes

1. **Real WAR shared-memory race in `kernels/cuda/softmax_rowwise.cu`:** Caught by `compute-sanitizer --tool racecheck` (`140 hazards` between reading `shared[0]` and Pass 2 writing `shared[warp_id]`). Fixed with `__syncthreads();` after `row_max = shared[0];`.
2. **`unsafe_code = "deny"` in `lifecycle_and_errors_gpu_tests.rs`:** Replaced raw `unsafe { func.launch(...) }` test call with safe `ctx.limits().validate_launch_dims` + `run_vector_add_f32(..., 2048)`.

## 11. Interview questions

1. Explain what a Write-After-Read (WAR) shared-memory hazard is and how `softmax_rowwise.cu` triggered one before the fix.
2. Why did all 11 numerical GPU tests pass *even while* the WAR race existed?
3. What is the difference between `memcheck`, `racecheck`, `initcheck`, and `synccheck`?
4. Why does KERNELX run Compute Sanitizer separately from microbenchmarks?
5. Why is passing all four Compute Sanitizer tools still not a security sandbox for untrusted GPU code?

## 12. Answers (read after attempting)

1. A WAR hazard occurs when one thread/warp overwrites a shared-memory slot before another thread/warp finishes reading the previous value stored there. Warp 0 wrote `shared[0] = local_sum` in Pass 2 before slower warps read `shared[0]` (`row_max`) from Pass 1.
2. On a given warp schedule, warps often read `shared[0]` before Warp 0 finishes Pass 2, masking the race until SM occupancy, block size, or architecture timing shifts—which is why `racecheck` is mandatory.
3. `memcheck` catches out-of-bounds accesses/leaks; `racecheck` catches shared-memory RAW/WAR/WAW hazards; `initcheck` catches reads of uninitialized VRAM; `synccheck` catches divergent `__syncthreads()` calls.
4. Sanitizer instrumentation slows kernels by 10x–100x (notice our 0.02 ms softmax became 16.7 ms under `racecheck`), so instrumented latencies are completely invalid for benchmarking.
5. Sanitizer only instruments tested dynamic execution paths and cannot defend against kernel-driver exploits, infinite loops/TDR hangs, or DMA/side-channel attacks.

## 13. Hands-on exercise and expected behavior

1. Inspect `evidence/p02/compute_sanitizer_report.txt` and verify all 4 tools show `EXIT_CODE=0` and `0 errors / 0 hazards`.
2. Re-run `compute-sanitizer --tool racecheck` yourself on the compiled `baseline_kernels_gpu_tests` executable.

## 14. References, limitations and next step

- **Phase P02 Gate:** PASSED LIVE ON NVIDIA GeForce RTX 5070 Laptop GPU (`sm_120`) — real CUDA Driver runtime, 5 reviewed baseline kernels + cuBLAS SGEMM, zero VRAM leaks, and 0 errors/hazards across all 4 Compute Sanitizer tools!
- **Next step:** Begin **Phase P03 (`kernelx-compiler`)** — NVRTC compiler service, typed template rendering, SHA-256 content-addressed compilation cache, and versioned compile worker protocol!
