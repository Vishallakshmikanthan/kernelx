# P02-T01 | Rust CUDA Driver Host Runtime and Reviewed Vector-Add Kernel

Status: VERIFIED (FIRST MILESTONE ACHIEVED LIVE ON NVIDIA GeForce RTX 5070 Laptop GPU sm_120 — max_abs_err = 0.000e0 across N=4..1048576)

## 1. Problem and industry context

Real GPU systems cannot rely on opaque Python wrappers when managing VRAM lifetimes, asynchronous stream ordering, allocation budgets, and error handling. In P02-T01 we build KERNELX's **First Milestone**: a narrow, audited dynamic-loading Rust CUDA Driver host runtime (`crates/kernelx-cuda`) that runs our first reviewed CUDA kernel (`kernels/cuda/vector_add.cu`) on real NVIDIA Blackwell hardware (`sm_120`) while keeping CPU-only CI builds 100% link-free and green.

## 2. Prerequisites and glossary

- **RAII (Resource Acquisition Is Initialization):** Binding GPU handles (`CUcontext`, `CUstream`, `CUevent`, `CUdeviceptr`, `CUmodule`) to Rust structs whose `Drop` frees GPU resources deterministically after synchronizing.
- **Dynamic FFI (`libloading`):** Loading `nvcuda.dll` / `libcuda.so` and `nvrtc64_*.dll` / `libnvrtc.so` at runtime so CPU-only CI compiles without a CUDA SDK and gracefully reports `KernelxError::Blocked`.
- **Single-Owner GPU Thread (`Rc<CudaContext>`):** Because `Rc` is `!Send` and `!Sync`, Rust statically forbids sharing raw CUDA context pointers across threads, enforcing a dedicated GPU-owner thread architecture without `unsafe impl Send`.
- **Native CUBIN vs PTX (`nvrtcGetCUBIN`):** Compiling with `--gpu-architecture=sm_120` produces native Blackwell SASS machine instructions directly. On Vishal's laptop (Driver `616.56` / CUDA UMD `13.4` vs NVRTC Toolkit `13.5`), loading native `sm_120` CUBIN works cleanly without triggering PTX JIT version mismatch!

## 3. Worked example with small values

### Vector add $N = 10$, `block_dim = 4`
- `grid_dim = div_ceil(10, 4) = 3` blocks -> 12 threads (`idx = 0..11`).
- `if (idx < n)` disables threads `10` and `11` cleanly.
- Measured live on RTX 5070 (`sm_120`, 36 SMs, warp size 32): `n=10`, `block=4`, `max_abs_err = 0.000e0`, VRAM budget returned cleanly to `0` bytes after `release_after_event(&stop_evt)`.

## 4. Architecture and data flow

```mermaid
flowchart LR
  HOST["Rust Host (Rc<CudaContext>)"] -->|"1. cuMemAlloc_v2 (AllocationBudget)"| BUF["CudaBuffer<f32>"]
  HOST -->|"2. cuMemcpyHtoDAsync_v2"| STREAM["CudaStream"]
  SRC["kernels/cuda/vector_add.cu"] -->|"3. NVRTC -> sm_120 CUBIN (5546 B)"| MOD["CudaModule / CudaFunction"]
  MOD -->|"4. cuLaunchKernel (validated LaunchDims)"| STREAM
  STREAM -->|"5. cuEventRecord + cuEventSynchronize"| EVT["CudaEvent Fence"]
  EVT -->|"6. cuMemcpyDtoH_v2"| OUT["Host Vec<f32>"]
  OUT --> VER["Verify vs ref_vector_add_f32 (max_abs_err = 0.000e0)"]
```

## 5. Implementation plan and acceptance conditions

- **Implemented files:** `Cargo.toml`, `Cargo.lock`, `crates/kernelx-cuda/Cargo.toml`, `crates/kernelx-cuda/src/{lib.rs,ffi.rs,runtime.rs}`, `crates/kernelx-cuda/tests/vector_add_gpu_tests.rs`, `kernels/cuda/vector_add.cu`, `evidence/p02/p02_t01_vector_add_gpu.txt`.
- **Acceptance conditions verified:**
  1. `cpu_safe_allocation_budget_enforces_cap_and_overflow` passes on both CPU and GPU hosts.
  2. Live GPU `vector_add_f32` matches `ref_vector_add_f32` (`max_abs_err = 0.000e0`) for `N = 4, 10, 1023, 65536, 1_048_576` on RTX 5070 Laptop GPU (`sm_120`).
  3. `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and `cargo test --workspace` (**35 passed, 0 failed**) all exit `0`.

## 6. Code walkthrough (real paths and symbols)

- `crates/kernelx-cuda/src/ffi.rs`:
  - `CudaDriverApi::load`: dynamically loads `nvcuda.dll` / `libcuda.so.1`, resolves CUDA Driver symbols matching CUDA 13.5 `cuda.h` (`cuDevicePrimaryCtxRetain`, `cuMemAlloc_v2`, `cuMemcpyHtoDAsync_v2`, `cuModuleLoadData`, `cuLaunchKernel`, etc.), and invokes `cuInit(0)`.
  - `NvrtcApi::load`: dynamically locates `nvrtc64_*.dll` / `libnvrtc.so*` from `CUDA_PATH` or standard loader paths, resolving `nvrtcGetCUBINSize`/`nvrtcGetCUBIN` alongside `nvrtcGetPTX`.
- `crates/kernelx-cuda/src/runtime.rs`:
  - `AllocationBudget`: atomic checked VRAM budget tracker (`try_reserve`, `release`).
  - `CudaContext::new`: retains primary context, queries live device attributes (`COMPUTE_CAPABILITY_MAJOR/MINOR`, `WARP_SIZE`, `MULTIPROCESSOR_COUNT`, `MAX_THREADS_PER_BLOCK`, `MAX_SHARED_MEMORY_PER_BLOCK`, `cuMemGetInfo_v2`), intersects `ResourceLimits` with actual hardware limits, and returns `Rc<CudaContext>`.
  - `CudaStream`, `CudaEvent`, `CudaBuffer<T>` (with `release_after_event`), `CudaModule`, `CudaFunction::launch`.
  - `compile_cuda_for_device`: validates `max_source_bytes`, compiles to dynamically queried `sm_XY` CUBIN (falling back to `compute_XY` PTX), captures full NVRTC diagnostic log.
  - `run_vector_add_f32`: safe end-to-end host launcher for `kernels/cuda/vector_add.cu`.

## 7. Rust/CUDA concepts, complexity and memory costs

- **Memory cost:** `vector_add` allocates $3 \times 4N = 12N$ bytes of VRAM (`d_a`, `d_b`, `d_c`), capped by `AllocationBudget`. For $N = 1,048,576$, peak VRAM = `12 MiB` (returns to `0` bytes after `release_after_event`).
- **Time complexity:** $O(N)$ parallel work across $36$ SMs on RTX 5070; single diagnostic launch at $N = 1,048,576$ took `0.0447 ms` (diagnostic only; statistically rigorous warmup + 100-sample microbenchmarking arrives in P05).
- **Unsafe isolation:** `crates/kernelx-cuda/Cargo.toml` sets `unsafe_code = "deny"` and allows `unsafe` strictly inside `ffi.rs` and `runtime.rs`, with `// SAFETY:` proofs on every block.

## 8. Safety invariants, alternatives and trade-offs

- **Safety invariants:**
  - `CudaBuffer::Drop` calls `cuCtxSynchronize` before `cuMemFree_v2`, guaranteeing no asynchronous kernel reads freed VRAM even on early error return.
  - `CudaBuffer::copy_from_host_on_stream` synchronizes the stream before returning so the borrowed `&[T]` slice cannot be dropped mid-DMA.
  - `CudaFunction::launch` validates `LaunchDims` against both `ResourceLimits` and live queried GPU limits before `cuLaunchKernel`.
- **Trade-offs:** Returning `Rc<CudaContext>` instead of `Arc<CudaContext>` prevents cross-thread context races at compile time, matching KERNELX's dedicated GPU-owner thread architecture.

## 9. Commands, actual results and evidence

Live output captured in `evidence/p02/p02_t01_vector_add_gpu.txt`:
- Device: `NVIDIA GeForce RTX 5070 Laptop GPU | CC 12.0 (sm_120) | SMs=36 | warp=32 | free=7013 MiB / total=8123 MiB`
- Artifact: `NVRTC Cubin target=sm_120 nvrtc=13.5 size=5546 bytes`
- Results: `n=4, 10, 1023, 65536, 1048576` -> all `PASS` with `max_abs_err=0.000e0`.
- Workspace checks: `cargo fmt --all -- --check` (`0`), `cargo clippy --workspace --all-targets -- -D warnings` (`0`), `cargo test --workspace` (`35 passed, 0 failed`).

## 10. Errors, debugging and fixes

1. **Invalid Rust numeric literal suffix `0_c_int`:** Replaced with typed bindings `let mut count: c_int = 0;`.
2. **Clippy pedantic `borrow_as_ptr` on raw FFI pointers:** Replaced `&mut x` with `&raw mut x` across all C Driver API and NVRTC calls (Rust 2024/1.101 best practice avoiding intermediate mutable references).
3. **Clippy `arc_with_non_send_sync` on `Arc<CudaContext>`:** Switched `CudaContext` ownership to `Rc<CudaContext>` so single-thread GPU context confinement is statically enforced by the compiler!

## 11. Interview questions

1. Why did compiling to native `sm_120` CUBIN via `nvrtcGetCUBIN` succeed on Driver CUDA UMD `13.4` even though the installed NVRTC toolkit is `13.5`?
2. Why does `CudaContext::new` return `Rc<CudaContext>` instead of `Arc<CudaContext>`?
3. Why must `CudaBuffer::copy_from_host_on_stream` synchronize the stream before returning when taking a borrowed `&[T]` slice?
4. Why does `CudaBuffer::Drop` synchronize the CUDA context before calling `cuMemFree_v2`?
5. Why is `kernelx-cuda` loaded dynamically with `libloading` instead of linking `cuda.lib` / `-lcuda` at compile time?

## 12. Answers (read after attempting)

1. PTX requires the driver's JIT compiler to understand the PTX ISA version emitted by the toolkit (which fails when toolkit PTX > driver UMD). Native `sm_120` CUBIN already contains hardware SASS machine instructions for Blackwell, bypassing PTX JIT compilation.
2. `CUcontext` (`*mut c_void`) is `!Send`/`!Sync` and thread-local bound via `cuCtxSetCurrent`. `Rc<CudaContext>` makes accidental cross-thread sharing a compile-time error, enforcing a dedicated GPU-owner thread.
3. Because `cuMemcpyHtoDAsync_v2` returns immediately while DMA still reads host memory; if the caller drops or mutates the `&[T]` slice before the stream finishes, it causes a use-after-free or data race.
4. If an asynchronous kernel is still reading `self.ptr` on a stream when a Rust scope exits early (e.g., on `?` error return), freeing VRAM before synchronization causes illegal GPU memory access (`CUDA_ERROR_ILLEGAL_ADDRESS`).
5. Dynamic loading lets CPU-only CI runners compile and test the entire Rust workspace without installing the NVIDIA CUDA Toolkit, cleanly returning `KernelxError::Blocked` when `nvcuda.dll`/`libcuda.so` is absent.

## 13. Hands-on exercise and expected behavior

1. Run `cargo test -p kernelx-cuda -- --nocapture` and inspect the live `sm_120`, SM count, CUBIN size, and `max_abs_err=0.000e0` output.
2. Add a test case in `crates/kernelx-cuda/tests/vector_add_gpu_tests.rs` with `n = 17` and `block_threads = 32` (1 partial warp) and verify `max_abs_err <= 1e-6`.

## 14. References, limitations and next step

- **References:** CUDA Driver API (`cuda.h`), NVRTC (`nvrtc.h`), `evidence/p02/p02_t01_vector_add_gpu.txt`.
- **Limitations:** Single-launch elapsed time reported here is a quick diagnostic—not a benchmark (warmup, 100-sample distributions, and interleaving arrive in P05).
- **Next step:** Execute **`P02-T02`** to implement and verify reviewed CUDA baseline kernels for fused elementwise, row-wise stable softmax, RMSNorm, and SwiGLU using warp shuffle (`__shfl_down_sync`) and shared-memory reductions on odd and large shapes!
