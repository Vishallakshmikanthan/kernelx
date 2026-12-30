# KERNELX Systems & GPU Engineering Interview Guide

> Prepared for Vishal Lakshmikanthan. Every metric, bug story, and architectural trade-off below is backed by real code and live RTX 5070 (`sm_120`) measurements committed in this repository.

---

## 1. Project Pitch Scripts

### 60-Second Elevator Pitch
> "I built **KERNELX**, a 15-crate Rust-native GPU kernel optimization and verification laboratory. Instead of blindly running LLM-generated CUDA code, KERNELX uses a safe Rust control plane (`unsafe_code = "forbid"` in 14 of 15 crates) to search a typed parameter space, compile native `sm_120` CUBINs via NVRTC with SHA-256 content-addressed caching, verify every candidate against `f64` CPU/PyTorch references with sentinel-buffer and immutability guards, benchmark with interleaved CUDA-event A/B trials, and export versioned binary bundles (`kernelx_ferrum_abi_v1`) with fail-closed fallback. On an RTX 5070 Laptop GPU, fusing `residual + RMSNorm` with aligned `float4` loads hit **1.223×–1.228× speedup** — **97.9% of the 1.25× Roofline DRAM ceiling** — and Compute Sanitizer caught and helped me fix a real 140-hazard shared-memory WAR race that passed every functional accuracy test."

### 3-Minute Technical Deep-Dive Structure
1. **Architecture & Safety (30s):** Strict 15-crate DAG; `kernelx-core` and `kernelx-search` have zero CUDA deps; only `kernelx-cuda` touches raw Driver/NVRTC/cuBLAS FFI via `libloading`, confined to a single GPU-owner thread via `Rc<CudaContext>` (`!Send`, `!Sync`) and RAII `CudaBuffer::release_after_event`.
2. **Real Systems Bugs Solved (60s):**
   - Driver `13.4` vs Toolkit `13.5` PTX JIT skew solved by compiling directly to native `sm_120` CUBIN (`nvrtcGetCUBIN`).
   - 140 shared-memory WAR hazards caught by `compute-sanitizer --tool racecheck` in `softmax_rowwise.cu` despite passing all `f64`/PyTorch checks -> fixed with trailing `__syncthreads()`.
   - Laptop DVFS drop (`11001 → 9001 MHz`, `1.222×`) matched `rms_norm` latency shift (`1.219×`), proving pure DRAM bandwidth saturation and motivating interleaved A/B timing.
3. **Optimization Wins & Honest Boundaries (60s):**
   - Evolutionary search beat `softmax [1024×4096]` baseline by `1.083×` (`794.9 GB/s`) on held-out A/B.
   - Flagship `fused_residual_rmsnorm` `float4` hit `1.223×` (`486.2 → 397.4 µs`) vs unfused, hitting 97.9% of theoretical `1.250×` DRAM reduction.
   - Honest negative/research comparisons: `16×16` tiled SGEMM (`1.87 TFLOP/s`) vs cuBLAS 13 (`8.17 TFLOP/s`, `4.37×` faster due to register micro-tiling), bit-exact INT8/INT4 dequantization (`298 GB/s`), and single-pass FlashAttention online softmax (`max_err = 1.19e-7`, `2 MB` HBM avoided at `N=512`).
4. **Reliability & Productionization (30s):** Checksummed WAL (`evaluations.jsonl`) with torn-tail crash recovery, atomic `create_new` exclusive GPU leases, fatal GPU quarantine halting, and standalone FERRUM ABI consumer verification.

---

## 2. Top 25 High-Signal Technical Interview Questions & Model Answers

### GPU Architecture & CUDA Execution
1. **Why can a CUDA kernel pass 100% of numerical accuracy tests yet still contain a real race condition?**
   Because warp scheduling on a given GPU/clock can happen to execute warps near-lockstep, hiding a missing `__syncthreads()`. In KERNELX `softmax_rowwise.cu`, Warp 0 wrote Pass 2 `smem[0]` before slower warps read Pass 1 `row_max = smem[0]` — passing every numerical test until `compute-sanitizer --tool racecheck` flagged 140 WAR hazards.
2. **Explain the difference between PTX and CUBIN, and how CUBIN solved a Driver/Toolkit mismatch.**
   PTX is virtual GPU assembly JIT-compiled by the GPU driver at load time; if Toolkit PTX ISA > Driver max PTX ISA (here Toolkit `13.5` vs Driver `13.4`), `cuModuleLoadData` fails with `CUDA_ERROR_UNSUPPORTED_PTX_VERSION`. CUBIN is native target SASS machine code (`sm_120`) emitted directly by NVRTC (`nvrtcGetCUBIN`), bypassing driver PTX JIT completely.
3. **Why does warp-shuffle reduction (`__shfl_down_sync`) beat shared-memory tree reduction in SRAM cost?**
   `__shfl_down_sync` exchanges values directly between thread registers inside a 32-thread warp without shared-memory writes or bank conflicts. Only 1 float per warp (at most `32` floats = `128 B` for a 1024-thread block) touches shared memory vs `blockDim.x * 4` bytes (`2048–4096 B`) for a full shared-memory tree.
4. **What safety invariants are required before casting `const float*` to `const float4*` in CUDA?**
   Both `(cols & 3) == 0` AND 16-byte alignment (`(ptr & 15) == 0`) on every row pointer (`rx`, `rr`, `w`, `rs`, `ry`). Even if base allocations are 256-byte aligned by `cuMemAlloc`, row `1` starts at `base + cols`, which is misaligned whenever `cols % 4 != 0` and triggers hardware `CUDA_ERROR_MISALIGNED_ADDRESS`.
5. **Why does `16×16` shared-memory tiled SGEMM need TWO `__syncthreads()` barriers per K-tile?**
   Barrier 1 prevents RAW races (ensure all threads finish loading `tile_a`/`tile_b` before reading). Barrier 2 prevents WAR races (ensure all threads finish FMAs on tile `t` before any thread overwrites `tile_a`/`tile_b` with tile `t+1`).
6. **Why did cuBLAS 13 beat our `16×16` tiled SGEMM by `4.37×` (`8.17` vs `1.87 TFLOP/s`)?**
   With 1 output element per thread, every FMA issues 2 shared-memory loads, saturating shared-memory bandwidth. Production cuBLAS computes multi-element register micro-tiles per thread/warp (`8×8` / Tensor Core `mma`) plus asynchronous double-buffered prefetching, raising the FLOP-to-shared-load ratio by `8×–16×`.
7. **Why did fusing `residual + RMSNorm` yield `1.223×` when single-kernel `RMSNorm` tuning yielded only `1.013×`?**
   At `[2048, 4096]` (`64 MB+`), `RMSNorm` is DRAM-bandwidth bound (~340 GB/s). Schedule tuning cannot cut global bytes moved. Fusion eliminates an entire `33.55 MB` intermediate global read of `sum_out` (`167.8 MB → 134.2 MB`, `1.250×` ceiling), achieving `97.9%` of the theoretical Roofline limit.
8. **Why was standalone INT4 dequantization only `1.128×` faster than INT8 even though INT4 weights are `2×` smaller?**
   Because standalone dequantization still writes `67.1 MB` of FP32 output to DRAM (`84.4 MB` INT8 total vs `76.0 MB` INT4 total → `1.111×` ratio). To capture the full `4×–8×` LLM decode speedup, dequantization must be fused on-the-fly inside GEMV registers so FP32 weights never touch DRAM.
9. **How does FlashAttention online softmax avoid `O(N^2)` HBM materialization without losing numerical stability?**
   It maintains running max $m$, running sum $l$, and output accumulator $o$ on-chip; for each new score $s$, $m_{\text{new}} = \max(m, s)$ and $\alpha = e^{m - m_{\text{new}}} \in (0, 1]$ rescales prior accumulators in $O(1)$ before adding $e^{s - m_{\text{new}}} V_j$.
10. **What is a grid-stride loop and what failure did it fix in KERNELX?**
    Looping `idx += gridDim.x * blockDim.x` decouples input length `N` from launch grid dimensions. Launching `16.78M` INT8 weights with 256 threads/block requested `grid_dim_x = 65536`, triggering our `ResourceLimits` guard (`65535` cap); switching to grid-stride loops handled arbitrary `N` safely within limits.

### Rust Systems Programming & Safety
11. **Why is `CudaContext` wrapped in `Rc<CudaContext>` instead of `Arc<CudaContext>`?**
    CUDA primary contexts are thread-local; making `CudaContext` `!Send + !Sync` via `Rc` statically prevents cross-thread misuse at compile time without writing an unsound `unsafe impl Send`.
12. **How does KERNELX guarantee a device buffer is never freed while a kernel is still reading it?**
    `CudaBuffer<T>` exposes `release_after_event(&stop_evt)` which blocks until the completion event finishes before releasing VRAM, and its `Drop` implementation synchronizes the context before calling `cuMemFree_v2` and returning bytes to `AllocationBudget`.
13. **Why does `kernelx-core` forbid `unsafe`, CUDA, SQL, and subprocesses — and how do you enforce that?**
    Keeping `kernelx-core` pure ensures fast CPU-only compilation, deterministic unit testing, and a clean DAG root. It is enforced automatically in CI by `kernelx_core_manifest_has_no_forbidden_dependencies` (and similarly in `kernelx-search`).
14. **How did `Box<ExportManifest>` optimize `ConsumerDispatch`?**
    Clippy's `large_enum_variant` flagged `UseOptimizedBinary` (`524 B`) vs `FallbackRequired` (`24 B`); boxing the manifest shrank every stack-allocated `ConsumerDispatch` from `528 B` to `~56 B`.
15. **How does `ExclusiveGpuLease` prevent TOCTOU race conditions across processes?**
    Using `OpenOptions::new().write(true).create_new(true)` invokes kernel-atomic `O_CREAT | O_EXCL` / `CREATE_NEW`, eliminating the check-then-create race window between two processes trying to benchmark GPU 0 simultaneously.

### Verification, Numerical Precision & Benchmarking Honesty
16. **Why does KERNELX pre-fill GPU output buffers with `OUTPUT_SENTINEL = -9.876543e19` before launching candidates?**
    If a buggy kernel returns early or skips tail indices on an output initialized to `0.0`, elements whose reference answer happens to be `0.0` would falsely pass! Pre-filling with an extreme sentinel guarantees any untouched element fails loudly (`SentinelUntouched`).
17. **Why do reference implementations accumulate in `f64` instead of `f32`?**
    In `f32` (24-bit significand), adding `1.0` to `16,777,216.0` loses `+1.0` completely because $\text{ULP}(2^{24}) = 2.0$. Accumulating reductions in `f64` (53-bit significand) prevents catastrophic drift from polluting the ground truth (verified in `demonstrates_f32_accumulation_drift_vs_f64_reference`).
18. **Why does KERNELX use interleaved `A, B, B, A` CUDA-event timing instead of running A 100 times then B 100 times?**
    Sequential runs get tricked by laptop thermal throttling and DVFS P-state drops (like our real `11001 → 9001 MHz` 22% shift in P06!). Interleaved `A, B, B, A` balances clock/thermal drift equally across both kernels and pairs median differences against a noise floor (`combined_iqr`).
19. **Why did `1M` `vector_add` report `1410.4 GB/s` on a GPU with `~384 GB/s` GDDR7 DRAM?**
    Because `1M × 3 × 4 B = 12 MB` fits inside the RTX 5070's L2 cache across batched launches! Effective bandwidth exceeded DRAM peak because data stayed L2-resident — which is why P06/P07 benchmarked `64–168 MB` tensors (`[2048, 4096]`) to measure true DRAM performance.
20. **What is the "winner's curse" in autotuning and how does KERNELX prevent it?**
    Selecting the minimum of many noisy measurements creates downward bias even when all configs are identical. KERNELX anchors Eval 0 to the baseline, requires speedup > `noise_floor_pct` (`RetainBaseline` otherwise), and confirms winners via held-out interleaved A/B on fresh inputs.

### Autotuning, Compilers, Security & Systems Design
21. **Why did Grid Search fail to beat baseline in 18 evaluations while Random/Evolutionary succeeded?**
    Grid search sweeps in lexicographic order; starting at `block_threads = 64` spent all 17 non-baseline evaluations trapped in low-occupancy 64-thread blocks, whereas random/evolutionary sampled `block_threads = 512` immediately.
22. **How does `ExperimentStore` survive a mid-write crash without duplicating finished evaluations?**
    Each evaluation appends a single JSON line carrying `payload_sha256` to `evaluations.jsonl` followed by `sync_data()`, and saves `checkpoint.json` via fsynced temp-file + atomic rename. On restart, torn trailing WAL lines fail checksum/parsing and are truncated cleanly; `evaluated_digests` + exact `SearchRng` state guarantee deterministic resume.
23. **How does `kernelx-propose` protect against prompt-injected or hallucinated LLM outputs?**
    It caps raw payload size to `32 KiB` before JSON parsing, uses `#[serde(deny_unknown_fields)]` (rejecting any injected `"cuda_source"` or shell field), validates every `CandidateGenome` against legal hardware bounds, redacts private identifiers (`GPU-*`, paths), and never executes free-form code.
24. **In `kernelx_ferrum_abi_v1`, why is SHA-256 mismatch a hard error while `sm_80` vs `sm_120` mismatch is a fallback?**
    Architecture mismatch is a normal portability condition where falling back to baseline keeps inference safe; SHA-256 mismatch indicates disk corruption or tampering and must fail closed immediately (`DigestMismatch`).
25. **Why does SSA IR make constant folding, Mul+Add→FMA fusion, and DCE straightforward?**
    Every SSA value has a single defining instruction, turning dataflow dependencies into a clean DAG where constant folding evaluates constant nodes in one linear scan, algebraic rules match `Add(Mul(a,b), c) → Fma(a,b,c)`, and backward reachability from the output root strips all dead code in $O(V)$.
