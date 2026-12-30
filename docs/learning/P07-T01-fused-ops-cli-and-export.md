# P07-T01 | Flagship Fused Residual+RMSNorm, Portable Export, FERRUM ABI, and Developer CLI

Status: VERIFIED (LIVE GPU)

## 1. Problem and industry context

Phase P06 proved on live RTX 5070 silicon that single-kernel `rms_norm [2048×4096]` is strictly DRAM-bandwidth bound: tuning thread-block count or unrolling alone gives only `~1.3%` because the kernel moves the same byte volume through global DRAM.

In Transformer decoders (LLaMA, Qwen, Mistral, and FERRUM), every attention and MLP block executes a **residual addition followed immediately by RMSNorm**:
$$h = x + r, \qquad y = \frac{h}{\sqrt{\frac{1}{D}\sum_{j=0}^{D-1} h_j^2 + \varepsilon}} \odot w$$

Running these as two separate kernels (`vector_add` then `rms_norm`) forces the GPU to write the entire intermediate tensor $h$ (`33.55 MB` at `[2048, 4096]`) out to global DRAM and immediately read it back from DRAM. **Kernel fusion** combines both into one CUDA kernel so each block computes $h = x + r$, accumulates $\sum h_j^2$ in registers while storing $h$ once, reduces via warp shuffles, and normalizes from SM L1/L2 cache using aligned 128-bit `float4` vector transactions.

Once KERNELX discovers and verifies a faster kernel, downstream engines such as **FERRUM** consume it through a versioned, tamper-evident **export bundle** (`kernelx-export`, `kernelx_ferrum_abi_v1`), driven by a full developer CLI (`run`, `status`, `inspect`, `compare`, `export`, `report`).

## 2. Prerequisites and glossary

- **Kernel fusion**: Merging two adjacent memory-bound operators into one CUDA kernel to eliminate intermediate global-DRAM round-trips and extra kernel launch barriers.
- **128-bit vectorized load/store (`float4`)**: Issuing one 16-byte GPU memory transaction (`LDG.E.128` / `STG.E.128`) per thread instead of four 4-byte transactions when pointers are 16-byte aligned and row width is a multiple of 4.
- **ABI (Application Binary Interface)**: The frozen binary calling contract (`kernelx_ferrum_abi_v1`) specifying entry symbol, argument order, target `sm_XY` architecture, supported `DType`s, launch grid formula, and SHA-256 integrity digests.
- **Fail-closed fallback contract**: Consumers return a hard error (`DigestMismatch`) on tampering and return `ConsumerDispatch::FallbackRequired` cleanly on architecture/dtype/shape mismatches instead of mis-launching an incompatible binary.

## 3. Worked example with small values

Consider one row of length $D = 4$ with $\varepsilon = 10^{-5}$:
- $x = [1.0, -2.0, 3.0, 0.0]$, $r = [1.0, 2.0, -1.0, 2.0]$, $w = [1.0, 1.0, 1.0, 1.0]$.
- Step 1: $h = x + r = [2.0, 0.0, 2.0, 2.0]$.
- Step 2: $\text{mean}(h^2) = (4 + 0 + 4 + 4)/4 = 3.0$.
- Step 3: $\text{inv\_rms} = (3.0 + 10^{-5})^{-1/2} \approx 0.5773493$.
- Step 4: $y = h \odot w \cdot \text{inv\_rms} \approx [1.154699, 0.0, 1.154699, 1.154699]$.

DRAM traffic scaling at `[2048, 4096]` (`8,388,608` FP32 elements = `33.55 MB` per tensor):
- **Unfused (`vector_add` + `rms_norm`):** `(3N + 2N + D) * 4 = 167,788,544 B` (`167.79 MB`) + 2 kernel launches.
- **Fused (`fused_residual_rmsnorm`):** `(4N + D) * 4 = 134,234,112 B` (`134.23 MB`) — the `16 KB` row of $h$ stays hot in SM L1/L2 cache between passes!
- **Theoretical Roofline fusion ceiling:** `167.79 / 134.23 = 1.250x`.

## 4. Architecture and data flow

```mermaid
flowchart LR
    CLI["kernelx CLI (run / status / inspect / compare / export / report)"] --> Search["kernelx-search + kernelx-store"]
    Search --> Comp["kernelx-compiler (float4 FusedResidualRmsNorm)"]
    Comp --> Ver["kernelx-verify (dual-output sentinels + f64 ref)"]
    Ver --> Bench["kernelx-bench (interleaved A/B)"]
    Bench --> Exp["kernelx-export (manifest.json + kernel.cu + kernel.cubin)"]
    Exp --> ABI["FERRUM ABI Consumer (SHA-256 + sm_XY check + clean fallback)"]
    Search --> HTML["Static HTML Report (from real persisted WAL only)"]
```

## 5. Implementation plan and acceptance conditions

1. Upgrade `TemplateOp::FusedResidualRmsNorm` with aligned `float4` loads/stores + exact scalar fallback; add `ref_fused_residual_rmsnorm_f32` and `verify_gpu_fused_residual_rmsnorm_module`.
2. Build `crates/kernelx-export` (`unsafe_code = "forbid"`) + `kernels/abi/README.md` implementing `kernelx_ferrum_abi_v1` export, fail-closed SHA-256 checks, and fallback dispatch.
3. Expand `crates/kernelx-cli` with `run` (real GPU + explicit `--simulate`), `status`, `inspect`, `compare`, `export` (refuses non-GPU runs fail-closed), and `report` (static HTML strictly from persisted WAL data).
4. Execute live RTX 5070 flagship fused vs unfused interleaved A/B benchmark (`[2048, 4096]`), standalone ABI consumer GPU test, and full CLI smoke test (`run` → `status` → `inspect` → `export` → `report`).

## 6. Code walkthrough (real paths and symbols)

- `crates/kernelx-compiler/src/template.rs`: `TemplateOp::FusedResidualRmsNorm` (`vec4_ok` runtime alignment check `(cols & 3) == 0` + 16-byte pointer checks -> `float4` fast-path with exact scalar fallback).
- `crates/kernelx-workload/src/reference.rs`: `ref_fused_residual_rmsnorm_f32` (`f64` reference returning `(sum_out, norm_out)`).
- `crates/kernelx-verify/src/arena.rs`: `verify_gpu_fused_residual_rmsnorm_module` (checks BOTH `sum_out` and `norm_out` with pre-filled `OUTPUT_SENTINEL` and input immutability across `x`, `residual`, `w`).
- `crates/kernelx-export/src/lib.rs`: `FERRUM_ABI_VERSION_V1`, `LaunchContract`, `ExportEvidence`, `ExportManifest`, `ConsumerDispatch::{UseOptimizedBinary, FallbackRequired}`, `export_verified_bundle`, `load_and_verify_bundle`.
- `kernels/abi/README.md`: frozen C ABI signatures and consumer verification steps.
- `crates/kernelx-cli/src/{main.rs, runner.rs, report.rs}`: full CLI (`doctor`, `workloads`, `validate`, `run`, `status`, `inspect`, `compare`, `export`, `report`).
- `crates/kernelx-bench/tests/p07_flagship_fusion_and_abi_gpu.rs`: live RTX 5070 flagship benchmark + standalone ABI consumer execution.

## 7. Rust/CUDA concepts, complexity and memory costs

- **Memory traffic:** Cutting one full `[2048, 4096]` tensor read saves `33.55 MB` per forward layer (`20%` of unfused traffic). Across a 32-layer Transformer with 2 norms per layer, that saves **`2.15 GB` of DRAM traffic per forward pass**!
- **Per-row working set:** One row of `cols = 4096` FP32 elements occupies `16 KB`, fitting comfortably inside an SM's L1 data cache (`128 KB` unified L1/shared on modern NVIDIA architectures) while `WarpShuffle` consumes only `128 B` of shared memory.
- **Enum stack size (`clippy::large_enum_variant`):** Boxing `Box<ExportManifest>` inside `ConsumerDispatch::UseOptimizedBinary` shrinks `size_of::<ConsumerDispatch>()` from `528 B` to `~56 B`.

## 8. Safety invariants, alternatives and trade-offs

- **Invariant 1 (Alignment safety for `float4`):** `reinterpret_cast<const float4*>` is UB/misaligned-trap on GPU if any pointer is not 16-byte aligned or `cols % 4 != 0`. Our template checks ALL 5 row pointers (`rx`, `rr`, `w`, `rs`, `ry`) plus `(cols & 3) == 0` at runtime and seamlessly drops to scalar on odd widths (`cols = 127` verified in `verify_gpu_fused_residual_rmsnorm_module`!).
- **Invariant 2 (Never export unverified or simulated kernels):** `export_verified_bundle` rejects `verification_cases_passed == 0`, and `kernelx export` rejects `ExecutionMode != RealGpu` fail-closed.
- **Trade-off (Two-pass L1-cached `rs` vs register-caching entire row):** Storing `rs[j] = h` and re-reading `rs[j]` from L1 in Pass 2 works for arbitrarily wide rows (`cols = 4096..65536`) without spilling registers to local memory, while keeping `h` resident in L1/L2 for typical hidden sizes.

## 9. Commands, actual results and evidence

Commands executed on `NVIDIA GeForce RTX 5070 Laptop GPU` (`sm_120`, `P0` boost `12001 MHz` memory clock, `85.5 W`):

```powershell
cargo fmt --all -- --check
cargo clippy --offline --workspace --all-targets -- -D warnings
cargo test --offline --workspace
cargo test --offline -p kernelx-bench --test p07_flagship_fusion_and_abi_gpu -- --ignored --nocapture
cargo run --offline -p kernelx-cli -- run --op fused_residual_rmsnorm --rows 2048 --cols 4096 --strategy evolutionary --budget 8 --seed 7 --store target\p07_cli_store --run-id p07_cli_fused
cargo run --offline -p kernelx-cli -- export --store target\p07_cli_store --run-id p07_cli_fused --out target\p07_cli_export
cargo run --offline -p kernelx-cli -- report --store target\p07_cli_store --run-id p07_cli_fused --out evidence\p07\fused_residual_rmsnorm_report.html
```

- **Workspace checks:** `62/62` tests pass (`cargo fmt`, `cargo clippy -- -D warnings` exit `0`).
- **Live RTX 5070 Flagship Interleaved A/B Results (`[2048, 4096]`, 80 samples × 3 launches; `evidence/p07/rtx5070_flagship_fusion.json`):**

| Implementation | DRAM Bytes Moved | Median Latency | Speedup vs Unfused | Effective DRAM BW | Max Abs Error vs `f64` |
|---|---:|---:|---:|---:|---:|
| Unfused (`vector_add` `float4` + `rmsnorm` `float4`) | `167.79 MB` | `486.18 µs` | `1.000x` (baseline) | `345.1 GB/s` | verified (P02/P04) |
| Fused `residual + RMSNorm` (scalar, `bt=256`) | `134.23 MB` | `402.78 µs` | **`1.207x`** | `333.3 GB/s` | `<= 1.43e-6` |
| Fused `residual + RMSNorm` (`float4`, `bt=256`) | `134.23 MB` | `397.39 µs` | **`1.223x` (`CandidateFaster`)** | `337.8 GB/s` | **`1.43e-6`** |
| CLI Evolutionary Winner (`bt=128, vw=4, SharedTree, unroll=4, rpb=2`) | `134.23 MB` | `395.83 µs` | **`1.228x` vs unfused (`1.063x` vs fused baseline)** | `339.1 GB/s` | verified (`8/8` cases) |

**Roofline efficiency analysis:** Theoretical maximum fusion speedup from eliminating `33.55 MB` of DRAM traffic is `167.79 / 134.23 = 1.250x`. Our verified `float4` fused kernel achieved **`1.223x–1.228x`** — **97.9%–98.2% of the theoretical hardware Roofline ceiling**!
- **Standalone FERRUM ABI Consumer live GPU check:** Loaded `evidence/p07/fused_residual_rmsnorm_bundle/kernel.cubin` (`17,114 B`, SHA-256 verified), rejected `sm_80` with `FallbackRequired`, executed live on `sm_120`, and matched `f64` CPU reference with `max_abs_err = 4.77e-7`!
- **Static HTML report:** Generated directly from live WAL records at `evidence/p07/fused_residual_rmsnorm_report.html` (`mode=real_gpu, evals=8`).

## 10. Errors, debugging and fixes

1. **`clippy::large_enum_variant` in `ConsumerDispatch`:** `UseOptimizedBinary` held a `524 B` `ExportManifest` inline while `FallbackRequired` held `24 B`. Boxing `Box<ExportManifest>` resolved the lint cleanly and reduced stack traffic on fallback paths.
2. **Partial move of `info.name` in `p07_flagship_fusion_and_abi_gpu.rs`:** Moving `info.name` before calling `info.sm_arch()` caused borrow error `E0382`; cloning `info.name.clone()` resolved it cleanly.

## 11. Interview questions

1. Why did `fused_residual_rmsnorm` achieve `1.223x` speedup on RTX 5070 when single-kernel `rmsnorm` autotuning in P06 plateaued at `1.013x`?
2. Derive the theoretical maximum speedup for fusing `x + residual` with `RMSNorm` when both `sum_out` and `norm_out` must be written to DRAM. What happens if `sum_out` is NOT needed by later layers?
3. Why must a `float4` CUDA fast-path check BOTH `(cols & 3) == 0` AND 16-byte alignment of `row_x`, `row_res`, `w`, `row_sum`, and `row_norm`?
4. In the `kernelx_ferrum_abi_v1` consumer contract, why should SHA-256 corruption return a hard `Err(DigestMismatch)` while an architecture mismatch (`sm_120` bundle on an `sm_80` GPU) returns `Ok(FallbackRequired)`?
5. Why does `kernelx export` explicitly refuse to export runs executed with `--simulate`?

## 12. Answers (read after attempting)

1. Both ops are DRAM-bandwidth bound (~340 GB/s). Schedule tuning alone cannot reduce DRAM bytes moved; fusion eliminates the entire `33.55 MB` intermediate read of `sum_out`, directly reducing memory traffic by 20% (`1.250x` theoretical ceiling, `1.223x` achieved).
2. Unfused moves `5N + D` floats (`x`, `r` read; `h` write; `h`, `w` read; `y` write). Fused keeping `sum_out` moves `4N + D` floats (`5/4 = 1.25x`). If `sum_out` were not needed (in-place or discarded), fused would move only `3N + D` floats (`5/3 = 1.67x` theoretical ceiling!).
3. On CUDA GPUs, `LDG.E.128` (`float4`) requires 16-byte address alignment; misaligned accesses cause hardware traps (`CUDA_ERROR_MISALIGNED_ADDRESS`). Even if base buffer `x` is 256-byte aligned by `cuMemAlloc`, row `1` starts at `x + cols`, which is misaligned whenever `cols % 4 != 0`! Checking `(cols & 3) == 0` and all five row pointers guarantees safety on every row.
4. A mismatched GPU architecture is a normal deployment portability scenario where falling back to a trusted baseline keeps inference working safely. A SHA-256 digest mismatch indicates disk corruption or tampering and must fail closed immediately rather than silently masking an integrity violation.
5. Simulated runs never compiled a real CUBIN or verified numerical correctness on a GPU. Refusing to export simulated runs enforces KERNELX's honesty invariant: exported binary bundles always correspond to verified real-hardware artifacts.

## 13. Hands-on exercise and expected behavior

**Exercise:** Run `kernelx run` on `softmax` at `[1024, 4096]` using `--strategy random --budget 10 --seed 99 --store target/my_lab --run-id sm_rand` and `--strategy evolutionary --budget 10 --seed 99 --store target/my_lab --run-id sm_evo`, then run:
1. `kernelx compare --store target/my_lab --run-a sm_rand --run-b sm_evo`
2. `kernelx export --store target/my_lab --run-id sm_evo --out target/my_sm_bundle`
3. `kernelx report --store target/my_lab --run-id sm_evo --out target/sm_report.html`
Inspect `target/my_sm_bundle/BUILD_RECIPE.md` and verify that tampering 1 byte in `kernel.cubin` causes `load_and_verify_bundle` to fail with `DigestMismatch`.

## 14. References, limitations and next step

- **Artifacts:** `crates/kernelx-export/`, `crates/kernelx-cli/`, `kernels/abi/README.md`, `evidence/p07/rtx5070_flagship_fusion.json`, `evidence/p07/fused_residual_rmsnorm_bundle/`, `evidence/p07/fused_residual_rmsnorm_report.html`.
- **Limitation:** Export bundles currently target `fp32` rows with optional `float4` fast-path; FP16/BF16/INT8 paths and asynchronous worker isolation follow in Phases P08–P09.
- **Next step (`Phase P08`):** Build `kernelx-propose` (provider-independent proposal JSON schemas + deterministic offline proposer + fail-closed malformed LLM schema tests), `kernelx-worker`, and `kernelx-controller` (state machine, exclusive GPU lease, crash recovery, and fatal GPU quarantine).
