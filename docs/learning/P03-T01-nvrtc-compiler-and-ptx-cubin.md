# P03-T01..T04 | Runtime NVRTC Compiler, Typed Templates, Content-Addressed Cache, and Worker Protocol

Status: VERIFIED (Phase P03 gate passed live on RTX 5070 sm_120: NVRTC 13.5 CUBIN compilation, allowlisted flags, typed templates, SHA-256 atomic cache + corruption rejection verified)

## 1. Problem and industry context

An autonomous kernel optimizer compiles dozens or hundreds of parameter variants per session. Calling `nvcc` via a shell introduces slow host-compiler startup, platform quoting bugs, and command-injection risk. Phase **P03 (`crates/kernelx-compiler`)** builds a pure-Rust, zero-`unsafe` compilation layer over `kernelx-core` and `kernelx-cuda`:
- **P03-T01:** Capability-derived NVRTC compilation (`sm_120` native CUBIN, falling back to `compute_XY` PTX) with full diagnostic log capture.
- **P03-T02:** Typed template renderer (`CandidateParams`, `render_reviewed_template`) for `vector_add`, `fused_elementwise`, `swiglu`, `softmax`, `rms_norm`, and `fused_residual_rmsnorm` (`float4` aligned fast-path + exact scalar tail, `WarpShuffle` vs `SharedTree`, `unroll_factor`, `rows_per_block`), plus strict flag allowlisting (`ALLOWLISTED_NVRTC_FLAGS`).
- **P03-T03:** Content-addressed disk cache (`CompileCache`) keyed by SHA-256 of `(template_version | target_arch | nvrtc_version | flags | source_sha256)` with atomic temp-file-and-rename writes and fail-closed `DigestMismatch` on disk corruption.
- **P03-T04:** Versioned `CompileRequest` / `CompileResponse` protocol (`CompileService`) enforcing source size bounds, schema versions, and digest checks before touching NVRTC.

## 2. Prerequisites and glossary

- **Allowlisted Compiler Flags:** Only 6 reviewed flags (`--use_fast_math`, `--fmad=true`, `--fmad=false`, `-lineinfo`, `--std=c++17`, `--restrict`) are accepted; any `-I`, shell metacharacter, or unknown flag fails closed.
- **Content-Addressed Build Cache:** Keyed by cryptographic hash of ALL build inputs so changing a single flag or template version immediately invalidates the cache without stale hits.
- **Atomic File Write:** Writing to `<name>.tmp.<pid>.<seq>` and renaming into place prevents half-written `.bin` files on crash.

## 3. Worked example with small values

Live compile & cache trace on RTX 5070 (`sm_120`, NVRTC `13.5`) for `rmsnorm` (`SharedTree`, `vector_width=4`, `block=256`, `unroll=4`):
1. `render_reviewed_template` validates `256` is power-of-two (required for `SharedTree`), emits aligned `float4` fast-path + scalar fallback + race-free `__syncthreads()` barriers, hashes source.
2. First `compile_for_device`: cache miss -> compiles `16,150`-byte `sm_120` CUBIN in `105 ms` -> atomic write to cache.
3. Second `compile_for_device`: cache hit (`cache_hit = true`) -> verifies binary SHA-256 -> returns in `< 1 ms`.
4. Corrupting 1 bit (`corrupted[5] ^= 0x01`) causes `CompileCache::get` to return `Err(KernelxError::DigestMismatch)`.

## 4. Architecture and data flow

```mermaid
flowchart LR
  P["CandidateParams (typed genome)"] --> T["render_reviewed_template (zero arbitrary code)"]
  T --> F["validate_nvrtc_flags (6-flag allowlist)"]
  F --> S["CompileService::compile_for_device"]
  S --> C["CompileCache (SHA-256 key)"]
  C -->|"Hit + SHA-256 verified"| R["CompileResponse (binary_bytes)"]
  C -->|"Miss"| N["NVRTC -> sm_120 CUBIN"]
  N -->|"Atomic tmp + rename"| C
```

## 5. Implementation plan and acceptance conditions

- **Implemented files:** `crates/kernelx-compiler/Cargo.toml`, `crates/kernelx-compiler/src/{lib.rs,flags.rs,template.rs,cache.rs,worker.rs}`, `crates/kernelx-compiler/tests/compiler_tests.rs`, `evidence/p03/p03_compiler_gpu.txt`.
- **Acceptance verified:** Disallowed flag rejection, non-power-of-two `SharedTree` rejection, cache invalidation on flag change, 1-bit disk corruption detection, and live RTX 5070 compilation/caching/execution of 3 variants (`max_err <= 4.77e-7`).

## 6. Code walkthrough (real paths and symbols)

- `crates/kernelx-compiler/src/flags.rs`: `ALLOWLISTED_NVRTC_FLAGS`, `validate_nvrtc_flags`.
- `crates/kernelx-compiler/src/template.rs`: `TemplateOp`, `ReductionStrategy`, `CandidateParams::validate`, `render_reviewed_template`, `RenderedKernel`.
- `crates/kernelx-compiler/src/cache.rs`: `BuildArtifactRecord`, `compute_compile_cache_key`, `CompileCache::open/get/put`, `atomic_write`.
- `crates/kernelx-compiler/src/worker.rs`: `CompileRequest`, `CompileResponse`, `CompileService::validate_request`, `CompileService::compile_for_device`.

## 7. Rust/CUDA concepts, complexity and memory costs

- **Compile latency vs cache hit:** First NVRTC compile takes ~60–105 ms on host CPU; cache hit verifies SHA-256 over ~12–16 KiB in < 0.2 ms (over 300x faster during evolutionary search repeats!).
- **Zero `unsafe` code:** `kernelx-compiler` inherits `[workspace.lints.rust] unsafe_code = "forbid"`.

## 8. Safety invariants, alternatives and trade-offs

- **Safety invariants:** Every `block_reduce_*` helper ends with a trailing `__syncthreads()` after reading `smem[0]`, structurally eliminating the WAR shared-memory race class caught in P02-T04 across all rendered templates! Every `float4` fast-path checks both `cols % 4 == 0` AND 16-byte pointer alignment (`(addr & 15) == 0`) at runtime before casting.
- **Trade-offs:** Keeping templates typed and reviewed trades away free-form arbitrary LLM CUDA strings in exchange for strong safety, sanitizer-clean defaults, and deterministic reproducibility.

## 9. Commands, actual results and evidence

Captured in `evidence/p03/p03_compiler_gpu.txt`:
- `rmsnorm` (`WarpShuffle`, `vw=1`, `blk=128`): `compile_ms=63`, `bin=12282B`, `max_err=4.768e-7`
- `rmsnorm` (`SharedTree`, `vw=4`, `blk=256`): `compile_ms=105`, `bin=16150B`, `max_err=4.768e-7`
- `softmax` (`SharedTree`, `vw=1`, `blk=256`): `compile_ms=61`, `bin=11632B`, `max_err=1.397e-9`
- `cargo fmt`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` (**43 passed**, 0 failed): exit `0`.

## 10. Errors, debugging and fixes

Zero compiler or Clippy warnings on first pass; all 3 integration tests passed cleanly.

## 11. Interview questions

1. Why must `compute_compile_cache_key` include `nvrtc_version`, `target_arch`, and `flags` in addition to `source_sha256`?
2. Why does the `float4` vectorized path check `(reinterpret_cast<unsigned long long>(ptr) & 15ULL) == 0ULL` in addition to `cols % 4 == 0`?
3. Why does `ReductionStrategy::SharedTree` reject `block_threads = 96` while `ReductionStrategy::WarpShuffle` accepts `96`?
4. How does `atomic_write` prevent half-written corrupted artifacts if a compiler worker crashes mid-write?
5. Why does `validate_nvrtc_flags` reject arbitrary `-I/path` or unknown flags even when running locally?

## 12. Answers (read after attempting)

1. Identical source compiled for a different GPU (`sm_89` vs `sm_120`), different NVRTC version, or `--use_fast_math` produces completely different machine code and numerical precision; omitting them causes silent stale cache bugs.
2. `float4` loads require 16-byte aligned addresses on GPU hardware; unaligned `float4*` casts trigger misaligned memory access faults caught by `memcheck`.
3. `SharedTree` halves `stride = blockDim.x >> 1` at each step, which drops threads if `blockDim.x` is not a power of two (e.g., `96 -> 48 -> 24 -> 12 -> 6 -> 3 -> 1` misses thread `2`!). `WarpShuffle` handles any multiple of 32 cleanly.
4. Writing to a unique temp file and invoking OS rename ensures readers observe either the complete old file or the complete new file—never a truncated partial buffer.
5. Arbitrary `-I` include paths could pull unintended host headers or sensitive files into compiler error messages; allowlisting bounds the compiler attack surface.

## 13. Hands-on exercise and expected behavior

1. Run `cargo test -p kernelx-compiler -- --nocapture`.
2. Add a test verifying `CandidateParams { op: TemplateOp::FusedResidualRmsNorm, block_threads: 256, vector_width: 1, reduction: ReductionStrategy::WarpShuffle, unroll_factor: 2, rows_per_block: 1, use_fast_math: false }` renders and compiles cleanly to a valid `sm_120` CUBIN.

## 14. References, limitations and next step

- **Phase P03 Gate:** PASSED LIVE ON RTX 5070 (`sm_120`).
- **Next step:** Begin **Phase P04 (`crates/kernelx-verify`)** — independent correctness arena with per-element error reporting, sentinel guard checks, input immutability checks, adversarial/boundary inputs, negative broken-kernel rejection fixtures, and sanitizer integration!
