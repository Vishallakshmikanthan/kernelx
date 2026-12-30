# P00-T02 | Modular Cargo Workspace, Typed Errors, Checked Limits, and CI

Status: VERIFIED (CPU workspace, DAG enforcement, typed errors, checked limits, ADRs, and CI verified)

## 1. Problem and industry context

Large GPU systems often decay into tightly coupled monoliths where search heuristics, SQL queries, and raw CUDA Foreign Function Interface (FFI) calls live in the same package. When that happens, CPU-only Continuous Integration (CI) runners cannot compile or test control-plane invariants, an unchecked integer multiplication can wrap around into a tiny allocation before a massive GPU write, and experimental backends can break the stable production path.

KERNELX prevents this from the start using a modular Rust **Cargo workspace**, an enforced **Directed Acyclic Graph (DAG)** rooted at `kernelx-core`, strongly typed errors (`KernelxError`), overflow-checked resource validators (`ResourceLimits`), opt-in feature flags (`cuda`, `experimental`), a pinned toolchain (`rust-toolchain.toml` + `Cargo.lock`), Architecture Decision Records (ADRs), and CPU-safe GitHub Actions CI.

## 2. Prerequisites and glossary

- **Cargo Workspace:** A repository containing multiple Rust crates sharing one `Cargo.lock` and one `target/` build folder, enforcing clean API boundaries at compile time.
- **DAG (Directed Acyclic Graph):** A one-way dependency graph with zero cycles. `kernelx-core` sits at the root with zero CUDA, SQL, or subprocess dependencies.
- **Typed Error (`thiserror`):** A Rust `enum` representing structured failure cases so callers match exact error variants (`KernelxError::LimitExceeded`, `KernelxError::ArithmeticOverflow`) rather than parsing strings.
- **Checked Arithmetic:** Integer operations (`checked_mul`, `checked_add`) that return `Option<T>` (`None` on overflow) instead of silently wrapping in release builds or panicking.
- **Feature Flag (`[features]`):** A compile-time Cargo flag that keeps GPU FFI (`cuda`) and research backends (`experimental`) opt-in without breaking default CPU builds.
- **ADR (Architecture Decision Record):** A short immutable record under `docs/adr/` explaining why a technical decision was made and its trade-offs.
- **CI (Continuous Integration):** Automated formatting, linting, and testing run on every push or pull request. CPU-only CI certifies control-plane invariants only—never GPU execution.

## 3. Worked example with small values

### Tracing checked tensor sizing and VRAM budget enforcement

Assume `dtype = DType::Fp32` (4 bytes per element) and `ResourceLimits::default()` (`max_device_memory_bytes = 1_073_741_824` bytes = 1 GiB):

1. **Valid shape `[128, 4096]`:**
   - `Shape::new(vec![128, 4096])` -> `Ok(Shape)` (non-empty, all dims `> 0`).
   - `element_count()` -> `128_u64.checked_mul(4096)` = `Ok(524_288)`.
   - `byte_size(Fp32)` -> `524_288_u64.checked_mul(4)` = `Ok(2_097_152)` (2 MiB).
   - `validate_tensor_allocation(&shape, Fp32)`: `2_097_152 <= 1_073_741_824` -> `Ok(2_097_152)`.
2. **Invalid zero dimension `[128, 0, 64]`:**
   - `Shape::new` inspects axis 1 (`0`) -> immediately returns `Err(KernelxError::InvalidShape { .. })`.
3. **Exceeds VRAM cap `[32_768, 16_384]` in `fp32`:**
   - `byte_size(Fp32)` = `2_147_483_648` bytes (2 GiB).
   - `2_147_483_648 > 1_073_741_824` -> returns `Err(KernelxError::LimitExceeded { resource: "device_memory_bytes", requested: 2147483648, limit: 1073741824 })`.
4. **64-bit integer overflow `[1_000_000_000_000, 1_000_000_000_000]`:**
   - $10^{24} > 2^{64} - 1 \approx 1.84 \times 10^{19}$.
   - `checked_mul` returns `None` -> `Err(KernelxError::ArithmeticOverflow { operation: "shape_element_count" })`. No wraparound, no silent truncation, no panic!

## 4. Architecture and data flow

```mermaid
flowchart BT
  CORE["crates/kernelx-core\nKernelxError | DType | Shape | ResourceLimits | Sha256Digest\nNO CUDA | NO SQL | NO subprocess | unsafe_code=forbid"]
  HW["crates/kernelx-hardware\nProbeRunner | DoctorReport | feature: cuda"]
  CLI["crates/kernelx-cli\nkernelx doctor | features: cuda, experimental"]

  HW --> CORE
  CLI --> HW
```

## 5. Implementation plan and acceptance conditions

- **Implemented files:**
  - Workspace & toolchain: `Cargo.toml`, `Cargo.lock`, `rust-toolchain.toml`, `LICENSE`, `NOTICE`, `.github/workflows/ci.yml`.
  - Core crate: `crates/kernelx-core/Cargo.toml`, `crates/kernelx-core/src/{lib.rs,error.rs,types.rs,limits.rs,digest.rs}`, `crates/kernelx-core/tests/core_tests.rs`.
  - Refactored dependents: `crates/kernelx-hardware/Cargo.toml`, `crates/kernelx-hardware/src/lib.rs`, `crates/kernelx-hardware/tests/probe_tests.rs`, `crates/kernelx-cli/Cargo.toml`.
  - Architecture & governance docs: `docs/adr/ADR-0001-rust-control-plane-and-cuda-device.md`, `docs/adr/ADR-0002-workspace-dependency-dag.md`, `docs/adr/ADR-0003-driver-toolkit-compatibility-and-host-os.md`, `docs/GLOSSARY.md`, `docs/ARCHITECTURE.md`, `README.md`.
- **Acceptance conditions verified:**
  1. All 7 `kernelx-core` tests pass (shape validation, overflow detection, VRAM cap, launch geometry bounds, NIST SHA-256 vectors + corruption detection, and ADR-0002 dependency-direction guard).
  2. Workspace builds cleanly with default features AND with `--features "kernelx-cli/cuda kernelx-cli/experimental"`.
  3. `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and `cargo test --workspace` all exit `0`.

## 6. Code walkthrough (real paths and symbols)

- `crates/kernelx-core/src/error.rs`:
  - `KernelxError` (`InvalidShape`, `ArithmeticOverflow`, `LimitExceeded`, `InvalidLaunchDims`, `InvalidDigest`, `DigestMismatch`, `SchemaVersionMismatch`, `Blocked`, `Io`, `Json`) and `Result<T>`.
- `crates/kernelx-core/src/types.rs`:
  - `CheckStatus` (`Available`, `Warn`, `Unavailable`, `Blocked`) — now single source of truth imported by `kernelx-hardware`.
  - `ExecutionMode` (`CpuProbeOnly`, `CpuSimulation`, `RealGpu`) — prevents CPU/mock outputs from masquerading as GPU measurements.
  - `DType` (`Fp16`, `Bf16`, `Fp32`, `Fp64`, `Int8`, `Int32`) with `const fn byte_width(self) -> u64`.
  - `Shape` with private `dims: Vec<u64>`, validated constructor `Shape::new`, `element_count()`, and `byte_size(DType)`.
  - `RunId` and `CandidateId` newtype wrappers.
- `crates/kernelx-core/src/limits.rs`:
  - `LaunchDims { grid: [u32; 3], block: [u32; 3], shared_mem_bytes: u32 }`.
  - `ResourceLimits` (`Default`: 1 GiB max device memory, 256 KiB max source size, 1024 threads/block, 48 KiB dynamic shared memory, 65,535 max grid dim per axis) with `validate_tensor_allocation`, `validate_source_size`, and `validate_launch_dims`.
- `crates/kernelx-core/src/digest.rs`:
  - `Sha256Digest` with `of_bytes`, `parse_hex` (enforces 64 ASCII hex chars, canonical lowercase), and `verify_bytes` (returns `KernelxError::DigestMismatch` on any bit difference).
- `crates/kernelx-core/tests/core_tests.rs`:
  - Includes `kernelx_core_manifest_has_no_forbidden_dependencies`, which inspects `crates/kernelx-core/Cargo.toml` at test time to fail CI if anyone accidentally adds CUDA, SQL, or async runtime crates to `kernelx-core`.
- `.github/workflows/ci.yml`:
  - Runs on `ubuntu-latest` and `windows-latest` with `permissions: contents: read`; checks `fmt`, `clippy -D warnings`, feature-gated `clippy`, `cargo test --workspace --locked`, and `kernelx doctor --json`.

### Concrete input trace (`validate_launch_dims`)

1. Caller passes `LaunchDims { grid: [3, 1, 1], block: [256, 1, 1], shared_mem_bytes: 16384 }` to `ResourceLimits::default().validate_launch_dims(&dims)`.
2. Non-zero checks pass (`!grid.contains(&0)` and `!block.contains(&0)`).
3. Grid axis caps pass (`3 <= 65_535`, `1 <= 65_535`, `1 <= 65_535`).
4. `threads_per_block = 256 * 1 * 1 = 256 <= 1024` (checked `u64` multiplication).
5. `shared_mem_bytes = 16384 <= 49152`.
6. `total_blocks = 3`, `total_launched_threads = 3 * 256 = 768` -> returns `Ok(768)`.

## 7. Rust/CUDA concepts, complexity and memory costs

- **Newtype encapsulation (`Shape` with private `dims`):** Because `Shape::dims` is private, no caller can construct an empty or zero-dimension `Shape` bypassing `Shape::new`—making invalid shapes unrepresentable in downstream crates.
- **Time complexity:**
  - `Shape::element_count` and `byte_size`: $O(R)$ where $R$ is tensor rank (typically $1 \le R \le 4$).
  - `ResourceLimits::validate_launch_dims`: $O(1)$ constant-time arithmetic.
  - `Sha256Digest::of_bytes`: $O(N)$ linear in input byte length $N$.
- **Memory cost:** `ResourceLimits` and `LaunchDims` are `Copy` stack values (< 64 bytes). `Sha256Digest` allocates one 64-byte hex `String`.
- **Safety:** Workspace enforces `[workspace.lints.rust] unsafe_code = "forbid"`.

## 8. Safety invariants, alternatives and trade-offs

- **Safety invariants:**
  - Overflow prevention: every element count, byte size, thread count, and block count uses `u64::checked_mul`.
  - Feature isolation: `cuda` and `experimental` features compile cleanly on CPU-only machines and never introduce unguarded GPU calls.
  - CI security boundary: `.github/workflows/ci.yml` uses least privilege (`contents: read`) and runs CPU jobs only—untrusted pull requests never touch a GPU runner.
- **Alternatives & trade-offs:**
  - *Alternative 1:* Use `anyhow::Error` inside `kernelx-core`. *Rejected* because library crates should expose matchable structured errors (`thiserror`) so callers and tests can assert exact failure modes (`LimitExceeded` vs `DigestMismatch`).
  - *Alternative 2:* Keep `CheckStatus` duplicated in `kernelx-hardware` and `kernelx-core`. *Rejected* in favor of defining `CheckStatus` and `ExecutionMode` once in `kernelx-core` and re-exporting from `kernelx-hardware` to preserve a single source of truth.

## 9. Commands, actual results and evidence

Executed offline on `2026-12-30` (`rustc 1.101.0`, `cargo 1.101.0`):

| Command | Exit Code | Result Summary |
|---|---|---|
| `cargo fmt --all -- --check` | `0` | Formatting clean |
| `cargo clippy --offline --workspace --all-targets -- -D warnings` | `0` | Zero warnings across all 3 crates |
| `cargo clippy --offline --workspace --all-targets --features "kernelx-cli/cuda kernelx-cli/experimental" -- -D warnings` | `0` | Optional feature flags compile cleanly |
| `cargo test --offline --workspace` | `0` | 15 passed (2 CLI + 7 core + 6 hardware), 0 failed |

## 10. Errors, debugging and fixes

1. **Unused direct dependency in `kernelx-cli`:**
   - *Symptom:* Adding `kernelx-core` to `crates/kernelx-cli/Cargo.toml` before `kernelx-cli` imported it directly would trigger Cargo 1.101.0's `unused_dependencies` warning.
   - *Fix:* Kept `kernelx-cli` depending only on the crates it actively imports (`clap`, `kernelx-hardware`, `serde_json`), and will add `kernelx-core` to `kernelx-cli` only when CLI subcommands directly consume `kernelx-core` schemas.
2. **Test API synchronization (`core_tests.rs`):**
   - *Symptom:* Initial test draft referenced `checked_element_count` / `hash_bytes` instead of `Shape::element_count` / `Sha256Digest::of_bytes`.
   - *Fix:* Aligned all tests cleanly to the finalized `kernelx-core` API and verified all 7 core tests pass with zero clippy warnings.

## 11. Interview questions

1. Why does `kernelx-core` forbid dependencies on CUDA, SQLite, and async runtimes, and how is that rule enforced in KERNELX?
2. What happens in a Rust release build if you compute `width * height * 4` using ordinary `*` on `u64` and the product exceeds `u64::MAX`? How does `Shape::byte_size` prevent this?
3. Explain the difference between `thiserror` and `anyhow` in a multi-crate Rust workspace.
4. Why does `Shape` keep its `dims: Vec<u64>` field private instead of `pub dims: Vec<u64>`?
5. Why can GitHub Actions CPU CI pass with exit code `0` while KERNELX GPU phases remain `BLOCKED`?

## 12. Answers (read after attempting)

1. Keeping `kernelx-core` pure (data types, errors, checked math, digests, schemas) allows every downstream crate—including CPU-only CI and future search algorithms—to compile and test without GPU drivers or database state. It is enforced by `kernelx_core_manifest_has_no_forbidden_dependencies` in `crates/kernelx-core/tests/core_tests.rs`.
2. In release mode (`--release`), ordinary integer `*` silently wraps modulo $2^{64}$ (two's complement wraparound), potentially turning a huge invalid size into a tiny allocation followed by an out-of-bounds GPU memory overwrite! `Shape::byte_size` uses `checked_mul`, returning `Err(KernelxError::ArithmeticOverflow)` before any allocation happens.
3. `thiserror` derives `std::error::Error` for structured library enums so callers can pattern-match exact failure modes programmatically. `anyhow` erases concrete error types for top-level application reporting; libraries like `kernelx-core` use `thiserror`.
4. Making `dims` private guarantees that any `Shape` instance in existence passed through `Shape::new`, enforcing the invariant that `dims` is non-empty and all dimensions are `> 0` ("parse, don't validate").
5. CPU CI runs on virtualized Linux/Windows hosts without NVIDIA GPUs and only tests control-plane logic. Passing CPU tests proves zero facts about CUDA compilation, device memory safety, or hardware latency.

## 13. Hands-on exercise and expected behavior

1. Open `crates/kernelx-core/tests/core_tests.rs`.
2. Add a test that constructs `LaunchDims { grid: [65_536, 1, 1], block: [256, 1, 1], shared_mem_bytes: 0 }` and calls `ResourceLimits::default().validate_launch_dims(&dims)`.
3. Assert that it returns `Err(KernelxError::LimitExceeded { resource: "grid_dim_x", requested: 65_536, limit: 65_535 })`.
4. Run `cargo test -p kernelx-core` and confirm the new test passes alongside the existing 7 tests.

## 14. References, limitations and next step

- **References:**
  - The Rust Programming Language Book (Workspaces, Error Handling): https://doc.rust-lang.org/book/
  - `docs/adr/ADR-0001-rust-control-plane-and-cuda-device.md`, `ADR-0002`, `ADR-0003`.
- **Limitations:**
  - `cuda` and `experimental` features are currently compile-checked feature gates only; native CUDA FFI bindings begin in P02.
  - `ResourceLimits::default()` uses portable conservative caps (1 GiB VRAM, 48 KiB shared memory); P02 will cross-check against live queried device limits.
- **Next step:** Execute `P00-T03` to add versioned benchmark/evidence schemas, JSON Schema definitions, `docs/THREAT_MODEL.md`, `docs/BENCHMARK_PROTOCOL.md`, `docs/STATUS.md`, `docs/learning/INDEX.md`, `benchmarks/manifest.json`, and deterministic + corruption test fixtures.
