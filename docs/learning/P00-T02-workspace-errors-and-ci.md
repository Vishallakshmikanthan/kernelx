# P00-T02 | Modular Cargo Workspace, Typed Errors, Checked Limits, and CI

Status: PLANNED

## 1. Problem and industry context

Large GPU systems often decay into tightly coupled monoliths where business logic, search heuristics, SQL queries, and raw CUDA FFI (Foreign Function Interface) calls live in the same module. When that happens, you cannot test search or validation logic on a CPU-only CI runner, a single integer overflow can trigger a massive illegal GPU allocation, and an experimental backend can break the stable build.

KERNELX prevents this from day one with a modular Rust **Cargo workspace**, an explicit **directed acyclic dependency graph (DAG)**, strongly typed errors (`KernelxError`), checked resource arithmetic (`ResourceLimits`), opt-in feature flags (`cuda`, `experimental`), pinned toolchain metadata (`rust-toolchain.toml` + `Cargo.lock`), Architecture Decision Records (ADRs), and automated CPU-safe Continuous Integration (CI).

## 2. Prerequisites and glossary

- **Cargo Workspace:** A single Git repository containing multiple Rust crates that share one `Cargo.lock` and `target/` build directory, enforcing clear module boundaries at compile time.
- **DAG (Directed Acyclic Graph):** A dependency structure with strict one-way arrows and no cycles. `kernelx-core` sits at the root with zero CUDA, SQL, or subprocess dependencies.
- **Typed Error (`thiserror`):** A Rust `enum` representing every structured failure mode so callers can match and handle failures deterministically instead of parsing error strings.
- **Checked Arithmetic:** Integer operations (`checked_mul`, `checked_add`) that return `Option<T>` (`None` on overflow) instead of silently wrapping in release builds or panicking.
- **Feature Flag (`[features]`):** A compile-time Cargo switch that gates optional or hardware-specific code (such as `cuda` or `experimental`) without breaking default CPU builds.
- **ADR (Architecture Decision Record):** A short, immutable markdown record explaining *why* a technical decision was chosen, what alternatives were rejected, and what trade-offs remain.
- **CI (Continuous Integration):** Automated checks (`cargo fmt`, `cargo clippy`, `cargo test`) run on every push or pull request. CPU-only CI validates control-plane correctness but **cannot** certify GPU execution.

## 3. Worked example with small values

### Checked tensor byte sizing and resource capping

Suppose a user submits a workload specification with `dtype = fp32` (4 bytes per element) and a resource limit of `max_device_memory_mib = 1024` (1,073,741,824 bytes):

1. **Valid shape `[128, 4096]`:**
   - Element count: `128_u64.checked_mul(4096)` = `Some(524_288)`.
   - Byte size: `524_288_u64.checked_mul(4)` = `Some(2_097_152)` bytes (2.0 MiB).
   - Limit check: `2_097_152 <= 1_073_741_824` -> **OK**.
2. **Zero dimension `[128, 0]`:**
   - Rejected immediately with `KernelxError::InvalidShape` (zero-sized dimensions are disallowed unless explicitly permitted by a workload contract).
3. **Exceeds VRAM budget `[32768, 16384]` in `fp32`:**
   - Elements: `536_870_912`. Bytes: `2_147_483_648` (2,048 MiB).
   - Limit check: `2_147_483_648 > 1_073_741_824` -> rejected with `KernelxError::LimitExceeded`.
4. **Integer overflow `[1_000_000_000_000, 1_000_000_000_000]`:**
   - `1_000_000_000_000_u64.checked_mul(1_000_000_000_000)` returns `None` -> rejected cleanly with `KernelxError::ArithmeticOverflow` instead of wrapping around to a tiny allocation!

## 4. Architecture and data flow

```mermaid
flowchart BT
  CORE["kernelx-core\n(errors, IDs, DType, Shape, limits, SHA-256, schemas)\nNO CUDA | NO SQL | NO subprocess"]
  HW["kernelx-hardware\n(read-only OS/CPU/GPU/CUDA/toolchain probe)\noptional feature: cuda"]
  CLI["kernelx-cli\n(doctor, future: validate, run, inspect, export)\noptional features: cuda, experimental"]

  HW --> CORE
  CLI --> CORE
  CLI --> HW
```

In later phases, `kernelx-workload`, `kernelx-search`, `kernelx-store`, `kernelx-cuda`, `kernelx-compiler`, `kernelx-worker`, `kernelx-verify`, `kernelx-bench`, `kernelx-profile`, `kernelx-export`, and `kernelx-controller` attach above `kernelx-core` following the same strict one-way dependency rules.

## 5. Implementation plan and acceptance conditions

### Proposed changes
1. Create `crates/kernelx-core` with:
   - `error`: `KernelxError` using `thiserror` (`InvalidShape`, `ArithmeticOverflow`, `LimitExceeded`, `SchemaVersionMismatch`, `DigestMismatch`, `Io`, `Serialization`, `Blocked`, `ProbeFailure`).
   - `types`: `DType` (`Fp32`, `Fp16`, `Bf16`, `Fp64`, `Int8`, `Int32`), `Shape`, `CheckStatus`, `ExecutionMode`, `RunId`, `CandidateId`, `Sha256Digest`.
   - `limits`: `ResourceLimits` with safe defaults and `checked_element_count`, `checked_byte_size`, `validate_allocation`, and `validate_launch_dims`.
2. Wire `kernelx-hardware` and `kernelx-cli` to `kernelx-core`, adding opt-in feature flags (`cuda`, `experimental`) and workspace lints (`unsafe_code = "forbid"` in `kernelx-core` and `kernelx-cli`).
3. Pin `rust-toolchain.toml`, commit `Cargo.lock`, add `LICENSE` (MIT) and `NOTICE`, write `.github/workflows/ci.yml` (CPU-only checks; no untrusted GPU auto-execution).
4. Add `docs/adr/ADR-0001-rust-control-plane-cuda-device.md`, `ADR-0002-workspace-dependency-dag.md`, `ADR-0003-driver-toolkit-compatibility-and-host-os.md`, `docs/GLOSSARY.md`, `docs/ARCHITECTURE.md`, and `README.md` with an honest capability matrix.

### Acceptance conditions
- Failing tests for overflow, zero dimensions, budget exceedance, launch-dimension limits, and digest mismatch are written before the implementation and pass afterward.
- Automated workspace test verifies `kernelx-core` declares zero forbidden dependencies (`cuda`, `rusqlite`, `tokio`, etc.).
- `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and `cargo test --workspace` all pass with exit code `0`.

### Expected commands
```powershell
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

## 6. Code walkthrough (real paths and symbols)

*(To be completed after implementation and verification.)*

## 7. Rust/CUDA concepts, complexity and memory costs

*(To be completed after implementation and verification.)*

## 8. Safety invariants, alternatives and trade-offs

*(To be completed after implementation and verification.)*

## 9. Commands, actual results and evidence

*(To be completed after running real checks.)*

## 10. Errors, debugging and fixes

*(To be completed after testing.)*

## 11. Interview questions

*(To be completed after testing.)*

## 12. Answers (read after attempting)

*(To be completed after testing.)*

## 13. Hands-on exercise and expected behavior

*(To be completed after testing.)*

## 14. References, limitations and next step

*(To be completed after testing.)*
