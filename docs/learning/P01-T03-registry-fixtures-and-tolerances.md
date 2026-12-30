# P01-T03 | Workload Registry, Deterministic Fixture Generator, and Tolerance Policies

Status: VERIFIED (Phase P01 gate passed: 33 workspace tests, PyTorch differential cross-check, CLI workloads/validate verified)

## 1. Problem and industry context

A single hardcoded numerical tolerance (such as `1e-5` everywhere) breaks verification: it falsely rejects valid `bf16` kernels (7-bit mantissa, $\epsilon_{\text{mach}} \approx 7.8 \times 10^{-3}$) while being overly permissive for exact `fp32` vector addition. Relying on OS-dependent random generators also breaks fixture reproducibility across Windows and Linux CI.

P01-T03 completes **Phase P01** with:
1. Per-op, per-dtype **TolerancePolicy** documenting exact `atol`/`rtol` bounds and rationales.
2. Pure-Rust SplitMix64 **DeterministicRng** and reproducible **GeneratedFixture** builder with canonical SHA-256 digests.
3. **WorkloadRegistry::standard()** containing 8 validated workloads across all 5 core operators (`vector_add`, `fused_elementwise`, `softmax`, `rms_norm`, `swiglu`).
4. Developer CLI commands **`kernelx workloads list [--json]`** and **`kernelx validate <spec>`**.

## 2. Prerequisites and glossary

- **Machine Epsilon ($\epsilon_{\text{mach}}$):** Gap between `1.0` and the next larger float (`fp64`: $2.22 \times 10^{-16}$, `fp32`: $1.19 \times 10^{-7}$, `fp16`: $9.77 \times 10^{-4}$, `bf16`: $7.81 \times 10^{-3}$).
- **SplitMix64:** Portable 64-bit integer PRNG defined purely by `wrapping_add`, XOR-shifts, and `wrapping_mul`—bit-identical on all platforms.
- **MaskPolicy:** Explicit handling contract for optional masks (`None`, `PaddingMaskRejectAllMasked`, `CausalLowerTriangular`).

## 3. Worked example with small values

### Tolerance scaling for `rms_norm`
- `fp32` output, `fp32` accum -> `atol = 1e-5, rtol = 1e-5` (accounts for warp-reduction reordering).
- `fp16` output, `fp32` accum -> `atol = 1e-3, rtol = 1e-3` (10-bit mantissa output cast dominates).
- `bf16` output, `fp32` accum -> `atol = 1e-2, rtol = 1e-2` (7-bit mantissa output cast dominates).

## 4. Architecture and data flow

```mermaid
flowchart LR
  CLI["kernelx workloads list / validate"] --> REG["WorkloadRegistry::standard()"]
  REG --> VAL["ValidatedWorkload + TolerancePolicy"]
  SEED["u64 Seed"] --> RNG["DeterministicRng (SplitMix64)"]
  VAL & RNG --> GEN["generate_deterministic_fixture"]
  GEN --> REF["kernelx_workload::reference (f64)"]
  REF --> FIX["GeneratedFixture + canonical_sha256"]
```

## 5. Implementation plan and acceptance conditions

- **Implemented files:** `crates/kernelx-workload/src/registry.rs`, `crates/kernelx-workload/tests/registry_tests.rs`, `crates/kernelx-cli/Cargo.toml`, `crates/kernelx-cli/src/main.rs`.
- **Acceptance conditions verified:** 3 registry tests failed in TDD red phase and passed afterward; CLI `workloads list` and `validate workloads/rmsnorm_small.yaml` exit `0`; **33 workspace tests** pass with zero warnings.

## 6. Code walkthrough (real paths and symbols)

- `crates/kernelx-workload/src/registry.rs`:
  - `TolerancePolicy::for_workload(op, dtype, accumulation)`: selects dtype- and operator-appropriate `atol`/`rtol` + human rationale.
  - `DeterministicRng::seeded(seed)`, `next_u64`, `next_f32_in_range`: portable SplitMix64 generator using top 24 bits for exact uniform `f32` generation.
  - `WorkloadRegistry::standard()`: exposes 8 validated built-in workloads matching the Minimum Experiment Suite (including odd sizes `1023`, `32x127`, and large shapes `1048576`, `128x4096`).
  - `generate_deterministic_fixture`: generates deterministic inputs, computes `f64` reference output, and hashes canonical little-endian IEEE-754 bit patterns into `canonical_sha256`.
- `crates/kernelx-cli/src/main.rs`:
  - Added `Commands::Workloads { action: WorkloadsAction::List { json } }` and `Commands::Validate { path }` with `validate_spec_file` + CLI unit test `validate_accepts_repo_rmsnorm_yaml`.

### Concrete input trace (`kernelx validate workloads/rmsnorm_small.yaml`)
1. `validate_spec_file` reads YAML text, parses via `parse_workload_yaml` (`deny_unknown_fields`), and validates against `ResourceLimits::default()`.
2. Prints `VALID: id=rmsnorm_128x4096_fp16 op=rms_norm shape=[128, 4096] dtype=fp16 accum=fp32 span_bytes=1048576` and exits `0`.

## 7. Rust/CUDA concepts, complexity and memory costs

- **Bit-exact hashing (`f32::to_bits().to_le_bytes()`):** Hashing raw IEEE-754 bit patterns avoids decimal formatting drift across platforms and detects even a 1-ULP difference in reference outputs.
- **Complexity:** Fixture generation is $O(N)$ time and $O(N)$ host RAM. Zero GPU VRAM used; zero `unsafe` code.

## 8. Safety invariants, alternatives and trade-offs

- **Safety invariants:** Every built-in registry workload is tested against `ResourceLimits::default()`; integer conversions from `u64` to `usize` use `usize::try_from` (fail-closed on 32-bit overflow).
- **Trade-offs:** Writing SplitMix64 in 12 lines avoids pulling external `rand` crates and guarantees zero PRNG algorithm changes across crate upgrades.

## 9. Commands, actual results and evidence

| Command | Exit Code | Result Summary |
|---|---|---|
| `cargo test --offline -p kernelx-workload --test registry_tests` (before impl) | `1` | TDD red: 0 passed, 3 failed |
| `cargo fmt --all -- --check` | `0` | Clean |
| `cargo clippy --offline --workspace --all-targets -- -D warnings` | `0` | Zero warnings |
| `cargo test --offline --workspace` | `0` | **33 passed**, 0 failed |
| `cargo run --offline -p kernelx-cli -- workloads list` | `0` | Listed 8 standard workloads |
| `cargo run --offline -p kernelx-cli -- validate workloads/rmsnorm_small.yaml` | `0` | Printed `VALID: ... span_bytes=1048576` |

## 10. Errors, debugging and fixes

Zero compiler or Clippy issues on first pass; all 33 workspace tests passed cleanly.

## 11. Interview questions

1. Why is `1e-5` an inappropriate tolerance for both `bf16` RMSNorm and `fp64` vector addition?
2. Why does `generate_deterministic_fixture` hash `v.to_bits().to_le_bytes()` instead of hashing `format!("{v}")`?
3. Why did KERNELX implement SplitMix64 directly instead of using OS randomness for fixture generation?
4. Why does `WorkloadRegistry::standard()` include odd shapes like `1023` and `32x127` alongside powers of two like `128x4096`?
5. What happens if `kernelx validate` is given a YAML file with an unknown typo key like `epsiln: 1e-5`?

## 12. Answers (read after attempting)

1. `bf16` has only 7 mantissa bits ($\epsilon_{\text{mach}} \approx 7.8 \times 10^{-3}$), so `1e-5` rejects every mathematically valid `bf16` output; meanwhile `fp64` vector add has $\epsilon_{\text{mach}} \approx 2.2 \times 10^{-16}$, so `1e-5` would hide huge numerical bugs.
2. `to_bits().to_le_bytes()` hashes the exact 32-bit IEEE-754 representation deterministically across platforms and catches even a 1-ULP change (and distinguishes `-0.0` vs `+0.0`).
3. OS entropy is non-reproducible, and even third-party PRNG crates occasionally change distribution algorithms between versions; a fixed 12-line SplitMix64 guarantees identical inputs forever.
4. Powers of two hide missing boundary guards (`if (idx < N)`) and vectorized `float4` tail bugs; odd shapes (`1023`, `127`) expose out-of-bounds reads/writes immediately.
5. `parse_workload_yaml` deserializes via `#[serde(deny_unknown_fields)]`, prints `ERROR: ... unknown field 'epsiln'`, and returns `ExitCode::FAILURE`.

## 13. Hands-on exercise and expected behavior

1. Run `cargo run -p kernelx-cli -- workloads list --json` and `cargo run -p kernelx-cli -- validate workloads/rmsnorm_small.yaml`.
2. Verify that passing `tests/fixtures/corrupted_malformed.json` to `cargo run -p kernelx-cli -- validate tests/fixtures/corrupted_malformed.json` exits non-zero with a clear `ERROR:` message.

## 14. References, limitations and next step

- **Phase P01 Gate:** PASSED (workload schemas, checked tensor metadata, `f64` CPU references, PyTorch `float64` oracle cross-check, registry, deterministic fixtures, and CLI validation all verified).
- **Next step:** Begin **Phase P02 (`P02-T01`)** — build `crates/kernelx-cuda` (dynamic-loading Rust CUDA Driver API host runtime with `// SAFETY:` proofs) and compile & execute our first real reviewed CUDA `vector_add` kernel on the RTX 5070 Laptop GPU (`sm_120`)!
