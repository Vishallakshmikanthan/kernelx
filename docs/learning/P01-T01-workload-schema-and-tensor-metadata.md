# P01-T01 | Workload Schema and Validated Tensor Metadata

Status: VERIFIED (CPU workload contracts, checked tensor metadata, stride/overflow validation, and strict JSON/YAML parsers verified)

## 1. Problem and industry context

Before an optimizer searches for faster GPU kernels, the mathematical contract must be frozen and validated fail-closed. If a workload spec leaves accumulation precision ambiguous, allows zero or overlapping strides, accepts `NaN` silently, or ignores unknown YAML typos (`epsiln` instead of `epsilon`), a candidate kernel can win benchmarks while solving the wrong problem or writing out of bounds.

P01-T01 delivers `crates/kernelx-workload` directly above `kernelx-core` (preserving ADR-0002's strict DAG with zero CUDA/SQL dependencies) to enforce:
1. Validated tensor metadata (`TensorMeta`) with checked element counts, byte sizes, linear storage spans, non-overlapping stride validation, and checked multidimensional offset calculation.
2. Versioned workload contracts (`WorkloadSpec`, `ValidatedWorkload`) for `vector_add`, `fused_elementwise`, `softmax`, `rms_norm`, and `swiglu` with strict dtype, accumulation precision, rank, `epsilon`, `InputDomain`, and `ResourceLimits` checks.
3. Fail-closed JSON and bounded YAML parsers (`#[serde(deny_unknown_fields)]`) that reject malformed specs, tab indentation, duplicate keys, unknown fields, and unsupported dtypes.

## 2. Prerequisites and glossary

- **Workload Contract (`WorkloadSpec`):** Immutable specification fixing operator, shape, dtype, accumulation precision, memory layout, parameters (`epsilon`), input domain, and reference ID.
- **Tensor Metadata (`TensorMeta`):** Validated description of `Shape`, `DType`, `MemoryLayout`, and element `strides` without owning device or host buffer memory.
- **Stride:** Number of elements skipped in linear memory to step by `+1` along a tensor axis. Contiguous row-major 2D `[rows, cols]` has strides `[cols, 1]`.
- **Span (Backing Footprint):** Minimum linear element capacity required to safely address every element of a strided tensor: $1 + \sum_i (\text{dim}_i - 1)\cdot\text{stride}_i$.
- **Injective Strides:** Strides where every distinct multidimensional coordinate maps to a distinct linear offset (zero overlap and no zero strides).
- **Accumulation Precision:** Intermediate scalar type used during reductions (`fp32` or `fp64`, always at least as wide as input `dtype`).
- **Fail-Closed Parsing (`deny_unknown_fields`):** Rejecting any unrecognized key in JSON/YAML rather than silently ignoring typos.

## 3. Worked example with small values

### Contiguous vs Strided `TensorMeta` for shape `[3, 4]` in `fp32` (4 bytes/element)

1. **Contiguous row-major `[3, 4]`:**
   - Canonical strides: `strides = [4, 1]`.
   - Logical elements = $3 \times 4 = 12$ (`48` bytes).
   - Coordinate `(2, 3)` offset: $2 \cdot 4 + 3 \cdot 1 = 11$.
   - Storage span = $1 + (3-1)\cdot 4 + (4-1)\cdot 1 = 12$ elements (`48` bytes).
2. **Row-padded strided `[3, 4]` with `strides = [8, 1]`:**
   - Logical elements = $12$, but linear span = $1 + (3-1)\cdot 8 + (4-1)\cdot 1 = 20$ elements (`80` bytes!).
   - Coordinate `(2, 3)` offset = $2 \cdot 8 + 3 \cdot 1 = 19$.
   - `WorkloadSpec::validate` checks `span_bytes` (`80`)—not dense `byte_size` (`48`)—against `ResourceLimits::max_device_memory_bytes` so padded allocations cannot under-allocate.
3. **Invalid inputs rejected fail-closed:**
   - `strides = [0, 1]` -> `KernelxError::InvalidStride` (zero stride aliases every row!).
   - `strides = [2, 1]` -> `KernelxError::InvalidStride` (axis 0 stride `2 <= max_lower_offset = 3`, rows overlap!).
   - `strides = [u64::MAX / 2, 1]` -> `KernelxError::ArithmeticOverflow` during `stride_overlap_span`.

## 4. Architecture and data flow

```mermaid
flowchart LR
  YAML["workloads/rmsnorm_small.yaml"] --> PARSE["parse_workload_yaml / parse_workload_json\n(strict subset + deny_unknown_fields)"]
  PARSE --> SPEC["WorkloadSpec"]
  SPEC --> VAL["WorkloadSpec::validate(&ResourceLimits)"]
  VAL --> OP["Schema v1 + Semver + Op/Rank/DType/Accum/Epsilon"]
  VAL --> META["TensorMeta::contiguous / strided\n(injective strides + checked span_bytes)"]
  VAL --> CAP["ResourceLimits::max_device_memory_bytes"]
  OP & META & CAP --> OUT["ValidatedWorkload"]
```

## 5. Implementation plan and acceptance conditions

- **Implemented files:**
  - `crates/kernelx-core/src/error.rs`: added `InvalidStride`, `UnsupportedDType`, and `InvalidWorkload` variants to `KernelxError`.
  - `Cargo.toml` & `Cargo.lock`: registered `crates/kernelx-workload` workspace member.
  - `crates/kernelx-workload/Cargo.toml` & `crates/kernelx-workload/src/lib.rs`: full implementation of `TensorMeta`, `MemoryLayout`, `OperatorKind`, `NonFinitePolicy`, `InputDomain`, `WorkloadSpec`, `ValidatedWorkload`, `parse_workload_json`, and `parse_workload_yaml`.
  - `crates/kernelx-workload/tests/workload_tests.rs`: 5 integration tests covering contiguous/strided spans, stride rejection, dtype/accumulation/epsilon/VRAM limits, domain checks, and YAML/JSON parsing.
  - `workloads/rmsnorm_small.yaml`: versioned sample RMSNorm workload spec (`128x4096`, `fp16` with `fp32` accumulation).
- **Acceptance conditions verified:**
  1. All 5 tests failed in the TDD red phase before implementation and passed afterward.
  2. `cargo fmt --all -- --check`, `cargo clippy --offline --workspace --all-targets -- -D warnings`, feature-gated clippy, and `cargo test --offline --workspace` (**24 passed, 0 failed**) all exited `0`.

## 6. Code walkthrough (real paths and symbols)

- `crates/kernelx-core/src/error.rs`:
  - `KernelxError::InvalidStride`, `KernelxError::UnsupportedDType`, `KernelxError::InvalidWorkload`.
- `crates/kernelx-workload/src/lib.rs`:
  - `TensorMeta::contiguous` & `TensorMeta::strided`: compute canonical row-major strides or verify arbitrary non-overlapping injective strides by sorting axes by ascending stride and asserting `stride > max_lower_offset` whenever `extent > 1`, all with `checked_mul`/`checked_add`.
  - `TensorMeta::span_elements`, `TensorMeta::span_bytes`, `TensorMeta::offset_of`: checked linear footprint and coordinate addressing.
  - `InputDomain::validate` & `InputDomain::check_value`: enforce finite bounds (`min_value <= max_value`) and explicit `NonFinitePolicy`.
  - `WorkloadSpec::validate`: checks schema v1, semver (`MAJOR.MINOR.PATCH`), operator rank (`Softmax`/`RmsNorm`/`SwiGlu` require 2D `[rows, cols]`), floating-point dtype, `fp32`/`fp64` accumulation width `>= dtype`, positive finite `epsilon` for `RmsNorm`, stride layout consistency, and `ResourceLimits::max_device_memory_bytes`.
  - `parse_workload_json` & `parse_workload_yaml`: strict deserializers using `#[serde(deny_unknown_fields)]`; `parse_strict_yaml_subset` rejects tabs, duplicate keys, unterminated inline arrays, and nested depth `> 2` without external YAML dependencies.

### Concrete input trace (`workloads/rmsnorm_small.yaml`)

1. `parse_workload_yaml` parses 2-space indented YAML into a `serde_json::Value` map and deserializes into `WorkloadSpec` (`deny_unknown_fields`).
2. `validate(&ResourceLimits::default())` verifies `schema_version == 1`, `semantic_version == "1.0.0"`, `domain` `[-10.0, 10.0]` (`Reject`), `op == RmsNorm` (2D `[128, 4096]`), `dtype == Fp16`, `accumulation == Fp32` (`4 >= 2`), `epsilon == Some(1e-5) > 0`.
3. `TensorMeta::contiguous` computes strides `[4096, 1]` and `span_bytes = 128 * 4096 * 2 = 1,048,576` bytes (1 MiB) `<= 1 GiB` -> returns `Ok(ValidatedWorkload)`.

## 7. Rust/CUDA concepts, complexity and memory costs

- **Injective stride verification:** Sorting axes by ascending stride in $O(R \log R)$ (for tensor rank $R$, typically $R \le 4$) detects overlapping layouts even for transposed or column-major strides without restricting valid non-contiguous views.
- **Time complexity:** Validation and offset calculation are $O(R \log R)$ and $O(R)$ respectively; YAML parsing is $O(L)$ in file length $L$.
- **Memory cost:** Tiny host metadata allocations only (< 1 KiB per `ValidatedWorkload`); zero GPU VRAM allocated.
- **Zero `unsafe` code:** Inherits workspace `[workspace.lints.rust] unsafe_code = "forbid"`.

## 8. Safety invariants, alternatives and trade-offs

- **Safety invariants:**
  - `required_allocation_bytes` uses `TensorMeta::span_bytes()` rather than logical `byte_size()`, preventing under-allocation on padded strided tensors.
  - Zero strides and overlapping strides are rejected before any kernel contract is accepted, preventing write-write data races on output tensors.
  - Unknown YAML/JSON keys fail deserialization immediately (`deny_unknown_fields`).
- **Alternatives & trade-offs:**
  - *Alternative 1:* Pull an external `serde_yaml` crate from crates.io. *Trade-off:* Implementing `parse_strict_yaml_subset` in ~120 lines of pure Rust keeps the workspace 100% offline, avoids unmaintained YAML crates, forbids YAML anchors/executable tags by construction, and routes through `serde_json`'s `deny_unknown_fields`; its intentional limitation is supporting 2-level workload mappings and inline lists only (expandable if nested search blocks require depth 3+ in P06).

## 9. Commands, actual results and evidence

Executed offline on `2026-12-30` (`rustc 1.101.0`, `cargo 1.101.0`):

| Command | Exit Code | Result Summary |
|---|---|---|
| `cargo test --offline -p kernelx-workload` (before impl) | `1` | TDD red phase: 0 passed, 5 failed |
| `cargo fmt --all -- --check` | `0` | Formatting clean |
| `cargo clippy --offline --workspace --all-targets -- -D warnings` | `0` | Zero warnings across all 4 crates |
| `cargo clippy --offline --workspace --all-targets --features "kernelx-cli/cuda kernelx-cli/experimental" -- -D warnings` | `0` | Feature flags clean |
| `cargo test --offline --workspace` | `0` | **24 passed** (2 CLI + 7 core + 4 schema/fixture + 6 hardware + 5 workload), 0 failed |

## 10. Errors, debugging and fixes

No unexpected compiler or Clippy errors occurred during P01-T01 implementation; all 5 TDD tests transitioned cleanly from red to green on the first build after implementation.

## 11. Interview questions

1. For a `[3, 4]` `fp32` tensor with padded row-major strides `[8, 1]`, why is `byte_size()` (48 bytes) unsafe for GPU allocation while `span_bytes()` (80 bytes) is required?
2. Why does `TensorMeta::strided` reject zero strides and overlapping strides (`[2, 1]` on `[3, 4]`)?
3. Why must `WorkloadSpec` specify `accumulation` precision separately from `dtype` (e.g., `dtype: fp16`, `accumulation: fp32`)?
4. What bug does `#[serde(deny_unknown_fields)]` prevent in YAML/JSON workload configs?
5. Why does `validate_operator_rules` require `epsilon > 0.0` and finite for `rms_norm`?

## 12. Answers (read after attempting)

1. The last element `(2, 3)` sits at linear index $2 \cdot 8 + 3 \cdot 1 = 19$, occupying bytes `76..80`. Allocating only `48` bytes causes out-of-bounds VRAM writes on rows 1 and 2.
2. Zero or overlapping strides map multiple logical coordinates to the same memory address. For an output tensor in parallel GPU threads, that causes unsynchronized write-write race conditions and corrupted outputs.
3. Half-precision (`fp16`) has small dynamic range (max $\approx 65504$) and ~3 decimal digits of precision; summing $x^2$ across 4096 elements in `fp16` overflows or loses catastrophic accuracy unless accumulated in `fp32`/`fp64`.
4. Without `deny_unknown_fields`, a typo such as `epsiln: 0.00001` or `dytpe: fp16` could be silently ignored, causing the benchmark to run with unintended defaults.
5. RMSNorm divides by $\sqrt{\text{mean}(x^2) + \epsilon}$. If $\epsilon = 0$ and a row is all zeros, it divides by zero (`NaN`/`Inf`); if $\epsilon < 0$, the radicand can become negative (`NaN`).

## 13. Hands-on exercise and expected behavior

1. Open `crates/kernelx-workload/tests/workload_tests.rs`.
2. Add a test for a valid transposed (column-major) `[3, 4]` `fp32` tensor with `strides = vec![1, 3]`:
   - Verify `TensorMeta::strided("col_major", shape, DType::Fp32, vec![1, 3])` succeeds.
   - Verify `offset_of(&[2, 3])` equals `2 * 1 + 3 * 3 = 11` and `span_bytes()` equals `48`.
3. Run `cargo test -p kernelx-workload` and confirm the new test passes alongside the existing 5 tests.

## 14. References, limitations and next step

- **References:**
  - `KERNELX_IMPLEMENTATION.md` §3 (Workload and candidate contracts)
  - `docs/adr/ADR-0002-workspace-dependency-dag.md`
- **Limitations:**
  - `parse_strict_yaml_subset` supports 2-level mappings and inline lists (designed for workload specs; nested multi-level job specs in P06 will extend the parser or pin a reviewed YAML parser).
  - CPU reference math (`vector_add`, `fused_elementwise`, stable `softmax`, `rms_norm`) is not implemented yet.
- **Next step:** Execute **`P01-T02`** to implement independent CPU reference mathematics in `kernelx-workload` with hand-calculated examples, `fp32` vs `fp64` accuracy analysis, and optional PyTorch differential cross-checking.
