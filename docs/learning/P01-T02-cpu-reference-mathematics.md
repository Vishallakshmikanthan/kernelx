# P01-T02 | Independent CPU Reference Mathematics and Oracle Cross-Check

Status: VERIFIED (Rust f64 CPU references verified across 29 workspace tests; independent PyTorch 2.12 float64 oracle cross-check passed with max error <= 1.83e-8)

## 1. Problem and industry context

A GPU kernel optimization laboratory is only as trustworthy as its ground-truth mathematical oracle. If a reference suffers from `exp(x)` overflow on large logits, accumulates thousands of `fp16`/`fp32` squares without sufficient precision, or shares code with the candidate GPU kernel, verification can certify wrong kernels as valid.

P01-T02 builds an independent pure-Rust `f64`-accumulating CPU reference suite in `crates/kernelx-workload/src/reference.rs` covering `vector_add`, `fused_elementwise` (`silu(a * b + c)`), numerically stable `softmax`, `rms_norm`, and `swiglu`, then cross-checks it against an independent PyTorch `float64` oracle (`python/oracle_reference.py`) on identical inputs.

## 2. Prerequisites and glossary

- **IEEE-754 `f32` vs `f64`:** `f32` has 24 bits of significand (~7 decimal digits, $\text{ULP}(2^{24}) = 2.0$); `f64` has 53 bits (~15–17 decimal digits).
- **Max-Shift Softmax Stability:** Subtracting $m = \max_j x_j$ before `exp` keeps all exponents $\le 0$, preventing `+Inf / +Inf = NaN`.
- **Stable SiLU:** Computing $\text{SiLU}(z) = z / (1 + e^{-z})$ for $z \ge 0$ and $z \cdot e^z / (1 + e^z)$ for $z < 0$ avoids `exp(+large)` overflow for large negative inputs.
- **Accumulation Drift:** Sequential summation in `f32` drops small summands completely once the running total crosses $2^{24} = 16,777,216$.
- **Differential Oracle Testing:** Comparing two completely separate implementations (Rust `f64` vs PyTorch `float64`) on identical inputs before introducing GPU code.

## 3. Worked example with small values

### A. Extreme-logit softmax ($x = [1000.0, 1001.0, 999.0]$)
- Naive `exp(1000.0_f32)` overflows to `+Inf` -> `NaN`.
- Stable shift by $m = 1001.0$: shifted $= [-1.0, 0.0, -2.0]$, exponentials $= [0.36787944, 1.0, 0.13533528]$, sum $= 1.50321472$, output $= [0.24472847, 0.66524096, 0.09003057]$, sum $= 1.00000000$.

### B. `f32` vs `f64` accumulation drift
- Input: `[16_777_216.0, 1.0, 1.0, ..., 1.0]` (`1000` ones).
- Sequential `f32` sum: `16_777_216.0_f32` (all 1000 additions lost because $\text{ULP}(2^{24}) = 2.0$, rounding `16_777_217.0` back to even `16_777_216.0`!).
- `f64` reference sum: exact `16_778_216.0_f64`.

## 4. Architecture and data flow

```mermaid
flowchart LR
  FIX["Deterministic & Analytical Inputs (f32)"] --> RUST["kernelx_workload::reference (f64 accum)"]
  FIX --> TORCH["python/oracle_reference.py (PyTorch float64)"]
  RUST --> CMP["Elementwise Tolerance Check"]
  TORCH --> CMP
  CMP --> EVID["evidence/p01/pytorch_oracle_crosscheck.json"]
```

## 5. Implementation plan and acceptance conditions

- **Implemented files:**
  - `crates/kernelx-workload/src/reference.rs` & `crates/kernelx-workload/src/lib.rs`
  - `crates/kernelx-workload/tests/reference_tests.rs` (5 integration tests)
  - `python/oracle_reference.py` & `evidence/p01/pytorch_oracle_crosscheck.json`
- **Acceptance conditions verified:**
  1. All 5 TDD tests failed before implementation and passed afterward.
  2. Independent PyTorch `2.12.0.dev20260408+cu128` `float64` oracle matched all 6 reference checks (`max_abs_err <= 1.83e-8`).
  3. `cargo fmt --all -- --check`, `cargo clippy --offline --workspace --all-targets -- -D warnings`, and `cargo test --offline --workspace` (**29 passed, 0 failed**) all exited `0`.

## 6. Code walkthrough (real paths and symbols)

- `crates/kernelx-workload/src/reference.rs`:
  - `silu_f64(z)`: branch-stabilized SiLU avoiding `exp(+large)` overflow for both positive and negative `z`.
  - `ref_vector_add_f32`: validates non-empty matching lengths and `NonFinitePolicy`, sums in `f64`, casts to `f32`.
  - `ref_fused_elementwise_f32`: computes `silu_f64(a.mul_add(b, c))` in `f64`.
  - `ref_softmax_rowwise_f32`: validates `rows * cols` with `checked_mul`, performs 2-pass max-shifted `exp` and normalization in `f64`.
  - `ref_rmsnorm_rowwise_f32`: validates positive finite `epsilon`, `weight.len() == cols`, computes `1.0 / (mean(x^2) + epsilon).sqrt()` in `f64`.
  - `ref_swiglu_f32`: computes `silu_f64(gate) * up` in `f64`.
  - `sum_f32_vs_f64`: educational demonstration of `f32` precision collapse vs `f64`.
- `python/oracle_reference.py`:
  - Standalone differential checker verifying P00 fixtures and analytical cases against PyTorch `float64` and emitting `evidence/p01/pytorch_oracle_crosscheck.json`.

### Concrete input trace (`ref_rmsnorm_rowwise_f32`)

1. Input `[1.0, -2.0, 3.0, -4.0]`, weight `[1.0, 0.5, 2.0, 1.5]`, `rows = 1`, `cols = 4`, `epsilon = 1e-5`.
2. Checks `rows > 0`, `cols > 0`, `epsilon > 0`, `input.len() == 4`, `weight.len() == 4`, all finite.
3. Computes `sum_sq = 1 + 4 + 9 + 16 = 30.0_f64`, `inv_rms = 1.0 / (7.5 + 1e-5).sqrt() = 0.36514812867874285`.
4. Multiplies `x * w * inv_rms` in `f64` and casts to `f32`: `[0.36514813, -0.36514813, 2.19088877, -2.19088877]`.

## 7. Rust/CUDA concepts, complexity and memory costs

- **Time complexity:** Every reference operator runs in $O(N)$ linear time in total element count $N = \text{rows} \times \text{cols}$.
- **Memory cost:** Output allocation is $4N$ bytes (`Vec<f32>`); `ref_softmax_rowwise_f32` allocates a temporary `Vec<f64>` of length `cols` ($8 \cdot \text{cols}$ bytes) per row. Zero GPU VRAM allocated.
- **Zero `unsafe` code:** Inherits workspace `unsafe_code = "forbid"`.

## 8. Safety invariants, alternatives and trade-offs

- **Safety invariants:** Checked `rows.checked_mul(cols)` prevents integer wraparound; explicit `NonFinitePolicy::Reject` prevents silent `NaN` propagation; `silu_f64` handles extreme negative values without `Inf/Inf = NaN`.
- **Alternatives & trade-offs:** Using `f64` accumulation on CPU is slower than SIMD `f32`, which is the right trade-off for a verification oracle because accuracy—not CPU throughput—is the oracle's job.

## 9. Commands, actual results and evidence

Executed on `2026-12-31` (`rustc 1.101.0`, PyTorch `2.12.0.dev20260408+cu128` CPU `float64`):

| Command | Exit Code | Result Summary |
|---|---|---|
| `cargo test --offline -p kernelx-workload --test reference_tests` (before impl) | `1` | TDD red phase: 0 passed, 5 failed |
| `cargo fmt --all -- --check` | `0` | Clean |
| `cargo clippy --offline --workspace --all-targets -- -D warnings` | `0` | Zero warnings |
| `cargo test --offline --workspace` | `0` | **29 passed**, 0 failed |
| `python313 python/oracle_reference.py` | `0` | All 6 PyTorch `float64` oracle checks passed (`max_abs_err <= 1.83e-8`) |

Evidence: `evidence/p01/pytorch_oracle_crosscheck.json`.

## 10. Errors, debugging and fixes

1. **Clippy `same_item_push` lint in `reference_tests.rs`:**
   - *Symptom:* `for _ in 0..1000 { values.push(1.0_f32); }` failed `-D warnings`.
   - *Fix:* Replaced with `values.extend(std::iter::repeat_n(1.0_f32, 1000));`.

## 11. Interview questions

1. Why does naive softmax fail on `[1000.0, 1001.0, 999.0]` in `f32`, and why does subtracting `row_max` produce the exact same mathematical distribution?
2. Why does adding `1.0_f32` a thousand times to `16_777_216.0_f32` leave the sum completely unchanged in IEEE-754 `f32`?
3. Why does `silu_f64` split into two branches (`z >= 0` vs `z < 0`)?
4. Why does KERNELX keep PyTorch strictly as an optional independent differential oracle instead of using it as the production execution runtime?
5. Why did `ref_softmax_rowwise_f32` compute `rows.checked_mul(cols)` even before indexing `input`?

## 12. Answers (read after attempting)

1. In `f32`, `exp(89)` already overflows to `+Inf`, turning `exp(x) / sum(exp(x))` into `Inf / Inf = NaN`. Subtracting any constant $m$ multiplies numerator and denominator by $e^{-m}$, which cancels algebraically while keeping all exponents $\le 0$ so `exp(x - m) <= 1.0`.
2. At $2^{24} = 16,777,216$, IEEE-754 `f32` has 24 significand bits so the spacing between adjacent representable floats (ULP) is `2.0`. Halfway value `16,777,217.0` rounds to even (`16,777,216.0`) on every single iteration!
3. For large negative `z` (e.g., `-1000`), `(-z).exp()` overflows to `+Inf` in `z / (1 + exp(-z))`. Using `z * exp(z) / (1 + exp(z))` when `z < 0` ensures `exp(z) <= 1.0` and cleanly underflows toward `0.0`.
4. Keeping the trusted Rust control plane independent of Python avoids Python runtime/GIL/packaging fragility in production while letting PyTorch serve as a completely separate mathematical implementation for differential verification.
5. If an untrusted caller passes huge `rows` and `cols` whose product wraps modulo $2^{64}$ to match `input.len()`, unchecked multiplication would silently accept malformed dimensions.

## 13. Hands-on exercise and expected behavior

1. Run `cargo test -p kernelx-workload --test reference_tests` and `& "C:\Users\Lenovo\AppData\Local\Programs\Python\Python313\python.exe" python/oracle_reference.py`.
2. Add a test in `crates/kernelx-workload/tests/reference_tests.rs` passing `z = -1000.0_f32` into `ref_swiglu_f32(&[-1000.0], &[1.0], NonFinitePolicy::Reject)` and verify the output is finite `0.0` (not `NaN`).

## 14. References, limitations and next step

- **References:** IEEE-754 floating-point arithmetic; PyTorch `torch.nn.functional.softmax` & `silu`; `evidence/p01/pytorch_oracle_crosscheck.json`.
- **Limitations:** Reference helpers currently accept `f32` slices (with `f64` internal accumulation); `fp16`/`bf16` rounding emulation will be layered when half-precision GPU kernels are tested in P02/P09.
- **Next step:** Execute **`P01-T03`** to build the `WorkloadRegistry`, deterministic seeded fixture generator, per-op dtype tolerance policies, and `kernelx workloads list` / `kernelx validate` CLI commands.
