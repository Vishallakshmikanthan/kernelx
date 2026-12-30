# P04-T01..T04 | Independent Correctness Arena, Adversarial Tests, and Negative Fixtures

Status: VERIFIED (Phase P04 gate passed live on RTX 5070 sm_120: 5 negative failure modes rejected; GPU RMSNorm 4/4, Softmax 3/3, and broken partial-write CUDA kernel rejection verified)

## 1. Problem and industry context

Optimization labs fail when incorrect kernels receive timing scores. Phase **P04 (`crates/kernelx-verify`)** builds a zero-`unsafe` independent correctness arena that gates every candidate before timing:
- Per-element `|c - r| <= atol + rtol * |r|` check with explicit denominator floor (`1e-12`), non-finite checks, and first failing index.
- Pre-filled `OUTPUT_SENTINEL` (`-9.876_543e19_f32`) guards catching partial writes even on `AllZeros` cases.
- SHA-256 input immutability checks before vs after kernel execution.
- Adversarial suites (`AllZeros`, `NearZeroTinyScale`, `ExtremeLogitsShift = 1000+`, `AlternatingSignLarge`, odd widths `127`, `8193`).
- Explicit negative fixtures proving broken kernels (including a live GPU partial-write CUDA kernel) are rejected fail-closed!

## 2. Prerequisites and glossary

- **`OUTPUT_SENTINEL`:** Recognizable finite sentinel pre-loaded into device output VRAM before kernel launch to expose skipped/unwritten elements.
- **Input Immutability Hash:** SHA-256 over exact IEEE-754 little-endian input bit patterns before and after execution.
- **Negative Fixture:** Intentionally defective kernel used to verify that the verification arena catches bugs before timing.

## 3. Worked example with small values

On `1x4` `AllZeros` RMSNorm, a broken CUDA kernel with loop bound `j + 1 < cols` skips column `3`. Because device `d_y` was initialized with `OUTPUT_SENTINEL`, index `3` stays `-9.876_543e19` -> `VerificationArena` rejects it with `SentinelUntouched` (`first_failure_index = Some(3)`).

## 4. Architecture and data flow

```mermaid
flowchart LR
  ADV["generate_adversarial_vec (held-out seeds)"] --> H1["hash_f32_slice(before)"]
  SENT["d_y filled with OUTPUT_SENTINEL"] --> GPU["Candidate Kernel on RTX 5070"]
  H1 --> GPU
  GPU --> CMP["compare_elementwise + check_input_immutability + check_softmax_invariants"]
  CMP --> VERDICT["ArenaVerdict (PASS -> P05 | FAIL -> disqualified)"]
```

## 5. Implementation plan and acceptance conditions

- **Implemented files:** `crates/kernelx-verify/Cargo.toml`, `crates/kernelx-verify/src/{lib.rs,comparator.rs,adversarial.rs,arena.rs}`, `crates/kernelx-verify/tests/verify_tests.rs`, `crates/kernelx-cuda/src/baselines.rs` (pre-allocated buffer launch helpers), `evidence/p04/p04_verify_arena.txt`.
- **Acceptance verified:** All 5 broken-kernel failure modes rejected; live RTX 5070 arena passed RMSNorm (`4/4`, `worst_abs = 9.537e-7`), Softmax (`3/3`, `worst_abs = 5.960e-8`), and rejected the broken partial-write CUDA kernel at `output[3]`.

## 6. Code walkthrough (real paths and symbols)

- `crates/kernelx-verify/src/comparator.rs`: `OUTPUT_SENTINEL`, `REL_ERR_DENOM_FLOOR`, `VerificationFailureKind`, `ComparisonReport`, `hash_f32_slice`, `compare_elementwise`, `check_softmax_invariants`, `check_input_immutability`.
- `crates/kernelx-verify/src/adversarial.rs`: `AdversarialPattern`, `generate_adversarial_vec`.
- `crates/kernelx-verify/src/arena.rs`: `ArenaVerdict`, `verify_vector_add_suite`, `verify_gpu_rmsnorm_module`, `verify_gpu_softmax_module`, `is_disqualifying`.
- `crates/kernelx-cuda/src/baselines.rs`: `launch_rmsnorm_raw`, `launch_softmax_raw`, `launch_vector_add_raw`, `launch_fused_residual_rmsnorm_raw`.

## 7. Rust/CUDA concepts, complexity and memory costs

- **Zero `unsafe` in `kernelx-verify`:** Delegates raw FFI launch exclusively to checked `kernelx-cuda` helpers while inheriting `unsafe_code = "forbid"`.
- **Complexity:** Verification is $O(N)$ per test case in element count $N$.

## 8. Safety invariants, alternatives and trade-offs

- **Safety invariants:** Every device buffer is pre-filled with `OUTPUT_SENTINEL` and reclaimed via `release_after_event`; inputs are downloaded after launch and compared by SHA-256 bit digest against pre-launch hashes.
- **Honest limit:** Passing tested seeds provides strong empirical evidence, never a formal proof over all $2^{32N}$ inputs.

## 9. Commands, actual results and evidence

Captured in `evidence/p04/p04_verify_arena.txt`:
- `arena_rejects_all_five_negative_broken_kernel_classes`: `ok`
- `live_gpu_arena_accepts_reviewed_baselines_and_rejects_broken_partial_write_cuda_kernel`: `ok` (`RMSNorm 4/4 worst_abs=9.537e-7`, `Softmax 3/3 worst_abs=5.960e-8`, broken CUDA kernel rejected with `SentinelUntouched`).
- `cargo fmt`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` (**45 passed**, 0 failed): exit `0`.

## 10. Errors, debugging and fixes

Zero compiler or Clippy errors on first run; all 45 workspace tests passed cleanly.

## 11. Interview questions

1. Why does `OUTPUT_SENTINEL` catch partial-write bugs that zero-initialized VRAM misses?
2. Why does `kernelx-verify` hash inputs before AND after GPU execution?
3. Why is accepting a kernel purely on mean absolute error (MAE) or cosine similarity dangerous?
4. Why does `compare_elementwise` floor the relative-error denominator at `REL_ERR_DENOM_FLOOR = 1e-12`?
5. Why must verification seeds remain isolated from candidate proposal logic?

## 12. Answers (read after attempting)

1. When the true reference answer at an unwritten index happens to be `0.0` (e.g., `AllZeros`), zero-initialized VRAM accidentally matches `0.0`; `OUTPUT_SENTINEL` (`-9.876_543e19`) guarantees an unmistakable mismatch.
2. A cheating or buggy kernel could mutate input buffers in-place, corrupting subsequent comparisons or breaking caller contracts.
3. One catastrophically wrong element (or `NaN` hidden in a million zeros) barely shifts MAE/cosine similarity yet breaks downstream neural network layers.
4. Dividing by `|r| = 0.0` produces `+Inf`/`NaN` for tiny rounding noise; flooring the denominator keeps reported `max_rel_error` finite and interpretable while `atol + rtol * |r|` governs pass/fail.
5. Exposing hidden seeds allows an optimizer or LLM to overfit or memorize answers rather than implementing the general operator contract.

## 13. Hands-on exercise and expected behavior

1. Run `cargo test -p kernelx-verify -- --nocapture` and inspect the rejected `OUTPUT_SENTINEL` output.
2. Add a 6th negative test where a broken kernel writes `f32::INFINITY` at index `0` and assert `VerificationFailureKind::NonFiniteOutput`.

## 14. References, limitations and next step

- **Phase P04 Gate:** PASSED LIVE ON RTX 5070 (`sm_120`).
- **Next step:** Begin **Phase P05 (`crates/kernelx-bench` + `crates/kernelx-profile`)** — trusted CUDA-event microbenchmark harness (warmup, 100 measured samples, interleaved A/B ordering, median/mean/IQR/p95/p99 statistics, thermal telemetry, real roofline diagnostics, and live RTX 5070 measurements!).
