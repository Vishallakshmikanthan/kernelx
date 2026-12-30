# P10-T01 | Tiny SSA Elementwise IR Lowering and Native Rust GPU Backend Study

Status: VERIFIED (Isolated SSA IR verified; native Rust GPU honestly marked `BLOCKED_PINNED_TOOLCHAIN`)

## 1. Problem and industry context

Modern GPU kernel compilers (MLIR, XLA, TorchInductor, TVM Relax, Triton) lower high-level tensor expressions through a **Static Single Assignment (SSA) Intermediate Representation (IR)** where every value is defined once and never reassigned. SSA makes constant folding, algebraic simplification, operator fusion (`Mul + Add → FMA`), and dead code elimination (DCE) mathematically clean and easy to verify before lowering to CUDA C++ or PTX.

Phase P10 keeps both research tracks isolated under `experiments/` so the stable 15-crate workspace never breaks:
1. `experiments/mlir/` (`kernelx-tiny-ir`): a standalone, zero-dependency Rust SSA IR optimizer and CUDA C++ code generator.
2. `experiments/cuda-rust/README.md`: an honest architecture assessment of native Rust GPU compilation (`BLOCKED_PINNED_TOOLCHAIN` on stable `rustc 1.101.0`).

## 2. Prerequisites and glossary

- **SSA (Static Single Assignment)**: IR where every virtual register (`%v0`, `%v1`, …) is assigned once, forming an explicit def-use DAG.
- **Constant folding**: Evaluating operations with compile-time constant operands (`2.0 * 3.0 → 6.0`) at compile time.
- **Dead Code Elimination (DCE)**: Walking backwards from output roots to mark reachable values and compacting away unused computations.
- **Lowering**: Emitting bounds-checked target CUDA C++ code (`fmaf`, `silu_f32`) from optimized SSA nodes.

## 3. Worked example with small values

Unoptimized SSA expression: `silu((a * b + (2.0 * 3.0)) + 0.0)` with dead branch `a * 99.0` (**12 SSA nodes**):
1. **Constant folding** collapses `Mul(Const(2.0), Const(3.0))` → `Const(6.0)`.
2. **Algebraic simplification + FMA fusion** removes `+ 0.0` and rewrites `Add(Mul(a, b), Const(6.0))` → `Fma(a, b, Const(6.0))`.
3. **DCE** strips the dead `99.0` branch and unreferenced constants → **5 SSA nodes** (`Input("a")`, `Input("b")`, `Const(6.0)`, `Fma`, `Silu`), cutting node count by `58%` while preserving `f64` semantics within `< 1e-12`!

## 4. Architecture and data flow

```mermaid
flowchart LR
    Graph["Unoptimized SSA IrModule (12 nodes)"] --> CF["Pass 1: constant_fold"]
    CF --> FMA["Pass 2: simplify_and_fuse_fma"]
    FMA --> DCE["Pass 3: dead_code_eliminate (5 nodes)"]
    DCE --> Equiv["eval_f64 Semantic Equivalence Proof"]
    DCE --> Emit["Pass 4: lower_to_cuda_elementwise (CUDA C++)"]
```

## 5. Implementation plan and acceptance conditions

1. Build isolated crate `experiments/mlir/` (`kernelx-tiny-ir`, `unsafe_code = "forbid"`, zero external deps).
2. Verify `cargo fmt`, `cargo clippy -- -D warnings`, and `cargo test` on `experiments/mlir/Cargo.toml`.
3. Document honest `BLOCKED_PINNED_TOOLCHAIN` analysis of `nvptx64-nvidia-cuda` / `rustc_codegen_nvvm` in `experiments/cuda-rust/README.md`.

## 6. Code walkthrough (real paths and symbols)

- `experiments/mlir/src/lib.rs`: `ValueId`, `IrOp`, `IrModule::{push, set_output, eval_f64}`, `constant_fold`, `simplify_and_fuse_fma`, `dead_code_eliminate`, `optimize_pipeline`, `lower_to_cuda_elementwise`.
- `experiments/cuda-rust/README.md`: comparison of stable Rust-host + NVRTC `sm_120` CUBIN vs nightly `nvptx64` PTX emission.

## 7. Rust/CUDA concepts, complexity and memory costs

- **Pass complexity:** `constant_fold`, `simplify_and_fuse_fma`, and `dead_code_eliminate` each run in $O(V)$ linear time over $V$ SSA nodes (with $O(V \log V)$ `BTreeSet` ordering for deterministic dense compaction).
- **Zero-dependency isolation:** Separating `experiments/mlir` via its own `[workspace]` table guarantees experimental compiler passes never bloat the main workspace's `Cargo.lock` or break CI.

## 8. Safety invariants, alternatives and trade-offs

- **Invariant 1 (Finite constant folding):** Constant folding guards with `.is_finite()` so compile-time overflow/NaN never silently creates invalid literal syntax in emitted CUDA C++.
- **Invariant 2 (Honest toolchain boundary):** Rather than installing an unapproved nightly Rust toolchain or faking `nvptx64` compilation, `experiments/cuda-rust/README.md` records `BLOCKED_PINNED_TOOLCHAIN` and explains why PTX-only LLVM NVPTX emission would also hit the Driver `13.4` vs Toolkit `13.5` PTX skew we solved with `nvrtcGetCUBIN`.

## 9. Commands, actual results and evidence

```powershell
cargo fmt --manifest-path experiments/mlir/Cargo.toml --all -- --check
cargo clippy --offline --manifest-path experiments/mlir/Cargo.toml --all-targets -- -D warnings
cargo test --offline --manifest-path experiments/mlir/Cargo.toml -- --nocapture
```

- **Result:** `0` warnings, `1/1` test passed (`12` SSA nodes reduced to `5`, `fmaf` + `silu_f32` emitted, dead `99.0` branch eliminated, `|before - after| < 1e-12` across all tested inputs).

## 10. Errors, debugging and fixes

- Zero compiler errors or warnings on first build; `.gitignore` checked so isolated `experiments/mlir/target/` stays untracked.

## 11. Interview questions

1. Why does Static Single Assignment (SSA) simplify compiler optimizations like constant folding and Dead Code Elimination compared to mutable variable IR?
2. Why is fusing `a * b + c` into hardware `fmaf(a, b, c)` both faster AND more numerically accurate on NVIDIA GPUs?
3. Why should algebraic simplification (`x + 0.0 -> x`) be careful about IEEE-754 signed zeros (`-0.0`) and `NaN` in strict IEEE mode?
4. Why does `nvptx64-nvidia-cuda` / `rustc_codegen_nvvm` face extra friction on a host with CUDA Toolkit 13.5 and Driver 13.4 compared to NVRTC `nvrtcGetCUBIN`?
5. Why did KERNELX isolate `experiments/mlir` as its own workspace instead of coupling it into `kernelx-core`?

## 12. Answers (read after attempting)

1. In SSA, each value has exactly one defining instruction, so use-def chains are immediate array lookups without data-flow liveness/aliasing analysis.
2. Hardware `fmaf` executes multiply-add in a single FP32 instruction (half the issue latency) and performs only one rounding step instead of two (avoiding intermediate rounding error and catastrophic cancellation).
3. In strict IEEE-754, `-0.0 + 0.0 = +0.0` (so eliminating `+ 0.0` changes the sign bit of `-0.0`), and `NaN * 0.0 = NaN` (so folding `x * 0.0 -> 0.0` is unsound without fast-math / no-NaN contracts). KERNELX's workload domain rejects NaN inputs upfront.
4. LLVM's NVPTX backend emits textual PTX rather than SASS CUBIN; if the emitted PTX ISA version exceeds the installed GPU driver's maximum JIT PTX version, `cuModuleLoadData` fails with `CUDA_ERROR_UNSUPPORTED_PTX_VERSION` unless compiled to CUBIN via `ptxas`/NVRTC.
5. Keeping experimental compiler/language research isolated guarantees experimental changes can never break `kernelx-core`'s zero-dependency guarantees or the stable CPU/CUDA production path.

## 13. Hands-on exercise and expected behavior

**Exercise:** Add a `Relu(ValueId)` variant to `IrOp` in `experiments/mlir/src/lib.rs`, support constant folding, DCE traversal, `eval_f64`, and CUDA lowering (`fmaxf(v, 0.0f)`), plus an idempotence pass `Relu(Relu(x)) -> Relu(x)`. Verify node reduction and semantic equivalence with `cargo test --offline --manifest-path experiments/mlir/Cargo.toml`.

## 14. References, limitations and next step

- **Artifacts:** `experiments/mlir/`, `experiments/cuda-rust/README.md`.
- **Limitation:** `kernelx-tiny-ir` covers pure elementwise DAGs (not loop nests/reductions like full MLIR Linalg/Affine), and native Rust GPU remains `BLOCKED_PINNED_TOOLCHAIN`.
- **Next step (`Phase P11`):** Build and verify **FlashAttention-style online softmax tiled attention** live on RTX 5070 (with causal mask & all-masked row policy verified against `f64`), a reviewed KernelBench-compatible workload spec adapter, and a multi-objective Pareto study.
