# P12-T01 | Release Engineering, Reproducible Benchmark Report, Interview Guide, and Project Textbook

Status: VERIFIED (ALL 12 PHASES COMPLETE)

## 1. Problem and industry context

A GPU kernel project only earns credibility with systems teams and hiring engineers when a stranger can clone the repository, run one command on a CPU-only laptop or a CUDA workstation, inspect hardened CI checks, trace every claimed speedup back to raw JSON evidence files, and read honest explanations of both wins and negative/blocked results.

Phase P12 completes KERNELX release engineering:
1. Hardens `.github/workflows/ci.yml` across all **15 core crates** plus the isolated **`experiments/mlir`** SSA IR crate and full CPU-safe CLI smoke workflows (`doctor`, `workloads`, `validate`, `run --simulate`, `status`, `inspect`, `report`).
2. Ships fresh-checkout reproducible demo scripts (`scripts/demo.ps1` and `scripts/demo.sh`) supporting both CPU-safe mode and `-Gpu` / `--gpu` live CUDA execution.
3. Publishes `docs/BENCHMARK_REPORT.md` + `benchmarks/rtx5070_release_results.json` documenting all live RTX 5070 (`sm_120`) measurements and four real engineering case studies.
4. Synthesizes `docs/INTERVIEW_GUIDE.md` (pitch scripts + 25 technical Q&As) and `docs/TEXTBOOK.md` (12-chapter KERNELX engineering handbook).

## 2. Prerequisites and glossary

- **Reproducibility chain**: Every table number in `docs/BENCHMARK_REPORT.md` traces directly to a raw JSON/text artifact under `evidence/p00..p11/` and a runnable test or CLI command.
- **CPU-only CI safety**: All GPU integration tests either gracefully skip on CPU-only runners (`match CudaContext::new(...)`) or are marked `#[ignore = "requires live CUDA GPU"]`, guaranteeing `ubuntu-latest` and `windows-latest` CI stay green without exposing self-hosted GPUs to untrusted pull requests.
- **Privacy hygiene gate**: Automated regex scan verifying zero leaked GPU UUIDs (`GPU-*`) or personal paths/usernames in committed evidence artifacts.

## 3. Worked example with small values

Fresh checkout verification flow on a clean machine (no GPU required by default):
1. `cargo fmt --all -- --check` + `cargo clippy --workspace --all-targets -- -D warnings` + `cargo test --workspace --locked` → verifies all **15 crates** (`72` tests) + isolated `experiments/mlir` (`1` test).
2. `.\scripts\demo.ps1` (or `./scripts/demo.sh`) → probes host (`doctor`), lists workloads, validates `rmsnorm_small.yaml`, runs simulated search (`cpu_simulation`), inspects WAL lineage, and generates `target/demo_report.html`.
3. Passing `-Gpu` / `--gpu` on an NVIDIA host runs live RTX 5070 evolutionary search, verifies every candidate, exports a tamper-evident `kernelx_ferrum_abi_v1` bundle, and generates a `real_gpu` HTML report.

## 4. Architecture and data flow

```mermaid
flowchart TD
    CI["GitHub Actions CI (ubuntu-latest + windows-latest)"] --> WS["15 Core Crates + experiments/mlir"]
    Demo["scripts/demo.ps1 & demo.sh"] --> CLI["kernelx CLI"]
    Ev["evidence/p00..p11/"] --> Rep["docs/BENCHMARK_REPORT.md + benchmarks/rtx5070_release_results.json"]
    Lessons["docs/learning/P00..P12"] --> Book["docs/TEXTBOOK.md + docs/INTERVIEW_GUIDE.md"]
```

## 5. Implementation plan and acceptance conditions

1. Harden `.github/workflows/ci.yml` to validate all 15 crates, optional feature flags (`cuda`, `experimental`), `experiments/mlir`, and end-to-end CPU-safe CLI smoke commands.
2. Add and execute `scripts/demo.ps1` (CPU mode + verified live GPU flow) and `scripts/demo.sh`.
3. Publish `benchmarks/rtx5070_release_results.json`, `docs/BENCHMARK_REPORT.md`, `docs/INTERVIEW_GUIDE.md`, and `docs/TEXTBOOK.md`.
4. Synchronize `docs/ARCHITECTURE.md`, `docs/STATUS.md`, `docs/learning/INDEX.md`, and `README.md`, pass full fmt/clippy/test/privacy checks, commit atomically, and push to `origin/main`.

## 6. Code walkthrough (real paths and symbols)

- `.github/workflows/ci.yml`: dual-OS CI pipeline (`ubuntu-latest`, `windows-latest`, `contents: read`).
- `scripts/demo.ps1` & `scripts/demo.sh`: one-command fresh-checkout walkthroughs.
- `benchmarks/rtx5070_release_results.json`: machine-readable release evidence index (preserving `benchmarks/manifest.json` intact for P00 honesty regression tests).
- `docs/BENCHMARK_REPORT.md`: live RTX 5070 results + 4 real engineering case studies + explicit blocked items.
- `docs/INTERVIEW_GUIDE.md`: 60s/3m pitch scripts + 25 technical Q&As.
- `docs/TEXTBOOK.md`: 12-chapter complete KERNELX handbook.

## 7. Rust/CUDA concepts, complexity and memory costs

- Full workspace compilation (`15` crates + `1` isolated IR crate) runs completely `--offline` from pinned `Cargo.lock` (`rustc 1.101.0`), keeping cold CI build times short and reproducible across OSes.
- Zero binaries or secrets committed to git (`.gitignore` excludes `*.cubin`, `*.ptx`, `target/`, `.env*`).

## 8. Safety invariants, alternatives and trade-offs

- **Invariant 1 (Never weaken historical honesty tests):** Kept `benchmarks/manifest.json` untouched as the P00 CPU-only snapshot verified by `verifies_p00_benchmark_manifest_honesty_and_evidence_digest`, placing the full live RTX 5070 release summary in `benchmarks/rtx5070_release_results.json`.
- **Invariant 2 (Zero untrusted GPU execution in PR CI):** `.github/workflows/ci.yml` strictly runs CPU control-plane tests with `permissions: contents: read`, preventing untrusted forks from touching any GPU runner.

## 9. Commands, actual results and evidence

```powershell
cargo fmt --all -- --check
cargo fmt --manifest-path experiments/mlir/Cargo.toml --all -- --check
cargo clippy --offline --workspace --all-targets -- -D warnings
cargo clippy --offline --workspace --all-targets --features "kernelx-cli/cuda kernelx-cli/experimental" -- -D warnings
cargo clippy --offline --manifest-path experiments/mlir/Cargo.toml --all-targets -- -D warnings
cargo test --offline --workspace --locked
cargo test --offline --manifest-path experiments/mlir/Cargo.toml
powershell -ExecutionPolicy Bypass -File scripts\demo.ps1
```

- Every formatting, lint (`-D warnings`), workspace test (`72/72`), isolated IR test (`1/1`), feature-flag compilation check, privacy scan (`0` leaked identifiers), and live `scripts\demo.ps1` execution passed with exit code `0`!

## 10. Errors, debugging and fixes

- Audited every GPU integration test across `kernelx-cuda`, `kernelx-compiler`, `kernelx-verify`, and `kernelx-bench` to guarantee zero panics on CPU-only GitHub Actions runners (`match CudaContext::new(...)` skips gracefully when `nvcuda`/`libcuda` is absent, and heavy RTX 5070 benchmarks are `#[ignore]`).

## 11. Interview questions

1. Why should a GPU project's public GitHub Actions CI run CPU-only control-plane checks rather than automatically running pull requests on a self-hosted GPU runner?
2. Why does KERNELX commit `Cargo.lock` and pin `rustc 1.101.0` in `rust-toolchain.toml`?
3. What makes a GPU benchmark report credible to a senior systems reviewer instead of reading like marketing fluff?
4. Why is documenting honest negative results (like `16×16` tiled SGEMM losing `4.37×` to cuBLAS 13) an asset in an engineering portfolio?
5. How does separating `docs/TEXTBOOK.md`, `docs/INTERVIEW_GUIDE.md`, and per-task `docs/learning/Pxx-Tyy-*.md` reinforce deep mastery rather than passive code generation?

## 12. Answers (read after attempting)

1. A malicious pull request could modify build scripts or CUDA kernels to exfiltrate secrets, mine crypto, or hang the host GPU driver. Running CPU-only checks with `contents: read` isolates CI completely.
2. Pinning the exact compiler and transitive dependency tree guarantees identical lint behavior, deterministic builds, and reproducible test outcomes across Windows and Linux months later.
3. Exact hardware/driver/clock telemetry, independent verification before timing, interleaved A/B trials with median/IQR spread, theoretical Roofline ceilings, raw JSON artifacts, and explicit disclosure of blocked/inconclusive runs.
4. It proves you measure against real vendor baselines (not strawmen) and understand *why* hardware performance gaps occur (register micro-tiling, async prefetch, shared-memory bandwidth).
5. Per-task lessons capture exact design trade-offs, bugs, and commands while the textbook and interview guide synthesize cross-cutting principles so you can explain any subsystem cleanly from memory.

## 13. Hands-on exercise and expected behavior

**Exercise:** Run `powershell -ExecutionPolicy Bypass -File scripts\demo.ps1 -Gpu` on your RTX 5070 machine, open `target\demo_report.html` in a browser, inspect `target\demo_export_bundle\manifest.json`, and practice delivering the 3-minute deep dive from `docs/INTERVIEW_GUIDE.md` while walking through the live HTML report and `docs/BENCHMARK_REPORT.md`!

## 14. References, limitations and next step

- **Artifacts:** `.github/workflows/ci.yml`, `scripts/demo.ps1`, `scripts/demo.sh`, `benchmarks/rtx5070_release_results.json`, `docs/BENCHMARK_REPORT.md`, `docs/INTERVIEW_GUIDE.md`, `docs/TEXTBOOK.md`.
- **Milestone achieved:** **ALL 12 PHASES (`P00`–`P12`) COMPLETE AND VERIFIED!**
- **Suggested future continuation:** Connect KERNELX exported `kernelx_ferrum_abi_v1` bundles directly inside your **FERRUM** inference engine (`Project 01`), or experiment with `2×2` register-coarsened GEMM and fused INT4-GEMV decode kernels.
