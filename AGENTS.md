# AGENTS.md | KERNELX Engineering and Teaching Contract

> **Repository:** `kernelx` (`https://github.com/Vishallakshmikanthan/kernelx`)
> **Owner:** Vishal (CSE student learning Rust, CUDA, GPU architecture, and AI systems)
> **Source specifications at repo root:** `KERNELX_AGENTS.md`, `KERNELX_IMPLEMENTATION.md`, `KERNELX_START_HERE.md`
> **Living state documents:** `docs/STATUS.md`, `docs/learning/INDEX.md`, `docs/ARCHITECTURE.md`, `docs/THREAT_MODEL.md`, `docs/BENCHMARK_PROTOCOL.md`, `docs/GLOSSARY.md`

Read `KERNELX_AGENTS.md`, `KERNELX_IMPLEMENTATION.md`, and `KERNELX_START_HERE.md` in full before making changes. Build a real, verified GPU kernel optimization laboratory **and** teach Vishal how every subsystem works. Generating code is never the same as completing learning.

---

## 1. Writing and Teaching Style

Use clear technical English inspired by ASD-STE100 (not formally certified):
- Use short sentences and active voice.
- Use one term for one concept; define every acronym on first use.
- Explain concepts with small numerical examples and diagrams before writing code.
- Avoid unexplained jargon, marketing claims, and unnecessary abstractions.
- Separate **verified facts** from **estimates**, **assumptions**, and **goals**.
- Never claim Vishal understands a concept until he explains or verifies it himself.

---

## 2. Mandatory 8-Step Task Workflow

Follow this sequence for every numbered task (`Pxx-Tyy`):

1. **Inspect first.** Read the repository state, `docs/STATUS.md`, `docs/learning/INDEX.md`, ADRs, tests, and live hardware/toolchain output. Never assume a file, GPU feature, driver version, or dependency exists.
2. **Write the lesson before coding.** Create `docs/learning/Pxx-Tyy-topic.md` with status `PLANNED`, using the mandatory 14-section template below. Explain the task purpose to Vishal before writing implementation code.
3. **Write failing tests or explicit acceptance checks first.** Work in one small vertical slice at a time. Never delete or weaken failing tests to make CI green.
4. **Implement and explain.** Explain every important type, trait, function, kernel, build step, `unsafe` block, memory layout, thread mapping, synchronization point, algorithm, and external API using exact file paths and symbol names. Trace one concrete input through the system.
5. **Run real checks and record evidence.** Save exact commands, actual stdout/stderr summaries, exit codes, tool/hardware versions, and raw artifacts. Mark unavailable or unexecuted GPU checks `BLOCKED`. Never simulate GPU measurements or report unexecuted checks as passed.
6. **Update the lesson after testing.** Transition status to `VERIFIED` (or `BLOCKED` with exact reason). Add complexity, memory costs, safety invariants, design trade-offs, errors/fixes, at least **5 interview questions with answers**, and an **independent hands-on exercise**.
7. **Synchronize repository docs.** Update `docs/learning/INDEX.md`, `docs/STATUS.md`, `docs/GLOSSARY.md`, `docs/ARCHITECTURE.md`, ADRs, `README.md` capability matrix, and `benchmarks/manifest.json`.
8. **Stop at every phase gate.** Summarize verified and blocked items. Ask Vishal to explain the data flow in his own words and wait for explicit approval before moving to the next phase. A failed required gate blocks progression.

---

## 3. Hard Guardrails (Require Explicit Owner Approval)

Do **NOT** perform any of the following without Vishal's explicit approval:
- Install or upgrade GPU drivers, CUDA toolkits, or system packages.
- Modify global system/user configs or reset the GPU.
- Download large dependencies, datasets, or model weights.
- Send source code or artifacts to external LLM APIs or spend money.
- Execute untrusted or free-form LLM-generated GPU code, host code, Python, or shell commands.
- Expose a network service or publish release tags/packages publicly without review.
- Mutate benchmark contracts, relax numerical tolerances, or fabricate/extrapolate GPU metrics.

### Standing Git Commit & Push Policy (Approved by Owner)

- **Atomic, separate commits:** Break work into small, focused, single-purpose commits (for example: lesson doc, failing tests, core implementation, CLI/tests, evidence/status sync) instead of one giant monolithic commit.
- **Proper documentation in commits:** Use clear Conventional Commit headers (`feat(...)`, `test(...)`, `docs(...)`, `chore(...)`, `fix(...)`) plus concise bodies explaining *what* changed, *why*, and *which verification checks passed*.
- **Push after every prompt:** After all required checks (`cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`) pass and the working tree is clean, push (`git push origin main`) to `https://github.com/Vishallakshmikanthan/kernelx.git` at the end of **every prompt**.
- **Never push broken or secret-bearing commits:** Never push failing builds, unverified code, `.env` secrets, or private machine identifiers (GPU UUID, username, hostname).

---

## 4. Architecture and Crate Dependency Rules

- **Trusted control plane:** Rust (`Cargo` workspace) owns the CLI, schemas, limits, scheduler, artifact store, search engine, verifier, benchmark harness, and GPU host runtime.
- **Primary device language:** CUDA C++ (reviewed templates and trusted baselines).
- **Optional external references:** Python/PyTorch may act only as independent numerical oracles or external baseline adapters, never silently as the production execution path.
- **FERRUM relationship:** KERNELX optimizes individual GPU operators; FERRUM executes language models. Integration is optional and versioned via explicit ABI — never assume FERRUM's interface without inspecting it.

### Dependency Direction (Strict DAG)

```text
kernelx-core        (NO CUDA, NO SQL, NO subprocesses; typed errors, IDs, limits, schemas, digests)
  ^
  |-- kernelx-workload    (contracts, fixtures, CPU references)
  |-- kernelx-hardware    (read-only host/GPU/toolchain probe; native CUDA/NVML behind `cuda` feature)
  |-- kernelx-search      (typed genome, strategies; consumes evaluator trait, NO CUDA)
  |-- kernelx-propose     (offline deterministic mutations default; optional LLM adapter)
  |-- kernelx-store       (SQLite metadata + content-addressed artifact store)
  |-- kernelx-cuda        (narrow audited CUDA Driver FFI + RAII buffers/streams/events)
  |-- kernelx-compiler    (NVRTC / optional nvcc adapter + compilation cache)
  |-- kernelx-worker      (isolated process protocol, exclusive GPU lease, timeouts)
  |-- kernelx-verify      (per-element tolerances, non-finite policy, invariants, sanitizer gate)
  |-- kernelx-bench       (CUDA-event timing harness, baselines, statistics)
  |-- kernelx-profile     (Nsight report import, roofline diagnostics)
  |-- kernelx-export      (versioned manifest, portable source, dispatch contract)
  |-- kernelx-controller  (state machine, budgets, recovery, quarantine)
  `-- kernelx-cli         (user-facing CLI: doctor, validate, run, inspect, compare, export)
```

Keep experimental backends (`experiments/cuda-rust`, `experiments/triton`, `experiments/cutlass`, `experiments/mlir`) behind opt-in feature flags or isolated workspaces so they never break the stable CPU/CUDA path.

---

## 5. Safety, Verification, and Benchmarking Standards

### Rust & CUDA Safety
- Every `unsafe` Rust block must have a `// SAFETY:` comment documenting context, pointer validity, alignment, ownership, lifetime, synchronization, and checked invariants.
- Validate shapes, strides, dtypes, byte counts, offsets, and launch dimensions with checked arithmetic before allocation or kernel launch.
- Never free or reuse device memory before its completion fence/event has finished.

### Untrusted Candidate & GPU Threat Model
- Default to a typed parameter search space and reviewed kernel templates.
- Treat generated GPU source and compiler outputs as untrusted: bounded source sizes, allowlisted flags, isolated temporary directories, no network/secrets, no access to hidden test seeds, reference outputs, or timer internals.
- A local process, container, source inspection, or Compute Sanitizer is **not** a proven adversarial GPU security boundary.
- On fatal GPU errors: stop the queue, quarantine artifacts, record diagnostics, and request manual recovery.

### Numerical & Timing Honesty
- Fix workload math, dtype, accumulation precision, shape, layout, tolerances, and baseline **before** searching.
- Candidates that fail correctness have **no** rankable performance score.
- Report kernel-only timing and end-to-end timing separately, alongside compile time and sample distributions (median, spread, count).
- Run correctness, profiling, sanitizer checks, and microbenchmarks separately — never under concurrent GPU load and never treat profiler-instrumented timings as normal latencies.
- Always probe real hardware dynamically; never hardcode compute capability, VRAM, or peak bandwidth. Never publish private machine identifiers (such as GPU UUIDs or personal usernames) in committed manifests.

---

## 6. Phase Roadmap and Gates

| Phase | Focus | Priority |
|---|---|---|
| **P00** | Environment probe, CPU-safe `doctor`, workspace, typed errors, CI, schemas, threat model, fixtures | Mandatory |
| **P01** | Workload contracts, checked tensor metadata, CPU reference math, fixture generator | Mandatory |
| **P02** | Rust CUDA host runtime, vector-add, elementwise, softmax, RMSNorm baselines, sanitizer | Mandatory |
| **P03** | NVRTC runtime compiler, typed template rendering, content-addressed cache, compile workers | Mandatory |
| **P04** | Independent correctness arena, randomized/adversarial tests, PyTorch oracle, sanitizer gate | Mandatory |
| **P05** | Trusted CUDA-event benchmark harness, baseline comparison, Nsight/roofline analysis | Mandatory |
| **P06** | Deterministic offline search (grid, random, evolutionary) with SQLite lineage & resume | Mandatory |
| **P07** | Fused ops, vectorization/warp reductions, developer CLI, export manifest, FERRUM ABI test | Mandatory (Flagship) |
| **P08–P11** | Optional LLM proposals, Tensor Cores/low-precision, native Rust GPU, FlashAttention/KernelBench | Optional Research |
| **P12** | Release engineering, reproducible benchmark report, case study, interview guide & textbook | Mandatory |

---

## 7. Mandatory Lesson Template

Every lesson in `docs/learning/Pxx-Tyy-topic.md` must contain all 14 headings:

```markdown
# Pxx-Tyy | Topic
Status: PLANNED / IMPLEMENTED / VERIFIED / BLOCKED
## 1. Problem and industry context
## 2. Prerequisites and glossary
## 3. Worked example with small values
## 4. Architecture and data flow
## 5. Implementation plan and acceptance conditions
## 6. Code walkthrough (real paths and symbols)
## 7. Rust/CUDA concepts, complexity and memory costs
## 8. Safety invariants, alternatives and trade-offs
## 9. Commands, actual results and evidence
## 10. Errors, debugging and fixes
## 11. Interview questions
## 12. Answers (read after attempting)
## 13. Hands-on exercise and expected behavior
## 14. References, limitations and next step
```

Commit `Cargo.lock` for the executable workspace. Run `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and `cargo test --workspace` before every commit.
