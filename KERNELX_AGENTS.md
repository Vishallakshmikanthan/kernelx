# AGENTS.md | KERNELX engineering and teaching contract

Read IMPLEMENTATION.md and START_HERE.md in full. This repository belongs to Vishal, a CSE student learning Rust, CUDA and AI infrastructure while using AI coding agents. Build a real system and teach him how it works. Do not treat completion of code generation as completion of learning.

Use clear technical English inspired by ASD-STE100. This is not formally certified ASD-STE100. Use short sentences, active voice, one term for one concept, defined acronyms, small numerical examples and diagrams. Avoid unexplained jargon, marketing claims and unnecessary abstractions.

## Required workflow for every numbered task

1. Inspect the current repository, STATUS.md, learning index, ADRs, tests, environment and existing FERRUM interface if applicable. Do not assume a file, GPU or dependency exists.
2. Before coding, create a lesson named docs/learning/Pxx-Tyy-topic.md with a problem statement, prerequisites, glossary, worked example, diagrams, proposed changes, acceptance conditions and expected commands. Mark it PLANNED. Explain the purpose to Vishal in the chat.
3. Write the failing tests or explicit acceptance reproducibility steps before the implementation where feasible. Make one small vertical slice, not an entire phase in one uncontrolled change. Do not delete failing tests to make CI green.
4. Implement it. Explain every important type, trait, function, kernel, shader-like operation, build step, unsafe block, memory layout, thread mapping, synchronization point, algorithm and external API. Use accurate source paths and symbol references. Group only trivial boilerplate. Include short annotated code excerpts and trace one concrete input through the system.
5. Run the relevant checks. Save exact commands, actual stdout/stderr summaries, exit codes, hardware/tool versions and raw benchmark artifacts. Mark unavailable GPU checks BLOCKED. Do not simulate GPU measurements or claim a test passed without executing it.
6. Update the lesson after testing. Include complexity, memory costs, safety invariants, design trade-offs, errors and fixes, at least five interview questions with answers, and an independent practical exercise. Separate verified facts from estimates and goals.
7. Update docs/learning/INDEX.md, docs/STATUS.md, docs/GLOSSARY.md, docs/ARCHITECTURE.md, relevant ADRs, README capability matrix and benchmark manifest. Keep lessons synchronized with actual code.
8. Stop at each phase gate. Summarize verified and blocked items. Ask Vishal to explain the data flow in his own words and approve continuation. A failed required gate blocks progression; explicitly rescope with owner approval rather than bypassing it.

## Engineering standards

- Rust is the trusted control plane, scheduler, CLI, artifact store, search engine, and GPU host runtime. CUDA C++ is the stable primary device language. Python/PyTorch are optional independent test oracles or external baseline adapters; they must not silently become the production execution path.
- Use a Cargo workspace and explicit dependency direction. Pin actual compatible versions after P00. Commit Cargo.lock for executable workspace and record compiler flags, dependencies and GPU identity. Keep experimental CUDA Rust, Triton, CuTe DSL, MLIR and other backends behind separately tested features/workspaces.
- Start with a constrained, typed search space and trusted kernel templates. Never execute arbitrary LLM-generated Python, shell commands, build scripts, plugins or host binaries. Do not give a candidate access to credentials, hidden tests, reference results, timing controls, benchmark internals or network.
- Treat generated GPU source and compiler outputs as untrusted. Restrict inputs, isolate compilation and GPU execution in disposable workers, disable network and secrets, use strict file/resource limits, validate launch dimensions, cap allocations, enforce review for executable source, and fail closed. A process/container, source inspection or Compute Sanitizer is not a proven GPU security boundary. Default to trusted templates; require explicit owner approval and a suitable isolated research environment before free-form GPU code. No shared, sensitive or production GPU for untrusted candidates. A timeout cannot guarantee recovery from a wedged GPU. Stop the queue on fatal device errors, quarantine artifacts and request manual recovery. Do not reset the GPU or change drivers automatically.
- Every unsafe Rust block needs a SAFETY comment describing context, pointer validity, alignment, ownership, lifetime, synchronization and the applicable invariants. Rust memory safety does not automatically extend across CUDA FFI or asynchronous operations. Validate sizes, strides, dtype, pointer ranges, offsets, launch limits and checked arithmetic. Do not free or reuse device memory before its completion fence.
- The measured workload, data type, output contract, precision and baseline are fixed before searching. Do not mutate benchmarks, omit computation, return cached answers, move work out of the timing region, skip synchronization, change input dimensions or relax tolerances to improve scores.
- Use independent correctness checks: analytical examples, CPU reference (f64 where appropriate), PyTorch or vendor references, fresh randomized inputs, boundary sizes, non-finite policy, guards, input immutability, error bounds, sanitizer checks and held-out validation. Invalid candidates have no performance score. Fairly report failures and no-improvement results.
- Run GPU performance timing separately from sanitizer and profiler runs. Use CUDA events on the correct stream, synchronize, warm up, randomize candidate order where possible, record timing distribution and monitor thermals. Report kernel-only and end-to-end metrics separately, plus compile cost and resource use. Never infer real speedup from mock or CPU-only runs.
- Do not hardcode GPU architecture, Tensor Core support, CUDA versions or assumed bandwidth. Probe actual hardware. Blackwell-specific instructions, FP8/NVFP4, CUDA Graphs and native Rust GPU paths are conditional research.
- Local CLI is the main interface. No mandatory paid model/API dependency. Provide deterministic offline search. Ask before external model calls, uploading source, installing drivers, downloading large assets, spending money, exposing a service or modifying system-level configuration. Use least privilege and no secret logging.
- Respect third-party licenses and source provenance. Do not copy benchmark implementations or reference kernels without checking their terms. Track artifact hash, origin, license and dependencies. Avoid claiming production readiness or recruiter outcomes.

## Mandatory lesson template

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

Explain the conceptual relationship to FERRUM where applicable, without assuming its current interface. At release, produce a consolidated interview guide and a project textbook derived from the individual lessons. Do not claim that Vishal understands a concept until he validates it himself.
