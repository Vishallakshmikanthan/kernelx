# KERNELX | Modular implementation specification
**Revision:** 2026-12-30  
**Status:** Design proposal; no code, GPU benchmark, or performance result has been implemented or measured by this kit.  
**Subtitle:** Rust-native autonomous GPU kernel discovery, verification and optimization laboratory.

## 1. Mission

Build a developer tool that takes a mathematical GPU workload, searches its implementation space, compiles candidate kernels, checks their numerical correctness, measures execution performance on real hardware, and exports a reproducible optimized artifact. The tool must run useful optimization jobs without an LLM. An optional LLM proposes structured changes, but measured GPU performance and correctness determine the result.

The engineering problem is the combinatorial cost of optimizing operators for different shapes, dtypes and GPU architectures. A kernel that is efficient at one size can be inefficient at another. Meta's published KernelEvolve system treats kernel authoring as a search-and-evaluation problem; KernelBench provides research precedent for joint correctness and speedup evaluation. KERNELX is an independent, limited-scope implementation inspired by these ideas, not a reproduction of either company's internal system.

KERNELX complements FERRUM. FERRUM executes language models, whereas KERNELX optimizes individual mathematical operations that a runtime can use. The integration is an optional, explicitly versioned adapter, not a dependency for core development.

### User stories
- A GPU engineer can optimize row-wise softmax for specific dimensions and precision from a YAML file and compare to CUDA and PyTorch baselines.
- A runtime developer can export a verified kernel with a manifest, launch contract, limitations and fallback.
- A researcher can compare random search, grid search and evolutionary search under the same evaluation budget.
- A student can reproduce the experiment on the same machine and understand why each candidate passed, failed or became faster.
- An engineer can inspect a profiler trace, candidate lineage, raw measurements, numerical errors and rejection reason.
- An offline user can run the entire trusted-template search without paying for an LLM.

### Scope
Stable target: Linux on a verified NVIDIA CUDA-capable GPU; Rust host + CUDA C++ kernels. Assume RTX 5070 Laptop GPU, 8 GB VRAM and 32 GB system RAM only for planning. Probe actual device, free memory, driver/toolkit and profiler support. WSL2 can be used only after feature checks. CPU-only CI tests control-plane logic, but cannot certify GPU code.

Initial operators: vector add (education), fused elementwise chain, row-wise softmax, RMSNorm. Flagship: add+RMSNorm, SwiGLU and a GEMM epilogue where appropriate. Advanced optional: tiled GEMM, FlashAttention-style attention, INT8/INT4 dequantization, native Rust GPU kernels or CuTe DSL. Do not promise superiority over optimized vendor libraries or universal input support.

Non-goals: general neural-network compiler, arbitrary PyTorch program compiler, training a new LLM, remotely executing untrusted code as a public service, mandatory dashboard, production-grade GPU isolation, full hardware portability, or multi-GPU speedup without real hardware.

## 2. System architecture

```mermaid
flowchart TD
  U[CLI / Job spec / Optional SDK] --> J[Job controller and bounded queue]
  J --> W[Workload registry and capability probe]
  W --> B[Fixed baseline and reference oracle]
  W --> S[Search engine]
  L[Optional LLM proposes typed mutations] --> S
  S --> C[Candidate validator and manifest]
  C --> R[Restricted compiler worker]
  R --> A[Content-addressed artifact cache]
  A --> G[Dedicated GPU execution worker]
  G --> V[Correctness and sanitizer gate]
  V -->|Failed| Q[Quarantine and failure report]
  V -->|Passed| T[Benchmark and profiling engine]
  T --> M[Metrics, lineage and experiment store]
  M --> S
  M --> E[Held-out validation and export]
  E --> F[Optional FERRUM adapter]
```

Trusted controller: Rust. GPU worker owns its CUDA context and allocations. Compiler workers use permitted compiler commands, fixed flags, bounded source sizes and temporary directories. They accept a versioned typed request, never arbitrary command strings. One exclusive GPU benchmark lease at a time on a laptop. Parallelize independent safe compilation jobs only within a CPU/RAM budget. Do not run correctness, profiling and microbenchmarks concurrently on the same GPU. Use SQLite for durable experiments and a content-addressed filesystem for artifacts; transactions record state changes and recover interrupted jobs without duplicating terminal results.

### Components and dependency rules

```text
kernelx/
  AGENTS.md
  IMPLEMENTATION.md
  START_HERE.md
  Cargo.toml
  Cargo.lock
  rust-toolchain.toml
  crates/
    kernelx-core/        # typed errors, IDs, shape, dtype, limits, protocol
    kernelx-workload/    # registry, workload contracts, fixtures, CPU references
    kernelx-hardware/    # CUDA/NVML capabilities and machine manifest
    kernelx-cuda/        # context, module, memory, launch, events, FFI
    kernelx-compiler/    # NVRTC/nvcc adapter, diagnostics and compilation cache
    kernelx-worker/      # isolated-process protocol, leases, timeouts, GPU runs
    kernelx-verify/      # reference comparison, numerical policies, test plans
    kernelx-bench/       # timing, baseline adapters, samples and statistics
    kernelx-profile/     # Nsight imports, optional CUPTI and roofline analysis
    kernelx-search/      # typed search space, strategies, ranking, checkpoints
    kernelx-propose/     # offline mutations and optional structured LLM provider
    kernelx-store/       # SQLite, migrations, hashes, lineage, artifact provenance
    kernelx-controller/  # state machine, orchestration, failure handling
    kernelx-export/      # export manifest, portable source and dispatch contract
    kernelx-cli/         # doctor, validate, run, inspect, compare, export
  kernels/
    cuda/               # reviewed source templates and trusted baselines
    abi/                # versioned host/device launch specification
  experiments/
    triton/             # external reference / comparison, opt-in
    cutlass/            # hardware-specific GEMM/epilogue
    cuda-rust/          # separate pinned native Rust GPU workspace
    mlir/               # optional restricted graph lowering experiment
  workloads/            # versioned YAML definitions, no executable code
  python/               # independent reference and optional API client
  tests/fixtures/       # deterministic small tensors and corruption cases
  benchmarks/           # workload suites, raw results, comparison scripts
  docs/
    learning/INDEX.md
    STATUS.md
    GLOSSARY.md
    ARCHITECTURE.md
    adr/
    THREAT_MODEL.md
    BENCHMARK_PROTOCOL.md
  scripts/
  .github/workflows/
```

Core has no CUDA or SQL dependency. Workload and search-space schema depend on core; search consumes a candidate-evaluation interface, not CUDA. CUDA and compiler adapters do not depend on search. Verify/bench use runner contracts and workload definitions. Controller wires components together; CLI depends on controller. Experimental backends cannot break the stable path. A trusted local GPU worker is not an adversarial security boundary.

### Technology selection (pin after hardware compatibility checks)
- Rust, Cargo, Serde, clap, thiserror, tracing, Tokio for orchestration and channels; rusqlite/SQLite for metadata. Use bounded subprocess supervision and an explicit GPU-owner thread/process, not async tasks that accidentally block the runtime.
- CUDA Driver API, NVRTC for runtime CUDA C++ compilation, optional nvcc for offline compilation; use one narrow audited FFI module and safe wrappers.
- cuBLAS/cuBLASLt and independently installed PyTorch baselines. CUTLASS/CuTe, Triton and CUDA Rust experiments only where supported.
- CUDA events for timing. NVML for supported device telemetry. Nsight Systems/Compute for traces and counters; optional CUPTI Activity API and NVTX ranges.
- SHA-256 artifact identifiers; schema versions and immutable experiment manifests; Criterion for CPU microbenchmarks and property-based tests (e.g., proptest), Pytest for independent oracles. No version guessing.
- LLM proposal provider via schema-validated JSON, with local deterministic mutations as default. No provider-specific dependency in the core.
- Optional static HTML experiment report generated from real data. Build CLI before any dashboard.

## 3. Workload and candidate contracts

A workload specifies the mathematical contract and legal input domain, independently of implementation. Input dimensions, dtype, strides, epsilon, mask semantics and accumulation policy are explicit. The trusted reference is immutable during optimization.

Example job spec (proposed; parser must validate):
```yaml
schema: 1
workload:
  op: rms_norm
  shape: [128, 4096]
  dtype: fp16
  accumulation: fp32
  epsilon: 0.00001
  layout: contiguous_row_major
search:
  strategy: evolutionary
  seed: 1729
  max_evaluations: 64
  wall_clock_budget_seconds: 1800
  proposal_provider: offline
  space:
    block_threads: [128, 256, 512]
    vector_width: [1, 2, 4]
    reduction: [warp_shuffle, shared_tree]
    rows_per_block: [1, 2]
verification:
  sample_seeds: [10, 11, 12]
  test_suite: rmsnorm_v1
  # Tolerances are selected from a documented dtype/operator policy
benchmark:
  warmup_iterations: 20
  measured_iterations: 100
  objective: median_device_latency_us
  baseline: reviewed_cuda
  max_device_memory_mib: 1024
```
All defaults are proposed, not measurements. Actual measurement counts depend on duration and noise; record both. Validate combinations (including vector alignment and shared/register resource limits) before launch.

### Versioned records and invariants

- WorkloadSpec: op ID, semantic version, shapes, parameters, dtype, strides, allowed input domain, reference implementation ID, precision contract and test-suite ID.
- DeviceFingerprint: UUID where available, GPU name, compute capability, driver/toolkit, free and total memory, selected feature flags, OS, CPU, power and relevant compiler versions. Do not publish a private machine identifier unnecessarily.
- CandidateSpec: workload hash, parent IDs, strategy, typed parameters, template version/hash, backend, source origin, entry point, ABI, compile flags, launch rule, resource estimates, provenance and seed. The GPU fingerprint matters for compiled artifacts and performance results.
- BuildArtifact: source hash, compiler identity and target, compilation time, diagnostics, PTX/cubin digest, ABI manifest, driver compatibility and resource attributes where available. Cache key covers every build input, including dependencies. No execution of host binary received from a model.
- Evaluation: run ID, candidate ID, correctness status, worst abs/rel error and dtype policy, guard/sanitizer observations, raw timing samples, timing scope, device fingerprint, failures, profiling artifacts, timestamps and status. Failed correctness candidates have no rankable performance score.
- Experiment: immutable spec, baseline results, seed, budgets, strategy version, lineage, searchable logs, held-out suite and final result. Reserve evaluation tokens before starting; no budget leakage through retries. On restart mark abandoned leases and reconcile safely.
- ExportManifest: op/dtype/shape range, alignment, layout, target architecture, launch rule, artifact hash, compiler version, dependencies, tolerances, verified test-suite ID, benchmark evidence, license, source and fallback behavior.

State machine: queued -> validating -> compiling -> verifying -> benchmarking -> evaluated -> held-out validation -> exported. Invalid, timeout, failed, cancelled and quarantined states are explicit. A job can terminate once. Cache hits are evidence of matching inputs, not proof against stale environment changes. Atomic artifact writes and SQLite transactions protect crash recovery; reconcile orphaned files on restart.

## 4. GPU fundamentals and optimization methods

Teach these concepts in order rather than pasting definitions:
- A kernel is GPU code launched by a host. A grid contains thread blocks. A block contains threads; a warp is the hardware-defined execution group (typically 32 NVIDIA threads; query relevant capabilities).
- Global memory, registers, shared memory, caches; allocation lifetime; coalesced accesses; alignment; bank conflicts; divergence; synchronization; occupancy and register pressure.
- CUDA device execution is asynchronous. An event after a kernel signals completion in its stream. The Rust handle must not outlive the context or release live buffers early.
- For vector add with N FP32 elements, an approximate minimum traffic is 12N bytes (two inputs + output), with N additions, excluding caches and overhead. Arithmetic intensity is about 1/12 FLOP per byte. It is a useful bandwidth-bound teaching workload, not a flagship result.
- For dense GEMM MxK times KxN, conventional count is 2MNK floating-point operations; effective arithmetic intensity uses stated traffic assumptions. Tiling reuses data and changes traffic. Do not report nominal peak as attained throughput.
- Stable softmax subtracts max(x) before exponentiation, then divides by the sum. A fused row-wise implementation can avoid materializing intermediate tensors; for very wide rows use an explicitly correct multi-stage strategy.
- RMSNorm: y_i = x_i * weight_i / sqrt(mean(x^2) + epsilon). Accumulate in the agreed precision; check that epsilon, weight, dimensions and output cast match reference.
- Roofline upper bound: achievable compute rate is bounded by min(peak compute rate, bandwidth x arithmetic intensity), conditional on meaningful measured/estimated quantities. Profile to identify bottlenecks. Roofline is not a guarantee.
- Optimize through thread/block sizes, vector widths, warp reductions, fusion, tiling, layout, pipelining, Tensor Core paths where legal, and optional architecture-specific instructions.

## 5. Search engine design

Use a typed genome rather than unrestricted source as the default.
1. Enumerate legal parameters, reject incompatible combinations and canonicalize each candidate.
2. Compile reviewed template source plus trusted configuration. Deduplicate by canonical hash. Cache compilation separately from correctness and performance.
3. Run fresh verification on unseen data and edge cases. Exclude any invalid candidate.
4. Time valid candidates fairly against a fixed baseline. Use median device latency as initial objective. A multi-objective Pareto archive tracks latency, resource usage and compile time only as an advanced feature.
5. Implement seeded grid and random search as baselines. Compare the best-so-far curves at equal evaluation and wall-clock budgets.
6. Implement evolutionary search with bounded population, tournament/rank selection, elitism, legal mutation and optional crossover; duplicate candidates do not quietly consume extra GPU runs. Checkpoint RNG state and search history.
7. Optional LLM receives workload contract, allowed mutation schema, bounded diagnostics and summary metrics, never hidden tests or oracle outputs. It proposes parameters or reviewed template edits requiring approval. Validate JSON, allowlist values, bound retries and costs. Offline provider remains functional.
8. Re-evaluate top candidates using held-out inputs and a longer interleaved benchmark. Export only if they meet correctness and resource gates. If no candidate improves the baseline, export a truthful recommendation to retain baseline, with evidence.

Experiment comparison: compare offline random, grid, evolutionary and optional LLM-assisted search under identical budget and workload suite. Track evaluations-to-best, invalid candidate fraction, compile success, best observed speedup, time-to-result, source generation costs and reproducibility. Avoid choosing hyperparameters using the final held-out suite.

## 6. Implementation sequence and acceptance gates

Use the teaching contract for every task. Each phase must yield an independently verifiable vertical slice. Estimates assume focused AI-assisted development and are not deadlines. Stop on failed gates. Owner approval is required before extending scope.

### P00 | Environment and engineering foundations (1–2 days)
- T01: Probe OS, CPU, RAM, GPU, free VRAM, compute capability, driver, nvcc/NVRTC, profiler and toolchain access. Teach host/device execution, GPU architecture, toolchain vs driver. Implement a CPU-safe doctor command with explicit unavailable statuses. No installation or system changes without approval.
- T02: Create Cargo workspace and dependency rules; typed errors, checked limits, format/lint/test CI, feature flags for GPU and experiments. Record toolchain, licenses, machine manifest and ADRs. Add task index and glossary.
- T03: Create benchmark schemas, evidence folder and status tracking; document threat model and trust boundaries, including the risks of compiled candidate code. Define deterministic test fixtures.
- Gate: CPU workspace tests pass; doctor accurately reports capability or BLOCKED; no GPU claims without real tests.

### P01 | Workload contract and reference mathematics (2–4 days)
- T01: Define workload schema and validated tensor metadata. Implement checked element and byte counts, shape/dtype rules, valid-domain checks and errors. Test overflowing sizes, invalid strides, unsupported dtype and malformed specs.
- T02: Implement independent CPU references for vector add, fused activation, stable softmax and RMSNorm. Walk through hand-calculated vectors, FP32 vs FP64 and stable reductions. Cross-check PyTorch on identical fixed and seeded inputs where available.
- T03: Establish workload registry and deterministic fixture generator. Specify dtype-specific per-op tolerances, accumulation, NaN/Inf handling, masks and nonempty dimension requirements. Record why tolerance is not a universal constant.
- Gate: references match known examples and independent oracle; malformed workloads rejected; fixture manifests reproducible.

### P02 | Rust CUDA host runtime and baseline kernels (3–5 days)
- T01: Implement CUDA context/device ownership, result/error mapping, RAII device buffers, H2D/D2H transfers, streams, events, checked launch parameters and synchronization. Write correct vector-add; explain thread index, boundary guard and stream order.
- T02: Implement reviewed CUDA baseline kernels for elementwise chain, row-wise stable softmax, RMSNorm; use contiguous layouts initially. Teach warp reductions, shared memory, synchronization and vectorization. Add reference tests on odd widths, small/large rows and nonmultiple block sizes.
- T03: Add trusted cuBLAS/cuBLASLt adapter for later GEMM and trusted external reference adapter with recorded model precision. Include row-major/column-major and leading-dimension lesson. Do not write GEMM optimization before baseline works.
- T04: Validate device memory lifecycle, event-based reclaim, allocation budget, driver errors, error reporting. Run applicable Compute Sanitizer tools on reviewed kernels.
- Gate: real GPU correctness passes for supported ops; relevant memory/sync tests pass or report BLOCKED; no fake GPU fallback.

### P03 | Runtime compiler and experiment artifacts (3–5 days)
- T01: Build narrow NVRTC adapter; compile a reviewed CUDA template into PTX/cubin, use capability-derived target, capture diagnostics, load via CUDA driver. Explain PTX vs cubin vs SASS and JIT compatibility.
- T02: Introduce template rendering from typed parameters; validate grid/block limits and resource bounds. Reject unknown fields, unsupported alignment/parameters/flags. Never interpolate arbitrary shell or user-supplied code into host build.
- T03: Build content-addressed cache and atomic artifact writes; fingerprint compiler, target, flags, includes and template. Test invalidation, concurrent builds and artifact corruption. Inspect compilation log and resource usage.
- T04: Add compile jobs and versioned worker messages; strict directory and resource controls. Optional nvcc adapter for trusted baseline only. Record unsupported targets.
- Gate: compile and launch reviewed candidate; cache reproducible; corrupted or incompatible artifacts rejected; compiler diagnostics surfaced.

### P04 | Independent correctness arena (3–5 days)
- T01: Implement per-element comparison with declared absolute/relative tolerance and explicit NaN/Inf behavior, maximum errors, failing index and invariant checks. Softmax row sums and nonnegativity where domain requires; RMSNorm matches weights/epsilon. Avoid accepting on aggregate metric alone.
- T02: Generate fresh randomized inputs, adversarial finite magnitude ranges, boundary shape cases, odd alignment and repeated runs. Keep held-out seeds independent from candidate proposals. Verify inputs unchanged and all required outputs written (sentinel initialization and guards where meaningful).
- T03: Integrate independent trusted Python/PyTorch oracle for optional differential checks; compare on same GPU if appropriate, same dtype, layout, mathematical contract and precision. Isolate oracle from candidate.
- T04: Add sanitizer gate for reviewed kernels: memcheck first, then appropriate racecheck, initcheck and synccheck. Record tool/driver support and limitations. Run negative fixtures for partial writes, wrong outputs, input mutation, missing boundaries and timing manipulation using safe reviewed tests. Do not execute known dangerous GPU hangs on user laptop.
- Gate: suite detects intentionally wrong implementations and rejects them before timing; actual sanitizer evidence present where supported; no claim of formal numerical or memory-safety proof.

### P05 | Benchmark laboratory and profiler (3–5 days)
- T01: Trusted CUDA-event harness with warmup, repeated launches, correct stream and synchronization, randomized inputs outside timed region; fixed work, no candidate-owned timing. Measure wall clock separately for compile/load and end-to-end.
- T02: Persist samples, median, spread, percentiles when sample count supports them, resource use and thermal/power telemetry where accessible. Compare reviewed custom baseline, PyTorch eager and optionally torch.compile/CUTLASS/cuBLAS for equivalent operations; explain any unmatched conditions.
- T03: Implement Nsight Compute report import and Nsight Systems trace documentation; compute achieved bandwidth and FLOP/s based on stated byte/operation model. Add roofline diagnostic and identify bottlenecks. Do not measure under profiler as a normal latency result.
- T04: Build benchmark suite with fixed small/medium/large shapes and seed, repeated interleaving of baseline/candidate. Test timing harness on no-op/known delays only as harness controls, never as real workload winners.
- Gate: reproducible raw timing samples from actual GPU; reference workload still correct; report noise, thermal variation and unjustified speedups for recheck. CPU-only results clearly tagged.

### P06 | Deterministic design-space search (3–5 days)
- T01: Typed genome, legal constraints, canonicalization, hashing and candidate registry. Use a mock evaluator for CPU tests only; never rank mock timings as GPU results.
- T02: Implement grid and random search with deterministic seed, bounded evaluation count, wall time, duplicate suppression and cancellation. Persist lineage and result status in SQLite.
- T03: Implement evolutionary algorithm with initialization, selection, mutation, elitism, stop condition and checkpoint/restart. Keep algorithms independent of compiler so they can be tested without CUDA.
- T04: Integrate real compile/verify/benchmark pipeline. Compare best-so-far trajectories under equal budgets. Add “keep baseline” outcome and return valid artifacts only.
- Gate: complete offline optimization on at least one real workload; resume interrupted search without corrupting records; no incorrect candidate ranked.

### P07 | Performance engineering and usable optimizer (4–7 days)
- T01: Add fused elementwise and residual+RMSNorm/SwiGLU templates; explain why fusion can save global memory traffic. Benchmark baseline vs fusion with same contract.
- T02: Implement legal vectorization and warp-shuffle/shared-tree reductions, with padding/odd-tail handling; tune rows-per-block and block size. Profile bank conflicts, occupancy, register pressure only with measured counters.
- T03: Add row softmax variant with wide-row handling. Teach trade-offs among one-block-per-row, warp-per-row and multi-stage reduction. Validate numerical stability.
- T04: Implement developer CLI run/inspect/compare/export; generate machine-readable JSON and optionally a portable static HTML report. Export source, manifest, build recipe, compatibility and fallback. No frontend required for gate.
- T05: Test integration with independent FERRUM adapter or standalone trusted sample calling exported kernel via ABI; inspect actual FERRUM repository if user supplies it. Keep versioned compatibility rather than guessing.
- Gate: another developer can optimize a workload, reproduce results and load a compatible artifact; at least one verified optimization attempt with transparent outcome (even if no speedup). This is the flagship release target.

### P08 | Optional LLM-assisted proposal and durable orchestration (3–6 days)
- T01: Define provider-independent ProposalRequest/Response JSON schemas. Include legal parameters, bounded diagnostic summaries, resource constraints and previous candidates. Use deterministic offline provider and fake LLM for tests.
- T02: Add opt-in LLM provider with explicit owner approval for secret setup and costs. Enforce token/iteration/wall-clock budget, schema, source redaction, rate limits, cancellation and log hygiene. No command or generated host-code execution.
- T03: Use profiler feedback to choose legal mutations. Compare model-assisted and offline methods under fixed budgets; report proposal errors and cost. Do not claim AI improves search without evidence.
- T04: Controller state machine, bounded compilation workers and exclusive GPU lease; crash/restart recovery, worker heartbeat, timeout, fatal GPU quarantine. Optional reviewed free-form source experiment only in a suitable dedicated isolated environment with explicit approval. A local subprocess alone is insufficient.
- Gate: deterministic offline path unaffected; malformed model responses fail safely; actual model costs/benefits recorded if enabled. No exposed remote arbitrary-code service.

### P09 | Tensor Core and low-precision research (4–8 days, optional)
- T01: Implement tiled GEMM experiment with shared-memory reuse, accumulation contract and boundary handling. Compare with cuBLAS/cuBLASLt at identical precision and output layout. Do not expect to beat vendor GEMM.
- T02: Try fused GEMM epilogue through reviewed CUTLASS/CuTe backend, with layout and architecture gating. Measure end-to-end compared with separate bias/activation.
- T03: Add INT8 or INT4 dequantization operation with explicit scale/grouping/packing and numerical test data. Distinguish storage savings from actual native low-precision arithmetic. FP8/NVFP4 or architecture-specific Tensor Core instructions only if verified capability and library support.
- T04: Optional CUDA Graph capture experiment for compatible stable launch shapes; compare launch overhead separately from mathematical compute. Treat captured execution as distinct timing scope; ensure equivalent benchmark for baseline.
- Gate: each optional kernel passes accuracy and workload-specific benchmarks, or is marked BLOCKED with explicit hardware reason.

### P10 | Native Rust GPU and compiler research (3–7 days, optional)
- T01: Inspect official NVIDIA CUDA Rust repository and release notes; pin a supported commit/toolchain. Build separate cuda-oxide SIMT vector-add and cutile-rs Tile example if hardware/tooling permit.
- T02: Port one already verified kernel to native Rust GPU and compare against CUDA C++ with same dtype, workload, hardware and timing scope. Teach host Rust vs compiled device Rust; document unsafe/runtime boundary and limitations. If unsupported, keep path blocked; do not substitute CPU.
- T03: Optional CuTe Rust preview, Triton or CuTe DSL backend adapter, using distinct trusted reviewed templates and capability checks. No maturity or hardware assumptions.
- T04: Optional MLIR experiment: lower tiny typed elementwise operation graph into an intermediate representation, apply constant folding/dead code elimination/fusion, and emit trusted template parameters or compatible GPU target. Teach IR, SSA and lowering; not a claim of general compiler.
- Gate: independent experimental builds do not break stable CUDA path; correctness, comparative measurements and compatibility limitations documented.

### P11 | Advanced workloads and research extensions (optional; 3–7 days)
- T01: FlashAttention-style online softmax experiment for small supported attention shapes; compare exact mathematical contract and numerical errors. Include causal-mask semantics and empty/fully masked inputs policy.
- T02: Workload suite import adapter for a small subset of KernelBench tasks only after license and format checks. Do not run arbitrary imported Python from an untrusted source; use reviewed trusted adapters. Record benchmark revision and fairness limits.
- T03: Optional Pareto search and resource-aware cost model; validate prediction against held-out measurements. Research shape-generalization via supported domain validation, not a universal dispatch claim.
- T04: Optional multi-machine worker protocol simulation with labeled artificial results. Real distributed GPU evaluation requires additional devices and approved isolation; avoid remote execution service by default.
- Gate: each extension independently verifiable and optional. Never sacrifice P07 correctness and reproducibility for breadth.

### P12 | Release engineering and interview preparation (2–4 days, mandatory)
- T01: CI CPU jobs (fmt, clippy, tests, schema/fuzz/property checks) and opt-in GPU self-hosted test job on reviewed code. No auto execution of untrusted pull requests on GPU host. Document toolchains, prerequisites, setup, security boundaries and model/API optionality.
- T02: Publish reproducible benchmark manifest, raw JSON/CSV, graphs from actual measurements, seed, commit, baselines, hardware details, and negative results. Include at least one detailed case study showing hypothesis, profile, change, test, result and trade-off.
- T03: Produce a release bundle, licenses/NOTICE, architecture diagram, verified feature matrix, troubleshooting and demo script. Release/tag/push publicly only after owner approval. Keep LLM-generated artifacts marked with provenance.
- T04: Write an interview guide and consolidated learning textbook from actual implementation lessons. Vishal must reproduce a small experiment independently and explain one timing harness, kernel, search strategy, safety invariant and performance regression.
- Gate: fresh-checkout installation and smoke run; actual GPU validation for claimed features; all unsupported features labeled; no fabricated metrics or production claims.

## 7. Benchmark and verification protocol (mandatory)

Define the workload before executing candidates. Compare identical mathematical operations, allowed input domain, shapes, dtype, accumulation, output layout, hardware and timing scope. Declare baseline versions and flags. A candidate must implement the complete operation, not a subset or a degraded output. Do not compare an eager multi-op baseline and fused candidate without also reporting stronger comparable baselines where available. Do not hide baseline wins.

### Numerical gate
For a finite reference r and output c, use declared absolute and relative tolerances, e.g. abs(c-r) <= atol + rtol*abs(r). Define tolerance per operator/dtype/accumulation using reference scale; assess cancellation and near-zero values. Check each element, non-finite behavior, input immutability, guard regions and deterministic invariants. Where relative error is reported, state denominator handling. Use fresh seed inputs and shape validation; verify the complete contract after timing too. Reject incomplete writes and incorrect candidates; codes that fail tests cannot win. Passing tests is evidence only for tested inputs, not a proof.

### Timing gate
- Kernel-only: fixed device-resident buffers, fixed stream, trusted launch, events bracketing the actual computation and synchronization at correct boundaries. Count actual executions; do not omit dependent kernels that form the claimed complete operation.
- End-to-end: consistent wall-clock boundaries including required data transfers, host launch and synchronization; separately report compile, load and cold-start costs.
- Warmup for stable execution, measure at least a practical sample count (initial default 100), batch very short kernels if needed and divide by verified launch count. Randomize or interleave A/B candidate order and repeat final candidates on fresh sessions. If timing variance is high, report uncertainty and use longer trials. Monitor GPU thermal/power/clock state where supported. Avoid unrelated GPU load. Never silently compare profiler-instrumented timing with uninstrumented timing.
- Record median, mean, spread and sample count. Report p95/p99 only with adequate samples and communicate uncertainty. Speedup = baseline median latency / candidate median latency under a matched protocol. Values above one mean faster. For suspicious improvements, inspect work and re-run held-out cases. Report correct-and-faster fraction across a suite, with threshold specified; do not cherry-pick shapes.
- Effective bandwidth = declared bytes / measured seconds. GFLOP/s = stated operation count / (seconds * 1e9). Distinguish effective algorithmic bytes from hardware-measured DRAM bytes. Report profiler-based measures separately.
- Search cost includes invalid candidates, compile time, evaluation time and optional LLM usage. Compare strategies at equal budgets; report both evaluation-count and wall-time efficiency. Correctness and held-out performance gate export. If speedup is noise-level, retain baseline or label inconclusive.

### Trusted measurement and threat model
Candidate cannot access reference outputs, validation seed list, trusted timer or result store. Use fixed ABI and controlled inputs; review template sources and compiler flags. Restrict optional candidate source to approved environments. Host code generation is out of scope. Implement tests that detect shortcut behaviors with benign fixtures. Do not consider container isolation or sanitizers sufficient for hostile GPU code. Do not run unknown GPU kernels on a machine with sensitive data or other tenants. On GPU fatal error quarantine, stop and document recovery; never escalate privileges or reset device automatically.

### Minimum experiment suite
| Workload | Shapes (examples, validate VRAM) | Metrics | Comparison |
|---|---|---|---|
| Vector add | 1023, 65536, 1048576 elements | latency, bandwidth, accuracy | reviewed CUDA |
| Fused elementwise | 1023, 65536, 1048576 | latency, traffic hypothesis | unfused + fused trusted baseline |
| Softmax | 32x127, 128x1024, 128x4096, 4x8193 | latency, row sum, error | CUDA + PyTorch |
| RMSNorm | 32x127, 128x1024, 128x4096 | latency, error | CUDA + PyTorch |
| SwiGLU | 128x1024, 128x4096 | latency, error | reference + reviewed CUDA |
| Optional GEMM | 127x129x65 and balanced large shapes | FLOP/s, latency, error | cuBLAS/cuBLASLt |
The shape tuple convention for GEMM is M,N,K. No fixed speedup requirement. A negative result can be a valid and informative engineering outcome.

## 8. Developer experience

Proposed interfaces; implement them progressively. Do not document as supported until verified.

```bash
kernelx doctor --json
kernelx workloads list
kernelx validate workloads/rmsnorm.yaml
kernelx run --spec workloads/rmsnorm.yaml --strategy random --budget 32
kernelx run --spec workloads/rmsnorm.yaml --strategy evolutionary --budget 64
kernelx status --run <run-id>
kernelx inspect --candidate <candidate-id>
kernelx compare --runs <id-a>,<id-b> --format json
kernelx export --run <run-id> --output ./artifacts/rmsnorm
kernelx report --run <run-id> --output report.html
```

Output should include device/model of execution, workload, baseline label, accepted and rejected counts, best verified candidate or baseline retention, measured speedup with sample count and scope, output directory and known limitations. For unsupported GPU, return actionable error and no fabricated output. CLI must run offline by default; include a CPU-only mock smoke mode clearly marked SIMULATION.

Export a versioned manifest, source code, compiled artifact if portable to declared target, build instructions, launch configuration, compiler/runtime compatibility, provenance, test results, license and performance evidence. A consumer should refuse incorrect shape/dtype/device or fall back to a trusted kernel. Do not promise exported binaries will run on every GPU.

Optional report: experiment summary, candidate lineage, best-so-far curve, latency distribution, numerical failures, roofline summary, thermal conditions, raw artifact links and a reproducibility command. Use actual records only, not demo placeholders presented as measurements.

## 9. Release scope and realistic development effort

- Minimum lab (P00–P05): verify real CUDA kernels and build a rigorous benchmark oracle. Approximately 15–26 focused working days.
- Flagship product (P06–P07 plus P12): automated offline search, meaningful optimizer CLI and reproducibility. Approximately 9–16 additional days.
- Frontier extensions (P08–P11): optional native Rust GPU, LLM proposals, Tensor Core and compiler experiments. Approximately 13–28 additional days, or longer with toolchain or hardware issues. Select one or two, not all.
- These are rough estimates for a constrained prototype, not measured time or a guarantee. If placement preparation competes for time, ship a smaller validated project. The core usability target is trusted local experiments, not a polished dashboard or a public cloud platform.
- Never claim this project, Rust/CUDA usage or an impressive benchmark guarantees a specific job/package.

## 10. Research and official technical references (checked 2026-12-30)

1. Meta Engineering, KernelEvolve (2 Apr 2026): https://engineering.fb.com/2026/04/02/developer-tools/kernelevolve-how-metas-ranking-engineer-agent-optimizes-ai-infrastructure/ | industry motivation for search-based GPU optimization across hardware; KERNELX is independent.
2. KernelBench: https://github.com/ScalingIntelligence/KernelBench | joint correctness/speed benchmark; https://github.com/ScalingIntelligence/KernelBench/blob/main/EVAL.md | evaluation pitfalls and adversarial benchmark validation.
3. NVIDIA CUDA Rust: https://github.com/NVIDIA/cuda-rust and https://github.com/NVIDIA/cuda-rust/releases | cuda-oxide SIMT and cutile-rs Tile model, host runtime, CuTe Rust preview. Pin and verify current release; treat research backend as opt-in.
4. NVIDIA NVRTC: https://docs.nvidia.com/cuda/nvrtc/ | compile CUDA C++ source to supported device artifacts at runtime; driver compatibility must be tested.
5. CUDA C++ best practices: https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/ | memory access, synchronization, timing and profiling.
6. Compute Sanitizer: https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html | memcheck, racecheck, initcheck, synccheck; these detect specific classes of errors, not universal safety.
7. Nsight Compute: https://docs.nvidia.com/nsight-compute/NsightCompute/ | memory workload analysis and roofline charts; feature support varies.
8. CUPTI: https://docs.nvidia.com/cupti/ | GPU activity tracing and profiling. Check APIs compatible with installed toolkit.
9. Triton fused-softmax tutorial: https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html | fusion and reductions.
10. NVIDIA CUTLASS: https://github.com/NVIDIA/cutlass | GEMM, CuTe and architecture-dependent optimizations. Check README, build matrix and license.
11. Rust Book: https://doc.rust-lang.org/book/ | ownership, errors, concurrency and traits.
12. MLIR: https://mlir.llvm.org/ | compiler research extension.
13. FlashAttention research: https://arxiv.org/abs/2205.14135 | optional attention algorithm study.
References are learning sources, not evidence that all technologies are supported on the target laptop or used internally by every target employer.

## 11. Recruitment evidence and learning outcomes

The repository must let Vishal demonstrate:
- Why a Rust runtime needs explicit asynchronous CUDA buffer lifetime tracking.
- How to compile CUDA source using a reviewed NVRTC path; what PTX and cubin represent.
- How coalescing, tiling, warp reductions, register pressure, occupancy and fusion influence performance.
- Why optimization requires numerical verification and trusted measurement.
- How a deterministic evolutionary search works and how it compares to random/grid search.
- How to debug a failed candidate, invalid buffer, GPU error, thermal bottleneck or unfair benchmark.
- How to assess experimental technologies without making unsupported hardware or software claims.
- How to reproduce one complete real GPU benchmark from the CLI and explain one improvement or negative result.

The strongest portfolio deliverable is a reproducible case study with real measurements and a clear explanation of a hardware bottleneck. A simple verified optimization is more valuable than an elaborate system with invented numbers. The learning documents are a release artifact, not optional documentation.
