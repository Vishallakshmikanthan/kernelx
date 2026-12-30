# P08-T01 | Schema-Checked Proposals, Isolated Worker Lease, and Fault-Tolerant Controller

Status: VERIFIED

## 1. Problem and industry context

Autonomous kernel search loops eventually face three operational failures in production:
1. **Untrusted or malformed candidate proposals** (from heuristics or optional LLM APIs) trying to inject illegal launch configs, unsupported fields, or free-form code strings.
2. **Concurrent GPU contention** when two processes benchmark on the same GPU simultaneously, corrupting latency numbers and VRAM budgets.
3. **Fatal GPU context errors** (`CUDA_ERROR_ILLEGAL_ADDRESS`, `CUDA_ERROR_LAUNCH_TIMEOUT`) that poison the CUDA context and require immediate queue halt, artifact quarantine, and manual recovery.

Phase P08 completes KERNELX's 15-crate control-plane DAG with:
- `kernelx-propose`: provider-independent JSON schemas with redaction guards, deterministic offline mutation proposer (default), and fail-closed schema validation for optional LLM responses (zero paid network calls).
- `kernelx-worker`: typed IPC protocol messages and a cross-process RAII `ExclusiveGpuLease` lockfile enforcing single-tenant GPU execution.
- `kernelx-controller`: explicit candidate lifecycle state machine, strict budgets, proposal integration, and fatal GPU quarantine orchestration.

## 2. Prerequisites and glossary

- **Redacted context (`RedactedHardwareContext`)**: Hardware summary stripped of private machine identifiers (GPU UUIDs `GPU-*`, host paths `C:\`, `/home/`, `/Users/`) before leaving the trust boundary.
- **Exclusive GPU lease (`ExclusiveGpuLease`)**: Atomic `OpenOptions::create_new(true)` lockfile (`gpu_<ordinal>.lock`) guaranteeing only one worker benchmarks a GPU ordinal at a time, automatically released via `Drop`.
- **Fail-closed schema validation**: Rejecting unknown JSON fields (`#[serde(deny_unknown_fields)]`), oversized payloads (`> 32 KiB`), wrong operator IDs, or illegal launch parameters before compilation.
- **Quarantine (`RunStatus::Quarantined`)**: Halting the evaluation queue immediately upon fatal GPU errors, recording offending candidate digests in `quarantine.jsonl`, and blocking automatic resume until manual inspection.

## 3. Worked example with small values

Trace a 3-candidate controller queue with an exclusive lease on `gpu_0`:
1. Controller acquires `locks/gpu_0.lock` (`owner_pid=4200`). A second concurrent worker calling `ExclusiveGpuLease::acquire(0)` receives `KernelxError::Blocked` immediately.
2. Candidate 0 transitions legally: `Queued → Validating → Compiling → Verifying → Benchmarking → Evaluated`. Attempting to skip `Verifying` (`Compiling → Benchmarking`) fails closed with `KernelxError::InvalidWorkload`.
3. Candidate 1 hits `EvaluationOutcome::FatalQuarantined { reason: "CUDA_ERROR_ILLEGAL_ADDRESS" }`. Controller records `QuarantineRecord`, marks the run `RunStatus::Quarantined`, halts before Candidate 2, and refuses automatic resume (`KernelxError::Blocked`).

## 4. Architecture and data flow

```mermaid
stateDiagram-v2
    [*] --> Queued
    Queued --> Validating
    Validating --> Compiling
    Validating --> Failed
    Compiling --> Verifying
    Compiling --> Failed
    Verifying --> Benchmarking
    Verifying --> Failed
    Verifying --> Quarantined
    Benchmarking --> Evaluated
    Benchmarking --> TimedOut
    Benchmarking --> Quarantined
    Evaluated --> HeldOutValidated
    HeldOutValidated --> Exported
    Queued --> Cancelled
```

## 5. Implementation plan and acceptance conditions

1. `crates/kernelx-propose` (`unsafe_code = "forbid"`): `RedactedHardwareContext`, `ProposalRequest`, `ProposalResponse`, `ProposalProvider`, `OfflineMutationProvider`, `parse_and_validate_proposal_json`.
2. `crates/kernelx-worker` (`unsafe_code = "forbid"`): `WorkerRequest`, `WorkerResponse`, `WorkerOutcome`, `ExclusiveGpuLease`.
3. `crates/kernelx-controller` (`unsafe_code = "forbid"`): `CandidateStage`, `CandidateStateMachine`, `ControllerBudget`, `RunController::{run, request_proposals}`.
4. All tests pass with zero warnings (`cargo fmt`, `cargo clippy -- -D warnings`, `cargo test --workspace`).

## 6. Code walkthrough (real paths and symbols)

- `crates/kernelx-propose/src/lib.rs`: `MAX_PROPOSAL_JSON_BYTES`, `RedactedHardwareContext::new`, `ProposalRequest`, `ProposalResponse`, `parse_and_validate_proposal_json`, `validate_proposal_response`, `ProposalProvider`, `OfflineMutationProvider`.
- `crates/kernelx-worker/src/lib.rs`: `WorkerRequest::validate`, `WorkerOutcome`, `WorkerResponse`, `LeaseMetadata`, `ExclusiveGpuLease::{acquire, Drop}`.
- `crates/kernelx-controller/src/lib.rs`: `CandidateStage`, `CandidateStateMachine::transition`, `ControllerBudget`, `ControlledRunReport`, `RunController::{open, run, request_proposals}`.
- Tests: `crates/kernelx-propose/tests/propose_tests.rs` (3 tests), `crates/kernelx-worker/tests/worker_tests.rs` (2 tests), `crates/kernelx-controller/tests/controller_tests.rs` (3 tests).

## 7. Rust/CUDA concepts, complexity and memory costs

- **Lock acquisition:** `OpenOptions::new().write(true).create_new(true)` maps to `O_CREAT | O_EXCL` on POSIX and `CREATE_NEW` on Windows — an $O(1)$ kernel-atomic mutual exclusion primitive with zero race window between check and create.
- **State machine:** `CandidateStateMachine::transition` is $O(1)$ pattern matching over `(current, next)` tuples, storing an audit trail `Vec<CandidateStage>` of length $\le 8$ per candidate.
- **JSON validation:** Bounding raw payload size to `32 KiB` BEFORE calling `serde_json::from_str` prevents memory-exhaustion DoS from adversarial or runaway LLM responses.

## 8. Safety invariants, alternatives and trade-offs

- **Invariant 1 (Zero free-form code execution):** `ProposalResponse` and `CandidateProposal` carry `#[serde(deny_unknown_fields)]` and accept only validated `CandidateGenome` fields — any injected `"cuda_source"` or shell string fails deserialization immediately.
- **Invariant 2 (Mandatory verification gate):** `CandidateStateMachine` has no edge from `Compiling` directly to `Benchmarking`, encoding the numerical-honesty invariant in code.
- **Alternative (File lock vs OS `flock` / named mutex):** Atomic `create_new(true)` lockfiles are 100% portable across Windows and Linux with zero `unsafe` FFI and record diagnostic `LeaseMetadata` (PID, run ID, timestamp) inside the file for human inspection if a process is hard-killed (`SIGKILL`).

## 9. Commands, actual results and evidence

```powershell
cargo fmt --all -- --check
cargo clippy --offline --workspace --all-targets -- -D warnings
cargo test --offline --workspace
```

- All **15 workspace crates** compile cleanly with `0` warnings and **`70/70` tests passing** (`3` in `kernelx-propose`, `2` in `kernelx-worker`, `3` in `kernelx-controller`).
- Optional paid external LLM API calls remain explicitly disabled (default offline `OfflineMutationProvider` + fail-closed mock LLM JSON tests per owner guardrails).

## 10. Errors, debugging and fixes

1. **Cargo 1.101 `unused_dependencies` warning on `kernelx-propose` in `kernelx-controller`:** Wired `RunController::request_proposals` to build redacted `ProposalRequest`s from persisted WAL history and invoke `ProposalProvider`, eliminating the unused dependency while completing controller-to-proposer integration.

## 11. Interview questions

1. Why must raw proposal JSON size be checked *before* invoking `serde_json::from_str`?
2. Why does `OpenOptions::create_new(true)` prevent a race condition compared to `if !path.exists() { File::create(path) }`?
3. How does `#[serde(deny_unknown_fields)]` act as a defense-in-depth control against prompt-injected LLM responses?
4. Why should a fatal GPU error (`CUDA_ERROR_ILLEGAL_ADDRESS`) quarantine the run and refuse automatic resume instead of simply retrying the next candidate?
5. What happens if a worker process holding `ExclusiveGpuLease` receives `SIGKILL` (unwinding skipped), and how does `LeaseMetadata` help operators recover safely?

## 12. Answers (read after attempting)

1. Without an upfront byte cap, a malicious or runaway provider emitting a 500 MB JSON blob would trigger huge heap allocations or OOM inside the parser before field validation ever runs.
2. Check-then-create has a Time-Of-Check-to-Time-Of-Use (TOCTOU) race where two processes both observe `!exists()` and overwrite the same lockfile. `create_new(true)` delegates atomic existence check + creation to the OS filesystem (`O_CREAT | O_EXCL` / `CREATE_NEW`), guaranteeing at most one winner.
3. Even if an LLM hallucinates or is prompt-injected to emit extra fields like `"cuda_source"` or `"shell_cmd"`, `deny_unknown_fields` rejects the entire JSON payload fail-closed rather than silently ignoring unexpected keys.
4. A fatal memory violation corrupts the CUDA context (sticky error state) and may indicate driver instability or an unsafe kernel template bug. Halting immediately, recording the offending digest in `quarantine.jsonl`, and requiring manual clearance prevents cascading false results or system hangs.
5. `Drop` does not run on `SIGKILL`, leaving `gpu_0.lock` on disk. Because the file stores JSON `LeaseMetadata` (`owner_pid`, `run_id`, `acquired_epoch_secs`), an operator or watchdog can verify that `owner_pid` is no longer alive before safely removing the stale lock.

## 13. Hands-on exercise and expected behavior

**Exercise:** Add a test in `crates/kernelx-propose/tests/propose_tests.rs` where a mock LLM returns `proposals.len() == 5` when `req.max_proposals == 4`, and another where `op` is `"softmax"` when `req.op` is `SearchOp::RmsNorm`. Confirm `parse_and_validate_proposal_json` rejects the first with `KernelxError::LimitExceeded` and the second with `KernelxError::InvalidWorkload`.

## 14. References, limitations and next step

- **Artifacts:** `crates/kernelx-propose/`, `crates/kernelx-worker/`, `crates/kernelx-controller/`.
- **Limitation:** External HTTP LLM transport is intentionally omitted by default to respect zero-spend guardrails; any future opt-in HTTP adapter plugs cleanly into `ProposalProvider` + `parse_and_validate_proposal_json`.
- **Next step (`Phase P09`):** Implement optional research benchmarks — reviewed tiled shared-memory GEMM vs cuBLAS 13 on RTX 5070, INT8/INT4 group-quantized dequantization kernel verified against `f64` reference, and CUDA Graph capture assessment.
