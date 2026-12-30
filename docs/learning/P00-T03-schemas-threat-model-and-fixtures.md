# P00-T03 | Benchmark Schemas, Evidence Tracking, Threat Model, and Deterministic Fixtures

Status: VERIFIED (versioned schemas, JSON Schema files, SHA-256 fixtures, corruption tests, threat model, benchmark protocol, and P00 evidence tracking verified)

## 1. Problem and industry context

Optimization labs fail scientifically when measurements cannot be reproduced, audited, or trusted. Common failure modes in GPU kernel benchmarks include comparing mismatched tensor shapes, silently corrupting reference fixtures, accepting broken JSON schemas, mixing profiler overhead into latency reports, or executing untrusted candidate code with access to host credentials and hidden verification seeds.

P00-T03 builds the scientific and security foundation before any kernel is compiled or timed:
1. **Versioned schemas** (Rust structs in `kernelx-core::schema` and JSON Schemas in `schemas/`) for `MachineManifest`, `BenchmarkManifest`, and `FixtureManifest`.
2. **SHA-256 content addressing** (`Sha256Digest`) linking `benchmarks/manifest.json` to `evidence/p00/machine_manifest.json` and verifying every deterministic fixture byte-for-byte.
3. **Explicit Threat Model (`docs/THREAT_MODEL.md`)** and **Benchmark Protocol (`docs/BENCHMARK_PROTOCOL.md`)** establishing trust boundaries, fail-closed quarantine rules, and timing/numerical honesty.
4. **Deterministic fixtures plus explicit negative corruption fixtures** (`tests/fixtures/`) tested automatically by `cargo test --workspace`.

## 2. Prerequisites and glossary

- **Schema Version (`schema_version`):** Explicit integer tag (`1`) embedded in persisted records so incompatible structural changes fail loudly (`KernelxError::SchemaVersionMismatch`) rather than silently misparsing data.
- **Content-Addressed Storage (CAS):** Identifying and verifying artifacts using the SHA-256 cryptographic hash of their exact bytes. Even a 1-bit edit changes the 64-character hex digest completely (the cryptographic avalanche effect).
- **Trust Boundary:** A strict boundary separating the trusted Rust control plane from untrusted candidate inputs, restricted compiler workers, and disposable GPU workers.
- **Fail-Closed:** Security rule requiring any digest mismatch, unknown schema version, malformed JSON, or fatal GPU fault to reject and halt instead of falling back silently.
- **Quarantine:** Isolating fault-inducing candidate specs/artifacts and pausing the GPU queue on fatal device errors until manual inspection.
- **Deterministic Fixture:** A small, bit-exact input/output tensor file committed with a known SHA-256 digest and explicit LF line endings (`.gitattributes`) so Windows and Linux CI verify identical bytes.

## 3. Worked example with small values

### Real SHA-256 tamper detection on `vector_add_small.json`

1. `tests/fixtures/vector_add_small.json` contains:
   - `a = [1.0, -2.0, 3.5, 0.0]`
   - `b = [0.5, 2.0, -1.5, 4.25]`
   - `expected_c = [1.5, 0.0, 2.0, 4.25]`
   - Exact SHA-256 over LF bytes: `61ad43b6b56da9899b0aa85166aaf9c110f81b0b089d7587402dbc0551c60c3a` (recorded in `tests/fixtures/manifest.json`).
2. `tests/fixtures/corrupted_bad_digest.json` changes **one single character**: `4.25` -> `4.26`.
   - Actual SHA-256: `517e69121dc708bfd22f7f66c033834702a717254ec68ea60475dd86e68d7917`.
   - `load_verified_json_with_digest` compares the expected and actual digests and immediately fails closed with `KernelxError::DigestMismatch` before even attempting to deserialize JSON!
3. `tests/fixtures/corrupted_bad_schema_version.json` sets `"schema_version": 999`.
   - `parse_vector_add_fixture` invokes `verify_schema_version("vector_add_fixture", 999)` and rejects with `KernelxError::SchemaVersionMismatch { expected: 1, actual: 999 }`.
4. `tests/fixtures/corrupted_malformed.json` truncates the JSON object mid-array.
   - `parse_vector_add_fixture` fails closed with `KernelxError::Json`.

## 4. Architecture and data flow

```mermaid
flowchart TD
  subgraph Disk["Committed Repository Artifacts (LF enforced via .gitattributes)"]
    FM["tests/fixtures/manifest.json"]
    FIX["vector_add_small / softmax_small / rmsnorm_small"]
    BAD["corrupted_bad_digest / bad_schema_version / malformed"]
    BM["benchmarks/manifest.json"]
    MM["evidence/p00/machine_manifest.json"]
  end

  subgraph Core["Trusted Control Plane (kernelx-core::schema)"]
    SHA["Sha256Digest::verify_bytes"]
    VER["verify_schema_version (v1)"]
    LOAD["load_and_verify_fixture_manifest\nload_and_verify_benchmark_manifest"]
  end

  FM --> LOAD
  FIX --> SHA --> VER --> LOAD
  BAD -->|"Rejects fail-closed"| Core
  BM --> LOAD
  MM --> SHA
```

## 5. Implementation plan and acceptance conditions

- **Implemented files:**
  - `.gitattributes` (enforces consistent LF line endings so SHA-256 digests match identically across Windows and Linux CI).
  - `crates/kernelx-core/src/schema.rs` and `crates/kernelx-core/src/lib.rs`.
  - `crates/kernelx-core/tests/schema_and_fixture_tests.rs`.
  - `schemas/machine_manifest.schema.json`, `schemas/benchmark_manifest.schema.json`, `schemas/fixture_manifest.schema.json`.
  - `tests/fixtures/{manifest.json,vector_add_small.json,softmax_small.json,rmsnorm_small.json,corrupted_bad_digest.json,corrupted_bad_schema_version.json,corrupted_malformed.json}`.
  - `docs/THREAT_MODEL.md`, `docs/BENCHMARK_PROTOCOL.md`, `docs/STATUS.md`, `docs/learning/INDEX.md`, `benchmarks/manifest.json`.
- **Acceptance conditions verified:**
  1. All 4 integration tests in `crates/kernelx-core/tests/schema_and_fixture_tests.rs` failed before implementation (TDD red phase) and passed afterward.
  2. Every valid fixture passes SHA-256 verification and mathematical sanity checks (`vector_add` exact sums, `softmax` non-negativity + row sum $\approx 1.0$, `rms_norm` exact formula in `f64`).
  3. All three corruption fixtures fail closed with the exact expected `KernelxError` variant (`DigestMismatch`, `SchemaVersionMismatch`, `Json`).
  4. `benchmarks/manifest.json` passes linked `machine_manifest.json` SHA-256 verification and honestly records zero GPU timings (`CheckStatus::Blocked`, `measured_samples = 0`, `median_device_latency_us = null`).

## 6. Code walkthrough (real paths and symbols)

- `crates/kernelx-core/src/schema.rs`:
  - `SCHEMA_VERSION_V1 = 1` and `verify_schema_version(record, actual)`: fail-closed schema version gate.
  - `FixtureManifest`, `FixtureEntry`, `VectorAddFixture`, `SoftmaxFixture`, `RmsNormFixture`: strongly typed fixture records.
  - `BenchmarkManifest`, `BenchmarkEntry`: records phase, `ExecutionMode`, linked `machine_manifest_path` + `machine_manifest_sha256`, and benchmark statuses.
  - `load_verified_json_with_digest<T>`: parses expected hex digest, reads raw file bytes, verifies SHA-256 **before** deserializing JSON, and returns typed `T`.
  - `load_and_verify_fixture_manifest`: parses `tests/fixtures/manifest.json`, checks `schema_version == 1`, and SHA-256 verifies every referenced fixture file on disk.
  - `load_and_verify_benchmark_manifest`: parses `benchmarks/manifest.json`, checks `schema_version == 1`, and verifies the SHA-256 of `evidence/p00/machine_manifest.json`.
- `crates/kernelx-core/tests/schema_and_fixture_tests.rs`:
  - `verifies_schema_version_fail_closed`
  - `verifies_all_deterministic_fixtures_and_reference_values`
  - `rejects_corrupted_digest_bad_schema_version_and_malformed_json_fixtures`
  - `verifies_p00_benchmark_manifest_honesty_and_evidence_digest`
- `docs/THREAT_MODEL.md`: defines Trust Zones 0–3, threat matrix, and mandatory fatal-GPU-error quarantine procedure.
- `docs/BENCHMARK_PROTOCOL.md`: defines fixed workload contracts, per-element numerical tolerance rules, separate kernel-only vs end-to-end timing scopes, statistical rigor, and the minimum experiment suite.

### Concrete input trace (`load_verified_json_with_digest`)

1. Caller passes `tests/fixtures/corrupted_bad_digest.json` and expected digest `61ad43b6...c3a`.
2. `Sha256Digest::parse_hex` validates 64 ASCII hex characters.
3. `read_bytes` reads the raw LF bytes from disk.
4. `expected.verify_bytes` hashes those bytes (`517e6912...917`), sees `517e6912... != 61ad43b6...`, and returns `Err(KernelxError::DigestMismatch { .. })` immediately—never invoking `serde_json::from_slice` on tampered data.

## 7. Rust/CUDA concepts, complexity and memory costs

- **Generic deserialization bound (`T: serde::de::DeserializeOwned`):** Allows one reusable verified-JSON loader (`load_verified_json_with_digest<T>`) to safely verify and deserialize `VectorAddFixture`, `SoftmaxFixture`, `RmsNormFixture`, or any future manifest type without duplicating hash checks.
- **Verify-before-parse ordering:** Verifying SHA-256 *before* passing bytes to `serde_json::from_slice` avoids parsing corrupted or tampered payloads altogether.
- **Time & memory complexity:** $O(B)$ time and $O(B)$ host RAM where $B$ is the fixture/manifest byte size (a few hundred bytes to a few kilobytes in P00; 0 bytes GPU VRAM).

## 8. Safety invariants, alternatives and trade-offs

- **Safety invariants:**
  - Verify-before-parse: cryptographic digest check precedes JSON parsing.
  - Cross-platform byte determinism: `.gitattributes` pins `eol=lf` for all `.json`/`.rs`/`.toml`/`.yml`/`.md` files so Windows and Linux compute identical SHA-256 digests.
  - Honest P00 evidence invariant: `verifies_p00_benchmark_manifest_honesty_and_evidence_digest` fails CI if anyone adds unverified or fabricated GPU timings to `benchmarks/manifest.json` during P00.
- **Alternatives & trade-offs:**
  - *Alternative 1:* Strip `\r` before hashing so CRLF checkouts pass silently. *Rejected* because silent byte normalization weakens exact content addressing; fixing line endings cleanly via `.gitattributes` keeps raw-byte CAS strict and portable.
  - *Alternative 2:* Store only prose descriptions of threats without negative fixture tests. *Rejected* because executable corruption tests prove our fail-closed parsers actually reject tampered inputs on every CI run.

## 9. Commands, actual results and evidence

Executed offline on `2026-12-30` (`rustc 1.101.0`, `cargo 1.101.0`):

| Command | Exit Code | Result Summary |
|---|---|---|
| `cargo test --offline -p kernelx-core --test schema_and_fixture_tests` (before impl) | `1` | TDD red phase: 0 passed, 4 failed as expected |
| `cargo fmt --all -- --check` | `0` | Formatting clean |
| `cargo clippy --offline --workspace --all-targets -- -D warnings` | `0` | Zero warnings |
| `cargo clippy --offline --workspace --all-targets --features "kernelx-cli/cuda kernelx-cli/experimental" -- -D warnings` | `0` | Optional features compile cleanly |
| `cargo test --offline --workspace` | `0` | 19 passed (2 CLI + 7 core + 4 schema/fixture + 6 hardware), 0 failed |
| `cargo run --offline -q -p kernelx-cli -- doctor` | `0` | Verified live probe + 4 explicit `BLOCKED` GPU gates |
| `cargo run --offline -q -p kernelx-cli -- doctor --json` | `0` | Verified valid JSON matching `evidence/p00/machine_manifest.json` SHA-256 |

## 10. Errors, debugging and fixes

1. **Cross-platform Git CRLF vs LF hazard for SHA-256 manifests:**
   - *Symptom:* Git on Windows (`core.autocrlf=true`) printed `LF will be replaced by CRLF` during P00-T02 commits. On Windows vs Ubuntu CI runners, differing line endings would cause raw-byte SHA-256 verification of `.json` fixtures to fail on one OS and pass on another!
   - *Fix:* Added `.gitattributes` enforcing `* text=auto eol=lf` and `*.json text eol=lf`, normalized all fixture and evidence JSON files to exact UTF-8 LF (no BOM), and verified exact SHA-256 hashes against `Get-FileHash` and `Sha256Digest::of_bytes`.

## 11. Interview questions

1. Why does `load_verified_json_with_digest` verify the SHA-256 digest **before** deserializing the JSON bytes?
2. Why is a local process, Docker container, or NVIDIA Compute Sanitizer **not** considered a proven security boundary against hostile GPU code?
3. Why did KERNELX add `.gitattributes` with `eol=lf` when storing SHA-256 digests of JSON fixtures?
4. What must the KERNELX controller do immediately if a GPU worker hits `CUDA_ERROR_ILLEGAL_ADDRESS`?
5. Why must kernel-only latency, end-to-end latency, and compilation time be reported separately in `docs/BENCHMARK_PROTOCOL.md`?

## 12. Answers (read after attempting)

1. Checking the cryptographic hash before parsing rejects corrupted or tampered bytes immediately in linear time without feeding untrusted or truncated structures into the parser—a classic defense-in-depth fail-closed pattern.
2. GPU drivers, kernels, and hardware share complex privilege and hardware-state surfaces (and Compute Sanitizer only detects specific bug classes on tested inputs, while containers still share the host kernel and GPU driver). Therefore, KERNELX defaults to reviewed templates + typed parameters rather than executing arbitrary hostile GPU code on a user's laptop.
3. Because SHA-256 hashes exact bytes; if Windows checks out `\r\n` (2 bytes) while Linux CI checks out `\n` (1 byte), the exact same JSON text produces completely different SHA-256 digests and breaks cross-platform reproducibility.
4. Immediately stop the experiment queue, quarantine the offending candidate spec/source/diagnostics/artifact digest, record the failure in persistent storage and `docs/STATUS.md`, and request manual owner recovery—never auto-reset the GPU or keep launching jobs onto a wedged device.
5. Each measures a different bottleneck: kernel-only timing isolates device compute/memory efficiency, end-to-end timing includes PCIe H2D/D2H transfers and host launch overhead, and compilation time is a one-time amortization cost. Mixing them hides whether an optimization actually sped up GPU execution or merely shifted work outside the timed region.

## 13. Hands-on exercise and expected behavior

1. Copy `tests/fixtures/softmax_small.json` to a temporary file or inspect `tests/fixtures/corrupted_bad_digest.json` vs `tests/fixtures/vector_add_small.json` using `git diff --no-index tests/fixtures/vector_add_small.json tests/fixtures/corrupted_bad_digest.json`.
2. Compute the SHA-256 hash of both files using PowerShell (`Get-FileHash -Algorithm SHA256 tests/fixtures/vector_add_small.json tests/fixtures/corrupted_bad_digest.json`) and confirm they match the digests recorded in Section 3 and `tests/fixtures/manifest.json`.
3. Add a new test in `crates/kernelx-core/tests/schema_and_fixture_tests.rs` that verifies `softmax_small.json` rejects a deliberately corrupted SHA-256 string (flip one hex digit of `sm_entry.sha256`) with `KernelxError::DigestMismatch`.
4. **Expected behavior:** `cargo test -p kernelx-core` passes with your new negative test confirming fail-closed rejection.

## 14. References, limitations and next step

- **References:**
  - KernelBench Evaluation Protocol (`EVAL.md`): https://github.com/ScalingIntelligence/KernelBench/blob/main/EVAL.md
  - `docs/THREAT_MODEL.md`, `docs/BENCHMARK_PROTOCOL.md`, `docs/STATUS.md`.
- **Limitations:**
  - Formal JSON Schema files in `schemas/` are currently validated structurally via strongly typed Rust structs (`serde`) and unit tests; a standalone JSON-Schema draft-2020-12 CLI validator is optional for later phases.
  - All GPU benchmarks in `benchmarks/manifest.json` remain `BLOCKED` until P02 (CUDA host runtime) and P05 (CUDA-event benchmark harness).
- **Next step:** **STOP at the P00 Phase Gate.** Summarize verified and blocked items for Vishal, ask him to explain the control-plane/worker data flow in his own words, confirm whether to push the local commits to GitHub `origin/main`, and wait for explicit approval before beginning **Phase P01**.
