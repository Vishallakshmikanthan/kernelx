# P00-T03 | Benchmark Schemas, Evidence Tracking, Threat Model, and Deterministic Fixtures

Status: VERIFIED (CPU schemas, SHA-256 fixture integrity, corruption tests, threat model, and evidence tracking verified; GPU benchmarks remain BLOCKED until P02/P05)

## 1. Problem and industry context

GPU optimization labs fail scientifically when results cannot be reproduced or audited. Common failure modes in kernel benchmarking include silently comparing mismatched shapes, mutating input tensors, accepting corrupted artifacts, mixing profiler overhead into latency numbers, or executing untrusted generated code with access to host credentials and hidden evaluation tests.

P00-T03 establishes four scientific and security pillars before any kernel is compiled or timed:
1. **Versioned schemas** (`SCHEMA_VERSION_V1 = 1`) in Rust (`kernelx-core::schema`) and JSON Schema (`schemas/`).
2. **Content-addressed integrity** using SHA-256 digests (`Sha256Digest`) so any single-bit modification to a fixture or evidence manifest fails closed immediately.
3. **Explicit Threat Model (`docs/THREAT_MODEL.md`)** and **Benchmark Protocol (`docs/BENCHMARK_PROTOCOL.md`)** defining trust boundaries, untrusted candidate risks, and fail-closed quarantine rules.
4. **Deterministic fixtures + negative corruption cases** under `tests/fixtures/` verified automatically on every `cargo test --workspace`.

## 2. Prerequisites and glossary

- **Schema Version (`schema_version`):** An explicit integer field embedded in every persisted JSON/YAML record so incompatible structural changes fail loudly with `KernelxError::SchemaVersionMismatch`.
- **Content-Addressed Storage (CAS):** Verifying or naming artifacts by the cryptographic SHA-256 digest of their exact bytes.
- **Avalanche Effect:** Property of cryptographic hashes like SHA-256 where flipping a single bit or changing one character (`4.25` -> `4.26`) changes roughly half of the output bits completely.
- **Trust Boundary:** A strict architectural boundary separating trusted control-plane code (Zone 0) from untrusted inputs (Zone 1), compiler workers (Zone 2), and disposable GPU workers (Zone 3).
- **Fail-Closed:** Security rule where any unknown field, schema mismatch, digest mismatch, or fatal device error halts and rejects instead of continuing silently.
- **Quarantine:** Halting the GPU queue and isolating candidate artifacts and diagnostics upon a fatal GPU fault until manual owner recovery.

## 3. Worked example with small values

### Detecting 1-character fixture corruption with SHA-256

Consider our deterministic 4-element `fp32` vector-add fixture (`tests/fixtures/vector_add_small.json`):
- `a = [1.0, -2.0, 3.5, 0.0]`
- `b = [0.5,  2.0, -1.5, 4.25]`
- `expected_c = [1.5, 0.0, 2.0, 4.25]`

1. Exact SHA-256 of `tests/fixtures/vector_add_small.json` (LF line endings):
   `61ad43b6b56da9899b0aa85166aaf9c110f81b0b089d7587402dbc0551c60c3a`
2. In `tests/fixtures/corrupted_bad_digest.json`, **one single character** is changed (`4.25` -> `4.26`).
3. Recomputing SHA-256 yields:
   `517e69121dc708bfd22f7f66c033834702a717254ec68ea60475dd86e68d7917`
4. `load_verified_json_with_digest` compares expected vs actual digests and fails closed with `KernelxError::DigestMismatch` before deserializing or trusting the tensor values.
5. Likewise, `tests/fixtures/corrupted_bad_schema_version.json` sets `"schema_version": 999`, which `parse_vector_add_fixture` rejects with `KernelxError::SchemaVersionMismatch { expected: 1, actual: 999 }`.

## 4. Architecture and data flow

```mermaid
flowchart TD
  subgraph Untrusted["Untrusted / Candidate Zones (P03+)"]
    CAND["Typed Candidate Parameters / Template Output"]
    COMP["Restricted Compiler Worker\n(no net, no secrets, bounded dir)"]
    GPU["Dedicated GPU Worker\n(no hidden seeds, no timer access)"]
  end

  subgraph Trusted["Trusted Control Plane (Zone 0)"]
    SCH["kernelx-core::schema\n(verify_schema_version + Sha256Digest)"]
    FIX["tests/fixtures/manifest.json\n(valid + corruption fixtures)"]
    EVID["benchmarks/manifest.json +\nevidence/p00/machine_manifest.json"]
    QUAR["Quarantine & docs/STATUS.md"]
  end

  CAND -->|"Allowlisted schema"| SCH
  SCH -->|"Validated request"| COMP
  COMP -->|"Hashed artifact"| GPU
  FIX -->|"SHA-256 verified bytes"| SCH
  GPU -->|"Fail / fatal error"| QUAR
  GPU -->|"Verified outputs + raw samples"| EVID
```

## 5. Implementation plan and acceptance conditions

- **Implemented files:**
  - `.gitattributes` (enforces LF endings so SHA-256 hashes match identically on Windows and Linux CI).
  - `crates/kernelx-core/src/schema.rs` & `crates/kernelx-core/src/lib.rs`.
  - `crates/kernelx-core/tests/schema_and_fixture_tests.rs`.
  - `schemas/{machine_manifest,benchmark_manifest,fixture_manifest}.schema.json`.
  - `tests/fixtures/{manifest,vector_add_small,softmax_small,rmsnorm_small,corrupted_bad_digest,corrupted_bad_schema_version,corrupted_malformed}.json`.
  - `benchmarks/manifest.json`, `docs/THREAT_MODEL.md`, `docs/BENCHMARK_PROTOCOL.md`, `docs/STATUS.md`, `docs/learning/INDEX.md`.
- **Acceptance conditions verified:**
  1. All 4 integration tests in `schema_and_fixture_tests.rs` failed before implementation (TDD red phase) and passed afterward.
  2. All 3 valid deterministic fixtures (`vector_add_small`, `softmax_small`, `rmsnorm_small`) pass SHA-256 verification and mathematical sanity checks.
  3. All 3 corruption fixtures fail closed with exact expected error variants (`DigestMismatch`, `SchemaVersionMismatch`, `Json`).
  4. `benchmarks/manifest.json` verifies against the exact SHA-256 of `evidence/p00/machine_manifest.json` and records 0 GPU runs (`BLOCKED` status).

## 6. Code walkthrough (real paths and symbols)

- `crates/kernelx-core/src/schema.rs`:
  - `SCHEMA_VERSION_V1` (`1`) and `verify_schema_version(record, actual)`: rejects any unsupported schema version fail-closed.
  - `FixtureManifest`, `FixtureEntry`, `VectorAddFixture`, `SoftmaxFixture`, `RmsNormFixture`: typed schemas for deterministic test fixtures.
  - `BenchmarkManifest` & `BenchmarkEntry`: links phase, `ExecutionMode`, `machine_manifest_path`, and `machine_manifest_sha256` to recorded benchmark rows.
  - `load_verified_json_with_digest<T>`: parses expected hex digest, reads raw bytes, calls `Sha256Digest::verify_bytes`, and only deserializes `T` after cryptographic integrity passes.
  - `load_and_verify_fixture_manifest`: verifies `tests/fixtures/manifest.json` plus every referenced fixture's SHA-256.
  - `load_and_verify_benchmark_manifest`: verifies `benchmarks/manifest.json` plus the SHA-256 of `evidence/p00/machine_manifest.json`.
- `crates/kernelx-core/tests/schema_and_fixture_tests.rs`:
  - `verifies_schema_version_fail_closed`
  - `verifies_all_deterministic_fixtures_and_reference_values`
  - `rejects_corrupted_digest_bad_schema_version_and_malformed_json_fixtures`
  - `verifies_p00_benchmark_manifest_honesty_and_evidence_digest`

### Concrete input trace (`load_and_verify_benchmark_manifest`)

1. Reads `benchmarks/manifest.json` bytes from disk.
2. Deserializes into `BenchmarkManifest` and checks `verify_schema_version("benchmark_manifest", 1)` -> `Ok(())`.
3. Parses `machine_manifest_sha256` (`3761455c75b7c669...`) with `Sha256Digest::parse_hex`.
4. Reads `evidence/p00/machine_manifest.json` raw bytes and hashes them with SHA-256.
5. Compares expected vs actual digest -> exact match -> returns `Ok(manifest)`.
6. Test then asserts `manifest.execution_mode == ExecutionMode::CpuProbeOnly` and every entry has `status == CheckStatus::Blocked`, `measured_samples == 0`, and `median_device_latency_us.is_none()`.

## 7. Rust/CUDA concepts, complexity and memory costs

- **Generic deserialization with trait bounds (`T: serde::de::DeserializeOwned`):** `load_verified_json_with_digest<T>` enforces SHA-256 verification once in a single audited helper for any fixture or manifest type, preventing callers from forgetting hash checks before `serde_json::from_slice`.
- **Time complexity:** $O(B)$ where $B$ is total byte size of verified manifest and fixture files (a few kilobytes -> < 1 ms).
- **Memory cost:** Only one file buffer (`Vec<u8>`) is held in host RAM at a time; zero GPU VRAM allocated.

## 8. Safety invariants, alternatives and trade-offs

- **Safety invariants:**
  - Verify-then-parse order: `load_verified_json_with_digest` checks the SHA-256 digest **before** invoking `serde_json::from_slice`, avoiding parsing untrusted corrupted bytes.
  - Honest GPU accounting: `verifies_p00_benchmark_manifest_honesty_and_evidence_digest` fails CI if anyone adds fake latency numbers to `benchmarks/manifest.json` during P00.
  - Threat-model clarity: `docs/THREAT_MODEL.md` explicitly states that processes, containers, source checks, and Compute Sanitizer are **not** proven adversarial GPU security boundaries.
- **Alternatives & trade-offs:**
  - *Alternative 1:* Normalize `\r\n` to `\n` in Rust before hashing. *Trade-off:* Checking raw exact bytes while enforcing `eol=lf` in `.gitattributes` is stricter (catches even accidental line-ending corruption) and keeps file hashes identical to standard `sha256sum` / `Get-FileHash -Algorithm SHA256`.
  - *Alternative 2:* Store fixtures as binary `.npy` / `.bin` files in P00. *Deferred* for large tensors in P01+; small JSON fixtures in P00 are human-readable for learning and diff review.

## 9. Commands, actual results and evidence

Executed offline on `2026-12-30` (`rustc 1.101.0`, `cargo 1.101.0`):

| Command | Exit Code | Result Summary |
|---|---|---|
| `cargo test --offline -p kernelx-core --test schema_and_fixture_tests` (before impl) | `1` | TDD red phase: 0 passed, 4 failed |
| `cargo fmt --all -- --check` | `0` | Clean |
| `cargo clippy --offline --workspace --all-targets -- -D warnings` | `0` | Zero warnings |
| `cargo clippy --offline --workspace --all-targets --features "kernelx-cli/cuda kernelx-cli/experimental" -- -D warnings` | `0` | Feature gates clean |
| `cargo test --offline --workspace` | `0` | **19 passed** (2 CLI + 7 core + 4 schema/fixture + 6 hardware), 0 failed |
| `cargo run --offline -q -p kernelx-cli -- doctor` / `--json` | `0` | Verified live Windows 11 + RTX 5070 probe |

## 10. Errors, debugging and fixes

1. **Cross-platform CRLF vs LF line-ending hazard on Windows (`core.autocrlf=true`):**
   - *Symptom:* Git warned `LF will be replaced by CRLF the next time Git touches it` during P00-T02 commit. On Windows, CRLF conversion would change raw file bytes and break SHA-256 fixture checks between Windows and `ubuntu-latest` CI!
   - *Fix:* Added `.gitattributes` enforcing `* text=auto eol=lf` and explicit `eol=lf` for `*.json`, `*.rs`, `*.toml`, `*.yml`, `*.yaml`, and `*.md`, and normalized all fixture/evidence JSON files to UTF-8 LF without BOM before recording SHA-256 hashes.

## 11. Interview questions

1. Why must KERNELX verify a fixture's SHA-256 digest *before* deserializing or passing it to a kernel verifier?
2. Why are local OS processes, Docker containers, static source scanners, and NVIDIA Compute Sanitizer **not** considered a proven security boundary against hostile GPU code?
3. Explain why `benchmarks/manifest.json` stores `machine_manifest_sha256` alongside benchmark entries.
4. Why does KERNELX require both `atol` and `rtol` in $|c - r| \le \text{atol} + \text{rtol} \cdot |r|$ instead of only relative error?
5. How did `.gitattributes` prevent a subtle cross-platform bug between Windows development and Linux CI?

## 12. Answers (read after attempting)

1. Checking SHA-256 first guarantees bit-exact integrity before any parser runs (verify-then-parse) and ensures silent disk corruption or accidental manual edits cannot turn a test suite green on wrong reference values.
2. GPU hardware/drivers share deep kernel-mode driver attack surfaces, DMA/memory-controller paths, and timing/thermal side channels; an infinite loop or fault can hang the GPU (TDR reset on WDDM) despite host timeouts, and Compute Sanitizer only detects specific bug classes on executed paths rather than proving general safety.
3. Binding every benchmark manifest cryptographically to its sanitized `machine_manifest.json` ensures you can always verify *which* exact GPU model, driver version, CUDA toolkit version, OS/driver model, and warnings produced those numbers.
4. When the reference value $r = 0$ (or is very close to zero, such as $1.5 + (-1.5) = 0.0$), pure relative error $|c - r| / |r|$ divides by zero or blows up for tiny floating-point rounding noise; `atol` handles near-zero values while `rtol` scales proportionally for large magnitudes.
5. Windows Git defaults to `core.autocrlf=true`, which replaces `\n` (1 byte) with `\r\n` (2 bytes) on checkout. Because SHA-256 hashes raw bytes, CRLF conversion would cause every JSON fixture digest to mismatch between Windows and `ubuntu-latest` CI unless `.gitattributes` pins `eol=lf`.

## 13. Hands-on exercise and expected behavior

1. Copy `tests/fixtures/softmax_small.json` to a temporary file outside Git (or edit one digit temporarily and revert with `git checkout -- tests/fixtures/softmax_small.json` afterward).
2. Change `0.64391426` to `0.64391427` in `tests/fixtures/softmax_small.json` and run `cargo test -p kernelx-core --test schema_and_fixture_tests`.
3. Observe the exact `KernelxError::DigestMismatch` error showing expected vs actual SHA-256 hashes.
4. Revert with `git checkout -- tests/fixtures/softmax_small.json` and re-run `cargo test --workspace` to confirm all 19 tests pass again.

## 14. References, limitations and next step

- **References:**
  - KernelBench `EVAL.md` (evaluation pitfalls): https://github.com/ScalingIntelligence/KernelBench/blob/main/EVAL.md
  - `docs/THREAT_MODEL.md`, `docs/BENCHMARK_PROTOCOL.md`, `docs/STATUS.md`, `docs/learning/INDEX.md`.
- **Limitations:**
  - JSON Schema files under `schemas/` are currently cross-checked via Rust's strongly typed `serde` structs rather than an external JSON Schema validator crate (keeping P00 dependency footprint minimal and 100% offline).
  - GPU execution, sanitizer runs, and timing benchmarks are all truthfully `BLOCKED` until P02–P05.
- **Next step:** Stop at the **P00 Phase Gate**. Wait for Vishal to explain the architecture/data flow in his own words, decide whether to push P00 to `origin/main`, and explicitly approve Phase **P01 (Workload Contract and Reference Mathematics)**.
