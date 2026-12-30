# P00-T03 | Benchmark Schemas, Evidence Tracking, Threat Model, and Deterministic Fixtures

Status: PLANNED

## 1. Problem and industry context

Optimization labs fail scientifically when results cannot be reproduced or audited. Common failure modes in GPU benchmarking include silently comparing mismatched shapes, mutating reference inputs, accepting corrupted artifacts, mixing profiler overhead into latency numbers, or executing untrusted generated code with access to host credentials and hidden evaluation tests.

P00-T03 builds the scientific and security bedrock before any kernel is compiled or timed:
1. **Versioned schemas** (in Rust and JSON Schema) for `MachineManifest`, `BenchmarkManifest`, `EvaluationRecord`, and `FixtureManifest`.
2. **Content-addressed integrity** using SHA-256 digests so any silent corruption of a fixture or evidence artifact is detected immediately.
3. **Explicit Threat Model (`docs/THREAT_MODEL.md`)** and **Benchmark Protocol (`docs/BENCHMARK_PROTOCOL.md`)** defining trust boundaries, untrusted candidate risks, and mandatory fail-closed quarantine rules.
4. **Deterministic test fixtures** (valid small tensors plus explicit corruption cases) verified by automated tests.

## 2. Prerequisites and glossary

- **Schema Version (`schema_version`):** An explicit integer tag embedded in every persisted JSON/YAML record so incompatible structural changes fail loudly instead of silently misparsing fields.
- **Content-Addressed Storage (CAS):** Naming or verifying artifacts by the cryptographic hash (SHA-256) of their exact byte contents. Any 1-bit modification changes the digest completely.
- **Trust Boundary:** A boundary separating components with different privilege or trust levels (for example, the trusted Rust controller vs a disposable compiler/GPU worker running candidate code).
- **Fail-Closed:** A security design rule where any validation error, unknown field, corrupted hash, or unexpected device fault halts execution and rejects the candidate instead of falling back to an unchecked path.
- **Quarantine:** Moving failed or fault-inducing candidate artifacts into an isolated record/directory and pausing the GPU queue until manual inspection.
- **Deterministic Fixture:** A small, bit-exact input/output test vector committed to the repository with a known SHA-256 digest so every developer and CI runner tests identical bytes.

## 3. Worked example with small values

### Detecting fixture tampering with SHA-256

Consider a tiny deterministic `vector_add` fixture with 4 `fp32` elements:
- `a = [1.0, -2.0, 3.5, 0.0]`
- `b = [0.5,  2.0, -1.5, 4.25]`
- Expected `c = [1.5, 0.0, 2.0, 4.25]`

1. We serialize the canonical fixture JSON and compute its SHA-256 digest, recording that digest in `tests/fixtures/manifest.json`.
2. During verification, the loader reads the fixture bytes, recomputes SHA-256, and compares against the manifest digest.
3. Now take a corruption test case (`tests/fixtures/corrupted_vector_add_4.json`) where `4.25` is altered to `4.26` (a tiny 1-character change in the file).
4. Recomputing SHA-256 produces a completely different 64-character hex string. The validator returns `KernelxError::DigestMismatch` and refuses to use the fixture.
5. Similarly, a fixture with `"schema_version": 999` is rejected with `KernelxError::SchemaVersionMismatch`.

## 4. Architecture and data flow

```mermaid
flowchart TD
  subgraph Untrusted["Untrusted / Candidate Zone (Future P03+)"]
    CAND["Candidate Parameters / Reviewed Template Output"]
    COMP["Restricted Compiler Worker\n(no net, no secrets, bounded dir)"]
    GPU["Dedicated GPU Worker\n(no hidden seeds, no timer control)"]
  end

  subgraph Trusted["Trusted Control Plane"]
    SCH["Schema & Digest Validator\n(kernelx-core::schema)"]
    FIX["Deterministic Fixtures\n(tests/fixtures/ + SHA-256 manifest)"]
    EVID["Evidence & Benchmark Manifest\n(evidence/ + benchmarks/manifest.json)"]
    QUAR["Quarantine & Status Tracker\n(docs/STATUS.md)"]
  end

  CAND -->|"Typed allowlisted spec"| SCH
  SCH -->|"Validated build request"| COMP
  COMP -->|"Hashed artifact"| GPU
  FIX -->|"SHA-256 verified inputs"| SCH
  GPU -->|"Fail / fatal error"| QUAR
  GPU -->|"Verified outputs + raw samples"| EVID
```

## 5. Implementation plan and acceptance conditions

### Proposed changes
1. Add `kernelx-core::schema` module with versioned structs (`SCHEMA_VERSION = 1`), `BenchmarkManifest`, `EvidenceEntry`, `FixtureManifest`, `FixtureEntry`, `VectorAddFixture`, and strict verification helpers (`verify_fixture_manifest`, `verify_schema_version`).
2. Add formal JSON Schema files under `schemas/` (`machine_manifest.schema.json`, `benchmark_manifest.schema.json`, `fixture_manifest.schema.json`).
3. Create `docs/THREAT_MODEL.md`, `docs/BENCHMARK_PROTOCOL.md`, `docs/STATUS.md`, `docs/learning/INDEX.md`, and `benchmarks/manifest.json` (honestly recording zero GPU measurements in P00 and explicit `BLOCKED` entries).
4. Create deterministic fixtures under `tests/fixtures/` (`vector_add_small.json`, `softmax_small.json`, `rmsnorm_small.json`, `manifest.json`) plus explicit negative/corruption fixtures (`corrupted_bad_digest.json`, `corrupted_bad_schema_version.json`, `corrupted_malformed.json`).
5. Write integration tests verifying all valid fixtures pass SHA-256 and mathematical sanity checks, and all corruption fixtures fail closed with the exact expected `KernelxError` variant.

### Acceptance conditions
- Integration tests fail before implementation and pass after implementation.
- Every valid fixture matches its SHA-256 digest in `tests/fixtures/manifest.json`.
- Corrupted digest, unsupported schema version, and malformed JSON fixtures are all rejected fail-closed.
- `evidence/p00/` stores real command outputs and `machine_manifest.json`; `docs/STATUS.md` and `docs/learning/INDEX.md` reflect real verified and blocked states.

### Expected commands
```powershell
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo run -p kernelx-cli -- doctor --json
```

## 6. Code walkthrough (real paths and symbols)

*(To be completed after implementation and verification.)*

## 7. Rust/CUDA concepts, complexity and memory costs

*(To be completed after implementation and verification.)*

## 8. Safety invariants, alternatives and trade-offs

*(To be completed after implementation and verification.)*

## 9. Commands, actual results and evidence

*(To be completed after running real checks.)*

## 10. Errors, debugging and fixes

*(To be completed after testing.)*

## 11. Interview questions

*(To be completed after testing.)*

## 12. Answers (read after attempting)

*(To be completed after testing.)*

## 13. Hands-on exercise and expected behavior

*(To be completed after testing.)*

## 14. References, limitations and next step

*(To be completed after testing.)*
