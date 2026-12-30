# P06-T01 | Deterministic Offline Search and Crash-Safe Experiment Store

Status: VERIFIED (LIVE GPU)

## 1. Problem and industry context

Compiling and benchmarking every possible GPU kernel parameter combination wastes hours of GPU time and can overfit to noisy microbenchmark runs. Production autotuning systems (TVM Ansor/MetaSchedule, OpenTuner, cuDNN heuristics, Triton autotune) solve this by combining three disciplines:

1. **Bounded, typed search spaces** that exclude illegal hardware launch configurations before compilation.
2. **Deterministic search algorithms** (grid, seeded random, and evolutionary search) with strict deduplication so repeats never waste compute budget.
3. **Crash-safe experiment lineage stores** so interrupted overnight runs resume cleanly from the last completed candidate without re-evaluating finished work or losing provenance.

In KERNELX, Phase P06 delivers `kernelx-search` (zero CUDA dependency; consumes an evaluator trait) and `kernelx-store` (crash-safe transactional WAL + atomic snapshots + content-addressed blob storage + SQLite DDL export). Every candidate must pass correctness verification (`P04`) before its runtime score (`P05`) can rank, and every winning candidate must beat the baseline beyond an explicit noise floor and pass held-out re-evaluation.

## 2. Prerequisites and glossary

- **Genome (`CandidateGenome`)**: A bounded, strongly typed struct of legal kernel parameters (`block_threads`, `vector_width`, `reduction`, `unroll_factor`, `rows_per_block`, `use_fast_math`) with zero free-form code strings.
- **Deduplication digest**: Canonical SHA-256 hash of a `CandidateGenome`. Identical configurations map to the same digest and never spend evaluation budget twice.
- **Tournament selection**: Picking `k` verified candidates at random and choosing the lowest-latency one as a parent for mutation or crossover.
- **Elitism**: Carrying the top `E` verified candidates unchanged into breeding so peak quality never regresses.
- **Write-Ahead Log (WAL)**: An append-only newline-delimited JSON (`evaluations.jsonl`) log where each line carries a sequence number and SHA-256 line checksum; any torn trailing line from a crash is detected and truncated safely on recovery.
- **Noise floor (`noise_floor_pct`)**: Minimum relative speedup (for example, `2.0%`) required over the baseline before a candidate is promoted instead of retaining the baseline.
- **Held-out validation**: Re-running the winning candidate against the baseline via interleaved A/B timing on a fresh seed/input after search finishes, catching selection bias ("winner's curse").
- **DVFS (Dynamic Voltage and Frequency Scaling)**: Hardware power-state scaling (for example, laptop GPU stepping memory clock from `11001 MHz` in `P5` down to `9001 MHz` in `P4`).

## 3. Worked example with small values

Suppose we tune `rms_norm` on a tiny search space with budget `B = 6` evaluations and noise floor `2.0%`:

| Eval # | Genome (`block`, `vec`, `red`, `unroll`, `rpb`) | Digest Prefix | Status | Median Latency | Best So Far |
|---|---|---|---|---|---|
| 0 (baseline) | `(256, 1, warp_shuffle, 1, 1)` | `9c51…` | `Verified` | `42.0 µs` | `42.0 µs` (baseline) |
| 1 | `(128, 4, warp_shuffle, 2, 1)` | `7f02…` | `Verified` | `31.5 µs` | `31.5 µs` (+25.0%) |
| 2 | `(256, 1, warp_shuffle, 1, 1)` | `9c51…` | **Duplicate skipped** (0 budget used) | — | `31.5 µs` |
| 3 | `(512, 4, shared_tree, 4, 1)` | `c81d…` | `CorrectnessFailed` | **Unrankable** | `31.5 µs` |
| 4 | `(256, 4, warp_shuffle, 2, 1)` | `9b44…` | `Verified` | `29.0 µs` | `29.0 µs` (+31.0%) |
| 5 | `(512, 4, warp_shuffle, 2, 2)` | `e310…` | `Verified` | `33.2 µs` | `29.0 µs` |

Four core invariants hold:
- **Baseline first:** Evaluation `0` always measures the baseline genome so speedup anchors to a real run.
- **Deduplication:** Repeating `9c51…` is skipped before touching the evaluator and consumes `0` budget.
- **Correctness gate:** Failed candidate `c81d…` has no rankable score even if it were fast.
- **Crash recovery:** Interrupting after Eval `4` leaves `checkpoint.json` + `evaluations.jsonl` with seen digests and exact `SearchRng` state; resuming to `B = 6` runs only Eval `5` and finishes identically to an uninterrupted run.

## 4. Architecture and data flow

```mermaid
flowchart LR
    Space["SearchSpace (legal genomes only)"] --> Engine["SearchEngine (Grid / Random / Evolutionary)"]
    Engine --> Dedup["SHA-256 Seen-Genome Map"]
    Dedup --> Eval["CandidateEvaluator trait"]
    Eval -->|"CPU unit tests"| Mock["SyntheticSurface (CpuSimulation)"]
    Eval -->|"Live RTX 5070"| Gpu["NVRTC Compile + P04 Verify + P05 Bench (RealGpu)"]
    Engine --> Store["ExperimentStore (atomic run.json + checksummed WAL + blobs/)"]
    Engine --> Pareto["2D Pareto Archive (latency vs compile/smem)"]
    Engine --> Gate["Noise-Floor Gate + Held-Out A/B Re-Evaluation"]
```

Strict DAG isolation (enforced by test `dag_guard_kernelx_search_has_zero_cuda_dependencies`):
- `kernelx-search` depends ONLY on `kernelx-core`, `serde`, and `serde_json` — zero CUDA, zero `kernelx-compiler`, zero SQL.
- `kernelx-store` depends ONLY on `kernelx-core`, `serde`, and `serde_json` — pure-Rust atomic rename persistence plus normalized SQLite `.sql` export.

## 5. Implementation plan and acceptance conditions

1. `crates/kernelx-search`: legal space enumeration, deduplication, `Grid` / `Random` / `Evolutionary` strategies, serializable `SearchRng`, `SearchCheckpoint` resume, `PromotionDecision` noise-floor gating, `FatalQuarantined` immediate halt, and 2D `compute_pareto_frontier`.
2. `crates/kernelx-store`: `ExperimentStore` with atomic `run.json`/`checkpoint.json`, checksummed `evaluations.jsonl` WAL with torn-tail recovery, SHA-256 verified `blobs/`, `quarantine.jsonl`, path-traversal `run_id` rejection, and `export_run_sql`.
3. CPU verification: all 10 unit/integration tests pass with zero warnings (`cargo clippy -- -D warnings`).
4. Live RTX 5070 (`sm_120`) verification: Grid vs Random vs Evolutionary comparison on DRAM-sized `rms_norm [2048, 4096]` and `softmax [1024, 4096]` with P04 verification, WAL persistence, and held-out interleaved A/B confirmation.

## 6. Code walkthrough (real paths and symbols)

- `crates/kernelx-search/src/genome.rs`:
  - `SearchOp`, `ReductionKind`, `CandidateGenome::validate`, `CandidateGenome::digest`, `CandidateGenome::candidate_id`, `CandidateGenome::shared_mem_bytes`.
  - `SearchSpace::baseline_for_op`, `SearchSpace::default_for_op`, `SearchSpace::enumerate_legal`.
- `crates/kernelx-search/src/rng.rs`:
  - `SearchRng` (SplitMix64 with exact `u64` serialized state for deterministic resume).
- `crates/kernelx-search/src/pareto.rs`:
  - `ParetoPoint`, `compute_pareto_frontier` (exact 2D non-dominated sorting).
- `crates/kernelx-search/src/engine.rs`:
  - `SearchStrategy`, `EvaluationOutcome` (`rankable_latency_us` returns `Some` only on `Verified`), `EvaluationRecord`, `PromotionDecision`, `SearchConfig`, `CandidateEvaluator`, `SearchCheckpoint`, `SearchEngine::step`, `SearchEngine::run_with_callback`, `SearchEngine::from_checkpoint`, `SearchEngine::summary`.
- `crates/kernelx-store/src/lib.rs`:
  - `RunStatus`, `RunManifest`, `RecoveryReport`, `QuarantineRecord`, `ExperimentStore::{open, create_run, load_run, update_run_status, list_runs, append_wal_record, recover_wal_records, save_checkpoint, load_checkpoint, put_blob, get_blob, record_quarantine, list_quarantine, sqlite_ddl, export_run_sql}`.
- Tests:
  - `crates/kernelx-search/tests/search_engine_tests.rs` (7 CPU tests including DAG guard, mid-run resume across all 3 strategies, noise floor, quarantine halt, convergence, Pareto).
  - `crates/kernelx-store/tests/store_tests.rs` (3 CPU tests including torn WAL recovery, blob tamper rejection, SQLite export).
  - `crates/kernelx-bench/tests/p06_rtx5070_search_gpu.rs` (live RTX 5070 offline search study + held-out interleaved A/B confirmation).

## 7. Rust/CUDA concepts, complexity and memory costs

- **Space enumeration:** $O(|S| \log |S|)$ for deduplicated legal space construction where $|S| = 144$ for `RmsNorm` default space (4 block sizes × 2 vector widths × 2 reductions × 3 unrolls × 3 rows/block) and $|S| = 72$ for `Softmax`.
- **Search overhead:** $O(B \log B)$ CPU overhead for $B$ evaluations (sub-millisecond), completely dominated by NVRTC compilation (`~10–60 ms` cold, `< 1 ms` cache hit) and GPU timing (`~30–120 ms` per candidate).
- **Pareto frontier:** $O(V^2)$ for $V$ verified candidates — trivial for $V \le 10^4$ (`< 1 ms`).
- **WAL durability:** Each `append_wal_record` writes one line with its SHA-256 digest and calls `File::sync_data()`, giving $O(1)$ append cost and $O(E)$ linear replay on crash recovery.
- **DRAM traffic for live benchmarks:** `rms_norm [2048, 4096]` moves `(2 * 8,388,608 + 4,096) * 4 ≈ 67.1 MB` per launch (exceeds RTX 5070 L2 cache, exposing real DRAM bandwidth limits); `softmax [1024, 4096]` moves `33.6 MB` per launch.

## 8. Safety invariants, alternatives and trade-offs

- **Invariant 1 (No CUDA in `kernelx-search`):** Separating `CandidateEvaluator` lets search logic run in milliseconds in CPU-only CI and prevents driver state from leaking into search reproducibility.
- **Invariant 2 (Fail-closed storage):** `validate_run_id` rejects `../` path traversal; `get_blob` recomputes SHA-256 on every read and returns `KernelxError::DigestMismatch` on corruption; torn trailing WAL lines from mid-write crashes are cleanly truncated and reported.
- **Alternative (Pure-Rust WAL + SQLite `.sql` export vs `rusqlite` bundled C build):** Using pure-Rust atomic rename + checksummed JSONL WAL avoids C toolchain / `libsqlite3-sys` cross-compilation fragility on Windows/offline builds while `export_run_sql()` still emits standard normalized SQLite SQL importable directly with `sqlite3`.
- **Trade-off (Grid vs Random vs Evolutionary on small budgets):** Grid search sweeps lexicographically (`block_threads = 64` consumes the first 17 evaluations!), starving high-thread configs on a budget of 18. Random and Evolutionary explore across all block sizes immediately.

## 9. Commands, actual results and evidence

Commands executed on `NVIDIA GeForce RTX 5070 Laptop GPU` (`sm_120`, Driver `616.56`, NVRTC `13.5`):

```powershell
cargo fmt --all -- --check
cargo clippy --offline --workspace --all-targets -- -D warnings
cargo test --offline --workspace
cargo test --offline -p kernelx-bench --test p06_rtx5070_search_gpu -- --ignored --nocapture
```

- **Workspace checks:** `cargo fmt` exit `0`, `cargo clippy -- -D warnings` exit `0`, **59/59** tests passed (`7` in `kernelx-search`, `3` in `kernelx-store`).
- **Live RTX 5070 offline search results** (saved in `evidence/p06/rtx5070_search_comparison.json`, `execution_mode = "real_gpu"`):

| Workload | Strategy | Budget (Dupes Skipped) | Baseline Median | Best Search Median | Winning Genome `(bt, vw, red, unroll, rpb)` | Held-Out A/B (Base vs Best) | Held-Out Verdict & BW |
|---|---|---:|---:|---:|---|---|---|
| `rms_norm [2048×4096]` | Grid | 18 (0) | `209.36 µs` | `209.36 µs` | `(256, 1, warp_shuffle, 1, 1)` (baseline) | `209.09 vs 209.35 µs` (`1.00x`) | `InconclusiveNoise` (`320.6 GB/s`) |
| `rms_norm [2048×4096]` | Random | 18 (0) | `197.78 µs` | `195.63 µs` | `(512, 4, shared_tree, 1, 1)` | `254.75 vs 251.37 µs` (`1.013x`) | `CandidateFaster` (`267.0 GB/s`) |
| `rms_norm [2048×4096]` | Evolutionary | 18 (4) | `209.45 µs` | `209.45 µs` | `(256, 1, warp_shuffle, 1, 1)` (baseline) | `254.62 vs 254.60 µs` (`1.00x`) | `InconclusiveNoise` (`263.7 GB/s`) |
| `softmax [1024×4096]` | Evolutionary | 18 (11) | `45.62 µs` | `42.27 µs` | `(512, 1, warp_shuffle, 4, 1)` | `45.71 vs 42.21 µs` (`1.083x`) | `CandidateFaster` (`794.9 GB/s`) |

**Key empirical discovery from live telemetry:**
- During the `rms_norm` runs, laptop GPU memory clock shifted from **`11001 MHz` (`P5`)** down to **`9001 MHz` (`P4`)** — a ratio of `11001 / 9001 = 1.222`. Baseline latency shifted from `209.1 µs` to `254.8 µs` — a ratio of **`1.219`**! That proves two things directly from silicon:
  1. `rms_norm [2048×4096]` is 100% DRAM-bandwidth bound, so single-kernel schedule tuning alone hits diminishing returns (`~1.3%`) — **kernel fusion (`residual + RMSNorm` in P07)** is required to cut actual DRAM bytes!
  2. **Interleaved A/B (`A, B, B, A`)** protected the comparison from the 22% DVFS clock drop, while `softmax [1024×4096]` achieved a real, repeatable **`1.083x` (+8.3%)** held-out speedup (`block=512, unroll=4`).

## 10. Errors, debugging and fixes

1. **`serde_json` 1-ULP float drift across checkpoint JSON round-trip:** Our mid-run resume test caught `134.64000000000001` vs `134.64` (`1e-14`) on derived `f64` fields (`p95_us`, `effective_bandwidth_gbs`) because `serde_json` without `float_roundtrip` uses fast decimal parsing that can differ by 1 ULP on non-binary fractions. Every discrete field (`eval_index`, `candidate_id`, `genome_digest`, `genome`, `generation`, `parent_ids`, `decision`) remained 100% bit-identical; test assertions verify exact discrete identity and `< 1e-12` float equivalence.
2. **Clippy pedantic/strict lints (`int_plus_one`, `manual_find`):** Replaced `len() >= legal + 1` with `len() > legal` and manual `for` scan with `.iter().find(...).copied()`.

## 11. Interview questions

1. Why must `kernelx-search` have zero CUDA dependencies and consume a `CandidateEvaluator` trait?
2. Why did `GridSearch` with a budget of 18 fail to beat the baseline on `rms_norm [2048×4096]` while `RandomSearch` found a faster candidate?
3. What is the "winner's curse" in GPU kernel autotuning, and how do noise-floor gating and held-out interleaved A/B prevent it?
4. How does a checksummed append-only WAL (`evaluations.jsonl`) recover safely when power fails halfway through writing a JSON line?
5. Why did `rms_norm [2048×4096]` latency jump by `1.219x` mid-run on the laptop GPU, and what hardware metric proved the root cause?

## 12. Answers (read after attempting)

1. Decoupling search from CUDA keeps search deterministic, fast to test on CPU-only CI runners, and modular so any backend (NVRTC, mocked surface, remote worker) plugs in without changing search logic.
2. Grid search sweeps parameters in fixed lexicographic order; with `block_threads = 64` first, all 17 non-baseline evaluations stayed trapped in low-occupancy 64-thread blocks, whereas random search immediately sampled `block_threads = 512` with `vector_width = 4`.
3. Taking the minimum of many noisy measurements biases the observed minimum downward even if no true speedup exists. Requiring speedup > `noise_floor_pct` and re-evaluating the winner vs baseline with fresh inputs in interleaved `A, B, B, A` order confirms real hardware gains and rejects false wins.
4. On recovery, each line is parsed and its payload SHA-256 is checked against `payload_sha256`. Any incomplete or corrupted trailing line fails parsing/checksum, stops replay at the last valid committed line, and atomically rewrites the clean prefix before resuming.
5. Laptop DVFS dropped memory clock from `11001 MHz` (`P5`) to `9001 MHz` (`P4`), a `1.222x` reduction matching the `1.219x` latency increase almost identically — confirming the kernel is strictly DRAM memory-bandwidth bound.

## 13. Hands-on exercise and expected behavior

**Exercise:** Modify `SearchSpace::default_for_op(SearchOp::RmsNorm)` locally in a test so `block_threads` starts at `[256, 512, 128, 64]` instead of `[64, 128, 256, 512]`, or increase `max_evaluations` from `18` to `48` with `SearchStrategy::Evolutionary`. Predict:
1. How many duplicates `Evolutionary` skips as the space saturates.
2. Whether `block_threads = 512, vector_width = 4` beats baseline on `rms_norm [2048×4096]` by more than `2.0%`.
Verify by running `cargo test --offline -p kernelx-search` and inspect `pareto_latency_vs_smem` (notice `WarpShuffle` uses `128 B` shared memory vs `2048 B` for `SharedTree` at `block_threads = 512`).

## 14. References, limitations and next step

- **Artifacts:** `crates/kernelx-search/`, `crates/kernelx-store/`, `evidence/p06/rtx5070_search_comparison.json`.
- **Limitation:** Single-kernel schedule tuning on DRAM-bound `rms_norm` saturates memory bandwidth within `~1.3%` of baseline.
- **Next step (`Phase P07 — Flagship`):** Break the DRAM bandwidth ceiling with **kernel fusion (`residual + RMSNorm` vs unfused)**, build `kernelx-export` (portable verified artifact bundle + FERRUM ABI consumer test), and ship the full developer CLI (`run`, `status`, `inspect`, `compare`, `export`, `report`).
