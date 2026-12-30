//! KERNELX developer command-line interface (Phases P00–P07).

mod report;
mod runner;

use clap::{Parser, Subcommand};
use kernelx_core::ResourceLimits;
use kernelx_hardware::{collect_doctor_report, format_doctor_report_human, SystemProbeRunner};
use kernelx_store::ExperimentStore;
use kernelx_workload::registry::WorkloadRegistry;
use kernelx_workload::{parse_workload_json, parse_workload_yaml};
use report::write_static_html_report;
use runner::{compare_runs, execute_run, export_run_winner, inspect_run, parse_op, parse_strategy};
use std::path::PathBuf;
use std::process::ExitCode;

#[derive(Debug, Parser)]
#[command(
    name = "kernelx",
    version,
    about = "KERNELX: Rust-native GPU kernel optimization laboratory"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Inspect host hardware, GPU, CUDA toolkit, and tool availability (read-only).
    Doctor {
        /// Output machine-readable JSON manifest instead of human-readable report.
        #[arg(long)]
        json: bool,
    },
    /// Inspect built-in workload contracts.
    Workloads {
        #[command(subcommand)]
        action: WorkloadsAction,
    },
    /// Validate a workload YAML or JSON specification file against schema and resource limits.
    Validate {
        /// Path to a `.yaml`, `.yml`, or `.json` workload specification.
        path: PathBuf,
    },
    /// Run a deterministic offline kernel search on live GPU (or explicit `--simulate` CPU mode).
    Run {
        #[arg(long, default_value = "fused_residual_rmsnorm")]
        op: String,
        #[arg(long, default_value_t = 2048)]
        rows: u32,
        #[arg(long, default_value_t = 4096)]
        cols: u32,
        #[arg(long, default_value = "evolutionary")]
        strategy: String,
        #[arg(long, default_value_t = 12)]
        budget: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value = ".kernelx_store")]
        store: PathBuf,
        #[arg(long)]
        run_id: Option<String>,
        /// Run deterministic CPU simulation (explicitly tagged `cpu_simulation`, never `real_gpu`).
        #[arg(long)]
        simulate: bool,
        #[arg(long)]
        json: bool,
    },
    /// List persisted experiment runs in a KERNELX store directory.
    Status {
        #[arg(long, default_value = ".kernelx_store")]
        store: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Inspect a single persisted run (WAL lineage, best candidate, Pareto frontier).
    Inspect {
        #[arg(long, default_value = ".kernelx_store")]
        store: PathBuf,
        #[arg(long)]
        run_id: String,
        #[arg(long)]
        json: bool,
    },
    /// Compare two persisted runs side-by-side.
    Compare {
        #[arg(long, default_value = ".kernelx_store")]
        store: PathBuf,
        #[arg(long)]
        run_a: String,
        #[arg(long)]
        run_b: String,
        #[arg(long)]
        json: bool,
    },
    /// Export the verified winning kernel from a real-GPU run into a portable FERRUM ABI bundle.
    Export {
        #[arg(long, default_value = ".kernelx_store")]
        store: PathBuf,
        #[arg(long)]
        run_id: String,
        #[arg(long)]
        out: PathBuf,
    },
    /// Generate a static HTML engineering report from real persisted run data.
    Report {
        #[arg(long, default_value = ".kernelx_store")]
        store: PathBuf,
        #[arg(long)]
        run_id: String,
        #[arg(long)]
        out: PathBuf,
    },
}

#[derive(Debug, Subcommand)]
enum WorkloadsAction {
    /// List all standard built-in workloads.
    List {
        /// Output JSON array instead of formatted table.
        #[arg(long)]
        json: bool,
    },
}

fn validate_spec_file(path: &PathBuf) -> Result<String, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read '{}': {e}", path.display()))?;
    let is_json = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("json"));
    let spec = if is_json {
        parse_workload_json(&text)
    } else {
        parse_workload_yaml(&text)
    }
    .map_err(|e| format!("validation parse failed: {e}"))?;

    let validated = spec
        .validate(&ResourceLimits::default())
        .map_err(|e| format!("workload contract rejected: {e}"))?;

    Ok(format!(
        "VALID: id={} op={} shape={:?} dtype={} accum={} span_bytes={}",
        validated.spec.id,
        validated.spec.op.as_str(),
        validated.primary_tensor.shape().dims(),
        validated.primary_tensor.dtype(),
        validated.spec.accumulation,
        validated.required_allocation_bytes
    ))
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match dispatch(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("ERROR: {err}");
            ExitCode::FAILURE
        }
    }
}

fn dispatch(cli: Cli) -> Result<(), String> {
    match cli.command {
        Commands::Doctor { json } => {
            let runner = SystemProbeRunner;
            let report = collect_doctor_report(&runner);
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
                );
            } else {
                print!("{}", format_doctor_report_human(&report));
            }
            Ok(())
        }
        Commands::Workloads {
            action: WorkloadsAction::List { json },
        } => {
            let reg = WorkloadRegistry::standard();
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(reg.list()).map_err(|e| e.to_string())?
                );
            } else {
                println!(
                    "{:<32} {:<18} {:<16} {:<6} {:<6}",
                    "ID", "OP", "SHAPE", "DTYPE", "ACCUM"
                );
                for w in reg.list() {
                    println!(
                        "{:<32} {:<18} {:<16} {:<6} {:<6}",
                        w.id,
                        w.op.as_str(),
                        format!("{:?}", w.shape),
                        w.dtype,
                        w.accumulation
                    );
                }
            }
            Ok(())
        }
        Commands::Validate { path } => {
            let msg = validate_spec_file(&path)?;
            println!("{msg}");
            Ok(())
        }
        Commands::Run {
            op,
            rows,
            cols,
            strategy,
            budget,
            seed,
            store,
            run_id,
            simulate,
            json,
        } => {
            let op_enum = parse_op(&op).map_err(|e| e.to_string())?;
            let strat_enum = parse_strategy(&strategy).map_err(|e| e.to_string())?;
            let rid = run_id.unwrap_or_else(|| {
                format!(
                    "{}_{}x{}_{}_s{}",
                    op_enum.as_str(),
                    rows,
                    cols,
                    strategy,
                    seed
                )
            });
            let insp = execute_run(
                &store, &rid, op_enum, rows, cols, strat_enum, budget, seed, simulate,
            )
            .map_err(|e| e.to_string())?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&insp).map_err(|e| e.to_string())?
                );
            } else {
                print_inspection_human(&insp);
            }
            Ok(())
        }
        Commands::Status { store, json } => {
            let st = ExperimentStore::open(&store).map_err(|e| e.to_string())?;
            let runs = st.list_runs().map_err(|e| e.to_string())?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&runs).map_err(|e| e.to_string())?
                );
            } else {
                println!(
                    "{:<36} {:<24} {:<14} {:<12} {:<6}",
                    "RUN_ID", "OP", "MODE", "STATUS", "EVALS"
                );
                for r in runs {
                    println!(
                        "{:<36} {:<24} {:<14} {:<12} {:<6}",
                        r.run_id.0,
                        r.op_name,
                        r.execution_mode.to_string(),
                        format!("{:?}", r.status),
                        r.evaluations_completed
                    );
                }
            }
            Ok(())
        }
        Commands::Inspect {
            store,
            run_id,
            json,
        } => {
            let insp = inspect_run(&store, &run_id).map_err(|e| e.to_string())?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&insp).map_err(|e| e.to_string())?
                );
            } else {
                print_inspection_human(&insp);
            }
            Ok(())
        }
        Commands::Compare {
            store,
            run_a,
            run_b,
            json,
        } => {
            let cmp = compare_runs(&store, &run_a, &run_b).map_err(|e| e.to_string())?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&cmp).map_err(|e| e.to_string())?
                );
            } else {
                println!(
                    "COMPARE: {} ({}) vs {} ({}) | best_a={:?} us, best_b={:?} us, speedup_b_over_a={:?}",
                    cmp.run_a_id,
                    cmp.run_a_mode,
                    cmp.run_b_id,
                    cmp.run_b_mode,
                    cmp.run_a_best_us,
                    cmp.run_b_best_us,
                    cmp.speedup_b_over_a
                );
            }
            Ok(())
        }
        Commands::Export { store, run_id, out } => {
            let manifest = export_run_winner(&store, &run_id, &out).map_err(|e| e.to_string())?;
            println!(
                "EXPORTED: dir={} abi={} op={} arch={} binary_sha256={}",
                out.display(),
                manifest.abi_version,
                manifest.operator,
                manifest.target_arch,
                manifest.binary_sha256.as_str()
            );
            Ok(())
        }
        Commands::Report { store, run_id, out } => {
            let insp = inspect_run(&store, &run_id).map_err(|e| e.to_string())?;
            write_static_html_report(&insp, &out).map_err(|e| e.to_string())?;
            println!(
                "REPORT WRITTEN: {} (mode={}, evals={})",
                out.display(),
                insp.manifest.execution_mode,
                insp.summary.total_evaluations
            );
            Ok(())
        }
    }
}

fn print_inspection_human(insp: &runner::RunInspection) {
    let m = &insp.manifest;
    let s = &insp.summary;
    println!(
        "RUN {} | op={} {:?} | mode={} | status={:?} | evals={}/{} (verified={}, dupes_skipped={})",
        m.run_id.0,
        m.op_name,
        m.workload_shape,
        m.execution_mode,
        m.status,
        s.total_evaluations,
        m.max_evaluations,
        s.verified_count,
        s.duplicates_skipped
    );
    if let Some(base) = &s.baseline_record {
        println!(
            "  Baseline: {} -> {:?} us",
            base.candidate_id.0,
            base.outcome.rankable_latency_us()
        );
    }
    if let Some(best) = &s.best_record {
        println!(
            "  Best:     {} (bt={}, vw={}, red={:?}, unroll={}, rpb={}) -> {:?} us",
            best.candidate_id.0,
            best.genome.block_threads,
            best.genome.vector_width,
            best.genome.reduction,
            best.genome.unroll_factor,
            best.genome.rows_per_block,
            best.outcome.rankable_latency_us()
        );
    }
    println!("  Decision: {:?}", s.decision);
}

#[cfg(test)]
mod tests {
    use super::*;
    use kernelx_hardware::{CommandOutput, ProbeRunner};
    use tempfile::TempDir;

    struct EmptyRunner;

    impl ProbeRunner for EmptyRunner {
        fn run_command(&self, _program: &str, _args: &[&str]) -> Option<CommandOutput> {
            None
        }
        fn env_var(&self, _key: &str) -> Option<String> {
            None
        }
        fn path_exists(&self, _path: &str) -> bool {
            false
        }
        fn list_dir(&self, _path: &str) -> Vec<String> {
            Vec::new()
        }
    }

    #[test]
    fn cli_parses_all_developer_subcommands() {
        assert!(Cli::try_parse_from(["kernelx", "doctor", "--json"]).is_ok());
        assert!(Cli::try_parse_from(["kernelx", "workloads", "list"]).is_ok());
        assert!(
            Cli::try_parse_from(["kernelx", "validate", "workloads/rmsnorm_small.yaml"]).is_ok()
        );
        assert!(Cli::try_parse_from([
            "kernelx",
            "run",
            "--op",
            "fused_residual_rmsnorm",
            "--budget",
            "6",
            "--simulate"
        ])
        .is_ok());
        assert!(Cli::try_parse_from(["kernelx", "status"]).is_ok());
        assert!(Cli::try_parse_from(["kernelx", "inspect", "--run-id", "r1"]).is_ok());
        assert!(
            Cli::try_parse_from(["kernelx", "compare", "--run-a", "r1", "--run-b", "r2"]).is_ok()
        );
        assert!(
            Cli::try_parse_from(["kernelx", "export", "--run-id", "r1", "--out", "out"]).is_ok()
        );
        assert!(
            Cli::try_parse_from(["kernelx", "report", "--run-id", "r1", "--out", "r.html"]).is_ok()
        );
    }

    #[test]
    fn human_report_contains_blocked_gpu_gate() {
        let report = collect_doctor_report(&EmptyRunner);
        let text = format_doctor_report_human(&report);
        assert!(text.contains("KERNELX Doctor"));
        assert!(text.contains("BLOCKED"));
        assert!(text.contains("gpu_kernel_execution"));
    }

    #[test]
    fn validate_accepts_repo_rmsnorm_yaml() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("crates")
            .parent()
            .expect("repo root")
            .join("workloads")
            .join("rmsnorm_small.yaml");
        let summary = validate_spec_file(&path).expect("repo rmsnorm_small.yaml must validate");
        assert!(summary.contains("VALID: id=rmsnorm_128x4096_fp16"));
    }

    #[test]
    fn simulated_end_to_end_run_inspect_compare_report_and_refuse_sim_export() {
        let dir = TempDir::new().expect("tempdir");
        let r1 = execute_run(
            dir.path(),
            "sim_grid",
            kernelx_search::SearchOp::FusedResidualRmsNorm,
            128,
            4096,
            kernelx_search::SearchStrategy::Grid,
            6,
            1,
            true,
        )
        .expect("run 1");
        assert_eq!(
            r1.manifest.execution_mode,
            kernelx_core::ExecutionMode::CpuSimulation
        );

        let r2 = execute_run(
            dir.path(),
            "sim_evo",
            kernelx_search::SearchOp::FusedResidualRmsNorm,
            128,
            4096,
            kernelx_search::SearchStrategy::Evolutionary,
            10,
            2,
            true,
        )
        .expect("run 2");
        assert_eq!(r2.summary.total_evaluations, 10);

        let cmp = compare_runs(dir.path(), "sim_grid", "sim_evo").expect("compare");
        assert!(cmp.speedup_b_over_a.is_some());

        let html_path = dir.path().join("report.html");
        write_static_html_report(&r2, &html_path).expect("html");
        let html = std::fs::read_to_string(&html_path).expect("read html");
        assert!(html.contains("CPU_SIMULATION"));
        assert!(html.contains("sim_evo"));

        // Exporting a simulated run must be blocked fail-closed (never export fake GPU bundle!).
        let export_err = export_run_winner(dir.path(), "sim_evo", &dir.path().join("bundle"));
        assert!(export_err.is_err());
    }
}
