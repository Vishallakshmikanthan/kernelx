//! KERNELX command-line interface.

use clap::{Parser, Subcommand};
use kernelx_core::ResourceLimits;
use kernelx_hardware::{collect_doctor_report, format_doctor_report_human, SystemProbeRunner};
use kernelx_workload::registry::WorkloadRegistry;
use kernelx_workload::{parse_workload_json, parse_workload_yaml};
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
    match cli.command {
        Commands::Doctor { json } => {
            let runner = SystemProbeRunner;
            let report = collect_doctor_report(&runner);
            if json {
                let output = serde_json::to_string_pretty(&report)
                    .expect("DoctorReport serialization should never fail");
                println!("{output}");
            } else {
                print!("{}", format_doctor_report_human(&report));
            }
            ExitCode::SUCCESS
        }
        Commands::Workloads {
            action: WorkloadsAction::List { json },
        } => {
            let reg = WorkloadRegistry::standard();
            if json {
                let out = serde_json::to_string_pretty(reg.list())
                    .expect("WorkloadRegistry serialization should never fail");
                println!("{out}");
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
            ExitCode::SUCCESS
        }
        Commands::Validate { path } => match validate_spec_file(&path) {
            Ok(msg) => {
                println!("{msg}");
                ExitCode::SUCCESS
            }
            Err(err) => {
                eprintln!("ERROR: {err}");
                ExitCode::FAILURE
            }
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kernelx_hardware::{CommandOutput, ProbeRunner};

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
    fn cli_parses_doctor_workloads_and_validate() {
        let parsed = Cli::try_parse_from(["kernelx", "doctor", "--json"])
            .expect("should parse doctor --json");
        assert!(matches!(parsed.command, Commands::Doctor { json: true }));

        let wl = Cli::try_parse_from(["kernelx", "workloads", "list"])
            .expect("should parse workloads list");
        assert!(matches!(
            wl.command,
            Commands::Workloads {
                action: WorkloadsAction::List { json: false }
            }
        ));

        let val = Cli::try_parse_from(["kernelx", "validate", "workloads/rmsnorm_small.yaml"])
            .expect("should parse validate");
        assert!(matches!(val.command, Commands::Validate { .. }));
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
}
