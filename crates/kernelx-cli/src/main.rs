//! KERNELX command-line interface.

use clap::{Parser, Subcommand};
use kernelx_core::ExecutionMode;
use kernelx_hardware::{collect_doctor_report, format_doctor_report_human, SystemProbeRunner};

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
}

fn main() {
    let cli = Cli::parse();
    match cli.command {
        Commands::Doctor { json } => {
            let runner = SystemProbeRunner;
            let report = collect_doctor_report(&runner);
            debug_assert_eq!(report.execution_mode, ExecutionMode::CpuProbeOnly);
            if json {
                let output = serde_json::to_string_pretty(&report)
                    .expect("DoctorReport serialization should never fail");
                println!("{output}");
            } else {
                print!("{}", format_doctor_report_human(&report));
            }
        }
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
    fn cli_parses_doctor_and_json_flag() {
        let parsed = Cli::try_parse_from(["kernelx", "doctor", "--json"])
            .expect("should parse doctor --json");
        assert!(matches!(parsed.command, Commands::Doctor { json: true }));
    }

    #[test]
    fn human_report_contains_blocked_gpu_gate() {
        let report = collect_doctor_report(&EmptyRunner);
        let text = format_doctor_report_human(&report);
        assert!(text.contains("KERNELX Doctor"));
        assert!(text.contains("BLOCKED"));
        assert!(text.contains("gpu_kernel_execution"));
    }
}
