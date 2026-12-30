use std::collections::HashMap;

use kernelx_hardware::{
    check_driver_toolkit_compatibility, collect_doctor_report, format_doctor_report_human,
    parse_nvcc_cuda_version, parse_nvidia_smi_csv, parse_nvidia_smi_driver_cuda_version,
    CheckStatus, CommandOutput, CudaVersion, ExecutionMode, ProbeRunner, DOCTOR_SCHEMA_VERSION,
};

struct FakeProbeRunner {
    commands: HashMap<(String, Vec<String>), CommandOutput>,
    envs: HashMap<String, String>,
    paths: Vec<String>,
    dirs: HashMap<String, Vec<String>>,
}

impl FakeProbeRunner {
    fn empty() -> Self {
        Self {
            commands: HashMap::new(),
            envs: HashMap::new(),
            paths: Vec::new(),
            dirs: HashMap::new(),
        }
    }

    fn with_command(mut self, program: &str, args: &[&str], stdout: &str) -> Self {
        self.commands.insert(
            (
                program.to_string(),
                args.iter().map(|s| (*s).to_string()).collect(),
            ),
            CommandOutput {
                success: true,
                stdout: stdout.to_string(),
                stderr: String::new(),
            },
        );
        self
    }

    fn with_env(mut self, key: &str, val: &str) -> Self {
        self.envs.insert(key.to_string(), val.to_string());
        self
    }

    fn with_path(mut self, path: &str) -> Self {
        self.paths.push(path.to_string());
        self
    }

    fn with_dir(mut self, dir: &str, entries: &[&str]) -> Self {
        self.dirs.insert(
            dir.to_string(),
            entries.iter().map(|s| (*s).to_string()).collect(),
        );
        self
    }
}

impl ProbeRunner for FakeProbeRunner {
    fn run_command(&self, program: &str, args: &[&str]) -> Option<CommandOutput> {
        let key = (
            program.to_string(),
            args.iter().map(|s| (*s).to_string()).collect(),
        );
        self.commands.get(&key).cloned()
    }

    fn env_var(&self, key: &str) -> Option<String> {
        self.envs.get(key).cloned()
    }

    fn path_exists(&self, path: &str) -> bool {
        self.paths.iter().any(|p| p == path)
    }

    fn list_dir(&self, path: &str) -> Vec<String> {
        self.dirs.get(path).cloned().unwrap_or_default()
    }
}

#[test]
fn parses_nvidia_smi_driver_cuda_umd_and_standard_header() {
    let sample_umd = "| NVIDIA-SMI 616.56                 KMD Version: 616.56        CUDA UMD Version: 13.4     |";
    assert_eq!(
        parse_nvidia_smi_driver_cuda_version(sample_umd),
        Some(CudaVersion {
            major: 13,
            minor: 4
        })
    );

    let sample_std =
        "| NVIDIA-SMI 570.124                Driver Version: 570.124    CUDA Version: 12.8     |";
    assert_eq!(
        parse_nvidia_smi_driver_cuda_version(sample_std),
        Some(CudaVersion {
            major: 12,
            minor: 8
        })
    );
}

#[test]
fn parses_nvidia_smi_csv_without_hardcoding_architecture() {
    let csv = "NVIDIA GeForce RTX 5070 Laptop GPU, 616.56, 12.0, 8151, 7335, 557, WDDM, 51, 5.38, 3090, 12001\n";
    let gpus = parse_nvidia_smi_csv(
        csv,
        Some(CudaVersion {
            major: 13,
            minor: 4,
        }),
    );
    assert_eq!(gpus.len(), 1);
    let gpu = &gpus[0];
    assert_eq!(gpu.name, "NVIDIA GeForce RTX 5070 Laptop GPU");
    assert_eq!(gpu.driver_version, "616.56");
    assert_eq!(gpu.compute_capability.as_deref(), Some("12.0"));
    assert_eq!(gpu.memory_total_mib, Some(8151));
    assert_eq!(gpu.memory_free_mib, Some(7335));
    assert_eq!(gpu.memory_used_mib, Some(557));
    assert_eq!(gpu.driver_model.as_deref(), Some("WDDM"));
    assert_eq!(gpu.temperature_c, Some(51));
    assert_eq!(gpu.max_graphics_clock_mhz, Some(3090));
    assert_eq!(gpu.max_memory_clock_mhz, Some(12001));
}

#[test]
fn parses_nvcc_release_version() {
    let sample = "nvcc: NVIDIA (R) Cuda compiler driver\n\
                  Cuda compilation tools, release 13.5, V13.5.79\n";
    assert_eq!(
        parse_nvcc_cuda_version(sample),
        Some(CudaVersion {
            major: 13,
            minor: 5
        })
    );
}

#[test]
fn warns_when_toolkit_exceeds_driver_cuda_version() {
    let item = check_driver_toolkit_compatibility(
        Some(CudaVersion {
            major: 13,
            minor: 4,
        }),
        Some(CudaVersion {
            major: 13,
            minor: 5,
        }),
    );
    assert_eq!(item.status, CheckStatus::Warn);
    assert!(item.detail.contains("13.5"));
    assert!(item.detail.contains("13.4"));

    let ok_item = check_driver_toolkit_compatibility(
        Some(CudaVersion {
            major: 13,
            minor: 5,
        }),
        Some(CudaVersion {
            major: 13,
            minor: 4,
        }),
    );
    assert_eq!(ok_item.status, CheckStatus::Available);
}

#[test]
fn cpu_only_runner_reports_unavailable_gpu_and_blocked_execution() {
    let runner = FakeProbeRunner::empty()
        .with_command("rustc", &["--version"], "rustc 1.101.0 (test)")
        .with_command("cargo", &["--version"], "cargo 1.101.0 (test)");

    let report = collect_doctor_report(&runner);
    assert_eq!(report.schema_version, DOCTOR_SCHEMA_VERSION);
    assert_eq!(report.execution_mode, ExecutionMode::CpuProbeOnly);
    assert!(report.gpus.is_empty());
    assert!(report
        .checks
        .iter()
        .any(|c| c.id == "nvidia_gpu" && c.status == CheckStatus::Unavailable));
    assert!(report
        .checks
        .iter()
        .any(|c| c.id == "gpu_kernel_execution" && c.status == CheckStatus::Blocked));
    assert!(report
        .blocked_capabilities
        .iter()
        .any(|b| b == "gpu_kernel_execution"));

    let json = serde_json::to_string(&report).expect("doctor report must serialize");
    assert!(!json.contains("GPU-"));
    assert!(report.privacy_redactions.iter().any(|r| r == "gpu_uuid"));

    let human = format_doctor_report_human(&report);
    assert!(human.contains("KERNELX Doctor"));
    assert!(human.contains("BLOCKED"));
}

#[test]
fn detects_nvrtc_and_cublas_under_cuda_path() {
    let runner = FakeProbeRunner::empty()
        .with_env("CUDA_PATH", "/fake/cuda")
        .with_path("/fake/cuda/include/nvrtc.h")
        .with_dir("/fake/cuda/bin", &["nvrtc64_130_0.dll", "cublas64_13.dll"])
        .with_command(
            "nvcc",
            &["--version"],
            "Cuda compilation tools, release 13.5, V13.5.79\n",
        );

    let report = collect_doctor_report(&runner);
    assert!(report.toolchain.nvrtc_available);
    assert!(report.toolchain.cublas_available);
    assert_eq!(
        report.toolchain.nvcc_cuda_version,
        Some(CudaVersion {
            major: 13,
            minor: 5
        })
    );
}
