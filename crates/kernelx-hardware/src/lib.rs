//! Read-only environment, GPU, CUDA, and toolchain probe for KERNELX.
//!
//! This crate never modifies system configuration, never installs drivers or packages,
//! and never executes GPU kernels. Private machine identifiers (such as GPU UUIDs,
//! OS usernames, and machine hostnames) are omitted from reports by construction.

use serde::{Deserialize, Serialize};
use std::fmt;
use std::fmt::Write as _;
use std::path::Path;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

/// Current JSON schema version for [`DoctorReport`].
pub const DOCTOR_SCHEMA_VERSION: u32 = 1;

/// CSV fields queried from `nvidia-smi`. GPU UUID is intentionally excluded.
const NVIDIA_SMI_QUERY_FIELDS: &str =
    "name,driver_version,compute_cap,memory.total,memory.free,memory.used,driver_model.current,temperature.gpu,power.draw,clocks.max.graphics,clocks.max.mem";

/// Status of an individual capability or environment check.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum CheckStatus {
    Available,
    Warn,
    Unavailable,
    Blocked,
}

impl fmt::Display for CheckStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Available => f.write_str("AVAILABLE"),
            Self::Warn => f.write_str("WARN"),
            Self::Unavailable => f.write_str("UNAVAILABLE"),
            Self::Blocked => f.write_str("BLOCKED"),
        }
    }
}

/// Major/minor CUDA version number (for example, `13.4` or `13.5`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct CudaVersion {
    pub major: u32,
    pub minor: u32,
}

impl fmt::Display for CudaVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}", self.major, self.minor)
    }
}

/// Captured stdout/stderr and exit status from a read-only probe command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommandOutput {
    pub success: bool,
    pub stdout: String,
    pub stderr: String,
}

/// Abstraction over read-only OS/process/filesystem inspection for deterministic tests.
pub trait ProbeRunner {
    fn run_command(&self, program: &str, args: &[&str]) -> Option<CommandOutput>;
    fn env_var(&self, key: &str) -> Option<String>;
    fn path_exists(&self, path: &str) -> bool;
    fn list_dir(&self, path: &str) -> Vec<String>;
}

/// Real OS-backed probe runner (strictly read-only).
#[derive(Debug, Default, Clone, Copy)]
pub struct SystemProbeRunner;

impl ProbeRunner for SystemProbeRunner {
    fn run_command(&self, program: &str, args: &[&str]) -> Option<CommandOutput> {
        let output = Command::new(program).args(args).output().ok()?;
        let stdout = decode_probe_bytes(&output.stdout);
        let stderr = decode_probe_bytes(&output.stderr);
        Some(CommandOutput {
            success: output.status.success(),
            stdout,
            stderr,
        })
    }

    fn env_var(&self, key: &str) -> Option<String> {
        std::env::var(key).ok()
    }

    fn path_exists(&self, path: &str) -> bool {
        Path::new(path).exists()
    }

    fn list_dir(&self, path: &str) -> Vec<String> {
        let Ok(entries) = std::fs::read_dir(path) else {
            return Vec::new();
        };
        let mut names: Vec<String> = entries
            .filter_map(|e| e.ok())
            .filter_map(|e| e.file_name().into_string().ok())
            .collect();
        names.sort();
        names
    }
}

/// Decodes probe output, handling UTF-8 as well as UTF-16LE (used by Windows `wsl.exe`).
fn decode_probe_bytes(bytes: &[u8]) -> String {
    if bytes.len() >= 2 && bytes.len() % 2 == 0 {
        let zero_count = bytes.iter().skip(1).step_by(2).filter(|&&b| b == 0).count();
        if zero_count > bytes.len() / 4 {
            let units: Vec<u16> = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&pair| u16::from_le_bytes(pair))
                .collect();
            return String::from_utf16_lossy(&units)
                .trim_start_matches('\u{feff}')
                .to_string();
        }
    }
    String::from_utf8_lossy(bytes).into_owned()
}

/// Structured host CPU, OS, and RAM summary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostInfo {
    pub os: String,
    pub arch: String,
    pub os_detail: Option<String>,
    pub cpu_model: Option<String>,
    pub logical_cpus: Option<usize>,
    pub total_memory_mib: Option<u64>,
    pub free_memory_mib: Option<u64>,
}

/// Structured GPU metadata with private identifiers (such as GPU UUID) omitted by design.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpuInfo {
    pub name: String,
    pub driver_version: String,
    pub driver_cuda_version: Option<CudaVersion>,
    pub compute_capability: Option<String>,
    pub memory_total_mib: Option<u64>,
    pub memory_free_mib: Option<u64>,
    pub memory_used_mib: Option<u64>,
    pub driver_model: Option<String>,
    pub temperature_c: Option<u32>,
    pub power_draw_w: Option<f32>,
    pub max_graphics_clock_mhz: Option<u32>,
    pub max_memory_clock_mhz: Option<u32>,
}

/// Discovered developer toolchain versions and availability flags.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolchainInfo {
    pub rustc_version: Option<String>,
    pub cargo_version: Option<String>,
    pub rustfmt_version: Option<String>,
    pub clippy_version: Option<String>,
    pub nvcc_version: Option<String>,
    pub nvcc_cuda_version: Option<CudaVersion>,
    pub nvrtc_available: bool,
    pub cublas_available: bool,
    pub ncu_version: Option<String>,
    pub nsys_version: Option<String>,
    pub nsys_on_path: bool,
    pub compute_sanitizer_version: Option<String>,
    pub host_cpp_compiler: Option<String>,
    pub host_cpp_on_path: bool,
    pub wsl_linux_distro_available: Option<bool>,
    pub python_version: Option<String>,
    pub pytorch_oracle: Option<String>,
}

/// Single diagnostic check item emitted by `kernelx doctor`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckItem {
    pub id: String,
    pub category: String,
    pub status: CheckStatus,
    pub summary: String,
    pub detail: String,
}

/// Complete read-only machine capability report emitted by `kernelx doctor`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DoctorReport {
    pub schema_version: u32,
    pub generated_utc_epoch_s: u64,
    pub execution_mode: String,
    pub privacy_redactions: Vec<String>,
    pub host: HostInfo,
    pub gpus: Vec<GpuInfo>,
    pub toolchain: ToolchainInfo,
    pub checks: Vec<CheckItem>,
    pub blocked_capabilities: Vec<String>,
    pub warnings: Vec<String>,
}

/// Parses a `major.minor` version token from the start of a string slice.
fn parse_major_minor_prefix(text: &str) -> Option<CudaVersion> {
    let trimmed = text.trim_start();
    let token: String = trimmed
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '.')
        .collect();
    let mut parts = token.split('.');
    let major = parts.next()?.parse::<u32>().ok()?;
    let minor = parts.next()?.parse::<u32>().ok()?;
    Some(CudaVersion { major, minor })
}

/// Extracts the driver-supported CUDA version from default `nvidia-smi` table output.
///
/// Supports both `CUDA UMD Version: X.Y` (Windows WDDM 616+ drivers) and
/// `CUDA Version: X.Y` (standard Linux and Windows drivers).
pub fn parse_nvidia_smi_driver_cuda_version(stdout: &str) -> Option<CudaVersion> {
    for marker in ["CUDA UMD Version:", "CUDA Version:"] {
        if let Some(idx) = stdout.find(marker) {
            let after = &stdout[idx + marker.len()..];
            if let Some(ver) = parse_major_minor_prefix(after) {
                return Some(ver);
            }
        }
    }
    None
}

/// Extracts the CUDA release version from `nvcc --version` output.
pub fn parse_nvcc_cuda_version(stdout: &str) -> Option<CudaVersion> {
    if let Some(idx) = stdout.find("release ") {
        let after = &stdout[idx + "release ".len()..];
        if let Some(ver) = parse_major_minor_prefix(after) {
            return Some(ver);
        }
    }
    None
}

fn parse_optional_string(field: Option<&str>) -> Option<String> {
    let val = field?.trim();
    if val.is_empty()
        || val.eq_ignore_ascii_case("N/A")
        || val.eq_ignore_ascii_case("[N/A]")
        || val.eq_ignore_ascii_case("[Not Supported]")
    {
        None
    } else {
        Some(val.to_string())
    }
}

fn parse_optional_u64(field: Option<&str>) -> Option<u64> {
    let s = parse_optional_string(field)?;
    let num = s.split_whitespace().next()?;
    num.parse::<u64>().ok()
}

fn parse_optional_u32(field: Option<&str>) -> Option<u32> {
    let s = parse_optional_string(field)?;
    let num = s.split_whitespace().next()?;
    num.parse::<u32>().ok()
}

fn parse_optional_f32(field: Option<&str>) -> Option<f32> {
    let s = parse_optional_string(field)?;
    let num = s.split_whitespace().next()?;
    num.parse::<f32>().ok()
}

/// Parses `nvidia-smi --query-gpu=... --format=csv,noheader,nounits` output.
pub fn parse_nvidia_smi_csv(stdout: &str, driver_cuda: Option<CudaVersion>) -> Vec<GpuInfo> {
    let mut gpus = Vec::new();
    for line in stdout.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let cols: Vec<&str> = trimmed.split(',').collect();
        if cols.len() < 6 {
            continue;
        }
        let Some(name) = parse_optional_string(cols.first().copied()) else {
            continue;
        };
        let driver_version =
            parse_optional_string(cols.get(1).copied()).unwrap_or_else(|| "unknown".to_string());
        gpus.push(GpuInfo {
            name,
            driver_version,
            driver_cuda_version: driver_cuda,
            compute_capability: parse_optional_string(cols.get(2).copied()),
            memory_total_mib: parse_optional_u64(cols.get(3).copied()),
            memory_free_mib: parse_optional_u64(cols.get(4).copied()),
            memory_used_mib: parse_optional_u64(cols.get(5).copied()),
            driver_model: parse_optional_string(cols.get(6).copied()),
            temperature_c: parse_optional_u32(cols.get(7).copied()),
            power_draw_w: parse_optional_f32(cols.get(8).copied()),
            max_graphics_clock_mhz: parse_optional_u32(cols.get(9).copied()),
            max_memory_clock_mhz: parse_optional_u32(cols.get(10).copied()),
        });
    }
    gpus
}

/// Compares driver-supported CUDA version against installed CUDA toolkit version.
pub fn check_driver_toolkit_compatibility(
    driver: Option<CudaVersion>,
    toolkit: Option<CudaVersion>,
) -> CheckItem {
    match (driver, toolkit) {
        (Some(drv), Some(tk)) if tk > drv => CheckItem {
            id: "cuda_driver_toolkit_compat".to_string(),
            category: "cuda".to_string(),
            status: CheckStatus::Warn,
            summary: format!("CUDA toolkit {tk} is newer than driver CUDA UMD {drv}"),
            detail: format!(
                "Installed nvcc/CUDA toolkit ({tk}) exceeds driver-supported CUDA ({drv}). \
                 PTX or cubins compiled with {tk} defaults may fail to load on driver {drv}. \
                 Verify PTX/NVRTC target compatibility in P02/P03 before assuming execution works; \
                 do not upgrade drivers without owner approval."
            ),
        },
        (Some(drv), Some(tk)) => CheckItem {
            id: "cuda_driver_toolkit_compat".to_string(),
            category: "cuda".to_string(),
            status: CheckStatus::Available,
            summary: format!("Driver CUDA {drv} supports installed toolkit {tk}"),
            detail: format!("Driver CUDA version ({drv}) >= CUDA toolkit version ({tk})."),
        },
        (Some(drv), None) => CheckItem {
            id: "cuda_driver_toolkit_compat".to_string(),
            category: "cuda".to_string(),
            status: CheckStatus::Unavailable,
            summary: format!("Driver CUDA {drv} detected, but CUDA toolkit (nvcc) is missing"),
            detail: "Install or expose a compatible CUDA toolkit before P02/P03 compilation."
                .to_string(),
        },
        (None, Some(tk)) => CheckItem {
            id: "cuda_driver_toolkit_compat".to_string(),
            category: "cuda".to_string(),
            status: CheckStatus::Unavailable,
            summary: format!("CUDA toolkit {tk} detected, but no NVIDIA GPU driver reported"),
            detail: "CPU-only or driverless environment; GPU execution remains blocked."
                .to_string(),
        },
        (None, None) => CheckItem {
            id: "cuda_driver_toolkit_compat".to_string(),
            category: "cuda".to_string(),
            status: CheckStatus::Unavailable,
            summary: "Neither NVIDIA driver nor CUDA toolkit detected".to_string(),
            detail: "CPU-only environment; control-plane checks can run, GPU phases are blocked."
                .to_string(),
        },
    }
}

fn first_non_empty_line(text: &str) -> Option<String> {
    text.lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .map(ToOwned::to_owned)
}

fn run_first_line(runner: &dyn ProbeRunner, program: &str, args: &[&str]) -> Option<String> {
    let out = runner.run_command(program, args)?;
    if !out.success {
        return None;
    }
    first_non_empty_line(&out.stdout).or_else(|| first_non_empty_line(&out.stderr))
}

fn probe_host_info(runner: &dyn ProbeRunner) -> HostInfo {
    let os = std::env::consts::OS.to_string();
    let arch = std::env::consts::ARCH.to_string();
    let logical_cpus = std::thread::available_parallelism().ok().map(|n| n.get());

    let mut os_detail = None;
    let mut cpu_model = None;
    let mut total_memory_mib = None;
    let mut free_memory_mib = None;

    if os == "windows" {
        let ps_script = "$o=Get-CimInstance Win32_OperatingSystem;\
                         $p=Get-CimInstance Win32_Processor | Select-Object -First 1;\
                         Write-Output (\"OS=\"+$o.Caption+\" \"+$o.Version);\
                         Write-Output (\"CPU=\"+$p.Name);\
                         Write-Output (\"TOTAL_KB=\"+$o.TotalVisibleMemorySize);\
                         Write-Output (\"FREE_KB=\"+$o.FreePhysicalMemory)";
        if let Some(out) = runner.run_command("powershell", &["-NoProfile", "-Command", ps_script])
        {
            if out.success {
                for line in out.stdout.lines() {
                    let trimmed = line.trim();
                    if let Some(v) = trimmed.strip_prefix("OS=") {
                        os_detail = parse_optional_string(Some(v));
                    } else if let Some(v) = trimmed.strip_prefix("CPU=") {
                        cpu_model = parse_optional_string(Some(v));
                    } else if let Some(v) = trimmed.strip_prefix("TOTAL_KB=") {
                        total_memory_mib = v.trim().parse::<u64>().ok().map(|kb| kb / 1024);
                    } else if let Some(v) = trimmed.strip_prefix("FREE_KB=") {
                        free_memory_mib = v.trim().parse::<u64>().ok().map(|kb| kb / 1024);
                    }
                }
            }
        }
    } else if os == "linux" {
        os_detail = run_first_line(runner, "uname", &["-sr"]);
        if let Some(out) = runner.run_command(
            "sh",
            &[
                "-c",
                "grep -m1 'model name' /proc/cpuinfo | cut -d: -f2; \
                 awk '/MemTotal|MemAvailable/ {print $1, $2}' /proc/meminfo",
            ],
        ) {
            if out.success {
                for line in out.stdout.lines() {
                    let trimmed = line.trim();
                    if let Some(rest) = trimmed.strip_prefix("MemTotal:") {
                        total_memory_mib = rest.trim().parse::<u64>().ok().map(|kb| kb / 1024);
                    } else if let Some(rest) = trimmed.strip_prefix("MemAvailable:") {
                        free_memory_mib = rest.trim().parse::<u64>().ok().map(|kb| kb / 1024);
                    } else if cpu_model.is_none() && !trimmed.is_empty() {
                        cpu_model = Some(trimmed.to_string());
                    }
                }
            }
        }
    }

    HostInfo {
        os,
        arch,
        os_detail,
        cpu_model,
        logical_cpus,
        total_memory_mib,
        free_memory_mib,
    }
}

fn probe_cuda_libraries(runner: &dyn ProbeRunner) -> (bool, bool) {
    let mut candidate_roots = Vec::new();
    if let Some(path) = runner.env_var("CUDA_PATH") {
        candidate_roots.push(path);
    }
    if std::env::consts::OS == "linux" {
        candidate_roots.push("/usr/local/cuda".to_string());
    }

    let mut nvrtc_found = false;
    let mut cublas_found = false;

    for root in candidate_roots {
        let root_trim = root.trim_end_matches(['/', '\\']);
        let header_unix = format!("{root_trim}/include/nvrtc.h");
        let header_win = format!("{root_trim}\\include\\nvrtc.h");
        let has_nvrtc_header = runner.path_exists(&header_unix) || runner.path_exists(&header_win);

        let subdirs = [
            format!("{root_trim}/bin"),
            format!("{root_trim}/bin/x64"),
            format!("{root_trim}/lib64"),
            format!("{root_trim}\\bin"),
            format!("{root_trim}\\bin\\x64"),
        ];

        let mut has_nvrtc_lib = false;
        for dir in &subdirs {
            for entry in runner.list_dir(dir) {
                let lower = entry.to_ascii_lowercase();
                if lower.starts_with("nvrtc64_") || lower.starts_with("libnvrtc.so") {
                    has_nvrtc_lib = true;
                }
                if lower.starts_with("cublas64_") || lower.starts_with("libcublas.so") {
                    cublas_found = true;
                }
            }
        }

        if has_nvrtc_header && has_nvrtc_lib {
            nvrtc_found = true;
        }
    }

    (nvrtc_found, cublas_found)
}

fn probe_ncu(runner: &dyn ProbeRunner) -> Option<String> {
    for bin in ["ncu", "ncu.bat"] {
        if let Some(out) = runner.run_command(bin, &["--version"]) {
            if out.success {
                if let Some(ver_line) = out
                    .stdout
                    .lines()
                    .find(|l| l.trim_start().starts_with("Version "))
                {
                    return Some(ver_line.trim().to_string());
                }
                return first_non_empty_line(&out.stdout);
            }
        }
    }
    None
}

fn probe_compute_sanitizer(runner: &dyn ProbeRunner) -> Option<String> {
    for bin in ["compute-sanitizer", "compute-sanitizer.bat"] {
        if let Some(out) = runner.run_command(bin, &["--version"]) {
            if out.success {
                if let Some(ver_line) = out
                    .stdout
                    .lines()
                    .find(|l| l.trim_start().starts_with("Version "))
                {
                    return Some(ver_line.trim().to_string());
                }
                return first_non_empty_line(&out.stdout);
            }
        }
    }
    None
}

fn probe_nsys(runner: &dyn ProbeRunner) -> (Option<String>, bool) {
    if let Some(ver) = run_first_line(runner, "nsys", &["--version"]) {
        return (Some(ver), true);
    }

    if std::env::consts::OS == "windows" {
        let base = r"C:\Program Files\NVIDIA Corporation";
        for entry in runner.list_dir(base) {
            if entry.starts_with("Nsight Systems") {
                let candidate = format!(r"{base}\{entry}\target-windows-x64\nsys.exe");
                if runner.path_exists(&candidate) {
                    if let Some(ver) = run_first_line(runner, &candidate, &["--version"]) {
                        return (Some(ver), false);
                    }
                }
            }
        }
    }

    (None, false)
}

fn probe_host_cpp_compiler(runner: &dyn ProbeRunner) -> (Option<String>, bool) {
    for (bin, args) in [
        ("cl", &[][..]),
        ("g++", &["--version"][..]),
        ("clang++", &["--version"][..]),
    ] {
        if let Some(out) = runner.run_command(bin, args) {
            if out.success {
                let summary = first_non_empty_line(&out.stdout)
                    .or_else(|| first_non_empty_line(&out.stderr))
                    .unwrap_or_else(|| bin.to_string());
                return (Some(summary), true);
            }
        }
    }

    if std::env::consts::OS == "windows" {
        let vswhere = r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe";
        if runner.path_exists(vswhere) {
            if let Some(out) = runner.run_command(
                vswhere,
                &["-latest", "-products", "*", "-property", "installationPath"],
            ) {
                if out.success {
                    if let Some(install_root) = first_non_empty_line(&out.stdout) {
                        let msvc_dir = format!(r"{install_root}\VC\Tools\MSVC");
                        let versions = runner.list_dir(&msvc_dir);
                        if let Some(latest) = versions.last() {
                            return (Some(format!("MSVC {latest} (VS BuildTools)")), false);
                        }
                    }
                }
            }
        }
    }

    (None, false)
}

fn probe_wsl_linux_distro(runner: &dyn ProbeRunner) -> Option<bool> {
    if std::env::consts::OS != "windows" {
        return None;
    }
    let out = runner.run_command("wsl", &["--list", "--quiet"])?;
    if !out.success {
        return Some(false);
    }
    let has_user_linux = out.stdout.lines().map(str::trim).any(|name| {
        !name.is_empty()
            && !name.eq_ignore_ascii_case("docker-desktop")
            && !name.eq_ignore_ascii_case("docker-desktop-data")
    });
    Some(has_user_linux)
}

fn probe_python_and_pytorch(runner: &dyn ProbeRunner) -> (Option<String>, Option<String>) {
    let mut py_ver = None;
    let mut torch_info = None;

    for py in ["python", "python3"] {
        if let Some(v) = run_first_line(runner, py, &["--version"]) {
            py_ver = Some(v);
            let script =
                "import torch; print(f'torch {torch.__version__} (cuda_available={torch.cuda.is_available()}, cuda={torch.version.cuda})')";
            if let Some(out) = runner.run_command(py, &["-c", script]) {
                if out.success {
                    torch_info = first_non_empty_line(&out.stdout);
                }
            }
            break;
        }
    }

    (py_ver, torch_info)
}

/// Runs the full read-only probe using the supplied [`ProbeRunner`].
pub fn collect_doctor_report(runner: &dyn ProbeRunner) -> DoctorReport {
    let generated_utc_epoch_s = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let host = probe_host_info(runner);

    let rustc_version = run_first_line(runner, "rustc", &["--version"]);
    let cargo_version = run_first_line(runner, "cargo", &["--version"]);
    let rustfmt_version = run_first_line(runner, "rustfmt", &["--version"]);
    let clippy_version = run_first_line(runner, "cargo", &["clippy", "--version"]);

    let driver_cuda = runner
        .run_command("nvidia-smi", &[])
        .filter(|o| o.success)
        .and_then(|o| parse_nvidia_smi_driver_cuda_version(&o.stdout));

    let gpus = runner
        .run_command(
            "nvidia-smi",
            &[
                &format!("--query-gpu={NVIDIA_SMI_QUERY_FIELDS}"),
                "--format=csv,noheader,nounits",
            ],
        )
        .filter(|o| o.success)
        .map(|o| parse_nvidia_smi_csv(&o.stdout, driver_cuda))
        .unwrap_or_default();

    let nvcc_output = runner
        .run_command("nvcc", &["--version"])
        .filter(|o| o.success);
    let nvcc_cuda_version = nvcc_output
        .as_ref()
        .and_then(|o| parse_nvcc_cuda_version(&o.stdout));
    let nvcc_version = nvcc_output.as_ref().and_then(|o| {
        o.stdout
            .lines()
            .find(|l| l.contains("release "))
            .map(|l| l.trim().to_string())
            .or_else(|| first_non_empty_line(&o.stdout))
    });

    let (nvrtc_available, cublas_available) = probe_cuda_libraries(runner);
    let ncu_version = probe_ncu(runner);
    let (nsys_version, nsys_on_path) = probe_nsys(runner);
    let compute_sanitizer_version = probe_compute_sanitizer(runner);
    let (host_cpp_compiler, host_cpp_on_path) = probe_host_cpp_compiler(runner);
    let wsl_linux_distro_available = probe_wsl_linux_distro(runner);
    let (python_version, pytorch_oracle) = probe_python_and_pytorch(runner);

    let mut checks = Vec::new();
    let mut warnings = Vec::new();

    // 1. Rust toolchain check
    if let (Some(rc), Some(cg)) = (&rustc_version, &cargo_version) {
        checks.push(CheckItem {
            id: "rust_toolchain".to_string(),
            category: "toolchain".to_string(),
            status: CheckStatus::Available,
            summary: format!("{rc}; {cg}"),
            detail: format!(
                "rustfmt={}, clippy={}",
                rustfmt_version.as_deref().unwrap_or("missing"),
                clippy_version.as_deref().unwrap_or("missing")
            ),
        });
    } else {
        checks.push(CheckItem {
            id: "rust_toolchain".to_string(),
            category: "toolchain".to_string(),
            status: CheckStatus::Unavailable,
            summary: "rustc or cargo not found on PATH".to_string(),
            detail: "Rust toolchain is required for the KERNELX control plane.".to_string(),
        });
    }

    // 2. Host OS note (spec stable target is Linux; Windows native / WSL2 needs feature checks)
    if host.os == "windows" {
        let wsl_note = match wsl_linux_distro_available {
            Some(true) => "Interactive WSL2 Linux distro detected.".to_string(),
            Some(false) => {
                "No interactive WSL2 Linux distro detected (only Docker Desktop or none)."
                    .to_string()
            }
            None => "WSL status unavailable.".to_string(),
        };
        let msg = format!(
            "Running on Windows native host (WDDM). Primary spec target is Linux; {wsl_note}"
        );
        warnings.push(msg.clone());
        checks.push(CheckItem {
            id: "host_os_target".to_string(),
            category: "host".to_string(),
            status: CheckStatus::Warn,
            summary: host
                .os_detail
                .clone()
                .unwrap_or_else(|| format!("{} {}", host.os, host.arch)),
            detail: msg,
        });
    } else {
        checks.push(CheckItem {
            id: "host_os_target".to_string(),
            category: "host".to_string(),
            status: CheckStatus::Available,
            summary: host
                .os_detail
                .clone()
                .unwrap_or_else(|| format!("{} {}", host.os, host.arch)),
            detail: "Host OS matches Linux target platform.".to_string(),
        });
    }

    // 3. NVIDIA GPU check
    if let Some(gpu) = gpus.first() {
        let cc = gpu.compute_capability.as_deref().unwrap_or("unknown");
        let total = gpu
            .memory_total_mib
            .map(|m| format!("{m} MiB"))
            .unwrap_or_else(|| "unknown".to_string());
        let free = gpu
            .memory_free_mib
            .map(|m| format!("{m} MiB"))
            .unwrap_or_else(|| "unknown".to_string());
        checks.push(CheckItem {
            id: "nvidia_gpu".to_string(),
            category: "gpu".to_string(),
            status: CheckStatus::Available,
            summary: format!(
                "{} (cc {}, VRAM {} total / {} free)",
                gpu.name, cc, total, free
            ),
            detail: format!(
                "Driver {}, CUDA UMD {}, model {}. GPU UUID omitted for privacy.",
                gpu.driver_version,
                gpu.driver_cuda_version
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "unknown".to_string()),
                gpu.driver_model.as_deref().unwrap_or("unknown"),
            ),
        });
    } else {
        checks.push(CheckItem {
            id: "nvidia_gpu".to_string(),
            category: "gpu".to_string(),
            status: CheckStatus::Unavailable,
            summary: "No NVIDIA GPU detected via nvidia-smi".to_string(),
            detail:
                "CPU-only mode active. Control-plane tests can run; all GPU tasks remain BLOCKED."
                    .to_string(),
        });
    }

    // 4. CUDA Driver vs Toolkit compatibility
    let compat = check_driver_toolkit_compatibility(driver_cuda, nvcc_cuda_version);
    if compat.status == CheckStatus::Warn {
        warnings.push(compat.summary.clone());
    }
    checks.push(compat);

    // 5. NVRTC and cuBLAS libraries
    checks.push(CheckItem {
        id: "cuda_nvrtc_cublas".to_string(),
        category: "cuda".to_string(),
        status: if nvrtc_available && cublas_available {
            CheckStatus::Available
        } else if nvrtc_available || cublas_available {
            CheckStatus::Warn
        } else {
            CheckStatus::Unavailable
        },
        summary: format!(
            "NVRTC={}, cuBLAS={}",
            if nvrtc_available {
                "present"
            } else {
                "missing"
            },
            if cublas_available {
                "present"
            } else {
                "missing"
            }
        ),
        detail: "Presence check only; runtime compilation and linking are verified in P02/P03."
            .to_string(),
    });

    // 6. Host C++ compiler (for nvcc host code)
    match (&host_cpp_compiler, host_cpp_on_path) {
        (Some(comp), true) => checks.push(CheckItem {
            id: "host_cpp_compiler".to_string(),
            category: "toolchain".to_string(),
            status: CheckStatus::Available,
            summary: comp.clone(),
            detail: "Host C++ compiler is available on PATH.".to_string(),
        }),
        (Some(comp), false) => {
            let msg = format!("{comp} found on disk, but not on default PATH");
            warnings.push(msg.clone());
            checks.push(CheckItem {
                id: "host_cpp_compiler".to_string(),
                category: "toolchain".to_string(),
                status: CheckStatus::Warn,
                summary: msg,
                detail: "Open a Visual Studio Developer shell or run vcvars64.bat before invoking nvcc; NVRTC does not require cl.exe."
                    .to_string(),
            });
        }
        (None, _) => checks.push(CheckItem {
            id: "host_cpp_compiler".to_string(),
            category: "toolchain".to_string(),
            status: CheckStatus::Unavailable,
            summary: "No host C++ compiler (cl/g++/clang++) detected".to_string(),
            detail: "Required for offline nvcc builds; not required for CPU-only Rust crates."
                .to_string(),
        }),
    }

    // 7. Profilers & Compute Sanitizer (CLI presence only)
    checks.push(CheckItem {
        id: "profiler_ncu".to_string(),
        category: "profiler".to_string(),
        status: if ncu_version.is_some() {
            CheckStatus::Available
        } else {
            CheckStatus::Unavailable
        },
        summary: ncu_version
            .clone()
            .unwrap_or_else(|| "ncu not found on PATH".to_string()),
        detail: "CLI presence only; hardware performance counter access is unverified in P00."
            .to_string(),
    });

    checks.push(CheckItem {
        id: "profiler_nsys".to_string(),
        category: "profiler".to_string(),
        status: match (&nsys_version, nsys_on_path) {
            (Some(_), true) => CheckStatus::Available,
            (Some(_), false) => {
                warnings.push("Nsight Systems (nsys) is installed but not on PATH".to_string());
                CheckStatus::Warn
            }
            (None, _) => CheckStatus::Unavailable,
        },
        summary: nsys_version
            .clone()
            .unwrap_or_else(|| "nsys not found".to_string()),
        detail: if nsys_on_path {
            "Nsight Systems CLI is available on PATH.".to_string()
        } else if nsys_version.is_some() {
            "Detected in NVIDIA Program Files directory, but not on PATH.".to_string()
        } else {
            "Install Nsight Systems if trace timelines are needed in P05.".to_string()
        },
    });

    checks.push(CheckItem {
        id: "compute_sanitizer_cli".to_string(),
        category: "sanitizer".to_string(),
        status: if compute_sanitizer_version.is_some() {
            CheckStatus::Available
        } else {
            CheckStatus::Unavailable
        },
        summary: compute_sanitizer_version
            .clone()
            .unwrap_or_else(|| "compute-sanitizer not found on PATH".to_string()),
        detail: "CLI presence only; live memcheck/racecheck execution is blocked until P02/P04."
            .to_string(),
    });

    // 8. Optional Python / PyTorch numerical oracle
    checks.push(CheckItem {
        id: "optional_pytorch_oracle".to_string(),
        category: "oracle".to_string(),
        status: if pytorch_oracle.is_some() {
            CheckStatus::Available
        } else {
            CheckStatus::Unavailable
        },
        summary: pytorch_oracle.clone().unwrap_or_else(|| {
            format!(
                "PyTorch not importable on default {} (optional oracle)",
                python_version.as_deref().unwrap_or("python")
            )
        }),
        detail: "PyTorch is an optional independent verification oracle only, never the production execution path."
            .to_string(),
    });

    // 9. Explicit BLOCKED GPU capabilities in P00 (never claim untested GPU support)
    let blocked_defs = [
        (
            "gpu_kernel_execution",
            "GPU kernel execution not implemented or tested in P00",
            "Requires verified CUDA Driver FFI and reviewed baseline kernels in P02.",
        ),
        (
            "compute_sanitizer_live_run",
            "Live Compute Sanitizer check not executed in P00",
            "Requires compiled CUDA binaries from P02+ before memcheck/racecheck evidence exists.",
        ),
        (
            "nsight_compute_hardware_counters",
            "Nsight Compute hardware counter permission unverified in P00",
            "Requires an executed CUDA kernel and counter access check in P05.",
        ),
        (
            "gpu_microbenchmarking",
            "CUDA-event microbenchmark harness not implemented in P00",
            "Zero GPU timing measurements exist in P00; requires P05 trusted timing harness.",
        ),
    ];

    let mut blocked_capabilities = Vec::new();
    for (id, summary, detail) in blocked_defs {
        blocked_capabilities.push(id.to_string());
        checks.push(CheckItem {
            id: id.to_string(),
            category: "gpu_gate".to_string(),
            status: CheckStatus::Blocked,
            summary: summary.to_string(),
            detail: detail.to_string(),
        });
    }

    DoctorReport {
        schema_version: DOCTOR_SCHEMA_VERSION,
        generated_utc_epoch_s,
        execution_mode: "cpu_probe_only".to_string(),
        privacy_redactions: vec![
            "gpu_uuid".to_string(),
            "os_username".to_string(),
            "hostname".to_string(),
        ],
        host,
        gpus,
        toolchain: ToolchainInfo {
            rustc_version,
            cargo_version,
            rustfmt_version,
            clippy_version,
            nvcc_version,
            nvcc_cuda_version,
            nvrtc_available,
            cublas_available,
            ncu_version,
            nsys_version,
            nsys_on_path,
            compute_sanitizer_version,
            host_cpp_compiler,
            host_cpp_on_path,
            wsl_linux_distro_available,
            python_version,
            pytorch_oracle,
        },
        checks,
        blocked_capabilities,
        warnings,
    }
}

/// Formats a [`DoctorReport`] for human-readable terminal display.
pub fn format_doctor_report_human(report: &DoctorReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "KERNELX Doctor (schema v{}, mode: {})",
        report.schema_version, report.execution_mode
    );
    let _ = writeln!(
        out,
        "================================================================"
    );
    let _ = writeln!(
        out,
        "Host: {} ({}) | CPU: {} ({} logical) | RAM: {} MiB total / {} MiB free",
        report.host.os_detail.as_deref().unwrap_or(&report.host.os),
        report.host.arch,
        report.host.cpu_model.as_deref().unwrap_or("unknown"),
        report
            .host
            .logical_cpus
            .map(|c| c.to_string())
            .unwrap_or_else(|| "?".to_string()),
        report
            .host
            .total_memory_mib
            .map(|m| m.to_string())
            .unwrap_or_else(|| "?".to_string()),
        report
            .host
            .free_memory_mib
            .map(|m| m.to_string())
            .unwrap_or_else(|| "?".to_string()),
    );

    if report.gpus.is_empty() {
        let _ = writeln!(out, "GPU : NONE DETECTED (CPU-only mode)");
    } else {
        for (idx, gpu) in report.gpus.iter().enumerate() {
            let _ = writeln!(
                out,
                "GPU{idx}: {} | CC {} | Driver {} (CUDA {}) | VRAM {} / {} MiB free | {}",
                gpu.name,
                gpu.compute_capability.as_deref().unwrap_or("?"),
                gpu.driver_version,
                gpu.driver_cuda_version
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "?".to_string()),
                gpu.memory_free_mib
                    .map(|m| m.to_string())
                    .unwrap_or_else(|| "?".to_string()),
                gpu.memory_total_mib
                    .map(|m| m.to_string())
                    .unwrap_or_else(|| "?".to_string()),
                gpu.driver_model.as_deref().unwrap_or("unknown"),
            );
        }
    }

    let _ = writeln!(out, "\nChecks:");
    for check in &report.checks {
        let _ = writeln!(
            out,
            "  [{:<11}] {:<32} {}",
            check.status.to_string(),
            check.id,
            check.summary
        );
    }

    if !report.warnings.is_empty() {
        let _ = writeln!(out, "\nWarnings ({}):", report.warnings.len());
        for w in &report.warnings {
            let _ = writeln!(out, "  - {w}");
        }
    }

    let _ = writeln!(
        out,
        "\nBlocked capabilities ({}): {}",
        report.blocked_capabilities.len(),
        report.blocked_capabilities.join(", ")
    );
    let _ = writeln!(
        out,
        "Privacy redactions: {}",
        report.privacy_redactions.join(", ")
    );

    out
}
