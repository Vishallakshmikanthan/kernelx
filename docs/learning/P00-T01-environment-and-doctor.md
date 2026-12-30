# P00-T01 | Environment Probe, GPU Execution Model, and CPU-Safe Doctor

Status: VERIFIED (CPU probe and `kernelx doctor` verified; live GPU execution, sanitizer, profiler counter access, and GPU benchmarking remain BLOCKED until P02–P05)

## 1. Problem and industry context

GPU kernel engineering fails quickly when code assumes a GPU model, driver version, toolkit version, or profiler capability that the host machine does not actually have. In real AI infrastructure systems (such as Meta's KernelEvolve or open evaluation harnesses like KernelBench), deterministic hardware and toolchain discovery runs before any kernel is compiled or timed.

**What KERNELX does:** KERNELX is a Rust-native GPU kernel optimization laboratory. Given a mathematical GPU operator (such as row-wise softmax or RMSNorm), KERNELX searches a typed space of legal kernel configurations, compiles candidate CUDA kernels, verifies numerical correctness against an independent reference, measures real hardware latency under a fixed protocol, and exports a reproducible verified artifact. KERNELX runs useful optimization loops completely offline without an LLM; an optional LLM can propose structured mutations later, while real hardware measurements always decide the winner.

**Conceptual relationship to FERRUM:** FERRUM executes end-to-end language models. KERNELX optimizes individual mathematical operators that an inference runtime like FERRUM can call through an explicit, versioned ABI (Application Binary Interface). KERNELX has zero compile-time dependency on FERRUM in P00.

Before writing any CUDA kernel, P00-T01 delivers a read-only, CPU-safe `kernelx doctor` command that inspects the live machine, flags real version incompatibilities honestly, omits private identifiers, and marks unexecuted GPU capabilities as `BLOCKED`.

## 2. Prerequisites and glossary

- **CPU (Central Processing Unit):** A host processor optimized for low latency on sequential control flow, complex branching, and deep caches.
- **GPU (Graphics Processing Unit):** A throughput-oriented accelerator containing thousands of parallel execution lanes grouped into Streaming Multiprocessors (SMs).
- **Host vs Device:** The **host** is the CPU and system RAM; the **device** is the GPU and its VRAM (Video RAM / global device memory).
- **Kernel:** A GPU device function launched asynchronously by the host across a grid of parallel threads.
- **Grid, Block, Warp, Thread:**
  - **Thread:** One scalar execution lane with private registers and a unique index.
  - **Warp:** The hardware lockstep execution unit (SIMT — Single Instruction, Multiple Threads; 32 threads on NVIDIA GPUs, queried via device properties).
  - **Block (CTA — Cooperative Thread Array):** A group of threads scheduled on one SM that share fast on-chip **shared memory** and synchronize via `__syncthreads()`.
  - **Grid:** All blocks launched by one kernel invocation.
- **CUDA Driver (`nvcuda.dll` / `libcuda.so`):** Installed with the NVIDIA display/compute driver. Owns GPU contexts, device memory, streams, and PTX JIT (Just-In-Time) compilation. Reports the maximum CUDA version the driver supports (`CUDA UMD Version` on Windows WDDM 616+ or `CUDA Version` on Linux).
- **CUDA Compiler (`nvcc` and `NVRTC`):**
  - **`nvcc`:** Offline CUDA C++ compiler driver; sends host C++ to MSVC `cl.exe` / `g++` and compiles device code to PTX/cubin.
  - **`NVRTC` (NVIDIA Runtime Compilation):** A shared library (`nvrtc64_*.dll` / `libnvrtc.so`) that compiles CUDA C++ device strings directly into PTX or cubin inside a process without needing `cl.exe` or a shell.
- **CUDA Runtime (`cudart`):** Higher-level C++ convenience library layered above the CUDA Driver API. KERNELX targets the narrower **CUDA Driver API** from Rust in P02 for explicit ownership and lifetime control.
- **PTX vs cubin vs SASS:** PTX (Parallel Thread Execution) is NVIDIA's virtual assembly IR. A `cubin` contains **SASS** (Streaming Assembler), hardware machine instructions tied to a specific compute capability (e.g., `sm_120`).
- **Compute Capability (`cc` / `sm_XY`):** GPU microarchitecture version (on this host: `12.0` / `sm_120` on RTX 5070 Laptop GPU). Always probe dynamically; never hardcode.
- **WDDM vs TCC:** Windows Display Driver Model (WDDM) shares the laptop GPU with desktop rendering and adds scheduling overhead compared to Linux or Tesla Compute Cluster (TCC) mode.

## 3. Worked example with small values

### A. CPU loop vs GPU kernel for vector addition ($N = 10$)

Given vectors $A$ and $B$ of length $N = 10$, compute $C[i] = A[i] + B[i]$:

- **CPU function:** One thread executes `for i in 0..10 { c[i] = a[i] + b[i]; }` directly in host RAM.
- **GPU kernel:** The host allocates $A_d, B_d, C_d$ in VRAM, copies $A$ and $B$ Host-to-Device (H2D), and launches `grid_dim = ceil(10 / 4) = 3` blocks with `block_dim = 4` threads per block:
  - Total threads launched: $3 \times 4 = 12$ (`idx = blockIdx.x * blockDim.x + threadIdx.x`).
  - Block 0 handles `0..=3`, Block 1 handles `4..=7`, Block 2 handles `8..=11`.
  - **Boundary guard:** Threads `10` and `11` are out of bounds (`idx >= 10`). Without `if (idx < n)`, they write past the end of $C_d$ in VRAM.
  - Because kernel launch is **asynchronous**, the CPU returns before the GPU finishes. The host must synchronize (or wait on a CUDA event on the same stream) before copying $C_d$ Device-to-Host (D2H) or freeing VRAM.

### B. Tracing a real input through `kernelx-hardware`

Trace the real probe input observed on Vishal's machine:
1. `nvidia-smi` banner contains: `KMD Version: 616.56        CUDA UMD Version: 13.4`.
   - `parse_nvidia_smi_driver_cuda_version` matches `"CUDA UMD Version:"` and parses `CudaVersion { major: 13, minor: 4 }`.
2. `nvcc --version` contains: `Cuda compilation tools, release 13.5, V13.5.79`.
   - `parse_nvcc_cuda_version` matches `"release "` and parses `CudaVersion { major: 13, minor: 5 }`.
3. `check_driver_toolkit_compatibility(Some(13.4), Some(13.5))` evaluates `tk > drv` (`(13, 5) > (13, 4)` -> `true`).
   - Returns `CheckItem { id: "cuda_driver_toolkit_compat", status: CheckStatus::Warn, summary: "CUDA toolkit 13.5 is newer than driver CUDA UMD 13.4", ... }`.
   - Appends the warning to `DoctorReport.warnings` instead of silently hiding the mismatch!

## 4. Architecture and data flow

### Why separate a trusted Rust controller from CUDA workers?

```mermaid
flowchart LR
  subgraph Trusted["Trusted Rust Control Plane (Host CPU)"]
    CLI["kernelx CLI / Controller"]
    VAL["Schema & Limit Validator"]
    STORE["Evidence & Artifact Store"]
  end

  subgraph Isolated["Disposable Workers (Phases P03–P05)"]
    COMP["Compiler Worker (NVRTC / bounded dir)"]
    GPUW["GPU Execution Worker (owns CUDA context)"]
  end

  CLI --> VAL
  VAL -->|"Versioned typed request"| COMP
  COMP -->|"PTX/cubin + diagnostics"| STORE
  STORE -->|"Reviewed artifact + exclusive lease"| GPUW
  GPUW -->|"Status + raw samples"| STORE
```

A candidate bug (out-of-bounds write causing `CUDA_ERROR_ILLEGAL_ADDRESS`, an infinite loop, or a compiler crash) poisons the worker's CUDA context or process. Keeping the trusted Rust controller outside that process protects search lineage, artifact integrity, hidden verification seeds, and reference outputs.

### P00-T01 `kernelx doctor` read-only data flow

```mermaid
flowchart TD
  CMD["kernelx doctor [--json]"] --> RUNNER["SystemProbeRunner (impl ProbeRunner)"]
  RUNNER --> COLLECT["collect_doctor_report(&runner)"]
  COLLECT --> HOST["probe_host_info (OS / CPU / RAM)"]
  COLLECT --> GPU["nvidia-smi banner + CSV (no UUID)"]
  COLLECT --> CUDA["nvcc + CUDA_PATH (nvrtc.h, nvrtc64, cublas64)"]
  COLLECT --> COMPAT["check_driver_toolkit_compatibility"]
  COLLECT --> TOOLS["ncu / nsys / compute-sanitizer / MSVC / WSL / Python"]
  COLLECT --> GATES["Explicit BLOCKED GPU gates (P00)"]
  HOST & GPU & CUDA & COMPAT & TOOLS & GATES --> REPORT["DoctorReport (schema_version = 1)"]
  REPORT -->|"default"| HUMAN["format_doctor_report_human"]
  REPORT -->|"--json"| JSON["serde_json::to_string_pretty"]
```

## 5. Implementation plan and acceptance conditions

1. Scaffold workspace `Cargo.toml`, `rust-toolchain.toml`, `crates/kernelx-hardware`, and `crates/kernelx-cli`.
2. Write failing tests first (red phase) covering CSV parsing, `CUDA UMD Version` vs `CUDA Version` parsing, `nvcc` parsing, driver-vs-toolkit compatibility warnings, CPU-only fallback, NVRTC/cuBLAS detection, and privacy redaction.
3. Implement read-only `ProbeRunner`, `SystemProbeRunner`, parsers, `collect_doctor_report`, `format_doctor_report_human`, and CLI `doctor [--json]`.
4. Verify with `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, and live `kernelx doctor` / `kernelx doctor --json`.
5. Save sanitized raw outputs under `evidence/p00/` with zero private identifiers.

## 6. Code walkthrough (real paths and symbols)

- `rust-toolchain.toml`: pins `channel = "1.101.0"` with `rustfmt` and `clippy`.
- `Cargo.toml`: defines the Cargo workspace (`edition = "2024"`, `unsafe_code = "forbid"`, Clippy `pedantic` warnings enabled).
- `crates/kernelx-hardware/src/lib.rs`:
  - `DOCTOR_SCHEMA_VERSION = 1` and `NVIDIA_SMI_QUERY_FIELDS` (intentionally excludes `uuid`).
  - `CheckStatus` (`Available`, `Warn`, `Unavailable`, `Blocked`), `CudaVersion`, `HostInfo`, `GpuInfo`, `ToolchainInfo`, `CheckItem`, `DoctorReport`.
  - `ProbeRunner` trait (`run_command`, `env_var`, `path_exists`, `list_dir`) and `SystemProbeRunner` (strictly read-only).
  - `decode_probe_bytes`: detects and decodes UTF-16LE output from Windows `wsl.exe` using safe `bytes.as_chunks::<2>()`.
  - `parse_nvidia_smi_driver_cuda_version`, `parse_nvidia_smi_csv`, `parse_nvcc_cuda_version`, `check_driver_toolkit_compatibility`.
  - `collect_doctor_report(&dyn ProbeRunner)` and `format_doctor_report_human(&DoctorReport)`.
- `crates/kernelx-hardware/tests/probe_tests.rs`: 6 deterministic CPU-only integration tests using `FakeProbeRunner`.
- `crates/kernelx-cli/src/main.rs`: Clap CLI `Cli` / `Commands::Doctor { json }` calling `collect_doctor_report(&SystemProbeRunner)` plus 2 unit tests (`cli_parses_doctor_and_json_flag`, `human_report_contains_blocked_gpu_gate`).

Annotated excerpt from `crates/kernelx-hardware/src/lib.rs` (compatibility gate):
```rust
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
            detail: format!("Installed nvcc/CUDA toolkit ({tk}) exceeds driver-supported CUDA ({drv})..."),
        },
        ...
```

## 7. Rust/CUDA concepts, complexity and memory costs

- **Dependency Injection via Trait Object (`&dyn ProbeRunner`):** Separates pure parsing/decision logic from OS subprocesses. Every parsing and compatibility path is unit-tested in `< 1 ms` on CPU-only CI runners without needing an NVIDIA driver.
- **Zero `unsafe` Code:** Enforced at compile time via `[workspace.lints.rust] unsafe_code = "forbid"`.
- **Complexity:** All parsers scan bounded CLI output once in $O(L)$ time and $O(L)$ memory where $L$ is output length (a few kilobytes). `collect_doctor_report` runs a small constant number ($O(1)$, ≤ 12) of read-only subprocess/directory probes.
- **Memory footprint:** Peak host memory for `DoctorReport` is a few kilobytes; **0 bytes** of GPU VRAM are allocated or touched in P00.

## 8. Safety invariants, alternatives and trade-offs

- **Safety invariants:**
  1. Strictly read-only: never invokes installers, package managers, `nvidia-smi --gpu-reset`, or global config editors.
  2. Privacy by construction: `NVIDIA_SMI_QUERY_FIELDS` never requests `uuid`, and `HostInfo` never reads `USERNAME`, `USER`, or `COMPUTERNAME`.
  3. Honesty invariant: `execution_mode` is fixed to `"cpu_probe_only"` and all four GPU execution/profiling gates are explicitly emitted as `BLOCKED`.
- **Alternative considered:** Directly calling NVML (`nvml.dll`) and CUDA Driver FFI (`nvcuda.dll`) in P00.
  - **Why rejected for P00:** Requires `unsafe` FFI and platform-specific dynamic loading before typed error handling and safety wrappers exist (planned for P02 behind the opt-in `cuda` feature flag). CLI probing via `nvidia-smi` + filesystem checks keeps P00 100% safe Rust and portable across CPU-only CI runners.
- **Trade-off:** Shelling out to PowerShell (`Get-CimInstance`) on Windows adds ~0.3–0.5 s latency to `kernelx doctor`. Because `doctor` runs interactively once per session (never inside a benchmark loop), simplicity and zero `unsafe` Win32 FFI win clearly.

## 9. Commands, actual results and evidence

- **Verified facts (executed on 2026-12-30 on this host):**
  - Host: Microsoft Windows 11 Home Single Language `10.0.26300` (`x86_64`), Intel Core Ultra 7 255HX (20 logical CPUs), `32189 MiB` total RAM (`8541 MiB` free at probe).
  - GPU: NVIDIA GeForce RTX 5070 Laptop GPU, Compute Capability `12.0` (`sm_120`), `8151 MiB` total VRAM (`7178 MiB` free at probe), Driver `616.56`, CUDA UMD `13.4`, driver model `WDDM`.
  - Rust: `rustc 1.101.0 (4fe83d837 2026-12-22)`, `cargo 1.101.0`, `rustfmt 1.12.0-stable`, `clippy 0.1.101`.
  - CUDA Toolkit: `nvcc` release `13.5` (`V13.5.79`), `nvrtc.h`, `nvrtc64_130_0.dll`, `cublas64_13.dll` present. **Compatibility warning:** Toolkit `13.5` > Driver CUDA UMD `13.4`.
  - Profilers & Sanitizer: `ncu` `2026.4.1.0` (on PATH, counters unverified), `compute-sanitizer` `2026.4.0.0` (on PATH, live run blocked), `nsys` `2026.5.2` (installed on disk, not on PATH).
  - Host C++: MSVC `14.51.36231` (Visual Studio BuildTools installed, `cl.exe` not on default PATH).
  - WSL2: only `docker-desktop` (Stopped); no interactive Ubuntu/Linux distro installed.
  - Python: default `Python 3.14.6` has no PyTorch (separate `Python 3.13.14` has PyTorch `2.12.0.dev+cu128` — optional oracle only).
- **Commands and exit codes:**
  - `cargo test --offline --workspace` (red phase, before impl) -> exit `101` (5 failed, 1 passed).
  - `cargo fmt --all -- --check` -> exit `0`.
  - `cargo clippy --offline --workspace --all-targets -- -D warnings` -> exit `0`.
  - `cargo test --offline --workspace` -> exit `0` (`8 passed; 0 failed`: 6 in `kernelx-hardware`, 2 in `kernelx-cli`).
  - `cargo run --offline -q -p kernelx-cli -- doctor` -> exit `0` (saved to `evidence/p00/doctor_human.txt`).
  - `cargo run --offline -q -p kernelx-cli -- doctor --json` -> exit `0` (saved to `evidence/p00/machine_manifest.json`; verified 0 private identifiers).
- **BLOCKED items (unexecuted by design in P00):**
  - `gpu_kernel_execution` (BLOCKED until P02)
  - `compute_sanitizer_live_run` (BLOCKED until P02/P04)
  - `nsight_compute_hardware_counters` (BLOCKED until P05)
  - `gpu_microbenchmarking` (BLOCKED until P05)

## 10. Errors, debugging and fixes

1. **Cargo 1.101.0 manifest warnings (`unused_workspace_dependencies`, `unused_dependencies`):**
   - *Symptom:* Declaring P00-T02 dependencies (`sha2`, `thiserror`, `tempfile`) early in `Cargo.toml` produced 3 manifest warnings, and keeping `serde_json` under `[dependencies]` instead of `[dev-dependencies]` in `kernelx-hardware` produced 1 warning.
   - *Fix:* Moved `serde_json` to `[dev-dependencies]` in `kernelx-hardware` and deferred `sha2`/`thiserror`/`tempfile` to P00-T02 when `kernelx-core` actually consumes them.
2. **Clippy 0.1.101 new lint (`clippy::chunks_exact_to_as_chunks`):**
   - *Symptom:* `bytes.chunks_exact(2)` in `decode_probe_bytes` failed under `-D warnings`.
   - *Fix:* Replaced with `bytes.as_chunks::<2>().0.iter()`, which gives compile-time `[u8; 2]` array slices with zero runtime bounds checks.
3. **Windows `nvidia-smi` banner wording & `wsl.exe` UTF-16LE encoding:**
   - *Symptom:* NVIDIA driver `616.56` prints `CUDA UMD Version: 13.4` instead of `CUDA Version: 13.4`, and Windows `wsl --list --quiet` outputs UTF-16LE with null bytes between ASCII characters.
   - *Fix:* Supported both `CUDA UMD Version:` and `CUDA Version:` markers in `parse_nvidia_smi_driver_cuda_version`, and added `decode_probe_bytes` to transparently decode UTF-16LE output.

## 11. Interview questions

1. What is the difference between the **CUDA Driver**, the **CUDA Compiler (`nvcc` / `NVRTC`)**, and the **CUDA Runtime (`cudart`)**? Why did `kernelx doctor` warn on this machine when `nvcc` was `13.5` and the driver reported `13.4`?
2. Why does a GPU kernel launch for $N = 10$ elements with `block_dim = 4` launch 12 threads, and what happens if you forget the boundary check `if (idx < N)`?
3. Why must KERNELX separate its trusted Rust control plane from disposable CUDA compiler and GPU execution workers?
4. Why does `kernelx-hardware` abstract OS commands behind a `ProbeRunner` trait instead of calling `std::process::Command` directly inside every parser?
5. Why does `kernelx doctor` intentionally omit GPU UUIDs, usernames, and hostnames from `evidence/p00/machine_manifest.json`?

## 12. Answers (read after attempting)

1. The **CUDA Driver** (`nvcuda.dll` / `libcuda.so`) ships with the GPU driver, owns the hardware/contexts/VRAM, and JIT-compiles PTX to SASS; its version sets the ceiling for supported CUDA/PTX versions. **`nvcc`** (offline) and **`NVRTC`** (in-process runtime) compile CUDA C++ into PTX/cubin. **`cudart`** is a higher-level C++ convenience layer above the driver API. Because toolkit `13.5` exceeds driver CUDA UMD `13.4`, PTX emitted with default 13.5 ISA features may fail to load on the 13.4 driver (`CUDA_ERROR_UNSUPPORTED_PTX_VERSION`) unless compatibility flags or matching versions are verified.
2. CUDA launches threads in whole blocks, so $\lceil 10 / 4 \rceil = 3$ blocks launch $3 \times 4 = 12$ threads (indices `0..11`). Without `if (idx < 10)`, threads `10` and `11` write past the allocated VRAM buffer, causing out-of-bounds memory corruption or `CUDA_ERROR_ILLEGAL_ADDRESS`.
3. A faulty candidate kernel can trigger unrecoverable CUDA context faults, OOMs, hangs, or compiler crashes. Running compilation and execution in isolated workers keeps the trusted Rust controller's state store, search lineage, hidden test seeds, reference outputs, and timing records clean and isolated.
4. Injecting `&dyn ProbeRunner` lets tests feed recorded `nvidia-smi`, `nvcc`, and missing-GPU outputs directly into `collect_doctor_report` in milliseconds on CPU-only CI runners without mocking global system state or requiring a physical GPU.
5. This repository is intended to be shared publicly on GitHub. GPU UUIDs, OS usernames, and hostnames are private machine identifiers unnecessary for technical reproducibility, whereas GPU model, compute capability, VRAM size, driver version, and toolkit version are required to interpret benchmarks.

## 13. Hands-on exercise and expected behavior

**Exercise (independent verification):**
1. Run `cargo run -p kernelx-cli -- doctor` and inspect the 4 warnings and 4 `BLOCKED` checks.
2. Add a new unit test in `crates/kernelx-hardware/tests/probe_tests.rs` simulating a Linux host with an RTX 4090 (compute capability `8.9`, driver `560.35`, `CUDA Version: 12.6`) and `nvcc` release `12.4`.
3. Assert that `check_driver_toolkit_compatibility` returns `CheckStatus::Available` and `gpus[0].compute_capability == Some("8.9")`.
4. Run `cargo test -p kernelx-hardware` and verify your new test passes without touching any real GPU.

**Expected behavior:** `cargo test -p kernelx-hardware` reports `7 passed; 0 failed` in under 1 second, proving `kernelx-hardware` never hardcodes RTX 5070 or compute capability `12.0`.

## 14. References, limitations and next step

- **References:** `KERNELX_IMPLEMENTATION.md` (§2, §4, §6 P00-T01); NVIDIA CUDA Driver vs Toolkit compatibility docs; NVIDIA NVRTC documentation (`https://docs.nvidia.com/cuda/nvrtc/`).
- **Limitations:** P00-T01 is strictly a read-only CPU probe. It does **not** verify that PTX compiled by CUDA 13.5 actually loads on driver 13.4, nor does it test live GPU execution, Compute Sanitizer, or Nsight Compute counter privileges.
- **Next step:** `P00-T02` — introduce `kernelx-core` with typed errors, checked arithmetic limits, strict workspace dependency rules, CI workflow, ADRs, glossary, and architecture documentation.
