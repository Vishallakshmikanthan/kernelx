# P00-T01 | Environment Probe, GPU Execution Model, and CPU-Safe Doctor

Status: VERIFIED (CPU read-only probe and CLI verified; live GPU execution, sanitizer runs, and benchmarking remain BLOCKED until P02/P05)

## 1. Problem and industry context

GPU kernel engineering fails quickly when code assumes a GPU model, driver version, toolkit version, or profiler capability that the host machine does not actually have. In real AI infrastructure systems (such as Meta's published KernelEvolve workflow and the KernelBench evaluation suite), the first step before compiling or benchmarking any kernel is deterministic hardware and toolchain discovery.

**What KERNELX does:** KERNELX is a Rust-native GPU kernel optimization laboratory. Given a mathematical GPU workload (for example, row-wise softmax or RMSNorm), KERNELX searches a typed space of legal kernel configurations, compiles candidate CUDA kernels, verifies numerical correctness against an independent reference, measures real hardware latency under a fixed protocol, and exports a reproducible verified artifact. KERNELX runs useful optimization loops completely offline without an LLM; an optional LLM can propose structured mutations later, while measured hardware correctness and speed always decide the winner.

**Conceptual relationship to FERRUM:** FERRUM executes language models end-to-end. KERNELX optimizes individual mathematical operators that a runtime such as FERRUM can call through an explicit, versioned Application Binary Interface (ABI). KERNELX has zero compile-time dependency on FERRUM in P00.

Before writing any CUDA kernel, P00-T01 delivers a read-only, CPU-safe `kernelx doctor` command that inspects the real machine, surfaces driver/toolkit mismatches honestly, omits private machine identifiers (such as GPU UUIDs), and explicitly marks unexecuted GPU capabilities as `BLOCKED`.

## 2. Prerequisites and glossary

- **CPU (Central Processing Unit):** A host processor optimized for low latency on sequential control flow, deep branch prediction, and large caches.
- **GPU (Graphics Processing Unit):** A throughput-oriented accelerator containing thousands of lightweight execution lanes grouped into Streaming Multiprocessors (SMs).
- **Host vs Device:** The **host** is the CPU and system RAM. The **device** is the GPU and its Video RAM (VRAM / global device memory).
- **Kernel:** A GPU device function launched asynchronously from the host across a grid of parallel threads.
- **Grid, Block, Warp, Thread:** CUDA organizes execution into four nested levels:
  - **Thread:** One scalar execution lane with private registers and a unique index.
  - **Warp:** The hardware execution unit scheduled in lockstep under Single Instruction, Multiple Threads (SIMT) — 32 threads on NVIDIA GPUs (queried dynamically via device properties).
  - **Block (Cooperative Thread Array / CTA):** A group of threads running on one SM that share fast on-chip **shared memory** and synchronize via `__syncthreads()`.
  - **Grid:** All blocks launched by one kernel invocation.
- **CUDA Driver (`nvcuda.dll` on Windows / `libcuda.so` on Linux):** Shipped with the NVIDIA GPU driver. It owns the hardware, contexts, VRAM allocations, streams, and Just-In-Time (JIT) compilation of PTX to hardware instructions. It determines the **maximum CUDA version the installed driver supports** (`CUDA UMD Version` in `nvidia-smi`).
- **CUDA Compiler (`nvcc` and `NVRTC`):**
  - **`nvcc`:** Offline CUDA C++ compiler driver. It separates host C++ code (delegated to MSVC `cl.exe` or `g++`) from device CUDA code (compiled to PTX and/or cubin).
  - **`NVRTC` (NVIDIA Runtime Compilation):** A shared library (`nvrtc64_*.dll` / `libnvrtc.so`) that compiles CUDA C++ device strings directly into PTX or cubin inside a process without calling a shell or host C++ compiler.
- **CUDA Runtime (`cudart`):** A higher-level C++ API built atop the CUDA Driver API. KERNELX targets the narrower **CUDA Driver API** from Rust (starting in P02) for explicit control over contexts, modules, memory lifetimes, and error codes.
- **PTX vs cubin vs SASS:** PTX (Parallel Thread Execution) is NVIDIA's virtual assembly intermediate representation (IR). A `cubin` binary holds **SASS** (Streaming Assembler), the real machine code for a specific compute capability (for example, `sm_120`).
- **Compute Capability (`sm_XY`):** Architecture version of an NVIDIA GPU (observed `12.0` / `sm_120` on the RTX 5070 Laptop GPU). Never hardcode it; always probe.
- **WDDM (Windows Display Driver Model):** The default Windows display/compute driver model on GeForce laptop GPUs. It shares the GPU with desktop compositing and adds scheduling overhead relative to Linux.

## 3. Worked example with small values

### A. CPU loop vs GPU kernel for vector addition ($N = 10$)

Suppose we compute $C[i] = A[i] + B[i]$ for $N = 10$ `fp32` elements:
- **CPU function:** One thread runs `for i in 0..10 { c[i] = a[i] + b[i]; }` sequentially in host RAM.
- **GPU kernel:** The host allocates $A$, $B$, $C$ in device VRAM, copies $A$ and $B$ Host-to-Device (H2D), and launches a grid with `block_dim = 4`:
  - `grid_dim = ceil(10 / 4) = 3` blocks -> $3 \times 4 = 12$ total threads (`idx` from `0` to `11`).
  - Each thread computes `idx = blockIdx.x * blockDim.x + threadIdx.x`.
  - Block 0 handles indices `0, 1, 2, 3`; Block 1 handles `4, 5, 6, 7`; Block 2 handles `8, 9, 10, 11`.
  - Threads `10` and `11` are out of bounds! The kernel **must** guard with `if (idx < 10)` so threads `10` and `11` do not corrupt adjacent VRAM.
  - Launching is **asynchronous**: the host queues the work on a CUDA stream and returns immediately. The host must synchronize before copying $C$ Device-to-Host (D2H) or freeing VRAM.

### B. Tracing real driver vs toolkit version comparison

On Vishal's actual machine, `nvidia-smi` reports `CUDA UMD Version: 13.4` while `nvcc --version` reports `release 13.5, V13.5.79`:
- `driver = Some(CudaVersion { major: 13, minor: 4 })`
- `toolkit = Some(CudaVersion { major: 13, minor: 5 })`
- Because `(13, 5) > (13, 4)`, `check_driver_toolkit_compatibility` returns `CheckStatus::Warn` instead of `CheckStatus::Available`.
- Why? Default PTX generated by CUDA 13.5 may require a 13.5+ driver JIT compiler and fail at `cuModuleLoadData` on a 13.4 driver unless verified with compatible target flags or aligned versions.

## 4. Architecture and data flow

### Why separate a trusted Rust controller from CUDA workers?

```mermaid
flowchart LR
  subgraph Trusted["Trusted Rust Control Plane (Host CPU)"]
    CLI["kernelx CLI / Controller"]
    VAL["Schema & Limit Validator"]
    STORE["Evidence & Artifact Store"]
  end

  subgraph Isolated["Disposable Workers (P03/P04/P05)"]
    COMP["Compiler Worker (NVRTC / bounded dir)"]
    GPUW["GPU Execution Worker (owns CUDA context)"]
  end

  CLI --> VAL
  VAL -->|"Versioned typed request"| COMP
  COMP -->|"PTX/cubin + diagnostics"| STORE
  STORE -->|"Reviewed artifact + exclusive lease"| GPUW
  GPUW -->|"Status + raw samples"| STORE
```

A candidate GPU kernel that triggers `CUDA_ERROR_ILLEGAL_ADDRESS` poisons its entire CUDA context. Isolating compilation and GPU execution into disposable worker processes protects the controller's state, SQLite metadata, hidden verification seeds, and reference outputs.

### P00-T01 `kernelx doctor` read-only data flow

```mermaid
flowchart TD
  CMD["kernelx doctor [--json]"] --> RUNNER["SystemProbeRunner (implements ProbeRunner)"]
  RUNNER --> COLLECT["collect_doctor_report(&runner)"]
  COLLECT --> HOST["probe_host_info (OS / CPU / RAM)"]
  COLLECT --> RUST["rustc / cargo / rustfmt / clippy"]
  COLLECT --> GPU["nvidia-smi header + CSV (no UUID)"]
  COLLECT --> CUDA["nvcc + CUDA_PATH (NVRTC / cuBLAS) + version check"]
  COLLECT --> TOOLS["ncu / nsys / compute-sanitizer / MSVC / WSL / Python"]
  HOST & RUST & GPU & CUDA & TOOLS --> REPORT["DoctorReport (with explicit BLOCKED GPU gates)"]
  REPORT -->|"default"| HUMAN["format_doctor_report_human"]
  REPORT -->|"--json"| JSON["serde_json::to_string_pretty"]
```

## 5. Implementation plan and acceptance conditions

- **Implemented files:** `Cargo.toml`, `rust-toolchain.toml`, `crates/kernelx-hardware/Cargo.toml`, `crates/kernelx-hardware/src/lib.rs`, `crates/kernelx-hardware/tests/probe_tests.rs`, `crates/kernelx-cli/Cargo.toml`, `crates/kernelx-cli/src/main.rs`, `evidence/p00/machine_manifest.json`, `evidence/p00/doctor_human.txt`.
- **Acceptance conditions verified:**
  1. Six unit/integration tests in `crates/kernelx-hardware/tests/probe_tests.rs` failed before implementation (TDD red phase) and passed afterward.
  2. `kernelx doctor` and `kernelx doctor --json` run strictly read-only, exit with code `0`, detect real hardware/toolchains dynamically, flag the CUDA 13.5 vs 13.4 mismatch, and mark all 4 GPU execution gates `BLOCKED`.
  3. Zero private machine identifiers (`GPU-`, username, hostname) appear in committed evidence files.

## 6. Code walkthrough (real paths and symbols)

- `crates/kernelx-hardware/src/lib.rs`:
  - `CheckStatus` (`Available`, `Warn`, `Unavailable`, `Blocked`): explicit four-state diagnostic enum.
  - `CudaVersion` (`major: u32`, `minor: u32`): derived `Ord` enables exact tuple-ordered comparison (`13.5 > 13.4`).
  - `ProbeRunner` trait & `SystemProbeRunner`: abstracts `run_command`, `env_var`, `path_exists`, and `list_dir` so all parsing and diagnostic logic can be tested deterministically on CPU-only CI runners using `FakeProbeRunner`.
  - `decode_probe_bytes`: handles both UTF-8 and Windows UTF-16LE output (required for `wsl.exe --list --quiet`).
  - `parse_nvidia_smi_driver_cuda_version`: parses both `CUDA UMD Version: X.Y` (Windows WDDM 616+ drivers) and `CUDA Version: X.Y` (standard Linux/Windows output).
  - `parse_nvidia_smi_csv`: parses `NVIDIA_SMI_QUERY_FIELDS` (intentionally excluding `uuid`) into `Vec<GpuInfo>`.
  - `parse_nvcc_cuda_version` & `check_driver_toolkit_compatibility`: extracts `release X.Y` from `nvcc --version` and emits `CheckStatus::Warn` whenever `toolkit > driver`.
  - `collect_doctor_report` & `format_doctor_report_human`: gathers all host/GPU/CUDA/profiler/compiler checks, always appends the 4 `BLOCKED` P00 GPU gates, and formats either structured JSON or a concise terminal table.
- `crates/kernelx-cli/src/main.rs`:
  - `Cli` and `Commands::Doctor { json }`: `clap` parser invoking `collect_doctor_report(&SystemProbeRunner)` and printing either pretty JSON or human output.
  - Unit tests `cli_parses_doctor_and_json_flag` and `human_report_contains_blocked_gpu_gate`.

### Concrete input trace (`kernelx doctor --json`)

1. `main()` parses `["kernelx", "doctor", "--json"]` into `Commands::Doctor { json: true }`.
2. `collect_doctor_report(&SystemProbeRunner)` runs `nvidia-smi`, extracts `CUDA UMD Version: 13.4` via `parse_nvidia_smi_driver_cuda_version`, and queries CSV fields into `GpuInfo { name: "NVIDIA GeForce RTX 5070 Laptop GPU", compute_capability: Some("12.0"), memory_total_mib: Some(8151), ... }`.
3. It runs `nvcc --version`, parses `CudaVersion { major: 13, minor: 5 }`, and passes `(Some(13.4), Some(13.5))` to `check_driver_toolkit_compatibility`, yielding `CheckStatus::Warn`.
4. It checks `CUDA_PATH` (`C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5`) for `include\nvrtc.h`, `nvrtc64_130_0.dll`, and `cublas64_13.dll` -> both `true`.
5. It appends `gpu_kernel_execution`, `compute_sanitizer_live_run`, `nsight_compute_hardware_counters`, and `gpu_microbenchmarking` as `CheckStatus::Blocked` and serializes `DoctorReport` with `serde_json::to_string_pretty`.

## 7. Rust/CUDA concepts, complexity and memory costs

- **Dependency injection with trait objects (`&dyn ProbeRunner`):** Allows swapping live OS subprocess calls (`SystemProbeRunner`) for in-memory fixtures (`FakeProbeRunner`) with zero conditional compilation hacks and no mocking macros.
- **Time complexity:** Parsing functions are $O(L)$ in the byte length $L$ of captured CLI output (a few kilobytes). Wall-clock latency of live `kernelx doctor` is dominated by OS subprocess startup (~0.5–1.5 s total across ~12 read-only probes).
- **Memory cost:** Only small `String` buffers and metadata structs (a few KiB of heap memory on host CPU; **0 bytes** of GPU VRAM allocated).
- **Zero `unsafe` code:** Workspace sets `unsafe_code = "forbid"` in `Cargo.toml`.

## 8. Safety invariants, alternatives and trade-offs

- **Safety invariants:**
  - Read-only guarantee: `SystemProbeRunner` only executes fixed, static, read-only inspection commands with literal argument arrays (never shell-interpolating user input).
  - Privacy-by-construction: `GpuInfo` has no `uuid` field and `NVIDIA_SMI_QUERY_FIELDS` never requests `uuid`; no username or hostname is collected.
  - Honesty invariant: `execution_mode` is `"cpu_probe_only"` and all GPU execution gates are hardcoded `CheckStatus::Blocked` in P00 until real GPU execution tests exist.
- **Alternatives & trade-offs:**
  - *Alternative 1:* Link directly to `nvml.dll` / `nvcuda.dll` via FFI in P00. *Rejected for P00* because FFI requires `unsafe` bindings, breaks CPU-only CI machines cleanly unless carefully dynamically loaded, and delays the CPU-safe `doctor`. Reserved behind the opt-in `cuda` feature for P02+.
  - *Alternative 2:* Hardcode RTX 5070 parameters. *Rejected* because it violates dynamic probing and would lie on any other machine or CI runner.

## 9. Commands, actual results and evidence

All checks were executed locally on `2026-12-30` with `rustc 1.101.0` / `cargo 1.101.0` (`--offline`, zero network downloads):

| Command | Exit Code | Result Summary |
|---|---|---|
| `cargo test --workspace --offline` (before impl) | `1` | TDD red phase: 0 passed, 6 failed as expected |
| `cargo fmt --all -- --check` | `0` | Formatting clean |
| `cargo clippy --workspace --all-targets --offline -- -D warnings` | `0` | Zero warnings |
| `cargo test --workspace --offline` | `0` | 8 passed (2 CLI + 6 hardware), 0 failed |
| `cargo run -p kernelx-cli --offline -- doctor` | `0` | Reported RTX 5070 Laptop GPU (`cc 12.0`, 8151 MiB, Driver 616.56 / CUDA UMD 13.4), `nvcc` 13.5 mismatch `WARN`, 4 `BLOCKED` GPU gates |
| `cargo run -p kernelx-cli --offline -- doctor --json` | `0` | Valid schema v1 JSON saved to `evidence/p00/machine_manifest.json`; privacy check matched 0 private tokens |

**Verified facts vs goals:**
- **Verified facts:** RTX 5070 Laptop GPU (`sm_120`, 8151 MiB total VRAM, WDDM), Driver 616.56 (CUDA UMD 13.4), CUDA Toolkit 13.5 (`nvcc` V13.5.79, `nvrtc64_130_0.dll`, `cublas64_13.dll`, `nvrtc.h`), `ncu` 2026.4.1, `compute-sanitizer` 2026.4.0, `nsys` 2026.5.2 (not on PATH), MSVC 14.51.36231 (not on PATH), Rust 1.101.0 (`rustfmt`, `clippy`), Python 3.14.6 on PATH (no PyTorch; secondary Python 3.13.14 has PyTorch 2.12 dev + CUDA 12.8).
- **Blocked / unverified:** Actual CUDA kernel compilation & launch (`sm_120` + 13.5 toolkit on 13.4 driver), live Compute Sanitizer checks, Nsight Compute hardware counter access permissions, and all GPU performance timings.

Raw evidence files:
- `evidence/p00/machine_manifest.json`
- `evidence/p00/doctor_human.txt`

## 10. Errors, debugging and fixes

1. **Cargo `unused_workspace_dependencies` / `unused_dependencies` warnings (Rust 1.101.0):**
   - *Symptom:* Declaring `sha2`, `tempfile`, and `thiserror` in workspace `Cargo.toml` before P00-T02 triggered manifest warnings.
   - *Fix:* Kept only dependencies actually used in P00-T01 and moved `serde_json` in `kernelx-hardware` to `[dev-dependencies]`.
2. **Clippy `chunks_exact_to_as_chunks` error under `-D warnings`:**
   - *Symptom:* `bytes.chunks_exact(2)` in `decode_probe_bytes` failed `clippy -D warnings` on Rust 1.101.0.
   - *Fix:* Replaced with `bytes.as_chunks::<2>().0.iter().map(|&pair| u16::from_le_bytes(pair))`.
3. **Windows UTF-16LE output from `wsl.exe`:**
   - *Symptom:* Raw `wsl --list` bytes contain interleaved NUL (`0x00`) bytes (`D\0e\0f\0a\0u\0l\0t\0`).
   - *Fix:* Added `decode_probe_bytes` to detect UTF-16LE zero-byte patterns and decode cleanly with `String::from_utf16_lossy`.

## 11. Interview questions

1. Explain the difference between the CUDA Driver (`nvcuda.dll`/`libcuda.so`), the CUDA Runtime (`cudart`), `nvcc`, and `NVRTC`.
2. What happens on this machine if CUDA Toolkit 13.5 emits PTX targeting CUDA 13.5 while the installed GPU driver supports CUDA UMD 13.4?
3. Why does a GPU vector-add kernel for $N = 10$ with `block_dim = 4` launch 12 threads, and what happens if you omit `if (idx < N)`?
4. Why does KERNELX separate the trusted Rust controller from CUDA compilation and execution workers instead of running everything in one process?
5. Why did `kernelx-hardware` introduce a `ProbeRunner` trait instead of calling `std::process::Command` directly inside `collect_doctor_report`?

## 12. Answers (read after attempting)

1. The **CUDA Driver** talks directly to the GPU hardware, manages contexts/VRAM/streams, and JIT-compiles PTX to device SASS; it sets the maximum CUDA version supported by the machine. The **CUDA Runtime** (`cudart`) is a convenience wrapper atop the driver API. **`nvcc`** is an offline compiler driver that coordinates a host C++ compiler (MSVC/gcc) and device compilation. **`NVRTC`** is a runtime library that compiles device CUDA C++ source strings directly to PTX/cubin inside a process without a shell or host C++ compiler.
2. The driver's JIT compiler only understands PTX ISA versions up to its own supported CUDA version (13.4). Loading a newer PTX version from toolkit 13.5 can fail with `CUDA_ERROR_UNSUPPORTED_PTX_VERSION` unless you target a compatible architecture/cubin or align driver and toolkit versions.
3. CUDA launches whole thread blocks (`grid_dim = ceil(10/4) = 3`, so `3 * 4 = 12` threads). Threads `10` and `11` have indices $\ge N$; without `if (idx < 10)`, they read and write past the allocated VRAM buffers, causing silent memory corruption or an illegal memory access trap.
4. A fatal CUDA error (such as an out-of-bounds write) corrupts the GPU context of the owning process, and untrusted compiler/kernel execution must not share address space with the controller's SQLite database, hidden verification seeds, reference outputs, or timing harness.
5. Injecting `&dyn ProbeRunner` decouples parsing and policy logic from the host OS so unit tests run deterministically in milliseconds on CPU-only CI runners (simulating missing GPUs, version mismatches, and Linux/Windows differences) without touching real hardware.

## 13. Hands-on exercise and expected behavior

1. Run `cargo run -p kernelx-cli -- doctor` and `cargo run -p kernelx-cli -- doctor --json` from the repository root.
2. Open `crates/kernelx-hardware/tests/probe_tests.rs` and write one new unit test where:
   - Driver CUDA version is `12.8` and Toolkit CUDA version is `12.8` -> assert `CheckStatus::Available`.
   - Driver CUDA version is `12.6` and Toolkit CUDA version is `12.8` -> assert `CheckStatus::Warn`.
3. Run `cargo test -p kernelx-hardware` and verify your new test passes without modifying any production code.
4. **Expected behavior:** `doctor` prints `RTX 5070 Laptop GPU`, `CC 12.0`, 4 `BLOCKED` GPU gates, and a `WARN` for toolkit 13.5 vs driver 13.4; your new test passes in < 1 second.

## 14. References, limitations and next step

- **References:**
  - NVIDIA NVRTC documentation: https://docs.nvidia.com/cuda/nvrtc/
  - NVIDIA CUDA C++ Best Practices Guide: https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/
  - Compute Sanitizer documentation: https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html
- **Current limitations:**
  - `doctor` uses CLI probing only (`cpu_probe_only`); it does not yet call the CUDA Driver API or verify live kernel execution, sanitizer runs, or Nsight Compute hardware counter permissions.
  - Host OS is Windows 11 (WDDM) with no interactive WSL2 Linux distro; Linux remains the primary target for stable benchmarking.
- **Next step:** Proceed to `P00-T02` to build `kernelx-core` (typed errors, checked resource limits, SHA-256 digests, workspace DAG enforcement), CPU-safe CI, ADRs, glossary, and architecture documentation.
