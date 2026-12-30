# Experimental Research Study: Native Rust GPU (`cuda-rust` / `nvptx64` / `cutile-rs`)

**Status:** `BLOCKED_PINNED_TOOLCHAIN` (Research documentation only; intentionally isolated from the stable 15-crate workspace per `AGENTS.md` §4.)

## Why This Track Is Isolated and Currently Blocked

KERNELX pins stable `rustc 1.101.0` in `rust-toolchain.toml` and prohibits silently installing nightly Rust toolchains, `llvm-bitcode-linker`, or experimental NVVM compiler plugins (`AGENTS.md` §3). Compiling native Rust directly to GPU device code today requires one of:

1. **Nightly Rust + `nvptx64-nvidia-cuda` target (`rustc +nightly -Z build-std=core`)**: Emits PTX via LLVM's NVPTX backend.
2. **`Rust-CUDA` (`rustc_codegen_nvvm`)**: Requires a pinned nightly compiler + libnvvm (`CUDA Toolkit`) + patched `core` bindings.
3. **NVIDIA `cutile-rs` / tile-based Rust DSLs**: Rapidly evolving research bindings for Hopper/Blackwell tile execution.

## Measured Architectural Comparison (KERNELX Stable Path vs Native Rust GPU)

| Dimension | KERNELX Stable Path (Rust Host + Reviewed CUDA C++ + NVRTC) | Native Rust GPU (`nvptx64` / `rustc_codegen_nvvm`) |
|---|---|---|
| **Toolchain stability** | Stable `rustc 1.101.0`, zero nightly breakage | Requires pinned nightly `rustc` + custom `build-std` |
| **Blackwell `sm_120` native CUBIN** | **VERIFIED LIVE:** `nvrtcGetCUBIN` bypasses Driver 13.4 vs Toolkit 13.5 PTX JIT skew directly | Emits PTX only (LLVM NVPTX), which fails `CUDA_ERROR_UNSUPPORTED_PTX_VERSION` on Driver 13.4 / Toolkit 13.5 skew without external `ptxas` |
| **Memory safety** | Host control plane is `unsafe_code = "forbid"` across 14/15 crates; narrow audited FFI in `kernelx-cuda` | Device kernels still require `unsafe` for shared memory, raw pointer indexing, and warp shuffle intrinsics |
| **Compile latency** | `~10–60 ms` via NVRTC + `< 1 ms` SHA-256 cache hits | Multi-second Cargo + LLVM invocation per candidate |
| **Ecosystem / Profiling** | First-class `compute-sanitizer` (`memcheck`, `racecheck`, `initcheck`, `synccheck`) and Nsight Compute source correlation | Partial debug/source correlation depending on DWARF PTX emission |

## Honest Conclusion

For a production kernel optimization laboratory on `sm_120`, **Rust control plane + reviewed parameterized CUDA C++ templates + NVRTC native CUBIN compilation** delivers stronger end-to-end reliability, faster autotuning iteration, and direct hardware compatibility than native Rust GPU today. Native Rust GPU remains an exciting future research target once stable `rustc` supports `nvptx64` + `ptxas`/CUBIN pipelines cleanly.
