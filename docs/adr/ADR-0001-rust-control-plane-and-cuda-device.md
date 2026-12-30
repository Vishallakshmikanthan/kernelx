# ADR-0001 | Trusted Rust Control Plane with Reviewed CUDA C++ Device Kernels

- **Status:** Accepted
- **Date:** 2026-12-30
- **Phase:** P00-T02

## Context

KERNELX needs a reliable host control plane (CLI, schema validation, checked resource limits, deterministic search, SQLite experiment store, artifact cache, verification harness) alongside high-performance NVIDIA GPU kernels.

## Decision

1. **Rust** owns the trusted host control plane, CLI, schemas, limits, search engine, verifier, benchmark harness, and audited CUDA Driver API host bindings.
2. **CUDA C++** is the primary stable device kernel language, driven by reviewed templates and compiled through NVRTC (runtime) or `nvcc` (trusted baselines).
3. **Python/PyTorch** may be used strictly as an optional independent numerical oracle or external baseline adapter—never silently as the production execution path.
4. Experimental backends (native Rust GPU via `cuda-rust`, Triton, CUTLASS/CuTe, MLIR) live behind opt-in Cargo features or isolated workspaces under `experiments/` and must never break the default CPU or CUDA build.

## Consequences

- **Positive:** Strong compile-time safety on the host, zero Python runtime requirement for core CLI/search, explicit `unsafe` boundaries around CUDA FFI, and mature CUDA C++ hardware support across NVIDIA architectures (including Blackwell `sm_120`).
- **Trade-off:** Requires careful FFI design and explicit asynchronous device memory lifetime management in Phase P02 (`kernelx-cuda`).
