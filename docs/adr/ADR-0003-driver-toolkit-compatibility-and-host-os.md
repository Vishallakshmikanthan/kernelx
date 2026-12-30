# ADR-0003 | Dynamic Hardware Probing, Driver/Toolkit Compatibility, and Host OS Policy

- **Status:** Accepted
- **Date:** 2026-12-30
- **Phase:** P00-T02

## Context

The live P00-T01 environment probe on the owner's development laptop revealed concrete platform realities:
- **Host OS:** Windows 11 Home (64-bit, WDDM driver model); WSL2 currently has only `docker-desktop` (Stopped) and no interactive Linux distro.
- **GPU:** NVIDIA GeForce RTX 5070 Laptop GPU (`compute_cap = 12.0` / `sm_120`, 8151 MiB total VRAM).
- **Version Skew:** Installed GPU driver `616.56` reports `CUDA UMD Version: 13.4`, while installed CUDA Toolkit reports `nvcc release 13.5, V13.5.79`.

## Decision

1. Never hardcode compute capability, VRAM size, driver version, or peak bandwidth. Always probe dynamically and record the sanitized `MachineManifest` (excluding GPU UUID, username, and hostname) with every experiment.
2. Treat `toolkit_version > driver_cuda_version` as an explicit `WARN` in `kernelx doctor`. Never automatically install or upgrade drivers or toolkits; verify PTX/cubin loading explicitly in P02/P03 or request owner approval for any environment alignment.
3. Support cross-platform CPU control-plane builds on both Linux and Windows (`ubuntu-latest` and `windows-latest` in CI), while documenting Windows WDDM overhead clearly whenever GPU benchmarks are collected on Windows rather than native Linux.

## Consequences

- **Positive:** Honest, reproducible measurements and early detection of PTX/driver version incompatibilities before debugging cryptic `CUDA_ERROR_UNSUPPORTED_PTX_VERSION` failures.
- **Trade-off:** Windows host benchmarks may show higher launch jitter than native Linux due to WDDM scheduling, which must be reported alongside raw timing distributions.
