# ADR-0002 | Strict Workspace Dependency DAG and Forbidding `unsafe` in Core

- **Status:** Accepted
- **Date:** 2026-12-30
- **Phase:** P00-T02

## Context

If domain schemas, limit validators, and search algorithms depend directly on CUDA FFI or SQLite, CPU-only CI cannot test control-plane invariants and low-level runtime bugs leak across module boundaries.

## Decision

1. Organize KERNELX as a Cargo workspace with a strict Directed Acyclic Graph (DAG) rooted at `kernelx-core`.
2. `kernelx-core` must **never** depend on CUDA, NVRTC, NVML, SQLite, Tokio, or OS subprocess execution. This invariant is enforced by an automated test (`kernelx_core_manifest_has_no_forbidden_dependencies`).
3. Set `[workspace.lints.rust] unsafe_code = "forbid"` by default across the workspace. Only future low-level FFI crates (such as `kernelx-cuda` in P02) may selectively opt out for narrow, audited FFI modules where every `unsafe` block carries a mandatory `// SAFETY:` proof comment.

## Consequences

- **Positive:** Fast offline CPU tests, zero hidden CUDA linkage in core/search crates, and clean separation between pure validation logic and OS/GPU side effects.
- **Trade-off:** Crates that need hardware probing (`kernelx-hardware`) or CUDA execution (`kernelx-cuda`) must define narrow trait abstractions above `kernelx-core`.
