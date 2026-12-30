# KERNELX Threat Model and Trust Boundaries

> **Status:** Active baseline established in P00-T03. Applies across all phases (`P00`–`P12`).

## 1. Security Scope and Core Assumptions

KERNELX is a **local developer GPU kernel optimization laboratory**. It is **not** a multi-tenant cloud sandbox and **not** a public remote code execution service.

**Hard truth (never overstate):**
- A local OS process, container, source-code inspection pass, or NVIDIA Compute Sanitizer is **not** a proven adversarial GPU security boundary.
- A timeout on the host cannot guarantee clean recovery from a wedged GPU or kernel-mode driver hang.
- Untrusted candidates must **never** run on a shared, sensitive, or production GPU.

## 2. Trust Boundaries

```mermaid
flowchart LR
  subgraph T1["Zone A: Trusted Control Plane (Rust)"]
    CLI["kernelx CLI & Controller"]
    SCHEMA["Schema, Limits & Digest Validator"]
    ORACLE["Independent Reference Oracle & Hidden Seeds"]
    TIMER["Trusted CUDA-Event Timer & Store"]
  end

  subgraph T2["Zone B: Restricted Compiler Worker (P03+)"]
    NVRTC["NVRTC / Allowlisted Flags / Bounded Temp Dir"]
  end

  subgraph T3["Zone C: Disposable GPU Execution Worker (P02/P04/P05)"]
    GPU["Dedicated CUDA Context + Exclusive Lease"]
  end

  CLI --> SCHEMA
  SCHEMA -->|"Typed validated request (no shell strings)"| NVRTC
  NVRTC -->|"Hashed PTX/cubin + bounded logs"| SCHEMA
  SCHEMA -->|"Reviewed artifact + capped VRAM + bounded launch"| GPU
  GPU -->|"Outputs + raw status (no access to oracle/seeds)"| SCHEMA
  SCHEMA --> ORACLE
  SCHEMA --> TIMER
```

## 3. Threat Matrix and Mandatory Mitigations

| # | Threat | Impact | Mitigation in KERNELX |
|---|---|---|---|
| **T1** | **Host command injection / arbitrary code execution** via LLM or YAML spec | Full host compromise | Never execute LLM-generated Python, shell scripts, build scripts, or host binaries. Default to typed parameter genomes and reviewed CUDA C++ templates. Pass literal argument arrays, never shell strings. |
| **T2** | **Integer overflow in tensor/launch sizing** | Silent wraparound -> undersized VRAM allocation -> out-of-bounds GPU write | All shapes, byte sizes, thread counts, and grid sizes pass through `kernelx-core` checked arithmetic (`Shape::byte_size`, `ResourceLimits::validate_tensor_allocation`, `validate_launch_dims`) before any allocation or launch. |
| **T3** | **Compiled candidate GPU faults** (OOB writes, data races, infinite loops, context poisoning) | Crashed worker, corrupted VRAM, hung GPU display driver (WDDM TDR) | Default to reviewed templates only; cap source size (`256 KiB`), VRAM (`1 GiB` default), threads/block (`1024`), shared memory (`48 KiB`), and compile/run time. Isolate execution in a disposable worker process with an exclusive GPU lease. Free-form generated GPU source is forbidden without explicit owner approval in a dedicated isolated research environment. |
| **T4** | **Benchmark gaming / reward hacking** | False speedups (cached answers, skipped math, omitted sync, altered shapes, accessing hidden reference) | Fix workload math, dtype, accumulation, shape, layout, and baseline before search. Candidate never sees reference outputs, held-out seeds, timer internals, or result store. Check every element, non-finite policy, sentinel/guard buffers, input immutability, and held-out seeds after timing. Invalid candidates receive no performance score. |
| **T5** | **Corrupted or tampered fixtures / cached artifacts** | Invalid correctness passes or silent regression | Content-addressed SHA-256 verification (`Sha256Digest::verify_bytes`) and strict `schema_version` checks fail closed (`DigestMismatch`, `SchemaVersionMismatch`). Enforce consistent LF line endings via `.gitattributes`. |
| **T6** | **Untrusted PR execution on GPU CI** | Remote attacker executes arbitrary code on owner's GPU laptop/host | `.github/workflows/ci.yml` runs strictly CPU-only checks on GitHub-hosted runners with `contents: read`. Self-hosted GPU tests (P12) must be manually opt-in on reviewed commits only. |
| **T7** | **Secret & private hardware ID leakage** | Exposure of API keys, GPU UUIDs, local usernames, or hostnames in public commits/logs | Never log secrets; never query or serialize GPU UUIDs (`GpuInfo` omits `uuid` by construction); redact usernames and hostnames from committed `machine_manifest.json`. |

## 4. Fatal GPU Error and Quarantine Protocol

If a GPU worker encounters a fatal CUDA error (such as `CUDA_ERROR_ILLEGAL_ADDRESS`, `CUDA_ERROR_LAUNCH_TIMEOUT`, or driver reset):
1. **Fail closed:** Immediately mark the candidate `QUARANTINED` and assign no performance score.
2. **Stop the queue:** Do not launch subsequent candidates against a potentially poisoned GPU state.
3. **Preserve diagnostics:** Record exact candidate hash, launch geometry, compiler log, and CUDA error code.
4. **Require manual recovery:** Never automatically reset the GPU, reload kernel drivers, or escalate OS privileges. Report the failure to the owner and await manual clearance.
