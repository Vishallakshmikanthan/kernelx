# KERNELX Technical Glossary

One term for one concept. Every acronym used in KERNELX documentation and lessons is defined here.

| Term / Acronym | Definition |
|---|---|
| **ABI (Application Binary Interface)** | Binary calling convention (argument types, memory layout, alignment, launch signature) between the Rust host runtime and a compiled GPU kernel or external consumer like FERRUM. |
| **ADR (Architecture Decision Record)** | Short immutable document under `docs/adr/` recording a major design decision, its context, and its trade-offs. |
| **Arithmetic Intensity** | Ratio of floating-point operations (FLOPs) to bytes transferred from global memory (FLOP/byte). Low intensity workloads (such as vector addition at ~1/12 FLOP/byte) are memory-bandwidth bound. |
| **Block (CTA — Cooperative Thread Array)** | Group of GPU threads executed on one Streaming Multiprocessor (SM) that can communicate through fast on-chip shared memory and synchronize with `__syncthreads()`. |
| **CAS (Content-Addressed Storage)** | Storing and indexing artifacts by the SHA-256 hash of their exact bytes so any corruption or input change produces a different key. |
| **CheckStatus** | Four-state diagnostic enum in `kernelx-core`: `AVAILABLE`, `WARN`, `UNAVAILABLE`, and `BLOCKED`. |
| **Compute Capability (`sm_XY`)** | Hardware architecture identifier of an NVIDIA GPU (for example, `12.0` / `sm_120` on Blackwell RTX 5070 Laptop GPU). Always probed dynamically, never hardcoded. |
| **Compute Sanitizer** | NVIDIA dynamic checking suite (`memcheck`, `racecheck`, `initcheck`, `synccheck`) that detects specific GPU memory/synchronization bug classes; not a formal security boundary. |
| **cubin** | NVIDIA binary object containing native SASS machine code compiled for a specific compute capability. |
| **CUDA Driver API** | Low-level C interface exposed by `nvcuda.dll` (Windows) or `libcuda.so` (Linux) for explicit GPU context, module, stream, event, and VRAM lifetime control. |
| **CUDA UMD Version** | Maximum CUDA version supported by the installed NVIDIA User-Mode Driver (reported by `nvidia-smi`). |
| **DAG (Directed Acyclic Graph)** | Dependency graph with strict one-way edges and no cycles (`kernelx-core` sits at the root with zero CUDA or SQL dependencies). |
| **Device / Host** | **Host** = CPU + system RAM; **Device** = GPU + VRAM (global device memory). |
| **D2H / H2D** | Device-to-Host (GPU VRAM -> CPU RAM) and Host-to-Device (CPU RAM -> GPU VRAM) memory transfers. |
| **Fail-Closed** | Security policy where any validation error, digest mismatch, schema mismatch, or device fault immediately rejects/halts execution rather than continuing unchecked. |
| **FERRUM** | Companion LLM inference runtime repository (Project 01). KERNELX (Project 02) optimizes individual operators; integration is optional via a versioned ABI. |
| **Grid** | Complete 1D/2D/3D collection of thread blocks launched by one CUDA kernel invocation. |
| **Kernel** | Device function launched asynchronously by the host across parallel GPU threads. |
| **NVRTC (NVIDIA Runtime Compilation)** | Shared library that compiles CUDA C++ device source strings into PTX/cubin at runtime inside a process without spawning a shell or host C++ compiler. |
| **NVML (NVIDIA Management Library)** | Telemetry library behind `nvidia-smi` for querying GPU memory, clocks, temperature, and power. |
| **PTX (Parallel Thread Execution)** | NVIDIA virtual assembly intermediate representation (IR) JIT-compiled by the CUDA driver to device SASS. |
| **Quarantine** | Isolating a candidate artifact and stopping the GPU queue after a fatal device fault until manual operator inspection. |
| **Roofline Model** | Performance upper bound: $\min(\text{Peak Compute}, \text{Bandwidth} \times \text{Arithmetic Intensity})$. Diagnostic guide, never a guarantee. |
| **SASS (Streaming Assembler)** | Concrete hardware instruction set executed on a specific NVIDIA GPU architecture. |
| **SIMT (Single Instruction, Multiple Threads)** | GPU execution model where threads in a warp execute the same instruction in lockstep over different data lanes. |
| **SM (Streaming Multiprocessor)** | Independent hardware compute unit on an NVIDIA GPU containing warp schedulers, register file, execution units, and shared memory. |
| **Warp** | Hardware thread scheduling group (32 threads on NVIDIA GPUs; queried dynamically via device properties). |
| **WDDM (Windows Display Driver Model)** | Windows GPU driver architecture shared with desktop display compositing (default on GeForce laptop GPUs). |
