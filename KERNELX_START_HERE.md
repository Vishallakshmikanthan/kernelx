# Start KERNELX

Project 02 in the FERRUM ecosystem: a Rust-native GPU kernel optimization laboratory. This kit is a build specification and teaching contract, not implemented software.

## Setup

1. Extract this kit into a new KERNELX repository. Keep AGENTS.md, IMPLEMENTATION.md and START_HERE.md at its root.
2. Open the repository with your coding agent. Keep your FERRUM repository separate; link it only for optional integration after inspecting its actual interface.
3. Paste the first prompt below. Do not request every phase in one session.
4. Make small commits after each verified task; do not publish until you approve.

## First prompt (copy as one block)

```text
Read AGENTS.md, IMPLEMENTATION.md and START_HERE.md completely. You are my engineering tutor and implementation agent. I am learning Rust, CUDA, GPU architecture and AI systems from the beginning.

Implement ONLY P00-T01, P00-T02 and P00-T03. Before any code, teach me what KERNELX does, how GPU kernels differ from normal CPU functions, what the CUDA driver/compiler/runtime do, and why we separate a trusted Rust controller from CUDA workers. Use short technical English, concrete examples and diagrams.

Create the required lesson documents before coding. Inspect my actual repository and hardware. Check available GPU, CUDA, Rust and compiler support; do not assume a particular compute capability. Scaffold the modular Cargo workspace, CPU-safe doctor, typed errors, schema/evidence tracking, threat model, and CI checks.

Run real checks. Record actual outputs, mark unavailable GPU checks BLOCKED, update learning index and STATUS.md. Explain every important implementation change with file paths and symbols. Stop at P00 gate.

Do NOT install drivers, edit global configs, download large dependencies/assets, send source to external LLMs, spend money, run untrusted generated GPU code or publish without my approval. Do not fabricate metrics. Give me an exercise and five interview questions. Wait for my explicit approval before P01.
```

## Continuation prompt

```text
Read AGENTS.md, IMPLEMENTATION.md, docs/STATUS.md and docs/learning/INDEX.md. Continue only the next unfinished task in the approved phase. Follow the teaching contract: explain the concepts before coding, implement and test a small vertical slice, document real code and actual results, update the index and stop at the next phase gate. Do not skip failed checks or use a mock GPU result as real data. Include a hands-on exercise and quiz. Ask me if a new permission, toolchain or external provider is required.
```

## Study routine

- Read the lesson before code changes. Predict the worked example.
- Inspect the actual diff and manually trace one input through Rust and CUDA.
- Run the tests and one benchmark yourself. Identify device timing vs end-to-end timing.
- Explain each subsystem in your own words. Complete the exercise and only then read the interview answers.
- Keep an engineering journal in docs/learning; use measured results and explain negative outcomes.
- Prioritize P00–P07 plus P12. Experimental phases are optional. Do not build a dashboard before the trusted optimizer works.

## First milestone

A reviewed vector-add kernel runs from a Rust host and produces correct results on the actual GPU. A local GPU benchmark records real data. The learning documents explain indexing, bounds, memory transfer, synchronization and numerical checks. If GPU support is missing, the initial environment and CPU tests can be verified, but the GPU milestone remains blocked.

## Flagship demo

Choose a supported softmax or RMSNorm workload. Run a fixed baseline. Search legal CUDA kernel variants offline. Reject wrong candidates. Re-evaluate the best on held-out inputs. Export a verified kernel or report that the baseline remains better. Explain the GPU bottleneck and show raw timing samples. Later, test an optional native Rust GPU backend or LLM-assisted mutation experiment.
