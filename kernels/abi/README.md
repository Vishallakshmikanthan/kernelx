# KERNELX <-> FERRUM Versioned Binary Dispatch ABI (`kernelx_ferrum_abi_v1`)

This directory documents the explicit, versioned Application Binary Interface (ABI) contract between **KERNELX** (producer of verified GPU kernel bundles) and optional downstream runtimes such as **FERRUM** (consumer executing LLM inference).

## Design Principles

1. **Zero implicit assumptions:** KERNELX never guesses FERRUM's internal C/Rust struct layout. Every exported bundle carries a self-describing `manifest.json` pinned to `abi_version = "kernelx_ferrum_abi_v1"` and `schema_version = 1`.
2. **Fail-closed integrity:** Consumers MUST verify both `source_sha256` (`kernel.cu`) and `binary_sha256` (`kernel.cubin` / `kernel.ptx`) before calling `cuModuleLoadData`. Any mismatch returns `KernelxError::DigestMismatch`.
3. **Clean baseline fallback:** If `runtime_arch != manifest.target_arch`, `dtype ∉ supported_dtypes`, or `(rows, cols)` violates `launch_contract`, the consumer MUST return `ConsumerDispatch::FallbackRequired` and execute its trusted baseline rather than silently launching an incompatible binary.

## Frozen C Kernel Signatures (`extern "C" __global__`)

| Operator | Symbol | Exact Argument ABI |
|---|---|---|
| `rms_norm` | `rmsnorm_rowwise_f32` | `(const float* x, const float* w, float* y, unsigned int rows, unsigned int cols, float eps)` |
| `softmax` | `softmax_rowwise_f32` | `(const float* x, float* y, unsigned int rows, unsigned int cols)` |
| `fused_residual_rmsnorm` | `fused_residual_rmsnorm_f32` | `(const float* x, const float* residual, const float* w, float* sum_out, float* norm_out, unsigned int rows, unsigned int cols, float eps)` |
| `vector_add` | `vector_add_f32` | `(const float* a, const float* b, float* c, unsigned long long n)` |

## Consumer Flow (`kernelx_export::load_and_verify_bundle`)

1. Read `manifest.json`, verify `schema_version == 1` and `abi_version == "kernelx_ferrum_abi_v1"`.
2. Read `kernel.cu` and `kernel.cubin`, verify SHA-256 digests fail-closed.
3. Compare `target_arch`, `supported_dtypes`, and `(rows, cols)` against `launch_contract`.
4. If compatible, load `binary_bytes` via `cuModuleLoadData`, look up `entry_symbol`, and launch with `launch_dims`. Otherwise fall back to trusted baseline.
