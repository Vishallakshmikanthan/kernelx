//! Narrow audited CUDA Driver API and NVRTC runtime for KERNELX.
//!
//! This crate dynamically loads `nvcuda.dll` / `libcuda.so` and `nvrtc64_*.dll` / `libnvrtc.so`
//! at runtime so CPU-only builds and CI checks compile and run cleanly with zero CUDA link
//! dependencies, while CUDA-capable machines execute real reviewed GPU kernels.

pub mod baselines;
pub mod cublas;
pub mod ffi;
pub mod runtime;

pub use baselines::{
    launch_dequant_int4_raw, launch_dequant_int8_raw, launch_flash_attention_small_raw,
    launch_fused_residual_rmsnorm_raw, launch_rmsnorm_raw, launch_softmax_raw,
    launch_tiled_sgemm_raw, launch_vector_add_raw, run_fused_elementwise_f32,
    run_rmsnorm_rowwise_f32, run_softmax_rowwise_f32, run_swiglu_f32, RmsNormLaunchConfig,
};
pub use cublas::{CublasHandle, GemmDims};
pub use runtime::{
    compile_cuda_for_device, run_vector_add_f32, AllocationBudget, CompiledBinaryKind, CudaBuffer,
    CudaContext, CudaDeviceInfo, CudaEvent, CudaFunction, CudaModule, CudaStream,
    NvrtcCompiledArtifact,
};
