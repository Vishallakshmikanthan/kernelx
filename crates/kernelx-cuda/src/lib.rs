//! Narrow audited CUDA Driver API and NVRTC runtime for KERNELX.
//!
//! This crate dynamically loads `nvcuda.dll` / `libcuda.so` and `nvrtc64_*.dll` / `libnvrtc.so`
//! at runtime so CPU-only builds and CI checks compile and run cleanly with zero CUDA link
//! dependencies, while CUDA-capable machines execute real reviewed GPU kernels.

pub mod ffi;
pub mod runtime;

pub use runtime::{
    compile_cuda_for_device, run_vector_add_f32, AllocationBudget, CompiledBinaryKind, CudaBuffer,
    CudaContext, CudaDeviceInfo, CudaEvent, CudaFunction, CudaModule, CudaStream,
    NvrtcCompiledArtifact,
};
