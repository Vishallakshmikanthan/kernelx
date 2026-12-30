//! Narrow, audited dynamic-loading FFI bindings for CUDA Driver API and NVRTC.
//!
//! This module is the ONLY place in `kernelx-cuda` (besides `cublas.rs`) that permits
//! `unsafe` code. Every `unsafe` block carries an explicit `// SAFETY:` proof comment
//! documenting invariants (ADR-0002, AGENTS.md Section 5).

#![allow(unsafe_code)]
#![allow(clippy::too_many_arguments)]

use kernelx_core::{KernelxError, Result};
use libloading::Library;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::path::Path;

pub type CuResult = c_int;
pub type CuDevice = c_int;
pub type CuContext = *mut c_void;
pub type CuModule = *mut c_void;
pub type CuFunction = *mut c_void;
pub type CuStream = *mut c_void;
pub type CuEvent = *mut c_void;
pub type CuDevicePtr = u64;

pub const CUDA_SUCCESS: CuResult = 0;

// Verified from CUDA 13.5 cuda.h CUdevice_attribute enum:
pub const CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK: c_int = 1;
pub const CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X: c_int = 5;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK: c_int = 8;
pub const CU_DEVICE_ATTRIBUTE_WARP_SIZE: c_int = 10;
pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;

pub type NvrtcResult = c_int;
pub type NvrtcProgram = *mut c_void;
pub const NVRTC_SUCCESS: NvrtcResult = 0;

/// Dynamically loaded CUDA Driver API function table (`nvcuda.dll` / `libcuda.so`).
pub struct CudaDriverApi {
    // Keep the loaded shared library alive for the full lifetime of all function pointers below.
    _lib: Library,
    pub cu_init: unsafe extern "system" fn(c_uint) -> CuResult,
    pub cu_device_get_count: unsafe extern "system" fn(*mut c_int) -> CuResult,
    pub cu_device_get: unsafe extern "system" fn(*mut CuDevice, c_int) -> CuResult,
    pub cu_device_get_name: unsafe extern "system" fn(*mut c_char, c_int, CuDevice) -> CuResult,
    pub cu_device_get_attribute: unsafe extern "system" fn(*mut c_int, c_int, CuDevice) -> CuResult,
    pub cu_device_primary_ctx_retain:
        unsafe extern "system" fn(*mut CuContext, CuDevice) -> CuResult,
    pub cu_device_primary_ctx_release: unsafe extern "system" fn(CuDevice) -> CuResult,
    pub cu_ctx_set_current: unsafe extern "system" fn(CuContext) -> CuResult,
    pub cu_ctx_synchronize: unsafe extern "system" fn() -> CuResult,
    pub cu_mem_get_info: unsafe extern "system" fn(*mut usize, *mut usize) -> CuResult,
    pub cu_mem_alloc: unsafe extern "system" fn(*mut CuDevicePtr, usize) -> CuResult,
    pub cu_mem_free: unsafe extern "system" fn(CuDevicePtr) -> CuResult,
    pub cu_memcpy_h_to_d: unsafe extern "system" fn(CuDevicePtr, *const c_void, usize) -> CuResult,
    pub cu_memcpy_d_to_h: unsafe extern "system" fn(*mut c_void, CuDevicePtr, usize) -> CuResult,
    pub cu_memcpy_h_to_d_async:
        unsafe extern "system" fn(CuDevicePtr, *const c_void, usize, CuStream) -> CuResult,
    pub cu_memcpy_d_to_h_async:
        unsafe extern "system" fn(*mut c_void, CuDevicePtr, usize, CuStream) -> CuResult,
    pub cu_module_load_data: unsafe extern "system" fn(*mut CuModule, *const c_void) -> CuResult,
    pub cu_module_unload: unsafe extern "system" fn(CuModule) -> CuResult,
    pub cu_module_get_function:
        unsafe extern "system" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult,
    pub cu_launch_kernel: unsafe extern "system" fn(
        CuFunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CuStream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CuResult,
    pub cu_stream_create: unsafe extern "system" fn(*mut CuStream, c_uint) -> CuResult,
    pub cu_stream_destroy: unsafe extern "system" fn(CuStream) -> CuResult,
    pub cu_stream_synchronize: unsafe extern "system" fn(CuStream) -> CuResult,
    pub cu_event_create: unsafe extern "system" fn(*mut CuEvent, c_uint) -> CuResult,
    pub cu_event_destroy: unsafe extern "system" fn(CuEvent) -> CuResult,
    pub cu_event_record: unsafe extern "system" fn(CuEvent, CuStream) -> CuResult,
    pub cu_event_synchronize: unsafe extern "system" fn(CuEvent) -> CuResult,
    pub cu_event_elapsed_time: unsafe extern "system" fn(*mut f32, CuEvent, CuEvent) -> CuResult,
    pub cu_get_error_name: unsafe extern "system" fn(CuResult, *mut *const c_char) -> CuResult,
    pub cu_get_error_string: unsafe extern "system" fn(CuResult, *mut *const c_char) -> CuResult,
}

impl std::fmt::Debug for CudaDriverApi {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaDriverApi")
            .field("loaded", &true)
            .finish()
    }
}

unsafe fn load_sym<T: Copy>(lib: &Library, name: &[u8]) -> Result<T> {
    // SAFETY: Caller guarantees `T` matches the exact C ABI signature of `name` from `cuda.h` /
    // `nvrtc.h`, and the returned raw function pointer is never used after `lib` is dropped.
    let sym = unsafe { lib.get::<T>(name) }.map_err(|e| KernelxError::Blocked {
        capability: "cuda_ffi_symbol".to_string(),
        reason: format!(
            "failed to resolve symbol {}: {e}",
            String::from_utf8_lossy(name)
        ),
    })?;
    Ok(*sym)
}

impl CudaDriverApi {
    /// Dynamically loads the platform CUDA Driver library (`nvcuda.dll` or `libcuda.so.1`).
    pub fn load() -> Result<Self> {
        let candidates: &[&str] = if cfg!(target_os = "windows") {
            &["nvcuda.dll", r"C:\Windows\System32\nvcuda.dll"]
        } else {
            &["libcuda.so.1", "libcuda.so"]
        };

        let mut last_err = String::new();
        let mut loaded = None;
        for name in candidates {
            // SAFETY: Loading the standard system NVIDIA CUDA Driver shared library is read-only
            // with respect to disk and invokes standard OS loader entry points.
            match unsafe { Library::new(*name) } {
                Ok(lib) => {
                    loaded = Some(lib);
                    break;
                }
                Err(e) => last_err = format!("{name}: {e}"),
            }
        }
        let lib = loaded.ok_or_else(|| KernelxError::Blocked {
            capability: "cuda_driver".to_string(),
            reason: format!("CUDA driver library unavailable ({last_err})"),
        })?;

        // SAFETY: Every symbol name and function pointer type matches CUDA Driver API `cuda.h`
        // (verified against installed CUDA 13.5 headers), and `_lib` is stored inside `Self`
        // so all pointers remain valid for `Self`'s lifetime.
        let api = unsafe {
            Self {
                cu_init: load_sym(&lib, b"cuInit\0")?,
                cu_device_get_count: load_sym(&lib, b"cuDeviceGetCount\0")?,
                cu_device_get: load_sym(&lib, b"cuDeviceGet\0")?,
                cu_device_get_name: load_sym(&lib, b"cuDeviceGetName\0")?,
                cu_device_get_attribute: load_sym(&lib, b"cuDeviceGetAttribute\0")?,
                cu_device_primary_ctx_retain: load_sym(&lib, b"cuDevicePrimaryCtxRetain\0")?,
                cu_device_primary_ctx_release: load_sym(&lib, b"cuDevicePrimaryCtxRelease_v2\0")
                    .or_else(|_| load_sym(&lib, b"cuDevicePrimaryCtxRelease\0"))?,
                cu_ctx_set_current: load_sym(&lib, b"cuCtxSetCurrent\0")?,
                cu_ctx_synchronize: load_sym(&lib, b"cuCtxSynchronize\0")?,
                cu_mem_get_info: load_sym(&lib, b"cuMemGetInfo_v2\0")?,
                cu_mem_alloc: load_sym(&lib, b"cuMemAlloc_v2\0")?,
                cu_mem_free: load_sym(&lib, b"cuMemFree_v2\0")?,
                cu_memcpy_h_to_d: load_sym(&lib, b"cuMemcpyHtoD_v2\0")?,
                cu_memcpy_d_to_h: load_sym(&lib, b"cuMemcpyDtoH_v2\0")?,
                cu_memcpy_h_to_d_async: load_sym(&lib, b"cuMemcpyHtoDAsync_v2\0")?,
                cu_memcpy_d_to_h_async: load_sym(&lib, b"cuMemcpyDtoHAsync_v2\0")?,
                cu_module_load_data: load_sym(&lib, b"cuModuleLoadData\0")?,
                cu_module_unload: load_sym(&lib, b"cuModuleUnload\0")?,
                cu_module_get_function: load_sym(&lib, b"cuModuleGetFunction\0")?,
                cu_launch_kernel: load_sym(&lib, b"cuLaunchKernel\0")?,
                cu_stream_create: load_sym(&lib, b"cuStreamCreate\0")?,
                cu_stream_destroy: load_sym(&lib, b"cuStreamDestroy_v2\0")?,
                cu_stream_synchronize: load_sym(&lib, b"cuStreamSynchronize\0")?,
                cu_event_create: load_sym(&lib, b"cuEventCreate\0")?,
                cu_event_destroy: load_sym(&lib, b"cuEventDestroy_v2\0")?,
                cu_event_record: load_sym(&lib, b"cuEventRecord\0")?,
                cu_event_synchronize: load_sym(&lib, b"cuEventSynchronize\0")?,
                cu_event_elapsed_time: load_sym(&lib, b"cuEventElapsedTime\0")?,
                cu_get_error_name: load_sym(&lib, b"cuGetErrorName\0")?,
                cu_get_error_string: load_sym(&lib, b"cuGetErrorString\0")?,
                _lib: lib,
            }
        };

        // SAFETY: `cuInit(0)` initializes the CUDA Driver API (idempotent per CUDA spec).
        let init_res = unsafe { (api.cu_init)(0) };
        api.check(init_res, "cuInit")?;
        Ok(api)
    }

    /// Maps a raw `CUresult` into `Result<()>` with human-readable CUDA error name and string.
    pub fn check(&self, code: CuResult, op: &str) -> Result<()> {
        if code == CUDA_SUCCESS {
            return Ok(());
        }
        let name = self.error_name(code);
        let desc = self.error_string(code);
        Err(KernelxError::Blocked {
            capability: format!("cuda:{op}"),
            reason: format!("{name} (code {code}): {desc}"),
        })
    }

    fn error_name(&self, code: CuResult) -> String {
        let mut ptr: *const c_char = std::ptr::null();
        // SAFETY: `ptr` is a valid stack slot; CUDA writes a static null-terminated string pointer.
        let rc = unsafe { (self.cu_get_error_name)(code, &raw mut ptr) };
        if rc == CUDA_SUCCESS && !ptr.is_null() {
            // SAFETY: CUDA guarantees the returned error name pointer is a valid static C string.
            unsafe { CStr::from_ptr(ptr) }
                .to_string_lossy()
                .into_owned()
        } else {
            format!("CUDA_ERROR_{code}")
        }
    }

    fn error_string(&self, code: CuResult) -> String {
        let mut ptr: *const c_char = std::ptr::null();
        // SAFETY: `ptr` is a valid stack slot; CUDA writes a static null-terminated string pointer.
        let rc = unsafe { (self.cu_get_error_string)(code, &raw mut ptr) };
        if rc == CUDA_SUCCESS && !ptr.is_null() {
            // SAFETY: CUDA guarantees the returned error string pointer is a valid static C string.
            unsafe { CStr::from_ptr(ptr) }
                .to_string_lossy()
                .into_owned()
        } else {
            "unknown CUDA driver error".to_string()
        }
    }
}

/// Dynamically loaded NVRTC runtime compiler API (`nvrtc64_*.dll` / `libnvrtc.so`).
pub struct NvrtcApi {
    _lib: Library,
    pub nvrtc_version: unsafe extern "C" fn(*mut c_int, *mut c_int) -> NvrtcResult,
    pub nvrtc_get_error_string: unsafe extern "C" fn(NvrtcResult) -> *const c_char,
    pub nvrtc_create_program: unsafe extern "C" fn(
        *mut NvrtcProgram,
        *const c_char,
        *const c_char,
        c_int,
        *const *const c_char,
        *const *const c_char,
    ) -> NvrtcResult,
    pub nvrtc_destroy_program: unsafe extern "C" fn(*mut NvrtcProgram) -> NvrtcResult,
    pub nvrtc_compile_program:
        unsafe extern "C" fn(NvrtcProgram, c_int, *const *const c_char) -> NvrtcResult,
    pub nvrtc_get_program_log_size: unsafe extern "C" fn(NvrtcProgram, *mut usize) -> NvrtcResult,
    pub nvrtc_get_program_log: unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> NvrtcResult,
    pub nvrtc_get_ptx_size: unsafe extern "C" fn(NvrtcProgram, *mut usize) -> NvrtcResult,
    pub nvrtc_get_ptx: unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> NvrtcResult,
    pub nvrtc_get_cubin_size: Option<unsafe extern "C" fn(NvrtcProgram, *mut usize) -> NvrtcResult>,
    pub nvrtc_get_cubin: Option<unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> NvrtcResult>,
}

impl std::fmt::Debug for NvrtcApi {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NvrtcApi").field("loaded", &true).finish()
    }
}

fn discover_nvrtc_library_candidates() -> Vec<String> {
    let mut paths = Vec::new();
    if let Ok(cuda_path) = std::env::var("CUDA_PATH") {
        let root = cuda_path.trim_end_matches(['/', '\\']);
        for sub in ["bin\\x64", "bin", "lib64"] {
            let dir = Path::new(root).join(sub);
            if let Ok(entries) = std::fs::read_dir(&dir) {
                let mut found: Vec<String> = entries
                    .filter_map(std::result::Result::ok)
                    .filter_map(|e| {
                        let name = e.file_name().into_string().ok()?;
                        let lower = name.to_ascii_lowercase();
                        if (lower.starts_with("nvrtc64_")
                            && Path::new(&lower)
                                .extension()
                                .is_some_and(|ext| ext.eq_ignore_ascii_case("dll")))
                            || lower.starts_with("libnvrtc.so")
                        {
                            Some(e.path().to_string_lossy().into_owned())
                        } else {
                            None
                        }
                    })
                    .collect();
                found.sort();
                paths.extend(found);
            }
        }
    }
    if cfg!(target_os = "windows") {
        paths.extend(
            [
                "nvrtc64_130_0.dll",
                "nvrtc64_120_0.dll",
                "nvrtc64_121_0.dll",
                "nvrtc64_122_0.dll",
            ]
            .into_iter()
            .map(ToOwned::to_owned),
        );
    } else {
        paths.extend(
            ["libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so"]
                .into_iter()
                .map(ToOwned::to_owned),
        );
    }
    paths
}

impl NvrtcApi {
    /// Dynamically loads the NVIDIA NVRTC library from `CUDA_PATH` or standard loader paths.
    pub fn load() -> Result<Self> {
        let candidates = discover_nvrtc_library_candidates();
        let mut last_err = String::new();
        let mut loaded = None;
        for cand in &candidates {
            // SAFETY: Loading NVIDIA's NVRTC shared library uses standard OS dynamic loading.
            match unsafe { Library::new(cand) } {
                Ok(lib) => {
                    loaded = Some(lib);
                    break;
                }
                Err(e) => last_err = format!("{cand}: {e}"),
            }
        }
        let lib = loaded.ok_or_else(|| KernelxError::Blocked {
            capability: "nvrtc".to_string(),
            reason: format!("NVRTC shared library unavailable ({last_err})"),
        })?;

        // SAFETY: Every symbol matches `nvrtc.h` C ABI signatures and `_lib` outlives all pointers.
        unsafe {
            Ok(Self {
                nvrtc_version: load_sym(&lib, b"nvrtcVersion\0")?,
                nvrtc_get_error_string: load_sym(&lib, b"nvrtcGetErrorString\0")?,
                nvrtc_create_program: load_sym(&lib, b"nvrtcCreateProgram\0")?,
                nvrtc_destroy_program: load_sym(&lib, b"nvrtcDestroyProgram\0")?,
                nvrtc_compile_program: load_sym(&lib, b"nvrtcCompileProgram\0")?,
                nvrtc_get_program_log_size: load_sym(&lib, b"nvrtcGetProgramLogSize\0")?,
                nvrtc_get_program_log: load_sym(&lib, b"nvrtcGetProgramLog\0")?,
                nvrtc_get_ptx_size: load_sym(&lib, b"nvrtcGetPTXSize\0")?,
                nvrtc_get_ptx: load_sym(&lib, b"nvrtcGetPTX\0")?,
                nvrtc_get_cubin_size: load_sym(&lib, b"nvrtcGetCUBINSize\0").ok(),
                nvrtc_get_cubin: load_sym(&lib, b"nvrtcGetCUBIN\0").ok(),
                _lib: lib,
            })
        }
    }

    pub fn version(&self) -> Result<(i32, i32)> {
        let mut major: c_int = 0;
        let mut minor: c_int = 0;
        // SAFETY: `major` and `minor` are valid writable stack pointers.
        let rc = unsafe { (self.nvrtc_version)(&raw mut major, &raw mut minor) };
        self.check(rc, "nvrtcVersion")?;
        Ok((major, minor))
    }

    pub fn check(&self, code: NvrtcResult, op: &str) -> Result<()> {
        if code == NVRTC_SUCCESS {
            return Ok(());
        }
        // SAFETY: `nvrtcGetErrorString` returns a static null-terminated ASCII string.
        let ptr = unsafe { (self.nvrtc_get_error_string)(code) };
        let msg = if ptr.is_null() {
            format!("NVRTC_ERROR_{code}")
        } else {
            // SAFETY: Non-null static C string from NVRTC.
            unsafe { CStr::from_ptr(ptr) }
                .to_string_lossy()
                .into_owned()
        };
        Err(KernelxError::Blocked {
            capability: format!("nvrtc:{op}"),
            reason: format!("{msg} (code {code})"),
        })
    }
}
