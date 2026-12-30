//! Safe RAII CUDA host runtime abstractions built atop the narrow audited FFI module.
//!
//! Every device allocation, transfer, stream, event, module, and kernel launch enforces:
//! - Checked byte-count arithmetic and live `ResourceLimits` VRAM budgeting.
//! - Live device-capability launch validation (`max_threads_per_block`, `max_shared_memory`).
//! - Explicit synchronization before host reads or buffer reclamation.

#![allow(unsafe_code)]

use crate::ffi::{
    CuContext, CuDevice, CuDevicePtr, CuEvent, CuFunction, CuModule, CuStream, CudaDriverApi,
    NvrtcApi, NvrtcProgram, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, CU_DEVICE_ATTRIBUTE_WARP_SIZE, NVRTC_SUCCESS,
};
use kernelx_core::{KernelxError, LaunchDims, ResourceLimits, Result};
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::marker::PhantomData;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

/// Dynamically queried CUDA device properties (never hardcoded).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudaDeviceInfo {
    pub ordinal: i32,
    pub name: String,
    pub compute_capability: (i32, i32),
    pub warp_size: i32,
    pub multiprocessor_count: i32,
    pub max_threads_per_block: u32,
    pub max_shared_mem_per_block_bytes: u32,
    pub max_grid_dim_x: u32,
    pub total_vram_bytes: usize,
    pub free_vram_bytes: usize,
}

impl CudaDeviceInfo {
    /// Returns the `sm_XY` architecture tag (for example, `sm_120`).
    #[must_use]
    pub fn sm_arch(&self) -> String {
        format!(
            "sm_{}{}",
            self.compute_capability.0, self.compute_capability.1
        )
    }

    /// Returns the `compute_XY` virtual architecture tag (for example, `compute_120`).
    #[must_use]
    pub fn compute_arch(&self) -> String {
        format!(
            "compute_{}{}",
            self.compute_capability.0, self.compute_capability.1
        )
    }
}

/// Output artifact format produced by NVRTC compilation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompiledBinaryKind {
    Cubin,
    Ptx,
}

/// Result of compiling CUDA C++ source via NVRTC.
#[derive(Debug, Clone)]
pub struct NvrtcCompiledArtifact {
    pub kind: CompiledBinaryKind,
    pub target_arch: String,
    pub nvrtc_version: (i32, i32),
    pub image: Vec<u8>,
    pub log: String,
}

/// Pure checked allocation budget tracker (testable on CPU-only hosts without a GPU).
#[derive(Debug)]
pub struct AllocationBudget {
    max_bytes: u64,
    allocated_bytes: AtomicU64,
}

impl AllocationBudget {
    #[must_use]
    pub const fn new(max_bytes: u64) -> Self {
        Self {
            max_bytes,
            allocated_bytes: AtomicU64::new(0),
        }
    }

    /// Atomically reserves `bytes` against `max_bytes`, failing closed on overflow or cap exceed.
    pub fn try_reserve(&self, bytes: u64) -> Result<()> {
        let mut current = self.allocated_bytes.load(Ordering::Acquire);
        loop {
            let next = current
                .checked_add(bytes)
                .ok_or(KernelxError::ArithmeticOverflow {
                    operation: "cuda_budget_reserve",
                })?;
            if next > self.max_bytes {
                return Err(KernelxError::LimitExceeded {
                    resource: "device_memory_bytes",
                    requested: next,
                    limit: self.max_bytes,
                });
            }
            match self.allocated_bytes.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Ok(()),
                Err(observed) => current = observed,
            }
        }
    }

    /// Releases previously reserved bytes back to the budget.
    pub fn release(&self, bytes: u64) {
        self.allocated_bytes.fetch_sub(bytes, Ordering::AcqRel);
    }

    #[must_use]
    pub fn allocated_bytes(&self) -> u64 {
        self.allocated_bytes.load(Ordering::Acquire)
    }

    #[must_use]
    pub const fn max_bytes(&self) -> u64 {
        self.max_bytes
    }
}

/// Owns a retained CUDA primary context, queried hardware limits, and live VRAM budget.
#[derive(Debug)]
pub struct CudaContext {
    api: Rc<CudaDriverApi>,
    device: CuDevice,
    ctx: CuContext,
    info: CudaDeviceInfo,
    limits: ResourceLimits,
    budget: Rc<AllocationBudget>,
}

impl CudaContext {
    /// Initializes the CUDA Driver API and retains the primary context on GPU `ordinal`.
    ///
    /// Returns [`Rc<CudaContext>`] (`!Send`, `!Sync`) intentionally so all CUDA operations
    /// remain statically confined to one dedicated GPU-owner thread.
    pub fn new(ordinal: i32, limits: ResourceLimits) -> Result<Rc<Self>> {
        let api = Rc::new(CudaDriverApi::load()?);
        let mut count: c_int = 0;
        // SAFETY: `count` is a valid stack pointer and `cuInit` succeeded in `CudaDriverApi::load`.
        let rc = unsafe { (api.cu_device_get_count)(&raw mut count) };
        api.check(rc, "cuDeviceGetCount")?;
        if count <= 0 || ordinal < 0 || ordinal >= count {
            return Err(KernelxError::Blocked {
                capability: "cuda_device".to_string(),
                reason: format!("requested GPU ordinal {ordinal}, but {count} CUDA devices exist"),
            });
        }

        let mut device: CuDevice = 0;
        // SAFETY: `ordinal` is bounds-checked against `0..count`.
        api.check(
            unsafe { (api.cu_device_get)(&raw mut device, ordinal) },
            "cuDeviceGet",
        )?;

        let mut name_buf: [c_char; 256] = [0; 256];
        // SAFETY: `name_buf` is a 256-byte writable buffer; CUDA writes a null-terminated name.
        api.check(
            unsafe { (api.cu_device_get_name)(name_buf.as_mut_ptr(), 256, device) },
            "cuDeviceGetName",
        )?;
        // SAFETY: CUDA null-terminates `name_buf` within 256 bytes on `CUDA_SUCCESS`.
        let name = unsafe { CStr::from_ptr(name_buf.as_ptr()) }
            .to_string_lossy()
            .into_owned();

        let attr = |code: c_int| -> Result<i32> {
            let mut val: c_int = 0;
            // SAFETY: `val` is a valid stack pointer and `device` is a valid `CUdevice`.
            api.check(
                unsafe { (api.cu_device_get_attribute)(&raw mut val, code, device) },
                "cuDeviceGetAttribute",
            )?;
            Ok(val)
        };

        let cc_major = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?;
        let cc_minor = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?;
        let warp_size = attr(CU_DEVICE_ATTRIBUTE_WARP_SIZE)?;
        let sm_count = attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?;
        let max_threads =
            u32::try_from(attr(CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK)?).unwrap_or(1024);
        let max_smem = u32::try_from(attr(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)?)
            .unwrap_or(48 * 1024);
        let max_grid_x = u32::try_from(attr(CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X)?).unwrap_or(65_535);

        let mut ctx: CuContext = std::ptr::null_mut();
        // SAFETY: Retains the primary context for valid `device`; released in `Drop`.
        api.check(
            unsafe { (api.cu_device_primary_ctx_retain)(&raw mut ctx, device) },
            "cuDevicePrimaryCtxRetain",
        )?;
        // SAFETY: Binds our retained primary context to the current host thread.
        api.check(unsafe { (api.cu_ctx_set_current)(ctx) }, "cuCtxSetCurrent")?;

        let mut free_vram = 0_usize;
        let mut total_vram = 0_usize;
        // SAFETY: Context is current; `free_vram` and `total_vram` are valid writable pointers.
        api.check(
            unsafe { (api.cu_mem_get_info)(&raw mut free_vram, &raw mut total_vram) },
            "cuMemGetInfo",
        )?;

        let info = CudaDeviceInfo {
            ordinal,
            name,
            compute_capability: (cc_major, cc_minor),
            warp_size,
            multiprocessor_count: sm_count,
            max_threads_per_block: max_threads,
            max_shared_mem_per_block_bytes: max_smem,
            max_grid_dim_x: max_grid_x,
            total_vram_bytes: total_vram,
            free_vram_bytes: free_vram,
        };

        let effective_limits = ResourceLimits {
            max_threads_per_block: limits.max_threads_per_block.min(max_threads),
            max_shared_mem_per_block_bytes: limits.max_shared_mem_per_block_bytes.min(max_smem),
            max_grid_dim_x: limits.max_grid_dim_x.min(max_grid_x),
            ..limits
        };

        let budget = Rc::new(AllocationBudget::new(
            effective_limits.max_device_memory_bytes,
        ));

        Ok(Rc::new(Self {
            api,
            device,
            ctx,
            info,
            limits: effective_limits,
            budget,
        }))
    }

    pub fn make_current(&self) -> Result<()> {
        // SAFETY: `self.ctx` is a retained primary context valid for the lifetime of `self`.
        self.api.check(
            unsafe { (self.api.cu_ctx_set_current)(self.ctx) },
            "cuCtxSetCurrent",
        )
    }

    pub fn synchronize(&self) -> Result<()> {
        self.make_current()?;
        // SAFETY: Context is current on this thread; waits for all pending GPU work.
        self.api.check(
            unsafe { (self.api.cu_ctx_synchronize)() },
            "cuCtxSynchronize",
        )
    }

    #[must_use]
    pub fn device_info(&self) -> &CudaDeviceInfo {
        &self.info
    }

    #[must_use]
    pub const fn limits(&self) -> &ResourceLimits {
        &self.limits
    }

    #[must_use]
    pub fn allocated_bytes(&self) -> u64 {
        self.budget.allocated_bytes()
    }

    pub(crate) fn api(&self) -> &CudaDriverApi {
        &self.api
    }
}

impl Drop for CudaContext {
    fn drop(&mut self) {
        // SAFETY: Synchronize pending operations and release the primary context retained in `new`.
        // Errors during drop cannot panic safely; best-effort cleanup matches RAII discipline.
        unsafe {
            let _ = (self.api.cu_ctx_set_current)(self.ctx);
            let _ = (self.api.cu_ctx_synchronize)();
            let _ = (self.api.cu_device_primary_ctx_release)(self.device);
        }
    }
}

/// RAII CUDA stream owning an execution queue on its parent [`CudaContext`].
#[derive(Debug)]
pub struct CudaStream {
    ctx: Rc<CudaContext>,
    raw: CuStream,
}

impl CudaStream {
    pub fn new(ctx: Rc<CudaContext>) -> Result<Self> {
        ctx.make_current()?;
        let mut raw: CuStream = std::ptr::null_mut();
        // SAFETY: Context is current; `CU_STREAM_DEFAULT = 0`; handle freed in `Drop`.
        ctx.api().check(
            unsafe { (ctx.api().cu_stream_create)(&raw mut raw, 0) },
            "cuStreamCreate",
        )?;
        Ok(Self { ctx, raw })
    }

    pub fn synchronize(&self) -> Result<()> {
        self.ctx.make_current()?;
        // SAFETY: `self.raw` is a live stream owned by `self` on the current context.
        self.ctx.api().check(
            unsafe { (self.ctx.api().cu_stream_synchronize)(self.raw) },
            "cuStreamSynchronize",
        )
    }

    #[must_use]
    pub fn raw(&self) -> CuStream {
        self.raw
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        // SAFETY: Synchronize and destroy our owned CUDA stream before parent `CudaContext` drops.
        unsafe {
            let _ = self.ctx.make_current();
            let _ = (self.ctx.api().cu_stream_synchronize)(self.raw);
            let _ = (self.ctx.api().cu_stream_destroy)(self.raw);
        }
    }
}

/// RAII CUDA event used both as an asynchronous completion fence and trusted device timer.
#[derive(Debug)]
pub struct CudaEvent {
    ctx: Rc<CudaContext>,
    raw: CuEvent,
}

impl CudaEvent {
    pub fn new(ctx: Rc<CudaContext>) -> Result<Self> {
        ctx.make_current()?;
        let mut raw: CuEvent = std::ptr::null_mut();
        // SAFETY: Context is current; `CU_EVENT_DEFAULT = 0` enables timing; freed in `Drop`.
        ctx.api().check(
            unsafe { (ctx.api().cu_event_create)(&raw mut raw, 0) },
            "cuEventCreate",
        )?;
        Ok(Self { ctx, raw })
    }

    pub fn record(&self, stream: &CudaStream) -> Result<()> {
        self.ctx.make_current()?;
        // SAFETY: Both `self.raw` and `stream.raw` are live handles belonging to the same context.
        self.ctx.api().check(
            unsafe { (self.ctx.api().cu_event_record)(self.raw, stream.raw()) },
            "cuEventRecord",
        )
    }

    pub fn synchronize(&self) -> Result<()> {
        self.ctx.make_current()?;
        // SAFETY: Blocks host thread until all work prior to `self.raw` in its stream completes.
        self.ctx.api().check(
            unsafe { (self.ctx.api().cu_event_synchronize)(self.raw) },
            "cuEventSynchronize",
        )
    }

    /// Computes elapsed GPU device time in milliseconds between `start` and `self`.
    pub fn elapsed_ms_since(&self, start: &Self) -> Result<f32> {
        self.ctx.make_current()?;
        let mut ms = 0.0_f32;
        // SAFETY: Caller synchronized both events; `ms` is a valid stack slot.
        self.ctx.api().check(
            unsafe { (self.ctx.api().cu_event_elapsed_time)(&raw mut ms, start.raw, self.raw) },
            "cuEventElapsedTime",
        )?;
        Ok(ms)
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        // SAFETY: Destroys our owned CUDA event while parent `CudaContext` is still alive.
        unsafe {
            let _ = self.ctx.make_current();
            let _ = (self.ctx.api().cu_event_destroy)(self.raw);
        }
    }
}

/// Typed RAII GPU device memory buffer enforcing checked sizing, budget caps, and safe drop.
#[derive(Debug)]
pub struct CudaBuffer<T: Copy> {
    ctx: Rc<CudaContext>,
    ptr: CuDevicePtr,
    len: usize,
    byte_len: u64,
    _marker: PhantomData<T>,
}

impl<T: Copy> CudaBuffer<T> {
    /// Allocates `len` elements of `T` in device VRAM, enforcing checked arithmetic and VRAM budget.
    pub fn alloc(ctx: Rc<CudaContext>, len: usize) -> Result<Self> {
        if len == 0 {
            return Err(KernelxError::InvalidShape {
                reason: "device buffer element count must be > 0".to_string(),
            });
        }
        let elem_size = u64::try_from(std::mem::size_of::<T>()).map_err(|_| {
            KernelxError::ArithmeticOverflow {
                operation: "cuda_elem_size",
            }
        })?;
        let len_u64 = u64::try_from(len).map_err(|_| KernelxError::ArithmeticOverflow {
            operation: "cuda_buf_len_u64",
        })?;
        let byte_len = len_u64
            .checked_mul(elem_size)
            .ok_or(KernelxError::ArithmeticOverflow {
                operation: "cuda_buf_byte_len",
            })?;
        let byte_len_usize =
            usize::try_from(byte_len).map_err(|_| KernelxError::ArithmeticOverflow {
                operation: "cuda_buf_byte_len_usize",
            })?;

        ctx.budget.try_reserve(byte_len)?;
        ctx.make_current()?;

        let mut ptr: CuDevicePtr = 0;
        // SAFETY: Context is current, `byte_len_usize > 0`, and budget was reserved atomically.
        let rc = unsafe { (ctx.api().cu_mem_alloc)(&raw mut ptr, byte_len_usize) };
        if let Err(err) = ctx.api().check(rc, "cuMemAlloc_v2") {
            ctx.budget.release(byte_len);
            return Err(err);
        }

        Ok(Self {
            ctx,
            ptr,
            len,
            byte_len,
            _marker: PhantomData,
        })
    }

    /// Allocates device VRAM and uploads `host_data` synchronously.
    pub fn from_slice(ctx: Rc<CudaContext>, host_data: &[T]) -> Result<Self> {
        let mut buf = Self::alloc(ctx, host_data.len())?;
        buf.copy_from_host(host_data)?;
        Ok(buf)
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[must_use]
    pub const fn byte_len(&self) -> u64 {
        self.byte_len
    }

    /// Returns the raw `CUdeviceptr` address for passing into kernel parameter arrays.
    #[must_use]
    pub const fn device_ptr(&self) -> CuDevicePtr {
        self.ptr
    }

    /// Synchronously copies `host_data` (exact length match required) into device VRAM.
    pub fn copy_from_host(&mut self, host_data: &[T]) -> Result<()> {
        if host_data.len() != self.len {
            return Err(KernelxError::InvalidShape {
                reason: format!(
                    "H2D length mismatch: host slice has {} elements, device buffer has {}",
                    host_data.len(),
                    self.len
                ),
            });
        }
        self.ctx.make_current()?;
        let bytes =
            usize::try_from(self.byte_len).map_err(|_| KernelxError::ArithmeticOverflow {
                operation: "h2d_bytes",
            })?;
        // SAFETY: `self.ptr` owns `bytes` allocated VRAM; `host_data` holds exactly `bytes` valid
        // readable bytes; `cuMemcpyHtoD_v2` completes before returning to caller.
        self.ctx.api().check(
            unsafe {
                (self.ctx.api().cu_memcpy_h_to_d)(
                    self.ptr,
                    host_data.as_ptr().cast::<c_void>(),
                    bytes,
                )
            },
            "cuMemcpyHtoD_v2",
        )
    }

    /// Synchronously downloads device VRAM into a newly allocated host `Vec<T>`.
    pub fn copy_to_host(&self) -> Result<Vec<T>> {
        self.ctx.make_current()?;
        let bytes =
            usize::try_from(self.byte_len).map_err(|_| KernelxError::ArithmeticOverflow {
                operation: "d2h_bytes",
            })?;
        let mut out: Vec<std::mem::MaybeUninit<T>> = Vec::with_capacity(self.len);
        // SAFETY: `MaybeUninit<T>` requires no initialization; `out` has capacity `self.len`.
        unsafe {
            out.set_len(self.len);
        }
        // SAFETY: `self.ptr` owns `bytes` device VRAM; `out.as_mut_ptr()` points to `bytes`
        // writable aligned host memory; `cuMemcpyDtoH_v2` finishes synchronously before return.
        self.ctx.api().check(
            unsafe {
                (self.ctx.api().cu_memcpy_d_to_h)(
                    out.as_mut_ptr().cast::<c_void>(),
                    self.ptr,
                    bytes,
                )
            },
            "cuMemcpyDtoH_v2",
        )?;

        let mut initialized = Vec::with_capacity(self.len);
        for slot in out {
            // SAFETY: `cuMemcpyDtoH_v2` succeeded and wrote all `bytes` of `T: Copy` values.
            initialized.push(unsafe { slot.assume_init() });
        }
        Ok(initialized)
    }

    /// Queues an asynchronous H2D transfer on `stream`, synchronizing before returning so
    /// borrowed `host_data` is never read after its lifetime ends.
    pub fn copy_from_host_on_stream(&mut self, host_data: &[T], stream: &CudaStream) -> Result<()> {
        if host_data.len() != self.len {
            return Err(KernelxError::InvalidShape {
                reason: format!(
                    "H2D async length mismatch: host {}, device {}",
                    host_data.len(),
                    self.len
                ),
            });
        }
        self.ctx.make_current()?;
        let bytes =
            usize::try_from(self.byte_len).map_err(|_| KernelxError::ArithmeticOverflow {
                operation: "h2d_async_bytes",
            })?;
        // SAFETY: `host_data` remains valid and unmodified until `stream.synchronize()` finishes
        // right below (guaranteeing asynchronous DMA completes before borrow ends).
        self.ctx.api().check(
            unsafe {
                (self.ctx.api().cu_memcpy_h_to_d_async)(
                    self.ptr,
                    host_data.as_ptr().cast::<c_void>(),
                    bytes,
                    stream.raw(),
                )
            },
            "cuMemcpyHtoDAsync_v2",
        )?;
        stream.synchronize()
    }

    /// Explicitly waits for `completion_event` before freeing device memory (AGENTS.md Section 5).
    pub fn release_after_event(self, completion_event: &CudaEvent) -> Result<()> {
        completion_event.synchronize()?;
        drop(self);
        Ok(())
    }
}

impl<T: Copy> Drop for CudaBuffer<T> {
    fn drop(&mut self) {
        // SAFETY: Synchronize context so no in-flight async kernel can access `self.ptr` after
        // `cuMemFree_v2`, then free VRAM and return bytes to the context allocation budget.
        unsafe {
            let _ = self.ctx.make_current();
            let _ = (self.ctx.api().cu_ctx_synchronize)();
            let _ = (self.ctx.api().cu_mem_free)(self.ptr);
        }
        self.ctx.budget.release(self.byte_len);
    }
}

/// RAII loaded CUDA module (`PTX` or `cubin`).
#[derive(Debug)]
pub struct CudaModule {
    ctx: Rc<CudaContext>,
    raw: CuModule,
}

impl CudaModule {
    /// Loads a compiled PTX (null-terminated) or native CUBIN binary image into `ctx`.
    pub fn load_image(ctx: Rc<CudaContext>, image: &[u8]) -> Result<Self> {
        if image.is_empty() {
            return Err(KernelxError::InvalidWorkload {
                reason: "cannot load empty CUDA module image".to_string(),
            });
        }
        ctx.make_current()?;
        let mut raw: CuModule = std::ptr::null_mut();
        // SAFETY: Context is current; `image.as_ptr()` is valid for the duration of
        // `cuModuleLoadData` (which copies/loads the image before returning).
        ctx.api().check(
            unsafe {
                (ctx.api().cu_module_load_data)(&raw mut raw, image.as_ptr().cast::<c_void>())
            },
            "cuModuleLoadData",
        )?;
        Ok(Self { ctx, raw })
    }

    /// Resolves an `extern "C" __global__` kernel function by exact symbol name.
    pub fn get_function(&self, symbol: &str) -> Result<CudaFunction<'_>> {
        self.ctx.make_current()?;
        let c_name = CString::new(symbol).map_err(|_| KernelxError::InvalidWorkload {
            reason: format!("kernel symbol '{symbol}' contains interior NUL byte"),
        })?;
        let mut func: CuFunction = std::ptr::null_mut();
        // SAFETY: `self.raw` is a live loaded module and `c_name` is a valid C string.
        self.ctx.api().check(
            unsafe {
                (self.ctx.api().cu_module_get_function)(&raw mut func, self.raw, c_name.as_ptr())
            },
            "cuModuleGetFunction",
        )?;
        Ok(CudaFunction {
            module: self,
            raw: func,
        })
    }
}

impl Drop for CudaModule {
    fn drop(&mut self) {
        // SAFETY: Synchronize before unloading module so no running kernel executes unloaded code.
        unsafe {
            let _ = self.ctx.make_current();
            let _ = (self.ctx.api().cu_ctx_synchronize)();
            let _ = (self.ctx.api().cu_module_unload)(self.raw);
        }
    }
}

/// Borrowed CUDA kernel function handle whose lifetime is strictly tied to its parent [`CudaModule`].
#[derive(Debug)]
pub struct CudaFunction<'m> {
    module: &'m CudaModule,
    raw: CuFunction,
}

impl CudaFunction<'_> {
    /// Launches this kernel on `stream` after validating `dims` against `ResourceLimits` and
    /// live device limits.
    ///
    /// # Safety
    /// Caller must ensure `kernel_params` matches the exact parameter types, count, and order of
    /// the target CUDA `__global__` function, and that every device buffer pointer inside
    /// `kernel_params` stays alive until `stream` (or a recorded event) synchronizes.
    pub unsafe fn launch(
        &self,
        stream: &CudaStream,
        dims: &LaunchDims,
        kernel_params: &mut [*mut c_void],
    ) -> Result<()> {
        let _total_threads = self.module.ctx.limits().validate_launch_dims(dims)?;
        self.module.ctx.make_current()?;
        // SAFETY: `dims` passed checked limits against both `ResourceLimits` and live queried GPU
        // hardware limits; caller guarantees `kernel_params` ABI match and buffer lifetime.
        let rc = unsafe {
            (self.module.ctx.api().cu_launch_kernel)(
                self.raw,
                dims.grid[0],
                dims.grid[1],
                dims.grid[2],
                dims.block[0],
                dims.block[1],
                dims.block[2],
                dims.shared_mem_bytes,
                stream.raw(),
                kernel_params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        self.module.ctx.api().check(rc, "cuLaunchKernel")
    }
}

struct NvrtcProgramGuard<'a> {
    api: &'a NvrtcApi,
    prog: NvrtcProgram,
}

impl Drop for NvrtcProgramGuard<'_> {
    fn drop(&mut self) {
        // SAFETY: Destroys NVRTC program created in `compile_cuda_for_device` exactly once.
        unsafe {
            let _ = (self.api.nvrtc_destroy_program)(&raw mut self.prog);
        }
    }
}

/// Compiles CUDA C++ source via NVRTC for the given device's dynamically queried architecture.
///
/// Prefers native `sm_XY` CUBIN (`nvrtcGetCUBIN`) so the driver executes native SASS directly
/// without failing on PTX ISA version skew when toolkit > driver UMD; falls back to `compute_XY` PTX.
pub fn compile_cuda_for_device(
    source: &str,
    program_name: &str,
    device_info: &CudaDeviceInfo,
    extra_flags: &[&str],
    limits: &ResourceLimits,
) -> Result<NvrtcCompiledArtifact> {
    limits.validate_source_size(u64::try_from(source.len()).unwrap_or(u64::MAX))?;
    let nvrtc = NvrtcApi::load()?;
    let nvrtc_version = nvrtc.version()?;

    // Prefer native sm_XY CUBIN when nvrtcGetCUBIN is exported; otherwise emit compute_XY PTX.
    let use_cubin = nvrtc.nvrtc_get_cubin_size.is_some() && nvrtc.nvrtc_get_cubin.is_some();
    let target_arch = if use_cubin {
        device_info.sm_arch()
    } else {
        device_info.compute_arch()
    };

    let c_src = CString::new(source).map_err(|_| KernelxError::InvalidWorkload {
        reason: "CUDA source contains interior NUL byte".to_string(),
    })?;
    let c_name = CString::new(program_name).map_err(|_| KernelxError::InvalidWorkload {
        reason: "program name contains interior NUL byte".to_string(),
    })?;

    let mut prog: NvrtcProgram = std::ptr::null_mut();
    // SAFETY: `c_src` and `c_name` are valid null-terminated C strings; zero headers passed.
    let create_rc = unsafe {
        (nvrtc.nvrtc_create_program)(
            &raw mut prog,
            c_src.as_ptr(),
            c_name.as_ptr(),
            0,
            std::ptr::null(),
            std::ptr::null(),
        )
    };
    nvrtc.check(create_rc, "nvrtcCreateProgram")?;

    let guard = NvrtcProgramGuard { api: &nvrtc, prog };

    let arch_flag = format!("--gpu-architecture={target_arch}");
    let mut c_flags = vec![CString::new(arch_flag.as_str()).expect("valid ASCII flag")];
    for flag in extra_flags {
        c_flags.push(
            CString::new(*flag).map_err(|_| KernelxError::InvalidWorkload {
                reason: format!("compiler flag '{flag}' contains interior NUL byte"),
            })?,
        );
    }
    let flag_ptrs: Vec<*const c_char> = c_flags.iter().map(|s| s.as_ptr()).collect();
    let num_flags = c_int::try_from(flag_ptrs.len()).unwrap_or(c_int::MAX);

    // SAFETY: `guard.prog` is valid and `flag_ptrs` points to `num_flags` valid C strings.
    let compile_rc =
        unsafe { (nvrtc.nvrtc_compile_program)(guard.prog, num_flags, flag_ptrs.as_ptr()) };

    // Always capture compiler diagnostic log (warnings or errors).
    let mut log_size = 0_usize;
    // SAFETY: `guard.prog` is valid; retrieves NVRTC diagnostic buffer size.
    let _ = unsafe { (nvrtc.nvrtc_get_program_log_size)(guard.prog, &raw mut log_size) };
    let log = if log_size > 1 {
        let mut buf = vec![0_u8; log_size];
        // SAFETY: `buf` has exact length `log_size` requested by NVRTC.
        let _ = unsafe { (nvrtc.nvrtc_get_program_log)(guard.prog, buf.as_mut_ptr().cast()) };
        String::from_utf8_lossy(&buf)
            .trim_end_matches('\0')
            .to_string()
    } else {
        String::new()
    };

    if compile_rc != NVRTC_SUCCESS {
        return Err(KernelxError::Blocked {
            capability: "nvrtc:compile".to_string(),
            reason: format!("NVRTC compilation failed (code {compile_rc}): {log}"),
        });
    }

    if use_cubin {
        let get_sz = nvrtc.nvrtc_get_cubin_size.expect("checked above");
        let get_bin = nvrtc.nvrtc_get_cubin.expect("checked above");
        let mut cubin_size = 0_usize;
        // SAFETY: `guard.prog` compiled cleanly for `sm_XY`.
        nvrtc.check(
            unsafe { get_sz(guard.prog, &raw mut cubin_size) },
            "nvrtcGetCUBINSize",
        )?;
        if cubin_size > 0 {
            let mut cubin = vec![0_u8; cubin_size];
            // SAFETY: `cubin` has exact length `cubin_size` reported by NVRTC.
            nvrtc.check(
                unsafe { get_bin(guard.prog, cubin.as_mut_ptr().cast()) },
                "nvrtcGetCUBIN",
            )?;
            return Ok(NvrtcCompiledArtifact {
                kind: CompiledBinaryKind::Cubin,
                target_arch,
                nvrtc_version,
                image: cubin,
                log,
            });
        }
    }

    let mut ptx_size = 0_usize;
    // SAFETY: `guard.prog` compiled cleanly.
    nvrtc.check(
        unsafe { (nvrtc.nvrtc_get_ptx_size)(guard.prog, &raw mut ptx_size) },
        "nvrtcGetPTXSize",
    )?;
    let mut ptx = vec![0_u8; ptx_size];
    // SAFETY: `ptx` has exact length `ptx_size` reported by NVRTC (including NUL terminator).
    nvrtc.check(
        unsafe { (nvrtc.nvrtc_get_ptx)(guard.prog, ptx.as_mut_ptr().cast()) },
        "nvrtcGetPTX",
    )?;

    Ok(NvrtcCompiledArtifact {
        kind: CompiledBinaryKind::Ptx,
        target_arch,
        nvrtc_version,
        image: ptx,
        log,
    })
}

/// Safe high-level helper launching reviewed `vector_add_f32` on a live [`CudaContext`].
pub fn run_vector_add_f32(
    ctx: &Rc<CudaContext>,
    module: &CudaModule,
    a: &[f32],
    b: &[f32],
    block_threads: u32,
) -> Result<(Vec<f32>, f32)> {
    if a.is_empty() || a.len() != b.len() {
        return Err(KernelxError::InvalidShape {
            reason: format!(
                "vector_add_f32 requires non-empty equal lengths, got a={} b={}",
                a.len(),
                b.len()
            ),
        });
    }
    if block_threads == 0 {
        return Err(KernelxError::InvalidLaunchDims {
            reason: "block_threads must be > 0".to_string(),
        });
    }

    let n_u64 = u64::try_from(a.len()).map_err(|_| KernelxError::ArithmeticOverflow {
        operation: "vector_add_n",
    })?;
    let grid_x_u64 = n_u64.div_ceil(u64::from(block_threads));
    let grid_x = u32::try_from(grid_x_u64).map_err(|_| KernelxError::LimitExceeded {
        resource: "grid_dim_x",
        requested: grid_x_u64,
        limit: u64::from(u32::MAX),
    })?;

    let dims = LaunchDims {
        grid: [grid_x, 1, 1],
        block: [block_threads, 1, 1],
        shared_mem_bytes: 0,
    };
    let _ = ctx.limits().validate_launch_dims(&dims)?;

    let stream = CudaStream::new(Rc::clone(ctx))?;
    let start_evt = CudaEvent::new(Rc::clone(ctx))?;
    let stop_evt = CudaEvent::new(Rc::clone(ctx))?;

    let mut d_a = CudaBuffer::<f32>::alloc(Rc::clone(ctx), a.len())?;
    let mut d_b = CudaBuffer::<f32>::alloc(Rc::clone(ctx), b.len())?;
    let d_c = CudaBuffer::<f32>::alloc(Rc::clone(ctx), a.len())?;

    d_a.copy_from_host_on_stream(a, &stream)?;
    d_b.copy_from_host_on_stream(b, &stream)?;

    let func = module.get_function("vector_add_f32")?;
    let mut ptr_a = d_a.device_ptr();
    let mut ptr_b = d_b.device_ptr();
    let mut ptr_c = d_c.device_ptr();
    let mut n_param = n_u64;
    let mut params: [*mut c_void; 4] = [
        std::ptr::addr_of_mut!(ptr_a).cast(),
        std::ptr::addr_of_mut!(ptr_b).cast(),
        std::ptr::addr_of_mut!(ptr_c).cast(),
        std::ptr::addr_of_mut!(n_param).cast(),
    ];

    start_evt.record(&stream)?;
    // SAFETY: `params` matches `vector_add_f32(const float*, const float*, float*, unsigned long long)`
    // in `kernels/cuda/vector_add.cu`; `d_a`, `d_b`, `d_c` live until after `stop_evt.synchronize()`.
    unsafe { func.launch(&stream, &dims, &mut params)? };
    stop_evt.record(&stream)?;
    stop_evt.synchronize()?;

    let elapsed_ms = stop_evt.elapsed_ms_since(&start_evt)?;
    let result = d_c.copy_to_host()?;

    // Explicit fence-verified reclamation before drop.
    d_a.release_after_event(&stop_evt)?;
    d_b.release_after_event(&stop_evt)?;
    d_c.release_after_event(&stop_evt)?;

    Ok((result, elapsed_ms))
}
