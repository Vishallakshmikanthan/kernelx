//! Narrow audited dynamic-loading cuBLAS FFI adapter for trusted GEMM baselines (P02-T03).

#![allow(unsafe_code)]
#![allow(clippy::too_many_arguments)]

use crate::ffi::CuStream;
use crate::runtime::{CudaBuffer, CudaContext, CudaEvent, CudaStream};
use kernelx_core::{KernelxError, Result};
use libloading::Library;
use std::ffi::{c_int, c_void};
use std::path::Path;
use std::rc::Rc;

type CublasStatus = c_int;
type CublasHandleRaw = *mut c_void;
const CUBLAS_STATUS_SUCCESS: CublasStatus = 0;
const CUBLAS_OP_N: c_int = 0;

struct CublasApi {
    _lib: Library,
    cublas_create: unsafe extern "system" fn(*mut CublasHandleRaw) -> CublasStatus,
    cublas_destroy: unsafe extern "system" fn(CublasHandleRaw) -> CublasStatus,
    cublas_set_stream: unsafe extern "system" fn(CublasHandleRaw, CuStream) -> CublasStatus,
    cublas_sgemm: unsafe extern "system" fn(
        CublasHandleRaw,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        *const f32,
        *const f32,
        c_int,
        *const f32,
        c_int,
        *const f32,
        *mut f32,
        c_int,
    ) -> CublasStatus,
}

fn discover_cublas_candidates() -> Vec<String> {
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
                        if (lower.starts_with("cublas64_")
                            && Path::new(&lower)
                                .extension()
                                .is_some_and(|ext| ext.eq_ignore_ascii_case("dll")))
                            || lower.starts_with("libcublas.so")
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
            ["cublas64_13.dll", "cublas64_12.dll"]
                .into_iter()
                .map(ToOwned::to_owned),
        );
    } else {
        paths.extend(
            ["libcublas.so.13", "libcublas.so.12", "libcublas.so"]
                .into_iter()
                .map(ToOwned::to_owned),
        );
    }
    paths
}

impl CublasApi {
    fn load() -> Result<Self> {
        let candidates = discover_cublas_candidates();
        let mut last_err = String::new();
        let mut loaded = None;
        for cand in &candidates {
            // SAFETY: Loading NVIDIA's standard cuBLAS library uses OS dynamic loading.
            match unsafe { Library::new(cand) } {
                Ok(lib) => {
                    loaded = Some(lib);
                    break;
                }
                Err(e) => last_err = format!("{cand}: {e}"),
            }
        }
        let lib = loaded.ok_or_else(|| KernelxError::Blocked {
            capability: "cublas".to_string(),
            reason: format!("cuBLAS shared library unavailable ({last_err})"),
        })?;

        // SAFETY: Every symbol signature matches `cublas_api.h` verified against CUDA 13.5 headers,
        // and `_lib` outlives every resolved function pointer.
        unsafe {
            let cublas_create = *lib
                .get::<unsafe extern "system" fn(*mut CublasHandleRaw) -> CublasStatus>(
                    b"cublasCreate_v2\0",
                )
                .map_err(|e| KernelxError::Blocked {
                    capability: "cublas:symbol".to_string(),
                    reason: e.to_string(),
                })?;
            let cublas_destroy = *lib
                .get::<unsafe extern "system" fn(CublasHandleRaw) -> CublasStatus>(
                    b"cublasDestroy_v2\0",
                )
                .map_err(|e| KernelxError::Blocked {
                    capability: "cublas:symbol".to_string(),
                    reason: e.to_string(),
                })?;
            let cublas_set_stream = *lib
                .get::<unsafe extern "system" fn(CublasHandleRaw, CuStream) -> CublasStatus>(
                    b"cublasSetStream_v2\0",
                )
                .map_err(|e| KernelxError::Blocked {
                    capability: "cublas:symbol".to_string(),
                    reason: e.to_string(),
                })?;
            let cublas_sgemm = *lib
                .get::<unsafe extern "system" fn(
                    CublasHandleRaw,
                    c_int,
                    c_int,
                    c_int,
                    c_int,
                    c_int,
                    *const f32,
                    *const f32,
                    c_int,
                    *const f32,
                    c_int,
                    *const f32,
                    *mut f32,
                    c_int,
                ) -> CublasStatus>(b"cublasSgemm_v2\0")
                .map_err(|e| KernelxError::Blocked {
                    capability: "cublas:symbol".to_string(),
                    reason: e.to_string(),
                })?;
            Ok(Self {
                _lib: lib,
                cublas_create,
                cublas_destroy,
                cublas_set_stream,
                cublas_sgemm,
            })
        }
    }

    fn check(code: CublasStatus, op: &str) -> Result<()> {
        if code == CUBLAS_STATUS_SUCCESS {
            Ok(())
        } else {
            Err(KernelxError::Blocked {
                capability: format!("cublas:{op}"),
                reason: format!("cuBLAS error status code {code}"),
            })
        }
    }
}

/// RAII cuBLAS handle bound to a single-owner [`CudaContext`].
pub struct CublasHandle {
    ctx: Rc<CudaContext>,
    api: CublasApi,
    raw: CublasHandleRaw,
}

impl std::fmt::Debug for CublasHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CublasHandle")
            .field("active", &(!self.raw.is_null()))
            .finish_non_exhaustive()
    }
}

/// Checked `(M, N, K)` GEMM dimensions (convention from `KERNELX_IMPLEMENTATION.md`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GemmDims {
    pub m: usize,
    pub n: usize,
    pub k: usize,
}

impl CublasHandle {
    /// Creates a cuBLAS handle on `ctx`'s active CUDA primary context.
    pub fn new(ctx: Rc<CudaContext>) -> Result<Self> {
        ctx.make_current()?;
        let api = CublasApi::load()?;
        let mut raw: CublasHandleRaw = std::ptr::null_mut();
        // SAFETY: Context is current; `raw` is a valid stack pointer; destroyed in `Drop`.
        CublasApi::check(
            unsafe { (api.cublas_create)(&raw mut raw) },
            "cublasCreate_v2",
        )?;
        Ok(Self { ctx, api, raw })
    }

    /// Computes row-major `C[M, N] = A[M, K] * B[K, N]` using column-major `cublasSgemm_v2`
    /// via the zero-copy transpose identity `C^T = B^T * A^T`.
    pub fn sgemm_row_major(&self, a: &[f32], b: &[f32], dims: GemmDims) -> Result<(Vec<f32>, f32)> {
        let GemmDims { m, n, k } = dims;
        if m == 0 || n == 0 || k == 0 {
            return Err(KernelxError::InvalidShape {
                reason: format!("GEMM dimensions (M={m}, N={n}, K={k}) must all be > 0"),
            });
        }
        let a_len = m.checked_mul(k).ok_or(KernelxError::ArithmeticOverflow {
            operation: "gemm_a_len",
        })?;
        let b_len = k.checked_mul(n).ok_or(KernelxError::ArithmeticOverflow {
            operation: "gemm_b_len",
        })?;
        let c_len = m.checked_mul(n).ok_or(KernelxError::ArithmeticOverflow {
            operation: "gemm_c_len",
        })?;
        if a.len() != a_len || b.len() != b_len {
            return Err(KernelxError::InvalidShape {
                reason: format!(
                    "GEMM buffer mismatch: a={} (expected {a_len}), b={} (expected {b_len})",
                    a.len(),
                    b.len()
                ),
            });
        }

        let m_i = c_int::try_from(m).map_err(|_| KernelxError::ArithmeticOverflow {
            operation: "gemm_m_i32",
        })?;
        let n_i = c_int::try_from(n).map_err(|_| KernelxError::ArithmeticOverflow {
            operation: "gemm_n_i32",
        })?;
        let k_i = c_int::try_from(k).map_err(|_| KernelxError::ArithmeticOverflow {
            operation: "gemm_k_i32",
        })?;

        self.ctx.make_current()?;
        let stream = CudaStream::new(Rc::clone(&self.ctx))?;
        let start_evt = CudaEvent::new(Rc::clone(&self.ctx))?;
        let stop_evt = CudaEvent::new(Rc::clone(&self.ctx))?;

        let mut d_a = CudaBuffer::<f32>::alloc(Rc::clone(&self.ctx), a_len)?;
        let mut d_b = CudaBuffer::<f32>::alloc(Rc::clone(&self.ctx), b_len)?;
        let d_c = CudaBuffer::<f32>::alloc(Rc::clone(&self.ctx), c_len)?;

        d_a.copy_from_host_on_stream(a, &stream)?;
        d_b.copy_from_host_on_stream(b, &stream)?;

        // SAFETY: `self.raw` and `stream.raw()` belong to the active context.
        CublasApi::check(
            unsafe { (self.api.cublas_set_stream)(self.raw, stream.raw()) },
            "cublasSetStream_v2",
        )?;

        let alpha = 1.0_f32;
        let beta = 0.0_f32;
        start_evt.record(&stream)?;
        // SAFETY: Row-major `A (M x K)` = col-major `A^T (K x M, lda=K)`;
        // row-major `B (K x N)` = col-major `B^T (N x K, ldb=N)`;
        // row-major `C (M x N)` = col-major `C^T (N x M, ldc=N)`.
        // All device pointers own exact checked allocations and live past `stop_evt.synchronize()`.
        CublasApi::check(
            unsafe {
                (self.api.cublas_sgemm)(
                    self.raw,
                    CUBLAS_OP_N,
                    CUBLAS_OP_N,
                    n_i,
                    m_i,
                    k_i,
                    &raw const alpha,
                    d_b.device_ptr() as *const f32,
                    n_i,
                    d_a.device_ptr() as *const f32,
                    k_i,
                    &raw const beta,
                    d_c.device_ptr() as *mut f32,
                    n_i,
                )
            },
            "cublasSgemm_v2",
        )?;
        stop_evt.record(&stream)?;
        stop_evt.synchronize()?;

        let ms = stop_evt.elapsed_ms_since(&start_evt)?;
        let out = d_c.copy_to_host()?;
        d_a.release_after_event(&stop_evt)?;
        d_b.release_after_event(&stop_evt)?;
        d_c.release_after_event(&stop_evt)?;
        Ok((out, ms))
    }
}

impl Drop for CublasHandle {
    fn drop(&mut self) {
        // SAFETY: Synchronizes context before destroying cuBLAS handle on the same context.
        unsafe {
            let _ = self.ctx.make_current();
            let _ = self.ctx.synchronize();
            let _ = (self.api.cublas_destroy)(self.raw);
        }
    }
}
