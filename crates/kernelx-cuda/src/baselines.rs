//! Safe host launchers for reviewed KERNELX CUDA baseline kernels (P02-T02).

#![allow(unsafe_code)]

use crate::runtime::{CudaBuffer, CudaContext, CudaEvent, CudaModule, CudaStream};
use kernelx_core::{KernelxError, LaunchDims, Result};
use std::ffi::c_void;
use std::rc::Rc;

fn validate_warp_multiple(block_threads: u32) -> Result<()> {
    if block_threads == 0 || !block_threads.is_multiple_of(32) || block_threads > 1024 {
        return Err(KernelxError::InvalidLaunchDims {
            reason: format!(
                "reduction baseline requires block_threads to be a multiple of 32 in 32..=1024, got {block_threads}"
            ),
        });
    }
    Ok(())
}

/// Executes `fused_elementwise_f32`: `y[i] = silu(a[i]*b[i] + c[i])`.
pub fn run_fused_elementwise_f32(
    ctx: &Rc<CudaContext>,
    module: &CudaModule,
    a: &[f32],
    b: &[f32],
    c: &[f32],
    block_threads: u32,
) -> Result<(Vec<f32>, f32)> {
    if a.is_empty() || a.len() != b.len() || a.len() != c.len() {
        return Err(KernelxError::InvalidShape {
            reason: format!(
                "fused_elementwise_f32 length mismatch: a={}, b={}, c={}",
                a.len(),
                b.len(),
                c.len()
            ),
        });
    }
    if block_threads == 0 {
        return Err(KernelxError::InvalidLaunchDims {
            reason: "block_threads must be > 0".to_string(),
        });
    }
    let n_u64 = u64::try_from(a.len()).map_err(|_| KernelxError::ArithmeticOverflow {
        operation: "fused_n",
    })?;
    let grid_x = u32::try_from(n_u64.div_ceil(u64::from(block_threads))).map_err(|_| {
        KernelxError::LimitExceeded {
            resource: "grid_dim_x",
            requested: n_u64.div_ceil(u64::from(block_threads)),
            limit: u64::from(u32::MAX),
        }
    })?;
    let dims = LaunchDims {
        grid: [grid_x, 1, 1],
        block: [block_threads, 1, 1],
        shared_mem_bytes: 0,
    };

    let stream = CudaStream::new(Rc::clone(ctx))?;
    let start_evt = CudaEvent::new(Rc::clone(ctx))?;
    let stop_evt = CudaEvent::new(Rc::clone(ctx))?;

    let mut d_a = CudaBuffer::<f32>::alloc(Rc::clone(ctx), a.len())?;
    let mut d_b = CudaBuffer::<f32>::alloc(Rc::clone(ctx), b.len())?;
    let mut d_c = CudaBuffer::<f32>::alloc(Rc::clone(ctx), c.len())?;
    let d_y = CudaBuffer::<f32>::alloc(Rc::clone(ctx), a.len())?;

    d_a.copy_from_host_on_stream(a, &stream)?;
    d_b.copy_from_host_on_stream(b, &stream)?;
    d_c.copy_from_host_on_stream(c, &stream)?;

    let func = module.get_function("fused_elementwise_f32")?;
    let mut p_a = d_a.device_ptr();
    let mut p_b = d_b.device_ptr();
    let mut p_c = d_c.device_ptr();
    let mut p_y = d_y.device_ptr();
    let mut n_arg = n_u64;
    let mut params: [*mut c_void; 5] = [
        (&raw mut p_a).cast(),
        (&raw mut p_b).cast(),
        (&raw mut p_c).cast(),
        (&raw mut p_y).cast(),
        (&raw mut n_arg).cast(),
    ];

    start_evt.record(&stream)?;
    // SAFETY: `params` matches `fused_elementwise_f32` in `kernels/cuda/fused_elementwise.cu`;
    // all device buffers outlive `stop_evt.synchronize()`.
    unsafe { func.launch(&stream, &dims, &mut params)? };
    stop_evt.record(&stream)?;
    stop_evt.synchronize()?;

    let ms = stop_evt.elapsed_ms_since(&start_evt)?;
    let out = d_y.copy_to_host()?;
    d_a.release_after_event(&stop_evt)?;
    d_b.release_after_event(&stop_evt)?;
    d_c.release_after_event(&stop_evt)?;
    d_y.release_after_event(&stop_evt)?;
    Ok((out, ms))
}

/// Executes `swiglu_f32`: `y[i] = silu(gate[i]) * up[i]`.
pub fn run_swiglu_f32(
    ctx: &Rc<CudaContext>,
    module: &CudaModule,
    gate: &[f32],
    up: &[f32],
    block_threads: u32,
) -> Result<(Vec<f32>, f32)> {
    if gate.is_empty() || gate.len() != up.len() {
        return Err(KernelxError::InvalidShape {
            reason: format!(
                "swiglu_f32 length mismatch: gate={}, up={}",
                gate.len(),
                up.len()
            ),
        });
    }
    if block_threads == 0 {
        return Err(KernelxError::InvalidLaunchDims {
            reason: "block_threads must be > 0".to_string(),
        });
    }
    let n_u64 = u64::try_from(gate.len()).map_err(|_| KernelxError::ArithmeticOverflow {
        operation: "swiglu_n",
    })?;
    let grid_x = u32::try_from(n_u64.div_ceil(u64::from(block_threads))).map_err(|_| {
        KernelxError::LimitExceeded {
            resource: "grid_dim_x",
            requested: n_u64.div_ceil(u64::from(block_threads)),
            limit: u64::from(u32::MAX),
        }
    })?;
    let dims = LaunchDims {
        grid: [grid_x, 1, 1],
        block: [block_threads, 1, 1],
        shared_mem_bytes: 0,
    };

    let stream = CudaStream::new(Rc::clone(ctx))?;
    let start_evt = CudaEvent::new(Rc::clone(ctx))?;
    let stop_evt = CudaEvent::new(Rc::clone(ctx))?;

    let mut d_gate = CudaBuffer::<f32>::alloc(Rc::clone(ctx), gate.len())?;
    let mut d_up = CudaBuffer::<f32>::alloc(Rc::clone(ctx), up.len())?;
    let d_y = CudaBuffer::<f32>::alloc(Rc::clone(ctx), gate.len())?;

    d_gate.copy_from_host_on_stream(gate, &stream)?;
    d_up.copy_from_host_on_stream(up, &stream)?;

    let func = module.get_function("swiglu_f32")?;
    let mut p_gate = d_gate.device_ptr();
    let mut p_up = d_up.device_ptr();
    let mut p_y = d_y.device_ptr();
    let mut n_arg = n_u64;
    let mut params: [*mut c_void; 4] = [
        (&raw mut p_gate).cast(),
        (&raw mut p_up).cast(),
        (&raw mut p_y).cast(),
        (&raw mut n_arg).cast(),
    ];

    start_evt.record(&stream)?;
    // SAFETY: `params` matches `swiglu_f32` in `kernels/cuda/swiglu.cu`; buffers live past sync.
    unsafe { func.launch(&stream, &dims, &mut params)? };
    stop_evt.record(&stream)?;
    stop_evt.synchronize()?;

    let ms = stop_evt.elapsed_ms_since(&start_evt)?;
    let out = d_y.copy_to_host()?;
    d_gate.release_after_event(&stop_evt)?;
    d_up.release_after_event(&stop_evt)?;
    d_y.release_after_event(&stop_evt)?;
    Ok((out, ms))
}

/// Executes `softmax_rowwise_f32` on contiguous `[rows, cols]` input (one block per row).
pub fn run_softmax_rowwise_f32(
    ctx: &Rc<CudaContext>,
    module: &CudaModule,
    input: &[f32],
    rows: u32,
    cols: u32,
    block_threads: u32,
) -> Result<(Vec<f32>, f32)> {
    validate_warp_multiple(block_threads)?;
    if rows == 0 || cols == 0 {
        return Err(KernelxError::InvalidShape {
            reason: format!("softmax rows ({rows}) and cols ({cols}) must be > 0"),
        });
    }
    let expected = usize::try_from(u64::from(rows) * u64::from(cols)).map_err(|_| {
        KernelxError::ArithmeticOverflow {
            operation: "softmax_len",
        }
    })?;
    if input.len() != expected {
        return Err(KernelxError::InvalidShape {
            reason: format!("softmax input len {} != {rows}*{cols}", input.len()),
        });
    }

    let dims = LaunchDims {
        grid: [rows, 1, 1],
        block: [block_threads, 1, 1],
        shared_mem_bytes: 0,
    };

    let stream = CudaStream::new(Rc::clone(ctx))?;
    let start_evt = CudaEvent::new(Rc::clone(ctx))?;
    let stop_evt = CudaEvent::new(Rc::clone(ctx))?;

    let mut d_x = CudaBuffer::<f32>::alloc(Rc::clone(ctx), expected)?;
    let d_y = CudaBuffer::<f32>::alloc(Rc::clone(ctx), expected)?;
    d_x.copy_from_host_on_stream(input, &stream)?;

    let func = module.get_function("softmax_rowwise_f32")?;
    let mut p_x = d_x.device_ptr();
    let mut p_y = d_y.device_ptr();
    let mut r_arg = rows;
    let mut c_arg = cols;
    let mut params: [*mut c_void; 4] = [
        (&raw mut p_x).cast(),
        (&raw mut p_y).cast(),
        (&raw mut r_arg).cast(),
        (&raw mut c_arg).cast(),
    ];

    start_evt.record(&stream)?;
    // SAFETY: `params` matches `softmax_rowwise_f32` in `kernels/cuda/softmax_rowwise.cu`;
    // `block_threads` is validated as a multiple of 32 <= 1024; buffers live past `stop_evt`.
    unsafe { func.launch(&stream, &dims, &mut params)? };
    stop_evt.record(&stream)?;
    stop_evt.synchronize()?;

    let ms = stop_evt.elapsed_ms_since(&start_evt)?;
    let out = d_y.copy_to_host()?;
    d_x.release_after_event(&stop_evt)?;
    d_y.release_after_event(&stop_evt)?;
    Ok((out, ms))
}

/// Launch parameters for row-wise `RMSNorm` baseline execution.
#[derive(Debug, Clone, Copy)]
pub struct RmsNormLaunchConfig {
    pub rows: u32,
    pub cols: u32,
    pub eps: f32,
    pub block_threads: u32,
}

/// Executes `rmsnorm_rowwise_f32` on contiguous `[rows, cols]` input and `[cols]` weight.
pub fn run_rmsnorm_rowwise_f32(
    ctx: &Rc<CudaContext>,
    module: &CudaModule,
    input: &[f32],
    weight: &[f32],
    cfg: RmsNormLaunchConfig,
) -> Result<(Vec<f32>, f32)> {
    let RmsNormLaunchConfig {
        rows,
        cols,
        eps,
        block_threads,
    } = cfg;
    validate_warp_multiple(block_threads)?;
    if rows == 0 || cols == 0 {
        return Err(KernelxError::InvalidShape {
            reason: format!("rmsnorm rows ({rows}) and cols ({cols}) must be > 0"),
        });
    }
    if !eps.is_finite() || eps <= 0.0 {
        return Err(KernelxError::InvalidWorkload {
            reason: format!("rmsnorm eps must be finite > 0, got {eps}"),
        });
    }
    let expected = usize::try_from(u64::from(rows) * u64::from(cols)).map_err(|_| {
        KernelxError::ArithmeticOverflow {
            operation: "rmsnorm_len",
        }
    })?;
    if input.len() != expected || weight.len() != cols as usize {
        return Err(KernelxError::InvalidShape {
            reason: format!(
                "rmsnorm shape mismatch: input={}, weight={}, expected ({rows}*{cols}, {cols})",
                input.len(),
                weight.len()
            ),
        });
    }

    let dims = LaunchDims {
        grid: [rows, 1, 1],
        block: [block_threads, 1, 1],
        shared_mem_bytes: 0,
    };

    let stream = CudaStream::new(Rc::clone(ctx))?;
    let start_evt = CudaEvent::new(Rc::clone(ctx))?;
    let stop_evt = CudaEvent::new(Rc::clone(ctx))?;

    let mut d_x = CudaBuffer::<f32>::alloc(Rc::clone(ctx), expected)?;
    let mut d_w = CudaBuffer::<f32>::alloc(Rc::clone(ctx), weight.len())?;
    let d_y = CudaBuffer::<f32>::alloc(Rc::clone(ctx), expected)?;
    d_x.copy_from_host_on_stream(input, &stream)?;
    d_w.copy_from_host_on_stream(weight, &stream)?;

    let func = module.get_function("rmsnorm_rowwise_f32")?;
    let mut p_x = d_x.device_ptr();
    let mut p_w = d_w.device_ptr();
    let mut p_y = d_y.device_ptr();
    let mut r_arg = rows;
    let mut c_arg = cols;
    let mut eps_arg = eps;
    let mut params: [*mut c_void; 6] = [
        (&raw mut p_x).cast(),
        (&raw mut p_w).cast(),
        (&raw mut p_y).cast(),
        (&raw mut r_arg).cast(),
        (&raw mut c_arg).cast(),
        (&raw mut eps_arg).cast(),
    ];

    start_evt.record(&stream)?;
    // SAFETY: `params` matches `rmsnorm_rowwise_f32` in `kernels/cuda/rmsnorm.cu`; buffers live past sync.
    unsafe { func.launch(&stream, &dims, &mut params)? };
    stop_evt.record(&stream)?;
    stop_evt.synchronize()?;

    let ms = stop_evt.elapsed_ms_since(&start_evt)?;
    let out = d_y.copy_to_host()?;
    d_x.release_after_event(&stop_evt)?;
    d_w.release_after_event(&stop_evt)?;
    d_y.release_after_event(&stop_evt)?;
    Ok((out, ms))
}

/// Launches `rmsnorm_rowwise_f32` onto pre-allocated device buffers (used by P04 sentinel arena & P05 timer).
#[allow(clippy::too_many_arguments)]
pub fn launch_rmsnorm_raw(
    module: &CudaModule,
    stream: &CudaStream,
    dims: &LaunchDims,
    d_x: &CudaBuffer<f32>,
    d_w: &CudaBuffer<f32>,
    d_y: &CudaBuffer<f32>,
    rows: u32,
    cols: u32,
    eps: f32,
) -> Result<()> {
    let expected = (rows as usize).saturating_mul(cols as usize);
    if d_x.len() != expected || d_y.len() != expected || d_w.len() != cols as usize {
        return Err(KernelxError::InvalidShape {
            reason: "pre-allocated rmsnorm device buffer length mismatch".to_string(),
        });
    }
    let func = module.get_function("rmsnorm_rowwise_f32")?;
    let mut p_x = d_x.device_ptr();
    let mut p_w = d_w.device_ptr();
    let mut p_y = d_y.device_ptr();
    let mut r_arg = rows;
    let mut c_arg = cols;
    let mut eps_arg = eps;
    let mut params: [*mut c_void; 6] = [
        (&raw mut p_x).cast(),
        (&raw mut p_w).cast(),
        (&raw mut p_y).cast(),
        (&raw mut r_arg).cast(),
        (&raw mut c_arg).cast(),
        (&raw mut eps_arg).cast(),
    ];
    // SAFETY: Buffer lengths validated above; ABI matches `rmsnorm_rowwise_f32`; `CudaBuffer::Drop`
    // synchronizes before freeing VRAM.
    unsafe { func.launch(stream, dims, &mut params) }
}

/// Launches `softmax_rowwise_f32` onto pre-allocated device buffers (used by P04 & P05).
pub fn launch_softmax_raw(
    module: &CudaModule,
    stream: &CudaStream,
    dims: &LaunchDims,
    d_x: &CudaBuffer<f32>,
    d_y: &CudaBuffer<f32>,
    rows: u32,
    cols: u32,
) -> Result<()> {
    let expected = (rows as usize).saturating_mul(cols as usize);
    if d_x.len() != expected || d_y.len() != expected {
        return Err(KernelxError::InvalidShape {
            reason: "pre-allocated softmax device buffer length mismatch".to_string(),
        });
    }
    let func = module.get_function("softmax_rowwise_f32")?;
    let mut p_x = d_x.device_ptr();
    let mut p_y = d_y.device_ptr();
    let mut r_arg = rows;
    let mut c_arg = cols;
    let mut params: [*mut c_void; 4] = [
        (&raw mut p_x).cast(),
        (&raw mut p_y).cast(),
        (&raw mut r_arg).cast(),
        (&raw mut c_arg).cast(),
    ];
    // SAFETY: Buffer lengths validated above; ABI matches `softmax_rowwise_f32`.
    unsafe { func.launch(stream, dims, &mut params) }
}

/// Launches `vector_add_f32` onto pre-allocated device buffers (used by P04 & P05).
pub fn launch_vector_add_raw(
    module: &CudaModule,
    stream: &CudaStream,
    dims: &LaunchDims,
    d_a: &CudaBuffer<f32>,
    d_b: &CudaBuffer<f32>,
    d_c: &CudaBuffer<f32>,
    n: u64,
) -> Result<()> {
    let expected = usize::try_from(n).map_err(|_| KernelxError::ArithmeticOverflow {
        operation: "vector_add_raw_n",
    })?;
    if d_a.len() != expected || d_b.len() != expected || d_c.len() != expected {
        return Err(KernelxError::InvalidShape {
            reason: "pre-allocated vector_add device buffer length mismatch".to_string(),
        });
    }
    let func = module.get_function("vector_add_f32")?;
    let mut p_a = d_a.device_ptr();
    let mut p_b = d_b.device_ptr();
    let mut p_c = d_c.device_ptr();
    let mut n_arg = n;
    let mut params: [*mut c_void; 4] = [
        (&raw mut p_a).cast(),
        (&raw mut p_b).cast(),
        (&raw mut p_c).cast(),
        (&raw mut n_arg).cast(),
    ];
    // SAFETY: Buffer lengths validated above; ABI matches `vector_add_f32`.
    unsafe { func.launch(stream, dims, &mut params) }
}

/// Launches `fused_residual_rmsnorm_f32` onto pre-allocated device buffers (P07 flagship fusion).
#[allow(clippy::too_many_arguments)]
pub fn launch_fused_residual_rmsnorm_raw(
    module: &CudaModule,
    stream: &CudaStream,
    dims: &LaunchDims,
    d_x: &CudaBuffer<f32>,
    d_res: &CudaBuffer<f32>,
    d_w: &CudaBuffer<f32>,
    d_sum: &CudaBuffer<f32>,
    d_norm: &CudaBuffer<f32>,
    rows: u32,
    cols: u32,
    eps: f32,
) -> Result<()> {
    let expected = (rows as usize).saturating_mul(cols as usize);
    if d_x.len() != expected
        || d_res.len() != expected
        || d_sum.len() != expected
        || d_norm.len() != expected
        || d_w.len() != cols as usize
    {
        return Err(KernelxError::InvalidShape {
            reason: "pre-allocated fused_residual_rmsnorm buffer length mismatch".to_string(),
        });
    }
    let func = module.get_function("fused_residual_rmsnorm_f32")?;
    let mut p_x = d_x.device_ptr();
    let mut p_res = d_res.device_ptr();
    let mut p_w = d_w.device_ptr();
    let mut p_sum = d_sum.device_ptr();
    let mut p_norm = d_norm.device_ptr();
    let mut r_arg = rows;
    let mut c_arg = cols;
    let mut eps_arg = eps;
    let mut params: [*mut c_void; 8] = [
        (&raw mut p_x).cast(),
        (&raw mut p_res).cast(),
        (&raw mut p_w).cast(),
        (&raw mut p_sum).cast(),
        (&raw mut p_norm).cast(),
        (&raw mut r_arg).cast(),
        (&raw mut c_arg).cast(),
        (&raw mut eps_arg).cast(),
    ];
    // SAFETY: All 5 buffer lengths validated above; ABI matches `fused_residual_rmsnorm_f32`.
    unsafe { func.launch(stream, dims, &mut params) }
}

/// Launches `tiled_sgemm_f32` (Phase P09) onto pre-allocated row-major `[m,k] * [k,n] -> [m,n]` buffers.
#[allow(clippy::too_many_arguments)]
pub fn launch_tiled_sgemm_raw(
    module: &CudaModule,
    stream: &CudaStream,
    d_a: &CudaBuffer<f32>,
    d_b: &CudaBuffer<f32>,
    d_c: &CudaBuffer<f32>,
    m: u32,
    n: u32,
    k: u32,
) -> Result<()> {
    if d_a.len() != (m as usize).saturating_mul(k as usize)
        || d_b.len() != (k as usize).saturating_mul(n as usize)
        || d_c.len() != (m as usize).saturating_mul(n as usize)
    {
        return Err(KernelxError::InvalidShape {
            reason: "pre-allocated tiled_sgemm buffer length mismatch".to_string(),
        });
    }
    let dims = LaunchDims {
        grid: [n.div_ceil(16), m.div_ceil(16), 1],
        block: [16, 16, 1],
        shared_mem_bytes: 0,
    };
    let func = module.get_function("tiled_sgemm_f32")?;
    let mut p_a = d_a.device_ptr();
    let mut p_b = d_b.device_ptr();
    let mut p_c = d_c.device_ptr();
    let mut m_arg = m;
    let mut n_arg = n;
    let mut k_arg = k;
    let mut params: [*mut c_void; 6] = [
        (&raw mut p_a).cast(),
        (&raw mut p_b).cast(),
        (&raw mut p_c).cast(),
        (&raw mut m_arg).cast(),
        (&raw mut n_arg).cast(),
        (&raw mut k_arg).cast(),
    ];
    // SAFETY: Buffer lengths validated above; ABI matches `tiled_sgemm_f32` in `kernels/cuda/tiled_gemm.cu`.
    unsafe { func.launch(stream, &dims, &mut params) }
}

/// Launches `dequant_group_int8_f32` (Phase P09) onto pre-allocated device buffers.
pub fn launch_dequant_int8_raw(
    module: &CudaModule,
    stream: &CudaStream,
    d_q: &CudaBuffer<i8>,
    d_scales: &CudaBuffer<f32>,
    d_out: &CudaBuffer<f32>,
    n: u32,
    group_size: u32,
) -> Result<()> {
    if group_size == 0
        || d_q.len() != n as usize
        || d_out.len() != n as usize
        || d_scales.len() != (n.div_ceil(group_size)) as usize
    {
        return Err(KernelxError::InvalidShape {
            reason: "pre-allocated dequant_int8 buffer length mismatch".to_string(),
        });
    }
    let dims = LaunchDims {
        grid: [n.div_ceil(512).min(65_535), 1, 1],
        block: [512, 1, 1],
        shared_mem_bytes: 0,
    };
    let func = module.get_function("dequant_group_int8_f32")?;
    let mut p_q = d_q.device_ptr();
    let mut p_s = d_scales.device_ptr();
    let mut p_o = d_out.device_ptr();
    let mut n_arg = n;
    let mut g_arg = group_size;
    let mut params: [*mut c_void; 5] = [
        (&raw mut p_q).cast(),
        (&raw mut p_s).cast(),
        (&raw mut p_o).cast(),
        (&raw mut n_arg).cast(),
        (&raw mut g_arg).cast(),
    ];
    // SAFETY: Buffer lengths validated above; ABI matches `dequant_group_int8_f32`.
    unsafe { func.launch(stream, &dims, &mut params) }
}

/// Launches `dequant_packed_int4_f32` (Phase P09) onto pre-allocated device buffers.
pub fn launch_dequant_int4_raw(
    module: &CudaModule,
    stream: &CudaStream,
    d_packed: &CudaBuffer<u8>,
    d_scales: &CudaBuffer<f32>,
    d_out: &CudaBuffer<f32>,
    n: u32,
    group_size: u32,
) -> Result<()> {
    let n_bytes = n.div_ceil(2);
    if group_size == 0
        || d_packed.len() != n_bytes as usize
        || d_out.len() != n as usize
        || d_scales.len() != (n.div_ceil(group_size)) as usize
    {
        return Err(KernelxError::InvalidShape {
            reason: "pre-allocated dequant_int4 buffer length mismatch".to_string(),
        });
    }
    let dims = LaunchDims {
        grid: [n_bytes.div_ceil(512).min(65_535), 1, 1],
        block: [512, 1, 1],
        shared_mem_bytes: 0,
    };
    let func = module.get_function("dequant_packed_int4_f32")?;
    let mut p_p = d_packed.device_ptr();
    let mut p_s = d_scales.device_ptr();
    let mut p_o = d_out.device_ptr();
    let mut n_arg = n;
    let mut g_arg = group_size;
    let mut params: [*mut c_void; 5] = [
        (&raw mut p_p).cast(),
        (&raw mut p_s).cast(),
        (&raw mut p_o).cast(),
        (&raw mut n_arg).cast(),
        (&raw mut g_arg).cast(),
    ];
    // SAFETY: Buffer lengths validated above; ABI matches `dequant_packed_int4_f32`.
    unsafe { func.launch(stream, &dims, &mut params) }
}

/// Launches `flash_attention_small_f32` (Phase P11 online softmax attention, `head_dim <= 128`).
#[allow(clippy::too_many_arguments)]
pub fn launch_flash_attention_small_raw(
    module: &CudaModule,
    stream: &CudaStream,
    d_q: &CudaBuffer<f32>,
    d_k: &CudaBuffer<f32>,
    d_v: &CudaBuffer<f32>,
    d_out: &CudaBuffer<f32>,
    seq_len: u32,
    head_dim: u32,
    causal: bool,
) -> Result<()> {
    if seq_len == 0 || head_dim == 0 || head_dim > 128 {
        return Err(KernelxError::InvalidShape {
            reason: format!(
                "flash_attention_small requires seq_len > 0 and head_dim in 1..=128, got ({seq_len}, {head_dim})"
            ),
        });
    }
    let expected = (seq_len as usize).saturating_mul(head_dim as usize);
    if d_q.len() != expected
        || d_k.len() != expected
        || d_v.len() != expected
        || d_out.len() != expected
    {
        return Err(KernelxError::InvalidShape {
            reason: "pre-allocated flash_attention_small buffer length mismatch".to_string(),
        });
    }
    let block_threads = head_dim.div_ceil(32) * 32;
    let dims = LaunchDims {
        grid: [seq_len, 1, 1],
        block: [block_threads, 1, 1],
        shared_mem_bytes: 0,
    };
    let func = module.get_function("flash_attention_small_f32")?;
    let mut p_q = d_q.device_ptr();
    let mut p_k = d_k.device_ptr();
    let mut p_v = d_v.device_ptr();
    let mut p_o = d_out.device_ptr();
    let mut s_arg = seq_len;
    let mut d_arg = head_dim;
    let mut c_arg: u32 = u32::from(causal);
    let mut params: [*mut c_void; 7] = [
        (&raw mut p_q).cast(),
        (&raw mut p_k).cast(),
        (&raw mut p_v).cast(),
        (&raw mut p_o).cast(),
        (&raw mut s_arg).cast(),
        (&raw mut d_arg).cast(),
        (&raw mut c_arg).cast(),
    ];
    // SAFETY: Buffer lengths and `head_dim <= 128` validated above; ABI matches `flash_attention_small_f32`.
    unsafe { func.launch(stream, &dims, &mut params) }
}
