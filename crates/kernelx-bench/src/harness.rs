//! Trusted CUDA-event microbenchmarking harness with warmup, batching, and interleaved A/B runs (P05-T01/T04).

use crate::stats::{
    achieved_gflops, compare_ab, effective_bandwidth_gbs, summarize_samples_us, AbComparison,
    TimingStats,
};
use crate::telemetry::{sample_gpu_telemetry, ThermalTelemetry};
use kernelx_core::{ExecutionMode, KernelxError, Result};
use kernelx_cuda::{CudaContext, CudaEvent, CudaStream};
use serde::{Deserialize, Serialize};
use std::rc::Rc;
use std::time::Instant;

/// Protocol configuration for trusted GPU timing trials.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BenchmarkConfig {
    pub warmup_iterations: usize,
    pub measured_iterations: usize,
    pub launches_per_sample: usize,
}

impl Default for BenchmarkConfig {
    fn default() -> Self {
        Self {
            warmup_iterations: 20,
            measured_iterations: 100,
            launches_per_sample: 5,
        }
    }
}

/// Complete single-kernel measurement record with separate kernel-only and wall-clock scopes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KernelBenchmarkResult {
    pub label: String,
    pub execution_mode: ExecutionMode,
    pub config: BenchmarkConfig,
    pub device_name: String,
    pub target_arch: String,
    pub declared_bytes: u64,
    pub declared_flops: u64,
    pub kernel_only_stats: TimingStats,
    pub end_to_end_wall_ms: f64,
    pub effective_bandwidth_gbs: f64,
    pub achieved_gflops: f64,
    pub telemetry_before: ThermalTelemetry,
    pub telemetry_after: ThermalTelemetry,
}

/// Measures kernel-only GPU execution latency using CUDA events on a dedicated stream.
///
/// The caller allocates and populates device buffers *outside* `launch_once`, so `launch_once`
/// enqueues strictly the mathematical kernel work onto `stream`.
pub fn benchmark_cuda_kernel<F>(
    ctx: &Rc<CudaContext>,
    label: impl Into<String>,
    config: BenchmarkConfig,
    declared_bytes: u64,
    declared_flops: u64,
    mut launch_once: F,
) -> Result<KernelBenchmarkResult>
where
    F: FnMut(&CudaStream) -> Result<()>,
{
    if config.measured_iterations == 0 || config.launches_per_sample == 0 {
        return Err(KernelxError::InvalidWorkload {
            reason: "measured_iterations and launches_per_sample must both be > 0".to_string(),
        });
    }

    let telemetry_before = sample_gpu_telemetry();
    let stream = CudaStream::new(Rc::clone(ctx))?;
    let start_evt = CudaEvent::new(Rc::clone(ctx))?;
    let stop_evt = CudaEvent::new(Rc::clone(ctx))?;

    // Warmup outside timed region to settle GPU clocks and caches.
    for _ in 0..config.warmup_iterations {
        launch_once(&stream)?;
    }
    stream.synchronize()?;

    let wall_t0 = Instant::now();
    let mut samples_us = Vec::with_capacity(config.measured_iterations);
    #[allow(clippy::cast_precision_loss)]
    let batch_divisor = config.launches_per_sample as f64;

    for _ in 0..config.measured_iterations {
        start_evt.record(&stream)?;
        for _ in 0..config.launches_per_sample {
            launch_once(&stream)?;
        }
        stop_evt.record(&stream)?;
        stop_evt.synchronize()?;
        let batch_ms = f64::from(stop_evt.elapsed_ms_since(&start_evt)?);
        samples_us.push((batch_ms * 1000.0) / batch_divisor);
    }
    let end_to_end_wall_ms = wall_t0.elapsed().as_secs_f64() * 1000.0;
    let telemetry_after = sample_gpu_telemetry();

    let stats = summarize_samples_us(&samples_us)?;
    let bw = effective_bandwidth_gbs(declared_bytes, stats.median_us);
    let gf = achieved_gflops(declared_flops, stats.median_us);

    Ok(KernelBenchmarkResult {
        label: label.into(),
        execution_mode: ExecutionMode::RealGpu,
        config,
        device_name: ctx.device_info().name.clone(),
        target_arch: ctx.device_info().sm_arch(),
        declared_bytes,
        declared_flops,
        kernel_only_stats: stats,
        end_to_end_wall_ms,
        effective_bandwidth_gbs: bw,
        achieved_gflops: gf,
        telemetry_before,
        telemetry_after,
    })
}

/// Runs interleaved A/B CUDA-event measurements (`A, B, B, A, ...`) to reduce thermal drift bias.
pub fn benchmark_interleaved_ab<FA, FB>(
    ctx: &Rc<CudaContext>,
    config: BenchmarkConfig,
    mut launch_baseline: FA,
    mut launch_candidate: FB,
) -> Result<(TimingStats, TimingStats, AbComparison)>
where
    FA: FnMut(&CudaStream) -> Result<()>,
    FB: FnMut(&CudaStream) -> Result<()>,
{
    if config.measured_iterations == 0 || config.launches_per_sample == 0 {
        return Err(KernelxError::InvalidWorkload {
            reason: "measured_iterations and launches_per_sample must both be > 0".to_string(),
        });
    }

    let stream = CudaStream::new(Rc::clone(ctx))?;
    let start_evt = CudaEvent::new(Rc::clone(ctx))?;
    let stop_evt = CudaEvent::new(Rc::clone(ctx))?;

    for _ in 0..config.warmup_iterations {
        launch_baseline(&stream)?;
        launch_candidate(&stream)?;
    }
    stream.synchronize()?;

    let mut base_samples = Vec::with_capacity(config.measured_iterations);
    let mut cand_samples = Vec::with_capacity(config.measured_iterations);
    #[allow(clippy::cast_precision_loss)]
    let batch_divisor = config.launches_per_sample as f64;

    for iter in 0..config.measured_iterations {
        let baseline_first = iter % 2 == 0;
        if baseline_first {
            start_evt.record(&stream)?;
            for _ in 0..config.launches_per_sample {
                launch_baseline(&stream)?;
            }
            stop_evt.record(&stream)?;
            stop_evt.synchronize()?;
            base_samples
                .push((f64::from(stop_evt.elapsed_ms_since(&start_evt)?) * 1000.0) / batch_divisor);

            start_evt.record(&stream)?;
            for _ in 0..config.launches_per_sample {
                launch_candidate(&stream)?;
            }
            stop_evt.record(&stream)?;
            stop_evt.synchronize()?;
            cand_samples
                .push((f64::from(stop_evt.elapsed_ms_since(&start_evt)?) * 1000.0) / batch_divisor);
        } else {
            start_evt.record(&stream)?;
            for _ in 0..config.launches_per_sample {
                launch_candidate(&stream)?;
            }
            stop_evt.record(&stream)?;
            stop_evt.synchronize()?;
            cand_samples
                .push((f64::from(stop_evt.elapsed_ms_since(&start_evt)?) * 1000.0) / batch_divisor);

            start_evt.record(&stream)?;
            for _ in 0..config.launches_per_sample {
                launch_baseline(&stream)?;
            }
            stop_evt.record(&stream)?;
            stop_evt.synchronize()?;
            base_samples
                .push((f64::from(stop_evt.elapsed_ms_since(&start_evt)?) * 1000.0) / batch_divisor);
        }
    }

    let base_stats = summarize_samples_us(&base_samples)?;
    let cand_stats = summarize_samples_us(&cand_samples)?;
    let ab = compare_ab(&base_stats, &cand_stats);
    Ok((base_stats, cand_stats, ab))
}
