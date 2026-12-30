//! Trusted CUDA-event microbenchmark harness, statistics, and thermal telemetry (Phase P05).

pub mod harness;
pub mod stats;
pub mod telemetry;

pub use harness::{
    benchmark_cuda_kernel, benchmark_interleaved_ab, BenchmarkConfig, KernelBenchmarkResult,
};
pub use stats::{
    achieved_gflops, compare_ab, effective_bandwidth_gbs, summarize_samples_us, AbComparison,
    ComparisonOutcome, TimingStats,
};
pub use telemetry::{sample_gpu_telemetry, ThermalTelemetry};
