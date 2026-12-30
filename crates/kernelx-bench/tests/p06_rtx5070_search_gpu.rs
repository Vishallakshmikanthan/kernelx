//! Live RTX 5070 (`sm_120`) Phase P06 offline search comparison:
//! Grid vs Random vs Evolutionary on DRAM-sized `rms_norm` (`2048x4096`) and `softmax` (`1024x4096`),
//! with P04 correctness verification, ExperimentStore WAL+checkpoint persistence, and held-out A/B validation.

use kernelx_bench::{
    benchmark_cuda_kernel, benchmark_interleaved_ab, effective_bandwidth_gbs, sample_gpu_telemetry,
    BenchmarkConfig, ComparisonOutcome, ThermalTelemetry,
};
use kernelx_compiler::{
    render_reviewed_template, CandidateParams, CompileCache, CompileService, ReductionStrategy,
    TemplateOp,
};
use kernelx_core::{ExecutionMode, LaunchDims, ResourceLimits, Result, RunId};
use kernelx_cuda::{launch_rmsnorm_raw, launch_softmax_raw, CudaBuffer, CudaContext, CudaModule};
use kernelx_search::{
    CandidateEvaluator, CandidateGenome, EvaluationOutcome, ReductionKind, SearchConfig,
    SearchEngine, SearchOp, SearchSpace, SearchStrategy,
};
use kernelx_store::{ExperimentStore, RunManifest, RunStatus};
use kernelx_verify::{verify_gpu_rmsnorm_module, verify_gpu_softmax_module};
use kernelx_workload::registry::DeterministicRng;
use serde::Serialize;
use std::path::PathBuf;
use std::rc::Rc;
use tempfile::TempDir;

fn gen_vec(rng: &mut DeterministicRng, n: usize, min: f32, max: f32) -> Vec<f32> {
    (0..n).map(|_| rng.next_f32_in_range(min, max)).collect()
}

fn to_compiler_params(g: &CandidateGenome) -> CandidateParams {
    CandidateParams {
        op: match g.op {
            SearchOp::VectorAdd => TemplateOp::VectorAdd,
            SearchOp::FusedElementwise => TemplateOp::FusedElementwise,
            SearchOp::Softmax => TemplateOp::Softmax,
            SearchOp::RmsNorm => TemplateOp::RmsNorm,
            SearchOp::SwiGlu => TemplateOp::SwiGlu,
            SearchOp::FusedResidualRmsNorm => TemplateOp::FusedResidualRmsNorm,
        },
        block_threads: g.block_threads,
        vector_width: g.vector_width,
        reduction: match g.reduction {
            ReductionKind::WarpShuffle => ReductionStrategy::WarpShuffle,
            ReductionKind::SharedTree => ReductionStrategy::SharedTree,
        },
        unroll_factor: g.unroll_factor,
        rows_per_block: g.rows_per_block,
        use_fast_math: g.use_fast_math,
    }
}

struct LiveGpuEvaluator {
    ctx: Rc<CudaContext>,
    compile_svc: CompileService,
    op: SearchOp,
    rows: u32,
    cols: u32,
    eps: f32,
    d_x: CudaBuffer<f32>,
    d_w: Option<CudaBuffer<f32>>,
    d_y: CudaBuffer<f32>,
    bench_cfg: BenchmarkConfig,
    bytes_transferred: u64,
    declared_flops: u64,
}

impl LiveGpuEvaluator {
    fn new_rmsnorm(
        ctx: Rc<CudaContext>,
        cache_dir: &std::path::Path,
        rows: u32,
        cols: u32,
        eps: f32,
    ) -> Result<Self> {
        let cache = CompileCache::open(cache_dir)?;
        let compile_svc = CompileService::new(cache, ResourceLimits::default());
        let n = (rows as usize) * (cols as usize);
        let mut rng = DeterministicRng::seeded(0x0006_0001);
        let x = gen_vec(&mut rng, n, -2.0, 2.0);
        let w = gen_vec(&mut rng, cols as usize, 0.5, 1.5);
        let mut d_x = CudaBuffer::<f32>::alloc(Rc::clone(&ctx), n)?;
        let mut d_w = CudaBuffer::<f32>::alloc(Rc::clone(&ctx), cols as usize)?;
        let d_y = CudaBuffer::<f32>::alloc(Rc::clone(&ctx), n)?;
        d_x.copy_from_host(&x)?;
        d_w.copy_from_host(&w)?;
        // Read x (n*4), read w (cols*4), write y (n*4).
        let bytes_transferred = (2 * (n as u64) + u64::from(cols)) * 4;
        let declared_flops = 4 * (n as u64);
        Ok(Self {
            ctx,
            compile_svc,
            op: SearchOp::RmsNorm,
            rows,
            cols,
            eps,
            d_x,
            d_w: Some(d_w),
            d_y,
            bench_cfg: BenchmarkConfig {
                warmup_iterations: 10,
                measured_iterations: 40,
                launches_per_sample: 3,
            },
            bytes_transferred,
            declared_flops,
        })
    }

    fn new_softmax(
        ctx: Rc<CudaContext>,
        cache_dir: &std::path::Path,
        rows: u32,
        cols: u32,
    ) -> Result<Self> {
        let cache = CompileCache::open(cache_dir)?;
        let compile_svc = CompileService::new(cache, ResourceLimits::default());
        let n = (rows as usize) * (cols as usize);
        let mut rng = DeterministicRng::seeded(0x0006_0002);
        let x = gen_vec(&mut rng, n, -4.0, 4.0);
        let mut d_x = CudaBuffer::<f32>::alloc(Rc::clone(&ctx), n)?;
        let d_y = CudaBuffer::<f32>::alloc(Rc::clone(&ctx), n)?;
        d_x.copy_from_host(&x)?;
        let bytes_transferred = 2 * (n as u64) * 4;
        let declared_flops = 5 * (n as u64);
        Ok(Self {
            ctx,
            compile_svc,
            op: SearchOp::Softmax,
            rows,
            cols,
            eps: 0.0,
            d_x,
            d_w: None,
            d_y,
            bench_cfg: BenchmarkConfig {
                warmup_iterations: 10,
                measured_iterations: 40,
                launches_per_sample: 3,
            },
            bytes_transferred,
            declared_flops,
        })
    }

    fn compile_module(&self, genome: &CandidateGenome) -> Result<(CudaModule, f64)> {
        let params = to_compiler_params(genome);
        let rendered = render_reviewed_template(&params)?;
        let resp = self
            .compile_svc
            .compile_for_device(self.ctx.device_info(), &rendered, &[])?;
        let module = CudaModule::load_image(Rc::clone(&self.ctx), &resp.binary_bytes)?;
        #[allow(clippy::cast_precision_loss)]
        let compile_ms = resp.artifact.compile_time_ms as f64;
        Ok((module, compile_ms))
    }

    fn launch_dims(&self, genome: &CandidateGenome) -> LaunchDims {
        LaunchDims {
            grid: [self.rows.div_ceil(genome.rows_per_block), 1, 1],
            block: [genome.block_threads, 1, 1],
            shared_mem_bytes: 0,
        }
    }
}

impl CandidateEvaluator for LiveGpuEvaluator {
    fn execution_mode(&self) -> ExecutionMode {
        ExecutionMode::RealGpu
    }

    fn evaluate(&mut self, genome: &CandidateGenome) -> Result<EvaluationOutcome> {
        let (module, compile_ms) = match self.compile_module(genome) {
            Ok(m) => m,
            Err(err) => {
                return Ok(EvaluationOutcome::CompileFailed {
                    reason: err.to_string(),
                });
            }
        };

        // Independent P04 correctness verification on small, odd, and adversarial shapes BEFORE timing.
        let verdict = match self.op {
            SearchOp::RmsNorm => verify_gpu_rmsnorm_module(
                &self.ctx,
                &module,
                genome.block_threads,
                genome.rows_per_block,
                1e-4,
                1e-4,
                404,
            )?,
            SearchOp::Softmax => verify_gpu_softmax_module(
                &self.ctx,
                &module,
                genome.block_threads,
                genome.rows_per_block,
                1e-4,
                1e-4,
                505,
            )?,
            _ => unreachable!(),
        };

        if !verdict.passed {
            return Ok(EvaluationOutcome::CorrectnessFailed {
                max_abs_err: verdict.worst_abs_error,
                reason: verdict
                    .first_failure
                    .unwrap_or_else(|| "verification failed".to_string()),
            });
        }

        // Benchmark on DRAM-sized target tensor using P05 CUDA events.
        let dims = self.launch_dims(genome);
        let res = match self.op {
            SearchOp::RmsNorm => {
                let d_w = self.d_w.as_ref().expect("d_w");
                benchmark_cuda_kernel(
                    &self.ctx,
                    genome.candidate_id().0,
                    self.bench_cfg,
                    self.bytes_transferred,
                    self.declared_flops,
                    |stream| {
                        launch_rmsnorm_raw(
                            &module, stream, &dims, &self.d_x, d_w, &self.d_y, self.rows,
                            self.cols, self.eps,
                        )
                    },
                )?
            }
            SearchOp::Softmax => benchmark_cuda_kernel(
                &self.ctx,
                genome.candidate_id().0,
                self.bench_cfg,
                self.bytes_transferred,
                self.declared_flops,
                |stream| {
                    launch_softmax_raw(
                        &module, stream, &dims, &self.d_x, &self.d_y, self.rows, self.cols,
                    )
                },
            )?,
            _ => unreachable!(),
        };

        Ok(EvaluationOutcome::Verified {
            median_us: res.kernel_only_stats.median_us,
            iqr_us: res.kernel_only_stats.iqr_us,
            p95_us: res
                .kernel_only_stats
                .p95_us
                .unwrap_or(res.kernel_only_stats.median_us),
            compile_ms,
            shared_mem_bytes: genome.shared_mem_bytes(),
            effective_bandwidth_gbs: res.effective_bandwidth_gbs,
            sample_count: res.kernel_only_stats.sample_count,
        })
    }
}

#[derive(Debug, Serialize)]
struct StrategyRunArtifact {
    op: String,
    shape: [u32; 2],
    strategy: SearchStrategy,
    seed: u64,
    total_evaluations: usize,
    verified_count: usize,
    failed_count: usize,
    duplicates_skipped: usize,
    baseline_median_us: f64,
    best_median_us: f64,
    best_genome: CandidateGenome,
    search_speedup_ratio: f64,
    held_out_ab_outcome: ComparisonOutcome,
    held_out_ab_baseline_us: f64,
    held_out_ab_best_us: f64,
    held_out_ab_speedup_ratio: f64,
    held_out_ab_best_bw_gbs: f64,
    pareto_compile_count: usize,
    pareto_smem_count: usize,
}

#[derive(Debug, Serialize)]
struct P06EvidenceReport {
    execution_mode: ExecutionMode,
    device_name: String,
    compute_capability: String,
    telemetry_before: ThermalTelemetry,
    telemetry_after: ThermalTelemetry,
    runs: Vec<StrategyRunArtifact>,
}

#[test]
#[ignore = "requires live CUDA GPU"]
fn p06_live_rtx5070_offline_search_comparison() {
    let ctx = CudaContext::new(0, ResourceLimits::default()).expect("CUDA context");
    let info = ctx.device_info().clone();
    let telemetry_before = sample_gpu_telemetry();

    let cache_dir = TempDir::new().expect("cache dir");
    let store_dir = TempDir::new().expect("store dir");
    let store = ExperimentStore::open(store_dir.path()).expect("open store");

    let mut runs = Vec::new();

    // 1. RMSNorm [2048, 4096] (64 MiB DRAM-bound): compare Grid, Random, Evolutionary (budget=18 each).
    let rms_space = SearchSpace::default_for_op(SearchOp::RmsNorm);
    let rms_base = SearchSpace::baseline_for_op(SearchOp::RmsNorm);
    let mut rms_eval =
        LiveGpuEvaluator::new_rmsnorm(Rc::clone(&ctx), cache_dir.path(), 2048, 4096, 1e-5)
            .expect("rms eval");

    for (idx, strategy) in [
        SearchStrategy::Grid,
        SearchStrategy::Random,
        SearchStrategy::Evolutionary,
    ]
    .into_iter()
    .enumerate()
    {
        let run_id = RunId(format!("p06_rmsnorm_{idx}"));
        let manifest = RunManifest::new_running(
            run_id.clone(),
            "rms_norm",
            vec![2048, 4096],
            format!("{strategy:?}"),
            100 + idx as u64,
            18,
            ExecutionMode::RealGpu,
        );
        store.create_run(&manifest).expect("create run");

        let cfg = SearchConfig::new(strategy, 100 + idx as u64, 18, rms_base);
        let mut engine = SearchEngine::new(rms_space.clone(), cfg).expect("engine");
        let summary = engine
            .run_with_callback(&mut rms_eval, |rec, ckpt| {
                store.append_wal_record(&run_id, rec.eval_index as u64, rec)?;
                store.save_checkpoint(&run_id, ckpt)
            })
            .expect("search run");
        store
            .update_run_status(
                &run_id,
                RunStatus::Completed,
                summary.total_evaluations,
                None,
            )
            .expect("complete run");

        let base_us = summary
            .baseline_record
            .as_ref()
            .and_then(|r| r.outcome.rankable_latency_us())
            .expect("baseline us");
        let best = summary.best_record.as_ref().expect("best record");
        let best_us = best.outcome.rankable_latency_us().expect("best us");

        // Held-out interleaved A/B confirmation on a fresh input seed.
        let mut rng_ho = DeterministicRng::seeded(0xDEAD_BEEF + idx as u64);
        let ho_x = gen_vec(&mut rng_ho, 2048 * 4096, -3.0, 3.0);
        rms_eval.d_x.copy_from_host(&ho_x).expect("copy ho x");

        let (m_base, _) = rms_eval.compile_module(&rms_base).expect("m_base");
        let (m_best, _) = rms_eval.compile_module(&best.genome).expect("m_best");
        let d_base = rms_eval.launch_dims(&rms_base);
        let d_best = rms_eval.launch_dims(&best.genome);
        let d_w = rms_eval.d_w.as_ref().expect("d_w");
        let (ho_base, ho_best, ab) = benchmark_interleaved_ab(
            &ctx,
            BenchmarkConfig {
                warmup_iterations: 15,
                measured_iterations: 60,
                launches_per_sample: 3,
            },
            |stream| {
                launch_rmsnorm_raw(
                    &m_base,
                    stream,
                    &d_base,
                    &rms_eval.d_x,
                    d_w,
                    &rms_eval.d_y,
                    2048,
                    4096,
                    1e-5,
                )
            },
            |stream| {
                launch_rmsnorm_raw(
                    &m_best,
                    stream,
                    &d_best,
                    &rms_eval.d_x,
                    d_w,
                    &rms_eval.d_y,
                    2048,
                    4096,
                    1e-5,
                )
            },
        )
        .expect("held-out ab");

        println!(
            "P06 rms_norm [2048x4096] {strategy:?}: base={base_us:.1}us best={best_us:.1}us ({:.2}x) | held-out A/B: {:.1}us vs {:.1}us ({:.2}x {:?}, {:.1} GB/s)",
            base_us / best_us,
            ho_base.median_us,
            ho_best.median_us,
            ab.speedup,
            ab.outcome,
            effective_bandwidth_gbs(rms_eval.bytes_transferred, ho_best.median_us)
        );

        runs.push(StrategyRunArtifact {
            op: "rms_norm".to_string(),
            shape: [2048, 4096],
            strategy,
            seed: 100 + idx as u64,
            total_evaluations: summary.total_evaluations,
            verified_count: summary.verified_count,
            failed_count: summary.failed_count,
            duplicates_skipped: summary.duplicates_skipped,
            baseline_median_us: base_us,
            best_median_us: best_us,
            best_genome: best.genome,
            search_speedup_ratio: base_us / best_us,
            held_out_ab_outcome: ab.outcome,
            held_out_ab_baseline_us: ho_base.median_us,
            held_out_ab_best_us: ho_best.median_us,
            held_out_ab_speedup_ratio: ab.speedup,
            held_out_ab_best_bw_gbs: effective_bandwidth_gbs(
                rms_eval.bytes_transferred,
                ho_best.median_us,
            ),
            pareto_compile_count: summary.pareto_latency_vs_compile.len(),
            pareto_smem_count: summary.pareto_latency_vs_smem.len(),
        });
    }

    // 2. Softmax [1024, 4096] (32 MiB DRAM-bound): Evolutionary search (budget=18) + held-out A/B.
    let sm_space = SearchSpace::default_for_op(SearchOp::Softmax);
    let sm_base = SearchSpace::baseline_for_op(SearchOp::Softmax);
    let mut sm_eval = LiveGpuEvaluator::new_softmax(Rc::clone(&ctx), cache_dir.path(), 1024, 4096)
        .expect("sm eval");
    let cfg_sm = SearchConfig::new(SearchStrategy::Evolutionary, 2026, 18, sm_base);
    let mut eng_sm = SearchEngine::new(sm_space, cfg_sm).expect("sm engine");
    let sum_sm = eng_sm.run_to_completion(&mut sm_eval).expect("sm run");
    let sm_base_us = sum_sm
        .baseline_record
        .as_ref()
        .and_then(|r| r.outcome.rankable_latency_us())
        .expect("sm base");
    let sm_best = sum_sm.best_record.as_ref().expect("sm best");
    let sm_best_us = sm_best.outcome.rankable_latency_us().expect("sm best us");

    let (m_base, _) = sm_eval.compile_module(&sm_base).expect("sm m_base");
    let (m_best, _) = sm_eval.compile_module(&sm_best.genome).expect("sm m_best");
    let d_base = sm_eval.launch_dims(&sm_base);
    let d_best = sm_eval.launch_dims(&sm_best.genome);
    let (sm_ho_base, sm_ho_best, ab_sm) = benchmark_interleaved_ab(
        &ctx,
        BenchmarkConfig {
            warmup_iterations: 15,
            measured_iterations: 60,
            launches_per_sample: 3,
        },
        |stream| {
            launch_softmax_raw(
                &m_base,
                stream,
                &d_base,
                &sm_eval.d_x,
                &sm_eval.d_y,
                1024,
                4096,
            )
        },
        |stream| {
            launch_softmax_raw(
                &m_best,
                stream,
                &d_best,
                &sm_eval.d_x,
                &sm_eval.d_y,
                1024,
                4096,
            )
        },
    )
    .expect("sm ab");

    println!(
        "P06 softmax [1024x4096] Evolutionary: base={sm_base_us:.1}us best={sm_best_us:.1}us ({:.2}x) | held-out A/B: {:.1}us vs {:.1}us ({:.2}x {:?}, {:.1} GB/s)",
        sm_base_us / sm_best_us,
        sm_ho_base.median_us,
        sm_ho_best.median_us,
        ab_sm.speedup,
        ab_sm.outcome,
        effective_bandwidth_gbs(sm_eval.bytes_transferred, sm_ho_best.median_us)
    );

    runs.push(StrategyRunArtifact {
        op: "softmax".to_string(),
        shape: [1024, 4096],
        strategy: SearchStrategy::Evolutionary,
        seed: 2026,
        total_evaluations: sum_sm.total_evaluations,
        verified_count: sum_sm.verified_count,
        failed_count: sum_sm.failed_count,
        duplicates_skipped: sum_sm.duplicates_skipped,
        baseline_median_us: sm_base_us,
        best_median_us: sm_best_us,
        best_genome: sm_best.genome,
        search_speedup_ratio: sm_base_us / sm_best_us,
        held_out_ab_outcome: ab_sm.outcome,
        held_out_ab_baseline_us: sm_ho_base.median_us,
        held_out_ab_best_us: sm_ho_best.median_us,
        held_out_ab_speedup_ratio: ab_sm.speedup,
        held_out_ab_best_bw_gbs: effective_bandwidth_gbs(
            sm_eval.bytes_transferred,
            sm_ho_best.median_us,
        ),
        pareto_compile_count: sum_sm.pareto_latency_vs_compile.len(),
        pareto_smem_count: sum_sm.pareto_latency_vs_smem.len(),
    });

    let telemetry_after = sample_gpu_telemetry();
    let report = P06EvidenceReport {
        execution_mode: ExecutionMode::RealGpu,
        device_name: info.name,
        compute_capability: format!(
            "{}.{}",
            info.compute_capability.0, info.compute_capability.1
        ),
        telemetry_before,
        telemetry_after,
        runs,
    };

    let out_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../evidence/p06/rtx5070_search_comparison.json");
    std::fs::create_dir_all(out_path.parent().expect("parent")).expect("mkdir");
    let json = serde_json::to_string_pretty(&report).expect("json");
    std::fs::write(&out_path, format!("{json}\n")).expect("write evidence");
    assert_eq!(store.list_runs().expect("list").len(), 3);
}
