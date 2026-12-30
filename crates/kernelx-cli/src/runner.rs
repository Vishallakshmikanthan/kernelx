//! Run execution, live GPU / simulation evaluation, inspection, comparison, and bundle export.

use kernelx_bench::{benchmark_cuda_kernel, BenchmarkConfig};
use kernelx_compiler::{
    render_reviewed_template, CandidateParams, CompileCache, CompileService, ReductionStrategy,
    TemplateOp,
};
use kernelx_core::{DType, ExecutionMode, KernelxError, LaunchDims, ResourceLimits, Result, RunId};
use kernelx_cuda::{
    launch_fused_residual_rmsnorm_raw, launch_rmsnorm_raw, launch_softmax_raw, CudaBuffer,
    CudaContext, CudaModule,
};
use kernelx_export::{
    export_verified_bundle, BundleExportInput, ExportEvidence, ExportManifest, LaunchContract,
};
use kernelx_search::{
    CandidateEvaluator, CandidateGenome, EvaluationOutcome, EvaluationRecord, PromotionDecision,
    ReductionKind, SearchConfig, SearchEngine, SearchOp, SearchSpace, SearchStrategy,
    SearchSummary,
};
use kernelx_store::{ExperimentStore, RunManifest, RunStatus};
use kernelx_verify::{
    verify_gpu_fused_residual_rmsnorm_module, verify_gpu_rmsnorm_module, verify_gpu_softmax_module,
};
use kernelx_workload::registry::DeterministicRng;
use serde::Serialize;
use std::path::Path;
use std::rc::Rc;

pub fn parse_op(s: &str) -> Result<SearchOp> {
    match s {
        "rms_norm" | "rmsnorm" => Ok(SearchOp::RmsNorm),
        "softmax" => Ok(SearchOp::Softmax),
        "fused_residual_rmsnorm" => Ok(SearchOp::FusedResidualRmsNorm),
        other => Err(KernelxError::InvalidWorkload {
            reason: format!(
                "unsupported CLI search op '{other}'; choose rms_norm, softmax, or fused_residual_rmsnorm"
            ),
        }),
    }
}

pub fn parse_strategy(s: &str) -> Result<SearchStrategy> {
    match s {
        "grid" => Ok(SearchStrategy::Grid),
        "random" => Ok(SearchStrategy::Random),
        "evolutionary" | "evo" => Ok(SearchStrategy::Evolutionary),
        other => Err(KernelxError::InvalidWorkload {
            reason: format!("unsupported strategy '{other}'; choose grid, random, or evolutionary"),
        }),
    }
}

pub fn to_compiler_params(g: &CandidateGenome) -> CandidateParams {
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

fn gen_vec(rng: &mut DeterministicRng, n: usize, min: f32, max: f32) -> Vec<f32> {
    (0..n).map(|_| rng.next_f32_in_range(min, max)).collect()
}

/// Deterministic CPU-only simulation evaluator explicitly tagged [`ExecutionMode::CpuSimulation`].
struct CpuSimEvaluator;

impl CandidateEvaluator for CpuSimEvaluator {
    fn execution_mode(&self) -> ExecutionMode {
        ExecutionMode::CpuSimulation
    }

    fn evaluate(&mut self, genome: &CandidateGenome) -> Result<EvaluationOutcome> {
        let mut lat = 150.0_f64;
        if genome.vector_width == 4 {
            lat -= 35.0;
        }
        if genome.reduction == ReductionKind::WarpShuffle {
            lat -= 12.0;
        }
        lat += match genome.block_threads {
            256 | 512 => 0.0,
            128 => 8.0,
            _ => 22.0,
        };
        lat += match genome.unroll_factor {
            2 | 4 => 0.0,
            _ => 6.0,
        };
        Ok(EvaluationOutcome::Verified {
            median_us: lat,
            iqr_us: 1.0,
            p95_us: lat * 1.02,
            compile_ms: 5.0 + f64::from(genome.unroll_factor),
            shared_mem_bytes: genome.shared_mem_bytes(),
            effective_bandwidth_gbs: 6400.0 / lat,
            sample_count: 30,
        })
    }
}

struct LiveGpuCliEvaluator {
    ctx: Rc<CudaContext>,
    compile_svc: CompileService,
    op: SearchOp,
    rows: u32,
    cols: u32,
    d_x: CudaBuffer<f32>,
    d_res: Option<CudaBuffer<f32>>,
    d_w: Option<CudaBuffer<f32>>,
    d_sum: Option<CudaBuffer<f32>>,
    d_y: CudaBuffer<f32>,
    bytes_transferred: u64,
    declared_flops: u64,
    bench_cfg: BenchmarkConfig,
}

impl LiveGpuCliEvaluator {
    fn new(
        ctx: Rc<CudaContext>,
        cache_dir: &Path,
        op: SearchOp,
        rows: u32,
        cols: u32,
    ) -> Result<Self> {
        let cache = CompileCache::open(cache_dir)?;
        let compile_svc = CompileService::new(cache, ResourceLimits::default());
        let n =
            (rows as usize)
                .checked_mul(cols as usize)
                .ok_or(KernelxError::ArithmeticOverflow {
                    operation: "cli_tensor_len",
                })?;
        let mut rng = DeterministicRng::seeded(0x0007_0001);
        let x = gen_vec(&mut rng, n, -2.0, 2.0);
        let mut d_x = CudaBuffer::<f32>::alloc(Rc::clone(&ctx), n)?;
        let d_y = CudaBuffer::<f32>::alloc(Rc::clone(&ctx), n)?;
        d_x.copy_from_host(&x)?;

        let (d_res, d_w, d_sum, bytes_transferred, declared_flops) = match op {
            SearchOp::RmsNorm => {
                let w = gen_vec(&mut rng, cols as usize, 0.5, 1.5);
                let mut buf_w = CudaBuffer::<f32>::alloc(Rc::clone(&ctx), cols as usize)?;
                buf_w.copy_from_host(&w)?;
                (
                    None,
                    Some(buf_w),
                    None,
                    (2 * (n as u64) + u64::from(cols)) * 4,
                    4 * (n as u64),
                )
            }
            SearchOp::Softmax => (None, None, None, 2 * (n as u64) * 4, 5 * (n as u64)),
            SearchOp::FusedResidualRmsNorm => {
                let r = gen_vec(&mut rng, n, -1.5, 1.5);
                let w = gen_vec(&mut rng, cols as usize, 0.5, 1.5);
                let mut buf_r = CudaBuffer::<f32>::alloc(Rc::clone(&ctx), n)?;
                let mut buf_w = CudaBuffer::<f32>::alloc(Rc::clone(&ctx), cols as usize)?;
                let buf_sum = CudaBuffer::<f32>::alloc(Rc::clone(&ctx), n)?;
                buf_r.copy_from_host(&r)?;
                buf_w.copy_from_host(&w)?;
                // Read x, read r, write sum, read w, write norm.
                (
                    Some(buf_r),
                    Some(buf_w),
                    Some(buf_sum),
                    (4 * (n as u64) + u64::from(cols)) * 4,
                    5 * (n as u64),
                )
            }
            _ => {
                return Err(KernelxError::InvalidWorkload {
                    reason: format!("op {} not supported in CLI live evaluator", op.as_str()),
                });
            }
        };

        Ok(Self {
            ctx,
            compile_svc,
            op,
            rows,
            cols,
            d_x,
            d_res,
            d_w,
            d_sum,
            d_y,
            bytes_transferred,
            declared_flops,
            bench_cfg: BenchmarkConfig {
                warmup_iterations: 10,
                measured_iterations: 40,
                launches_per_sample: 3,
            },
        })
    }
}

impl CandidateEvaluator for LiveGpuCliEvaluator {
    fn execution_mode(&self) -> ExecutionMode {
        ExecutionMode::RealGpu
    }

    fn evaluate(&mut self, genome: &CandidateGenome) -> Result<EvaluationOutcome> {
        let params = to_compiler_params(genome);
        let rendered = render_reviewed_template(&params)?;
        let resp = match self
            .compile_svc
            .compile_for_device(self.ctx.device_info(), &rendered, &[])
        {
            Ok(r) => r,
            Err(err) => {
                return Ok(EvaluationOutcome::CompileFailed {
                    reason: err.to_string(),
                });
            }
        };
        let module = CudaModule::load_image(Rc::clone(&self.ctx), &resp.binary_bytes)?;

        let verdict = match self.op {
            SearchOp::RmsNorm => verify_gpu_rmsnorm_module(
                &self.ctx,
                &module,
                genome.block_threads,
                genome.rows_per_block,
                1e-4,
                1e-4,
                701,
            )?,
            SearchOp::Softmax => verify_gpu_softmax_module(
                &self.ctx,
                &module,
                genome.block_threads,
                genome.rows_per_block,
                1e-4,
                1e-4,
                702,
            )?,
            SearchOp::FusedResidualRmsNorm => verify_gpu_fused_residual_rmsnorm_module(
                &self.ctx,
                &module,
                genome.block_threads,
                genome.rows_per_block,
                1e-4,
                1e-4,
                703,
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

        let dims = LaunchDims {
            grid: [self.rows.div_ceil(genome.rows_per_block), 1, 1],
            block: [genome.block_threads, 1, 1],
            shared_mem_bytes: 0,
        };
        let res = match self.op {
            SearchOp::RmsNorm => {
                let d_w = self.d_w.as_ref().expect("d_w");
                benchmark_cuda_kernel(
                    &self.ctx,
                    genome.candidate_id().0,
                    self.bench_cfg,
                    self.bytes_transferred,
                    self.declared_flops,
                    |s| {
                        launch_rmsnorm_raw(
                            &module, s, &dims, &self.d_x, d_w, &self.d_y, self.rows, self.cols,
                            1e-5,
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
                |s| {
                    launch_softmax_raw(
                        &module, s, &dims, &self.d_x, &self.d_y, self.rows, self.cols,
                    )
                },
            )?,
            SearchOp::FusedResidualRmsNorm => {
                let d_res = self.d_res.as_ref().expect("d_res");
                let d_w = self.d_w.as_ref().expect("d_w");
                let d_sum = self.d_sum.as_ref().expect("d_sum");
                benchmark_cuda_kernel(
                    &self.ctx,
                    genome.candidate_id().0,
                    self.bench_cfg,
                    self.bytes_transferred,
                    self.declared_flops,
                    |s| {
                        launch_fused_residual_rmsnorm_raw(
                            &module, s, &dims, &self.d_x, d_res, d_w, d_sum, &self.d_y, self.rows,
                            self.cols, 1e-5,
                        )
                    },
                )?
            }
            _ => unreachable!(),
        };

        #[allow(clippy::cast_precision_loss)]
        let compile_ms = resp.artifact.compile_time_ms as f64;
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

/// Complete inspection payload returned by `kernelx inspect`.
#[derive(Debug, Clone, Serialize)]
pub struct RunInspection {
    pub manifest: RunManifest,
    pub wal_valid_entries: usize,
    pub wal_truncated_tail_lines: usize,
    pub summary: SearchSummary,
    pub quarantine_count: usize,
}

/// Side-by-side comparison returned by `kernelx compare`.
#[derive(Debug, Clone, Serialize)]
pub struct RunComparison {
    pub run_a_id: String,
    pub run_b_id: String,
    pub run_a_mode: ExecutionMode,
    pub run_b_mode: ExecutionMode,
    pub run_a_best_us: Option<f64>,
    pub run_b_best_us: Option<f64>,
    pub speedup_b_over_a: Option<f64>,
}

/// Executes a search run (`RealGpu` or explicit `--simulate`) and persists full lineage to `store_dir`.
#[allow(clippy::too_many_arguments)]
pub fn execute_run(
    store_dir: &Path,
    run_id_str: &str,
    op: SearchOp,
    rows: u32,
    cols: u32,
    strategy: SearchStrategy,
    budget: usize,
    seed: u64,
    simulate: bool,
) -> Result<RunInspection> {
    let store = ExperimentStore::open(store_dir)?;
    let run_id = RunId(run_id_str.to_string());
    let space = SearchSpace::default_for_op(op);
    let baseline = SearchSpace::baseline_for_op(op);
    let cfg = SearchConfig::new(strategy, seed, budget, baseline);

    let mode = if simulate {
        ExecutionMode::CpuSimulation
    } else {
        ExecutionMode::RealGpu
    };

    let manifest = RunManifest::new_running(
        run_id.clone(),
        op.as_str(),
        vec![u64::from(rows), u64::from(cols)],
        format!("{strategy:?}").to_lowercase(),
        seed,
        budget,
        mode,
    );
    store.create_run(&manifest)?;

    let mut engine = SearchEngine::new(space, cfg)?;
    let summary = if simulate {
        let mut sim = CpuSimEvaluator;
        engine.run_with_callback(&mut sim, |rec, ckpt| {
            store.append_wal_record(&run_id, rec.eval_index as u64, rec)?;
            store.save_checkpoint(&run_id, ckpt)
        })?
    } else {
        let ctx = CudaContext::new(0, ResourceLimits::default())?;
        let cache_dir = store_dir.join("compile_cache");
        let mut gpu = LiveGpuCliEvaluator::new(ctx, &cache_dir, op, rows, cols)?;
        engine.run_with_callback(&mut gpu, |rec, ckpt| {
            store.append_wal_record(&run_id, rec.eval_index as u64, rec)?;
            store.save_checkpoint(&run_id, ckpt)
        })?
    };

    let final_status = match &summary.decision {
        PromotionDecision::HaltedQuarantine { .. } => RunStatus::Quarantined,
        PromotionDecision::NoVerifiedCandidate { .. } => RunStatus::Failed,
        _ => RunStatus::Completed,
    };
    let updated =
        store.update_run_status(&run_id, final_status, summary.total_evaluations, None)?;

    Ok(RunInspection {
        manifest: updated,
        wal_valid_entries: summary.total_evaluations,
        wal_truncated_tail_lines: 0,
        summary,
        quarantine_count: store.list_quarantine(&run_id)?.len(),
    })
}

/// Loads a persisted run manifest + WAL records and reconstructs its [`RunInspection`].
pub fn inspect_run(store_dir: &Path, run_id_str: &str) -> Result<RunInspection> {
    let store = ExperimentStore::open(store_dir)?;
    let run_id = RunId(run_id_str.to_string());
    let manifest = store.load_run(&run_id)?;
    let (records, report): (Vec<EvaluationRecord>, _) = store.recover_wal_records(&run_id)?;
    let op = parse_op(&manifest.op_name)?;
    let space = SearchSpace::default_for_op(op);

    let summary = if let Some(ckpt) = store.load_checkpoint(&run_id)? {
        let eng = SearchEngine::from_checkpoint(space, ckpt)?;
        eng.summary(manifest.execution_mode)
    } else {
        let strategy = parse_strategy(&manifest.strategy_name)?;
        let baseline = SearchSpace::baseline_for_op(op);
        let cfg = SearchConfig::new(strategy, manifest.seed, manifest.max_evaluations, baseline);
        let eng = SearchEngine::new(space, cfg)?;
        let mut s = eng.summary(manifest.execution_mode);
        s.total_evaluations = records.len();
        s.records = records;
        s
    };

    Ok(RunInspection {
        manifest,
        wal_valid_entries: report.valid_entries,
        wal_truncated_tail_lines: report.truncated_tail_lines,
        summary,
        quarantine_count: store.list_quarantine(&run_id)?.len(),
    })
}

/// Compares two persisted runs side-by-side.
pub fn compare_runs(store_dir: &Path, run_a: &str, run_b: &str) -> Result<RunComparison> {
    let a = inspect_run(store_dir, run_a)?;
    let b = inspect_run(store_dir, run_b)?;
    let best_a = a
        .summary
        .best_record
        .as_ref()
        .and_then(|r| r.outcome.rankable_latency_us());
    let best_b = b
        .summary
        .best_record
        .as_ref()
        .and_then(|r| r.outcome.rankable_latency_us());
    let speedup = match (best_a, best_b) {
        (Some(la), Some(lb)) if lb > 0.0 => Some(la / lb),
        _ => None,
    };
    Ok(RunComparison {
        run_a_id: run_a.to_string(),
        run_b_id: run_b.to_string(),
        run_a_mode: a.manifest.execution_mode,
        run_b_mode: b.manifest.execution_mode,
        run_a_best_us: best_a,
        run_b_best_us: best_b,
        speedup_b_over_a: speedup,
    })
}

/// Exports the verified winning candidate of `run_id` into a portable FERRUM ABI bundle.
pub fn export_run_winner(
    store_dir: &Path,
    run_id_str: &str,
    out_dir: &Path,
) -> Result<ExportManifest> {
    let insp = inspect_run(store_dir, run_id_str)?;
    if insp.manifest.execution_mode != ExecutionMode::RealGpu {
        return Err(KernelxError::Blocked {
            capability: "export_verified_gpu_bundle".to_string(),
            reason: format!(
                "refusing to export non-GPU run '{}' (execution_mode={}); run without --simulate on a real GPU first",
                run_id_str, insp.manifest.execution_mode
            ),
        });
    }
    let best = insp
        .summary
        .best_record
        .as_ref()
        .ok_or_else(|| KernelxError::InvalidWorkload {
            reason: format!("run '{run_id_str}' has no verified winning candidate"),
        })?;
    let (median_us, bw_gbs) = match best.outcome {
        EvaluationOutcome::Verified {
            median_us,
            effective_bandwidth_gbs,
            ..
        } => (median_us, effective_bandwidth_gbs),
        _ => {
            return Err(KernelxError::InvalidWorkload {
                reason: "winning record is not verified".to_string(),
            });
        }
    };
    let base_us = insp
        .summary
        .baseline_record
        .as_ref()
        .and_then(|r| r.outcome.rankable_latency_us())
        .unwrap_or(median_us);

    let ctx = CudaContext::new(0, ResourceLimits::default())?;
    let cache = CompileCache::open(store_dir.join("compile_cache"))?;
    let compile_svc = CompileService::new(cache, ResourceLimits::default());
    let params = to_compiler_params(&best.genome);
    let rendered = render_reviewed_template(&params)?;
    let resp = compile_svc.compile_for_device(ctx.device_info(), &rendered, &[])?;

    // Re-verify exported binary before writing bundle to disk!
    let module = CudaModule::load_image(Rc::clone(&ctx), &resp.binary_bytes)?;
    let verdict = match best.genome.op {
        SearchOp::RmsNorm => verify_gpu_rmsnorm_module(
            &ctx,
            &module,
            best.genome.block_threads,
            best.genome.rows_per_block,
            1e-4,
            1e-4,
            999,
        )?,
        SearchOp::Softmax => verify_gpu_softmax_module(
            &ctx,
            &module,
            best.genome.block_threads,
            best.genome.rows_per_block,
            1e-4,
            1e-4,
            999,
        )?,
        SearchOp::FusedResidualRmsNorm => verify_gpu_fused_residual_rmsnorm_module(
            &ctx,
            &module,
            best.genome.block_threads,
            best.genome.rows_per_block,
            1e-4,
            1e-4,
            999,
        )?,
        _ => {
            return Err(KernelxError::InvalidWorkload {
                reason: format!("export unsupported for op {}", best.genome.op.as_str()),
            });
        }
    };
    if !verdict.passed {
        return Err(KernelxError::InvalidWorkload {
            reason: format!(
                "export re-verification failed: {}",
                verdict.first_failure.unwrap_or_default()
            ),
        });
    }

    let input = BundleExportInput {
        operator: best.genome.op.as_str(),
        entry_symbol: &rendered.entry_symbol,
        target_arch: &resp.artifact.target_arch,
        binary_kind: &resp.artifact.binary_kind,
        nvrtc_version: &resp.artifact.nvrtc_version,
        compiler_flags: resp.artifact.flags.clone(),
        supported_dtypes: vec![DType::Fp32],
        cuda_source: &rendered.source,
        binary_bytes: &resp.binary_bytes,
        launch_contract: LaunchContract {
            block_threads: best.genome.block_threads,
            rows_per_block: best.genome.rows_per_block,
            vector_width: best.genome.vector_width,
            shared_mem_bytes: best.genome.shared_mem_bytes(),
            min_rows: 1,
            min_cols: 4,
            alignment_bytes: 16,
            grid_formula: "ceil(rows / rows_per_block)".to_string(),
        },
        evidence: ExportEvidence {
            execution_mode: ExecutionMode::RealGpu,
            device_name: ctx.device_info().name.clone(),
            verification_cases_passed: verdict.cases_passed,
            worst_abs_error: verdict.worst_abs_error,
            median_latency_us: median_us,
            speedup_vs_baseline: base_us / median_us,
            effective_bandwidth_gbs: bw_gbs,
        },
    };
    export_verified_bundle(out_dir, &input)
}
