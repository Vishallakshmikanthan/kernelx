use kernelx_compiler::{
    compute_compile_cache_key, render_reviewed_template, validate_nvrtc_flags, BuildArtifactRecord,
    CandidateParams, CompileCache, CompileService, ReductionStrategy, TemplateOp,
};
use kernelx_core::schema::SCHEMA_VERSION_V1;
use kernelx_core::{KernelxError, ResourceLimits, Sha256Digest};
use kernelx_cuda::{
    run_rmsnorm_rowwise_f32, run_softmax_rowwise_f32, CudaContext, CudaModule, RmsNormLaunchConfig,
};
use kernelx_workload::reference::{ref_rmsnorm_rowwise_f32, ref_softmax_rowwise_f32};
use kernelx_workload::registry::DeterministicRng;
use kernelx_workload::NonFinitePolicy;

#[test]
fn rejects_disallowed_flags_and_invalid_template_parameters() {
    assert!(
        validate_nvrtc_flags(&["--use_fast_math".to_string(), "--restrict".to_string()]).is_ok()
    );
    assert!(matches!(
        validate_nvrtc_flags(&["-I/etc/passwd".to_string()]),
        Err(KernelxError::InvalidWorkload { .. })
    ));
    assert!(matches!(
        validate_nvrtc_flags(&["--use_fast_math; rm -rf /".to_string()]),
        Err(KernelxError::InvalidWorkload { .. })
    ));

    // SharedTree requires power-of-two block size (96 must be rejected)
    let bad_tree = CandidateParams {
        op: TemplateOp::RmsNorm,
        block_threads: 96,
        vector_width: 1,
        reduction: ReductionStrategy::SharedTree,
        unroll_factor: 1,
        rows_per_block: 1,
        use_fast_math: false,
    };
    assert!(matches!(
        render_reviewed_template(&bad_tree),
        Err(KernelxError::InvalidLaunchDims { .. })
    ));

    // Invalid vector_width (3) rejected
    let bad_vw = CandidateParams {
        op: TemplateOp::RmsNorm,
        block_threads: 128,
        vector_width: 3,
        reduction: ReductionStrategy::WarpShuffle,
        unroll_factor: 1,
        rows_per_block: 1,
        use_fast_math: false,
    };
    assert!(matches!(
        render_reviewed_template(&bad_vw),
        Err(KernelxError::InvalidWorkload { .. })
    ));
}

#[test]
fn content_addressed_cache_detects_invalidation_and_disk_corruption() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let cache = CompileCache::open(tmp.path()).expect("open cache");

    let src_digest = Sha256Digest::of_bytes(b"fake_cuda_source");
    let key_a = compute_compile_cache_key(&src_digest, "tpl_v1", "sm_120", "13.5", &[]);
    let key_b = compute_compile_cache_key(
        &src_digest,
        "tpl_v1",
        "sm_120",
        "13.5",
        &["--use_fast_math".to_string()],
    );
    assert_ne!(key_a, key_b, "flag change must invalidate cache key");

    let fake_bin = b"\x7fELFFakeCubinPayload1234";
    let record = BuildArtifactRecord {
        schema_version: SCHEMA_VERSION_V1,
        cache_key: key_a.clone(),
        source_sha256: src_digest,
        binary_sha256: Sha256Digest::of_bytes(fake_bin),
        template_id: "rms_norm_tpl_v1".to_string(),
        template_version: "tpl_v1".to_string(),
        entry_symbol: "rmsnorm_rowwise_f32".to_string(),
        target_arch: "sm_120".to_string(),
        nvrtc_version: "13.5".to_string(),
        binary_kind: "cubin".to_string(),
        flags: vec![],
        compile_time_ms: 12,
        diagnostics: String::new(),
        binary_bytes_len: fake_bin.len(),
    };

    cache.put(&record, fake_bin).expect("atomic put");
    let (loaded, bytes) = cache.get(&key_a).expect("get ok").expect("cache hit");
    assert_eq!(loaded, record);
    assert_eq!(bytes, fake_bin);

    // Corrupt 1 byte on disk -> fail-closed DigestMismatch!
    let mut corrupted = fake_bin.to_vec();
    corrupted[5] ^= 0x01;
    std::fs::write(cache.binary_path(&key_a), &corrupted).expect("corrupt bin");
    assert!(matches!(
        cache.get(&key_a),
        Err(KernelxError::DigestMismatch { .. })
    ));
}

#[test]
fn live_nvrtc_compiles_caches_and_runs_multiple_rmsnorm_and_softmax_variants_on_gpu() {
    let limits = ResourceLimits::default();
    let ctx = match CudaContext::new(0, limits) {
        Ok(c) => c,
        Err(KernelxError::Blocked { reason, .. }) => {
            eprintln!("SKIPPED (GPU BLOCKED): {reason}");
            return;
        }
        Err(e) => panic!("unexpected CUDA error: {e}"),
    };

    let tmp = tempfile::tempdir().expect("tempdir");
    let cache = CompileCache::open(tmp.path()).expect("open cache");
    let service = CompileService::new(cache, limits);

    let variants = [
        CandidateParams {
            op: TemplateOp::RmsNorm,
            block_threads: 128,
            vector_width: 1,
            reduction: ReductionStrategy::WarpShuffle,
            unroll_factor: 1,
            rows_per_block: 1,
            use_fast_math: false,
        },
        CandidateParams {
            op: TemplateOp::RmsNorm,
            block_threads: 256,
            vector_width: 4,
            reduction: ReductionStrategy::SharedTree,
            unroll_factor: 4,
            rows_per_block: 1,
            use_fast_math: false,
        },
        CandidateParams {
            op: TemplateOp::Softmax,
            block_threads: 256,
            vector_width: 1,
            reduction: ReductionStrategy::SharedTree,
            unroll_factor: 2,
            rows_per_block: 1,
            use_fast_math: false,
        },
    ];

    let rows = 32_u32;
    let cols = 1024_u32;
    let mut rng = DeterministicRng::seeded(777);
    let x: Vec<f32> = (0..(rows * cols) as usize)
        .map(|_| rng.next_f32_in_range(-3.0, 3.0))
        .collect();
    let w: Vec<f32> = (0..cols as usize)
        .map(|_| rng.next_f32_in_range(0.5, 1.5))
        .collect();
    let exp_rms = ref_rmsnorm_rowwise_f32(
        &x,
        &w,
        rows as usize,
        cols as usize,
        1e-5,
        NonFinitePolicy::Reject,
    )
    .expect("ref rms");
    let exp_sm = ref_softmax_rowwise_f32(&x, rows as usize, cols as usize, NonFinitePolicy::Reject)
        .expect("ref sm");

    for params in variants {
        let rendered = render_reviewed_template(&params).expect("render");
        let resp1 = service
            .compile_for_device(ctx.device_info(), &rendered, &[])
            .expect("first compile (miss)");
        assert!(!resp1.cache_hit, "first build must be a cache miss");

        let resp2 = service
            .compile_for_device(ctx.device_info(), &rendered, &[])
            .expect("second compile (hit)");
        assert!(resp2.cache_hit, "second build must be a verified cache hit");
        assert_eq!(resp1.artifact.binary_sha256, resp2.artifact.binary_sha256);

        let module = CudaModule::load_image(ctx.clone(), &resp2.binary_bytes).expect("load cubin");
        match params.op {
            TemplateOp::RmsNorm => {
                let (got, ms) = run_rmsnorm_rowwise_f32(
                    &ctx,
                    &module,
                    &x,
                    &w,
                    RmsNormLaunchConfig {
                        rows,
                        cols,
                        eps: 1e-5,
                        block_threads: params.block_threads,
                    },
                )
                .expect("run rms variant");
                let max_err = got
                    .iter()
                    .zip(exp_rms.iter())
                    .map(|(g, e)| (f64::from(*g) - f64::from(*e)).abs())
                    .fold(0.0_f64, f64::max);
                assert!(max_err <= 1e-5, "rmsnorm variant max_err={max_err}");
                eprintln!(
                    "  PASS P03 variant op=rmsnorm red={:?} vw={} blk={} compile_ms={} bin={}B max_err={max_err:.3e} run_ms={ms:.4}",
                    params.reduction, params.vector_width, params.block_threads,
                    resp1.artifact.compile_time_ms, resp1.artifact.binary_bytes_len
                );
            }
            TemplateOp::Softmax => {
                let (got, ms) =
                    run_softmax_rowwise_f32(&ctx, &module, &x, rows, cols, params.block_threads)
                        .expect("run sm variant");
                let max_err = got
                    .iter()
                    .zip(exp_sm.iter())
                    .map(|(g, e)| (f64::from(*g) - f64::from(*e)).abs())
                    .fold(0.0_f64, f64::max);
                assert!(max_err <= 1e-5, "softmax variant max_err={max_err}");
                eprintln!(
                    "  PASS P03 variant op=softmax red={:?} vw={} blk={} compile_ms={} bin={}B max_err={max_err:.3e} run_ms={ms:.4}",
                    params.reduction, params.vector_width, params.block_threads,
                    resp1.artifact.compile_time_ms, resp1.artifact.binary_bytes_len
                );
            }
            _ => unreachable!(),
        }
    }
    assert_eq!(ctx.allocated_bytes(), 0);
}
