use kernelx_core::{KernelxError, LaunchDims, ResourceLimits};
use kernelx_cuda::{
    compile_cuda_for_device, run_vector_add_f32, CudaBuffer, CudaContext, CudaEvent, CudaModule,
    CudaStream,
};

const VECTOR_ADD_SRC: &str = include_str!("../../../kernels/cuda/vector_add.cu");

#[test]
fn gpu_allocation_budget_enforces_cap_and_recovers_on_raii_drop() {
    let tight_limits = ResourceLimits {
        max_device_memory_bytes: 4096,
        ..ResourceLimits::default()
    };
    let ctx = match CudaContext::new(0, tight_limits) {
        Ok(c) => c,
        Err(KernelxError::Blocked { reason, .. }) => {
            eprintln!("SKIPPED (GPU BLOCKED): {reason}");
            return;
        }
        Err(e) => panic!("unexpected CUDA error: {e}"),
    };

    {
        let buf1 = CudaBuffer::<f32>::alloc(ctx.clone(), 512).expect("2048 B fits in 4096 B");
        assert_eq!(ctx.allocated_bytes(), 2048);

        let too_big = CudaBuffer::<f32>::alloc(ctx.clone(), 1024);
        assert!(matches!(
            too_big,
            Err(KernelxError::LimitExceeded {
                resource: "device_memory_bytes",
                requested: 6144,
                limit: 4096
            })
        ));
        assert_eq!(ctx.allocated_bytes(), 2048);
        drop(buf1);
    }
    assert_eq!(ctx.allocated_bytes(), 0);

    let buf3 = CudaBuffer::<f32>::alloc(ctx.clone(), 1024).expect("4096 B fits after drop");
    assert_eq!(ctx.allocated_bytes(), 4096);
    drop(buf3);
    assert_eq!(ctx.allocated_bytes(), 0);
}

#[test]
fn gpu_driver_error_mapping_nvrtc_diagnostics_and_event_reclamation() {
    let limits = ResourceLimits::default();
    let ctx = match CudaContext::new(0, limits) {
        Ok(c) => c,
        Err(KernelxError::Blocked { reason, .. }) => {
            eprintln!("SKIPPED (GPU BLOCKED): {reason}");
            return;
        }
        Err(e) => panic!("unexpected CUDA error: {e}"),
    };

    // 1. NVRTC syntax error captures compiler diagnostic message cleanly.
    let bad_src = r#"extern "C" __global__ void broken(float* x) { undeclared_symbol = 1; }"#;
    let bad_compile =
        compile_cuda_for_device(bad_src, "broken.cu", ctx.device_info(), &[], &limits);
    match bad_compile {
        Err(KernelxError::Blocked { capability, reason }) => {
            assert_eq!(capability, "nvrtc:compile");
            assert!(
                reason.contains("undeclared_symbol") || reason.contains("error"),
                "expected NVRTC diagnostic log, got: {reason}"
            );
        }
        other => panic!("expected NVRTC compile failure, got: {other:?}"),
    }

    // 2. Missing kernel symbol maps cleanly to CUDA_ERROR_NOT_FOUND.
    let art = compile_cuda_for_device(
        VECTOR_ADD_SRC,
        "vector_add.cu",
        ctx.device_info(),
        &[],
        &limits,
    )
    .expect("valid compile");
    let module = CudaModule::load_image(ctx.clone(), &art.image).expect("load module");
    let missing_sym = module.get_function("nonexistent_kernel_symbol");
    match missing_sym {
        Err(KernelxError::Blocked { capability, reason }) => {
            assert_eq!(capability, "cuda:cuModuleGetFunction");
            assert!(
                reason.contains("NOT_FOUND"),
                "expected CUDA_ERROR_NOT_FOUND, got: {reason}"
            );
        }
        other => panic!("expected missing symbol error, got: {other:?}"),
    }

    // 3. Invalid LaunchDims rejected safely before calling CUDA driver.
    let bad_dims = LaunchDims {
        grid: [1, 1, 1],
        block: [2048, 1, 1],
        shared_mem_bytes: 0,
    };
    let launch_err = ctx.limits().validate_launch_dims(&bad_dims);
    assert!(matches!(
        launch_err,
        Err(KernelxError::LimitExceeded {
            resource: "threads_per_block",
            ..
        })
    ));

    let a = vec![1.0_f32, 2.0, 3.0, 4.0];
    let b = vec![10.0_f32, 20.0, 30.0, 40.0];
    assert!(matches!(
        run_vector_add_f32(&ctx, &module, &a, &b, 2048),
        Err(KernelxError::LimitExceeded {
            resource: "threads_per_block",
            ..
        })
    ));

    // 4. Repeated event-fenced allocation/execution/reclamation cycles leak 0 bytes.
    let stream = CudaStream::new(ctx.clone()).expect("stream");
    for _ in 0..5 {
        let (out, _) = run_vector_add_f32(&ctx, &module, &a, &b, 32).expect("cycle run");
        assert_eq!(out, vec![11.0, 22.0, 33.0, 44.0]);
        assert_eq!(ctx.allocated_bytes(), 0);
    }

    // Explicit event synchronization test
    let evt = CudaEvent::new(ctx.clone()).expect("event");
    let buf = CudaBuffer::from_slice(ctx.clone(), &a).expect("from_slice");
    evt.record(&stream).expect("record");
    buf.release_after_event(&evt).expect("release_after_event");
    assert_eq!(ctx.allocated_bytes(), 0);
}
