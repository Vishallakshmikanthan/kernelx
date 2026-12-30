use kernelx_core::{KernelxError, ResourceLimits};
use kernelx_cuda::{
    compile_cuda_for_device, run_vector_add_f32, AllocationBudget, CudaContext, CudaModule,
};
use kernelx_workload::reference::ref_vector_add_f32;
use kernelx_workload::registry::DeterministicRng;
use kernelx_workload::NonFinitePolicy;

const VECTOR_ADD_SRC: &str = include_str!("../../../kernels/cuda/vector_add.cu");

#[test]
fn cpu_safe_allocation_budget_enforces_cap_and_overflow() {
    let budget = AllocationBudget::new(1024);
    assert_eq!(budget.allocated_bytes(), 0);
    budget.try_reserve(600).expect("600 <= 1024");
    assert_eq!(budget.allocated_bytes(), 600);

    assert!(matches!(
        budget.try_reserve(500),
        Err(KernelxError::LimitExceeded {
            resource: "device_memory_bytes",
            requested: 1100,
            limit: 1024
        })
    ));
    assert_eq!(budget.allocated_bytes(), 600);

    assert!(matches!(
        budget.try_reserve(u64::MAX),
        Err(KernelxError::ArithmeticOverflow { .. })
    ));

    budget.release(600);
    assert_eq!(budget.allocated_bytes(), 0);
}

#[test]
fn gpu_vector_add_matches_f64_cpu_reference_on_small_odd_and_large_inputs() {
    let limits = ResourceLimits::default();
    let ctx = match CudaContext::new(0, limits) {
        Ok(c) => c,
        Err(KernelxError::Blocked { reason, .. }) => {
            // Honest CPU-only CI behavior: never simulate GPU results when no CUDA driver exists.
            eprintln!("SKIPPED (GPU BLOCKED on this host): {reason}");
            return;
        }
        Err(e) => panic!("unexpected CUDA init error: {e}"),
    };

    let info = ctx.device_info();
    eprintln!(
        "LIVE GPU: {} | CC {}.{} ({}) | SMs={} | warp={} | free={} MiB / total={} MiB",
        info.name,
        info.compute_capability.0,
        info.compute_capability.1,
        info.sm_arch(),
        info.multiprocessor_count,
        info.warp_size,
        info.free_vram_bytes / (1024 * 1024),
        info.total_vram_bytes / (1024 * 1024),
    );

    let artifact = compile_cuda_for_device(VECTOR_ADD_SRC, "vector_add.cu", info, &[], &limits)
        .expect("NVRTC compilation of reviewed vector_add.cu must succeed");
    eprintln!(
        "NVRTC {:?} target={} nvrtc={}.{} size={} bytes",
        artifact.kind,
        artifact.target_arch,
        artifact.nvrtc_version.0,
        artifact.nvrtc_version.1,
        artifact.image.len()
    );

    let module =
        CudaModule::load_image(ctx.clone(), &artifact.image).expect("cuModuleLoadData must load");

    // Test exact worked example (N=4, N=10), odd tail (N=1023), medium (65536), and large (1M)
    for (n, block_threads) in [
        (4_usize, 4_u32),
        (10, 4),
        (1023, 256),
        (65_536, 256),
        (1_048_576, 256),
    ] {
        let mut rng = DeterministicRng::seeded(1729 + n as u64);
        let a: Vec<f32> = (0..n).map(|_| rng.next_f32_in_range(-10.0, 10.0)).collect();
        let b: Vec<f32> = (0..n).map(|_| rng.next_f32_in_range(-10.0, 10.0)).collect();
        let expected = ref_vector_add_f32(&a, &b, NonFinitePolicy::Reject).expect("cpu ref");

        let (got, elapsed_ms) =
            run_vector_add_f32(&ctx, &module, &a, &b, block_threads).expect("gpu vector_add");
        assert_eq!(got.len(), expected.len());
        let mut max_err = 0.0_f64;
        for (idx, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
            assert!(g.is_finite(), "non-finite GPU output at n={n} idx={idx}");
            let diff = f64::from((g - e).abs());
            if diff > max_err {
                max_err = diff;
            }
            assert!(
                diff <= 1e-6,
                "GPU mismatch at n={n} idx={idx}: got={g}, expected={e}, diff={diff}"
            );
        }
        assert_eq!(
            ctx.allocated_bytes(),
            0,
            "VRAM budget must return to 0 after RAII buffer reclamation"
        );
        eprintln!(
            "  PASS vector_add n={n:<7} block={block_threads:<3} max_abs_err={max_err:.3e} single_launch_ms={elapsed_ms:.4}"
        );
    }
}
