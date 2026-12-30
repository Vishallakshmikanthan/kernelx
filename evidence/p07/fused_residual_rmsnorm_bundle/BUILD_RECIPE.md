# KERNELX Build Recipe

- **ABI Version:** `kernelx_ferrum_abi_v1`
- **Operator:** `fused_residual_rmsnorm` (`fused_residual_rmsnorm_f32`)
- **Target Architecture:** `sm_120` (`cubin`)
- **NVRTC Version:** `13.5`
- **Flags:** `--restrict`
- **Source SHA-256:** `9b58e814985caa36e5dd221b68cfbc1dff4333132a2367edb484ce8b2fb3e2a1`
- **Binary SHA-256:** `03afdc9c9d0305c901301513baaeffc11b2e698d1dd77f3691e95613cc9c16e2`
- **Launch Contract:** `block_threads=256`, `rows_per_block=1`, `vector_width=4`, `grid=ceil(rows / rows_per_block)`
- **Verified Evidence:** mode=`real_gpu`, cases=`4`, worst_abs_err=`1.431e-6`, median=`397.39 us`, speedup=`1.223x`, bw=`337.8 GB/s`
