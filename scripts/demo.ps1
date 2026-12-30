<#
.SYNOPSIS
  KERNELX reproducible fresh-checkout demo script (Windows PowerShell).
.PARAMETER Gpu
  Pass -Gpu to run live CUDA compilation, P04 verification, P05 benchmarking, and FERRUM ABI export.
  Default runs CPU-safe simulation mode (clearly tagged `cpu_simulation`).
#>
param(
    [switch]$Gpu
)

$ErrorActionPreference = "Stop"
$StoreDir = "target\demo_store"
$ReportPath = "target\demo_report.html"
$ExportDir = "target\demo_export_bundle"

Write-Host "=== 1. KERNELX Doctor (Read-Only Hardware Probe) ===" -ForegroundColor Cyan
cargo run --locked -p kernelx-cli -- doctor

Write-Host "`n=== 2. Standard Workloads & YAML Validation ===" -ForegroundColor Cyan
cargo run --locked -p kernelx-cli -- workloads list
cargo run --locked -p kernelx-cli -- validate workloads\rmsnorm_small.yaml

if (Test-Path $StoreDir) { Remove-Item -Recurse -Force $StoreDir }
if (Test-Path $ExportDir) { Remove-Item -Recurse -Force $ExportDir }

if ($Gpu) {
    Write-Host "`n=== 3. Live GPU Evolutionary Search (fused_residual_rmsnorm 2048x4096) ===" -ForegroundColor Green
    cargo run --locked -p kernelx-cli -- run --op fused_residual_rmsnorm --rows 2048 --cols 4096 --strategy evolutionary --budget 8 --seed 7 --store $StoreDir --run-id demo_gpu_fused
    cargo run --locked -p kernelx-cli -- status --store $StoreDir
    cargo run --locked -p kernelx-cli -- inspect --store $StoreDir --run-id demo_gpu_fused
    cargo run --locked -p kernelx-cli -- export --store $StoreDir --run-id demo_gpu_fused --out $ExportDir
    cargo run --locked -p kernelx-cli -- report --store $StoreDir --run-id demo_gpu_fused --out $ReportPath
    Write-Host "`nDemo complete! Exported FERRUM ABI bundle: $ExportDir | HTML report: $ReportPath" -ForegroundColor Green
} else {
    Write-Host "`n=== 3. CPU-Safe Simulated Run (Explicitly Tagged cpu_simulation) ===" -ForegroundColor Yellow
    cargo run --locked -p kernelx-cli -- run --op fused_residual_rmsnorm --rows 128 --cols 4096 --strategy evolutionary --budget 6 --seed 42 --store $StoreDir --run-id demo_sim_fused --simulate
    cargo run --locked -p kernelx-cli -- status --store $StoreDir
    cargo run --locked -p kernelx-cli -- inspect --store $StoreDir --run-id demo_sim_fused
    cargo run --locked -p kernelx-cli -- report --store $StoreDir --run-id demo_sim_fused --out $ReportPath
    Write-Host "`nCPU demo complete! HTML report: $ReportPath (Pass -Gpu on a CUDA machine for live RTX export)." -ForegroundColor Yellow
}
