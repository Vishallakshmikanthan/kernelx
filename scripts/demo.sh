#!/usr/bin/env bash
# KERNELX reproducible fresh-checkout demo script (Linux / macOS).
# Pass --gpu on a CUDA host for live GPU search + FERRUM ABI bundle export.
set -euo pipefail

STORE_DIR="target/demo_store"
REPORT_PATH="target/demo_report.html"
EXPORT_DIR="target/demo_export_bundle"
USE_GPU=0
if [[ "${1:-}" == "--gpu" ]]; then
  USE_GPU=1
fi

echo "=== 1. KERNELX Doctor (Read-Only Hardware Probe) ==="
cargo run --locked -p kernelx-cli -- doctor

echo "=== 2. Standard Workloads & YAML Validation ==="
cargo run --locked -p kernelx-cli -- workloads list
cargo run --locked -p kernelx-cli -- validate workloads/rmsnorm_small.yaml

rm -rf "$STORE_DIR" "$EXPORT_DIR"

if [[ "$USE_GPU" -eq 1 ]]; then
  echo "=== 3. Live GPU Evolutionary Search (fused_residual_rmsnorm 2048x4096) ==="
  cargo run --locked -p kernelx-cli -- run --op fused_residual_rmsnorm --rows 2048 --cols 4096 --strategy evolutionary --budget 8 --seed 7 --store "$STORE_DIR" --run-id demo_gpu_fused
  cargo run --locked -p kernelx-cli -- status --store "$STORE_DIR"
  cargo run --locked -p kernelx-cli -- inspect --store "$STORE_DIR" --run-id demo_gpu_fused
  cargo run --locked -p kernelx-cli -- export --store "$STORE_DIR" --run-id demo_gpu_fused --out "$EXPORT_DIR"
  cargo run --locked -p kernelx-cli -- report --store "$STORE_DIR" --run-id demo_gpu_fused --out "$REPORT_PATH"
  echo "Demo complete! Exported bundle: $EXPORT_DIR | Report: $REPORT_PATH"
else
  echo "=== 3. CPU-Safe Simulated Run (Explicitly Tagged cpu_simulation) ==="
  cargo run --locked -p kernelx-cli -- run --op fused_residual_rmsnorm --rows 128 --cols 4096 --strategy evolutionary --budget 6 --seed 42 --store "$STORE_DIR" --run-id demo_sim_fused --simulate
  cargo run --locked -p kernelx-cli -- status --store "$STORE_DIR"
  cargo run --locked -p kernelx-cli -- inspect --store "$STORE_DIR" --run-id demo_sim_fused
  cargo run --locked -p kernelx-cli -- report --store "$STORE_DIR" --run-id demo_sim_fused --out "$REPORT_PATH"
  echo "CPU demo complete! Report: $REPORT_PATH (Pass --gpu on a CUDA host for live GPU export)."
fi
