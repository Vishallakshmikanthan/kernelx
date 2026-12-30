"""Independent PyTorch numerical oracle for KERNELX Phase P01/P04 differential checks.

This script is strictly an optional independent reference oracle—never part of the
Rust production execution path.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import torch
import torch.nn.functional as F


def max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.to(torch.float64) - b.to(torch.float64)).abs().max().item())


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    fixtures_dir = repo_root / "tests" / "fixtures"

    results: dict[str, object] = {
        "schema_version": 1,
        "oracle": f"pytorch {torch.__version__}",
        "cuda_available": bool(torch.cuda.is_available()),
        "torch_cuda_version": torch.version.cuda,
        "execution_device": "cpu_float64_oracle",
        "checks": [],
    }

    # 1. Cross-check P00 deterministic fixtures
    va = json.loads((fixtures_dir / "vector_add_small.json").read_text(encoding="utf-8"))
    va_a = torch.tensor(va["a"], dtype=torch.float64)
    va_b = torch.tensor(va["b"], dtype=torch.float64)
    va_exp = torch.tensor(va["expected_c"], dtype=torch.float64)
    va_err = max_abs_diff((va_a + va_b).to(torch.float32), va_exp)
    results["checks"].append({"id": "vector_add_small", "max_abs_err": va_err, "pass": va_err <= va["atol"]})

    sm = json.loads((fixtures_dir / "softmax_small.json").read_text(encoding="utf-8"))
    sm_x = torch.tensor(sm["input"], dtype=torch.float64).reshape(sm["shape"])
    sm_exp = torch.tensor(sm["expected_output"], dtype=torch.float64).reshape(sm["shape"])
    sm_out = F.softmax(sm_x, dim=-1).to(torch.float32)
    sm_err = max_abs_diff(sm_out, sm_exp)
    results["checks"].append({"id": "softmax_small", "max_abs_err": sm_err, "pass": sm_err <= sm["atol"]})

    rms = json.loads((fixtures_dir / "rmsnorm_small.json").read_text(encoding="utf-8"))
    rms_x = torch.tensor(rms["input"], dtype=torch.float64).reshape(rms["shape"])
    rms_w = torch.tensor(rms["weight"], dtype=torch.float64)
    rms_exp = torch.tensor(rms["expected_output"], dtype=torch.float64).reshape(rms["shape"])
    rms_out = (rms_x * rms_w * torch.rsqrt(rms_x.pow(2).mean(dim=-1, keepdim=True) + rms["epsilon"])).to(torch.float32)
    rms_err = max_abs_diff(rms_out, rms_exp)
    results["checks"].append({"id": "rmsnorm_small", "max_abs_err": rms_err, "pass": rms_err <= rms["atol"]})

    # 2. Cross-check analytical extreme softmax, fused elementwise, and SwiGLU
    extreme = torch.tensor([[1000.0, 1001.0, 999.0], [-1000.0, -999.0, -1001.0]], dtype=torch.float64)
    extreme_sm = F.softmax(extreme, dim=-1)
    extreme_ok = bool(torch.isfinite(extreme_sm).all().item() and (extreme_sm.sum(dim=-1) - 1.0).abs().max().item() < 1e-12)
    results["checks"].append({"id": "softmax_extreme_logits", "max_abs_err": float((extreme_sm.sum(dim=-1) - 1.0).abs().max().item()), "pass": extreme_ok})

    a = torch.tensor([1.0, 2.0, -1.0], dtype=torch.float64)
    b = torch.tensor([0.0, 0.5, 2.0], dtype=torch.float64)
    c = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
    fused_out = F.silu(a * b + c).to(torch.float32)
    fused_exp = torch.tensor([0.0, 0.7310586, -0.26894142], dtype=torch.float32)
    fused_err = max_abs_diff(fused_out, fused_exp)
    results["checks"].append({"id": "fused_elementwise_silu", "max_abs_err": fused_err, "pass": fused_err <= 1e-6})

    gate = torch.tensor([0.0, 1.0, -1.0], dtype=torch.float64)
    up = torch.tensor([5.0, 2.0, 4.0], dtype=torch.float64)
    swi_out = (F.silu(gate) * up).to(torch.float32)
    swi_exp = torch.tensor([0.0, 2.0 * 0.7310586, 4.0 * -0.26894142], dtype=torch.float32)
    swi_err = max_abs_diff(swi_out, swi_exp)
    results["checks"].append({"id": "swiglu_analytical", "max_abs_err": swi_err, "pass": swi_err <= 1e-6})

    out_dir = repo_root / "evidence" / "p01"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "pytorch_oracle_crosscheck.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n")

    all_pass = all(c["pass"] for c in results["checks"])
    print(json.dumps(results, indent=2))
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
