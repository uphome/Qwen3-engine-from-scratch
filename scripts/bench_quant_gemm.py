"""INT8 dequant-GEMM 微基准（阶段 2）

对比三种实现：
- bf16: 原始 BF16 权重 + cuBLAS GEMM（上限参考）
- stage1: 权重 INT8，先用 PyTorch 反量化成 BF16，再 cuBLAS GEMM
- fused: Triton 融合反量化 + GEMM（本阶段）

用法:
    python scripts/bench_quant_gemm.py --device cuda:1 \
        --json-out results/quant_gemm/microbench.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import os

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qwen3 import QuantWeight  # noqa: E402
from qwen3.kernels.dequant_gemm import dequant_gemm  # noqa: E402

# (name, N, K)，覆盖 0.6B / 8B 的 qkv/o/gate_up/down/lm_head
SHAPES = [
    ("qkv_0.6b", 4096, 1024),
    ("o_0.6b", 1024, 2048),
    ("gate_up_0.6b", 6144, 1024),
    ("down_0.6b", 1024, 3072),
    ("lm_head_0.6b", 151936, 1024),
    ("qkv_8b", 6144, 4096),
    ("o_8b", 4096, 4096),
    ("gate_up_8b", 12288, 4096),
    ("down_8b", 4096, 12288),
    ("lm_head_8b", 151936, 4096),
]
MS = (1, 8, 32)


def median_ms(fn, iters=30) -> float:
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        ts.append(start.elapsed_time(end))
    return statistics.median(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(0)

    rows = []
    for name, n, k in SHAPES:
        weight = torch.randn(n, k, device=device, dtype=torch.bfloat16)
        qw = QuantWeight.from_weight(weight)
        for m in MS:
            x = torch.randn(m, k, device=device, dtype=torch.bfloat16)

            def bf16():
                return torch.nn.functional.linear(x, weight)

            def stage1():
                return torch.nn.functional.linear(x, qw.dequantize(torch.bfloat16))

            def fused():
                return dequant_gemm(x, qw.weight_int8, qw.weight_scale)

            t_bf16 = median_ms(bf16, args.iters)
            t_stage1 = median_ms(stage1, args.iters)
            t_fused = median_ms(fused, args.iters)
            row = {
                "shape": name, "M": m, "N": n, "K": k,
                "bf16_ms": round(t_bf16, 4),
                "stage1_ms": round(t_stage1, 4),
                "fused_ms": round(t_fused, 4),
                "fused_vs_stage1": round(t_stage1 / t_fused, 3),
                "fused_vs_bf16": round(t_bf16 / t_fused, 3),
            }
            rows.append(row)
            print(
                f"{name:12s} M={m:2d} N={n:6d} K={k:5d}  "
                f"bf16 {t_bf16:7.3f}  stage1 {t_stage1:7.3f}  fused {t_fused:7.3f}  "
                f"vs_stage1 {row['fused_vs_stage1']:5.2f}x  "
                f"vs_bf16 {row['fused_vs_bf16']:5.2f}x"
            )

    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump({"device": str(device), "rows": rows}, f, indent=2, ensure_ascii=False)
        print(f"\nwrote {args.json_out}")


if __name__ == "__main__":
    main()
