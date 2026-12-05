"""
W8A8：权重 INT8 + 激活 INT8 的动态量化线性层

当前实现（阶段 3a）：

1. `_quant_act_kernel`：BF16 激活按 **per-token** 对称量化成 INT8，
   输出 ``xq[M,K]`` 和 ``sx[M]``；
2. `w8a8_linear`：调用 ``torch._int_mm``（cuBLASLt INT8 Tensor Core）
   得到 INT32 累加，再乘 ``sx[m] * sw[n]`` 还原成 BF16。

公式：

    amax_m = max_k |X[m,k]|
    sx[m]  = max(amax_m / 127, eps)
    xq[m,k]= clamp(round(X[m,k] / sx[m]), -127, 127)

    Y[m,n] = (sum_k xq[m,k] * wq[n,k]) * sx[m] * sw[n]

与 W8A16（`dequant_gemm.py`）的区别：
- W8A16：权重 INT8、激活 BF16，BF16 Tensor Core；
- W8A8：权重/激活都 INT8，INT8 Tensor Core（A100 算力约 BF16 2x）；
- 代价：每层多一次激活量化，且激活 outlier 会直接影响精度
  （SmoothQuant 要解决的问题）。

为什么用 `torch._int_mm` 而不是 Triton int8 `tl.dot`：
- Triton 2.2 在“int8 `tl.dot` + `tl.trans(w)` + 循环累加”的组合下会触发
  `unsupported layout conversion` 编译崩溃（本项目实测）；
- `torch._int_mm` 直接走 cuBLASLt INT8，形状要求 ``M > 16``；decode 的
  M=1/8/16 需要 pad 到 17 行，算完再切回，浪费很小；
- 后续 Triton/新版编译器修好后，可以替换成融合 kernel，接口不变。
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

_ACT_BLOCK_K = 1024
_INT_MM_MIN_M = 17   # cuBLASLt INT8 要求 M > 16


@triton.jit
def _quant_act_kernel(
    x_ptr,          # (M, K) bf16
    q_ptr,          # (M, K) int8
    s_ptr,          # (M,) float32
    M, K,
    stride_xm, stride_xk,
    stride_qm, stride_qk,
    clip,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    offs_k = tl.arange(0, BLOCK_K)

    # 第一遍：per-token amax
    amax = 0.0
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        cols = k * BLOCK_K + offs_k
        x = tl.load(
            x_ptr + row * stride_xm + cols * stride_xk,
            mask=cols < K,
            other=0.0,
        )
        amax = tl.maximum(amax, tl.max(tl.abs(x), axis=0))

    scale = tl.maximum(amax * clip / 127.0, 1e-8)
    inv = 1.0 / scale
    tl.store(s_ptr + row, scale)

    # 第二遍：量化写回 INT8
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        cols = k * BLOCK_K + offs_k
        x = tl.load(
            x_ptr + row * stride_xm + cols * stride_xk,
            mask=cols < K,
            other=0.0,
        )
        q = tl.math.round(x * inv)
        q = tl.minimum(tl.maximum(q, -127.0), 127.0)
        tl.store(
            q_ptr + row * stride_qm + cols * stride_qk,
            q.to(tl.int8),
            mask=cols < K,
        )


def quantize_activation_int8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """把 ``(..., K)`` BF16 激活按 per-token 对称量化成 INT8。

    Returns:
        ``(x_int8, scale)``：flatten 成 ``(M,K)`` 的 int8 与 ``(M,)`` float32。
    """
    x2 = x.contiguous().view(-1, x.shape[-1])
    m, k = x2.shape
    q = torch.empty((m, k), device=x.device, dtype=torch.int8)
    scale = torch.empty((m,), device=x.device, dtype=torch.float32)
    _quant_act_kernel[(m,)](
        x2, q, scale, m, k,
        x2.stride(0), x2.stride(1),
        q.stride(0), q.stride(1),
        float(os.environ.get("QWEN3_W8A8_CLIP", "1.0")),
        BLOCK_K=_ACT_BLOCK_K,
        num_warps=4,
    )
    return q, scale


def w8a8_linear(
    x: torch.Tensor,
    weight_int8: torch.Tensor,
    weight_scale: torch.Tensor,
    out_features: int | None = None,
) -> torch.Tensor:
    """动态 per-token W8A8 线性层：``Y = X @ W^T``。"""
    if not x.is_cuda:
        raise ValueError("w8a8_linear 只支持 CUDA 张量")
    if x.dtype != torch.bfloat16:
        raise ValueError(f"w8a8_linear 只支持 bf16 激活，收到 {x.dtype}")
    n, k = weight_int8.shape
    if out_features is not None and out_features != n:
        raise ValueError(f"out_features={out_features} 与权重 N={n} 不一致")
    if x.shape[-1] != k:
        raise ValueError(f"x 最后一维 {x.shape[-1]} 与权重 K={k} 不一致")
    if not hasattr(torch, "_int_mm"):
        raise RuntimeError("当前 PyTorch 没有 torch._int_mm，无法走 W8A8")

    x2 = x.reshape(-1, k)
    m = x2.shape[0]
    if m == 0:
        return x2.new_empty((0, n)).view(*x.shape[:-1], n)

    xq, sx = quantize_activation_int8(x2)
    if m < _INT_MM_MIN_M:
        # cuBLASLt INT8 要求 M > 16；补零到 17 行，算完切回。
        padded = torch.zeros((_INT_MM_MIN_M, k), device=x.device, dtype=torch.int8)
        padded[:m].copy_(xq)
        xq_for_mm = padded
    else:
        xq_for_mm = xq

    if not weight_int8.is_contiguous():
        weight_int8 = weight_int8.contiguous()
    ws = weight_scale.contiguous().view(-1)

    acc = torch._int_mm(xq_for_mm, weight_int8.t())[:m]   # (M, N) int32
    y = acc.to(torch.float32) * sx[:, None] * ws.to(torch.float32)[None, :]
    return y.to(torch.bfloat16).view(*x.shape[:-1], n)
