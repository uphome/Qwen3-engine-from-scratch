"""
INT8 dequant-GEMM（阶段 2）：把反量化融进 Triton GEMM

计算：``Y = X @ W_hat^T``，其中
- ``X``: ``(M, K)`` BF16 激活；
- ``W_int8``: ``(N, K)`` INT8 权重（per-output-channel 量化）；
- ``scale``: ``(N,)`` FP16，每行一个；
- ``W_hat[n, k] = W_int8[n, k] * scale[n]``；
- ``Y``: ``(M, N)`` BF16。

阶段 1 的做法是先把整个 ``W_int8`` 反量化成 BF16，再做普通 GEMM：
权重带宽变成 ``读 INT8 + 写 BF16 + GEMM 读 BF16``，所以只有显存收益。
本 kernel 在寄存器里反量化后直接参与 ``tl.dot``：
权重只从 HBM 读一遍 INT8，适合 decode 这种 M 很小、权重带宽受限的场景。

设计要点
--------
- 每个 program 算 ``(BLOCK_M, BLOCK_N)`` 输出块，沿 K 循环累加；
- ``W`` 按 ``(BLOCK_N, BLOCK_K)`` 连续加载，再用 ``tl.trans`` 喂给 ``tl.dot``；
- scale 按 ``BLOCK_N`` 广播到 K 维；
- decode 的 M 通常 1~32，``BLOCK_M`` 取下限 16（``tl.dot`` 要求 >=16），
  多余行算完丢弃；这是用少量算力换权重带宽的典型取舍；
- 只用于 CUDA + BF16 + 无 bias 的 ``QuantLinear``；其它情况回退
  PyTorch 反量化路径（``QWEN3_QUANT_GEMM=pytorch`` 可强制回退做消融）。
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _dequant_gemm_kernel(
    x_ptr,          # (M, K) bf16
    w_ptr,          # (N, K) int8
    s_ptr,          # (N,) fp16
    y_ptr,          # (M, N) bf16
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_ym, stride_yn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    w_ptrs = w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        x = tl.load(
            x_ptrs,
            mask=(offs_m[:, None] < M) & (offs_k[None, :] < K),
            other=0.0,
        )
        w = tl.load(
            w_ptrs,
            mask=(offs_n[:, None] < N) & (offs_k[None, :] < K),
            other=0,
        )
        s = tl.load(s_ptr + offs_n, mask=offs_n < N, other=0.0)
        # 反量化在寄存器里做：INT8 → BF16，再乘该输出通道的 scale。
        w = w.to(tl.bfloat16) * s[:, None].to(tl.bfloat16)
        acc = tl.dot(x, tl.trans(w), acc)
        x_ptrs += BLOCK_K * stride_xk
        w_ptrs += BLOCK_K * stride_wk

    y = acc.to(tl.bfloat16)
    y_ptrs = y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn
    tl.store(
        y_ptrs,
        y,
        mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
    )


def _select_blocks(m: int, n: int) -> tuple[int, int, int]:
    """按 M 选 tile；decode 的 M 很小，BLOCK_M 至少 16。"""
    if m <= 16:
        block_m = 16
    elif m <= 32:
        block_m = 32
    else:
        block_m = 64
    block_n = 64
    block_k = 128
    return block_m, block_n, block_k


def dequant_gemm(
    x: torch.Tensor,
    weight_int8: torch.Tensor,
    scale: torch.Tensor,
    out_features: int | None = None,
) -> torch.Tensor:
    """融合反量化的 INT8 GEMM。

    Args:
        x: ``(..., K)`` BF16 CUDA 张量；内部按最后一维 flatten 成 ``(M, K)``。
        weight_int8: ``(N, K)`` INT8，连续。
        scale: ``(N, 1)`` 或 ``(N,)`` FP16，连续。
        out_features: 可选的 N 校验。

    Returns:
        ``(..., N)`` BF16。
    """
    if not x.is_cuda:
        raise ValueError("dequant_gemm 只支持 CUDA 张量")
    if x.dtype != torch.bfloat16:
        raise ValueError(f"dequant_gemm 只支持 bf16 激活，收到 {x.dtype}")
    if weight_int8.dtype != torch.int8:
        raise ValueError("weight_int8 必须是 int8")
    n, k = weight_int8.shape
    if out_features is not None and out_features != n:
        raise ValueError(f"out_features={out_features} 与权重 N={n} 不一致")
    if x.shape[-1] != k:
        raise ValueError(f"x 最后一维 {x.shape[-1]} 与权重 K={k} 不一致")

    x2 = x.contiguous().view(-1, k)
    m = x2.shape[0]
    if m == 0:
        return x2.new_empty((0, n)).view(*x.shape[:-1], n)

    if not weight_int8.is_contiguous():
        weight_int8 = weight_int8.contiguous()
    scale1 = scale.contiguous().view(-1)

    y = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
    block_m, block_n, block_k = _select_blocks(m, n)
    grid = (triton.cdiv(m, block_m), triton.cdiv(n, block_n))
    _dequant_gemm_kernel[grid](
        x2, weight_int8, scale1, y,
        m, n, k,
        x2.stride(0), x2.stride(1),
        weight_int8.stride(0), weight_int8.stride(1),
        y.stride(0), y.stride(1),
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
        num_warps=4, num_stages=3,
    )
    return y.view(*x.shape[:-1], n)
