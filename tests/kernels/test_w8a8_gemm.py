"""W8A8：激活量化 + INT8 GEMM 的正确性测试"""

import pytest
import torch
import torch.nn.functional as F

from qwen3 import QuantLinear, QuantWeight
from qwen3.kernels.w8a8_gemm import quantize_activation_int8, w8a8_linear

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("m,k", [(1, 256), (8, 1024), (32, 4096)])
def test_quantize_activation_matches_pytorch(m, k):
    torch.manual_seed(0)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    q, s = quantize_activation_int8(x)

    amax = x.float().abs().amax(dim=1, keepdim=True).clamp_min(1e-8)
    s_ref = amax / 127
    q_ref = torch.round(x.float() / s_ref).clamp(-127, 127).to(torch.int8)

    assert q.shape == (m, k) and q.dtype == torch.int8
    assert s.shape == (m,)
    assert torch.allclose(s, s_ref.view(-1), atol=1e-6, rtol=1e-3)
    # 舍入在边界处可能有 1 个码点差异
    assert (q.int() - q_ref.int()).abs().max().item() <= 1


@pytest.mark.parametrize(
    "m,n,k",
    [(1, 128, 256), (8, 256, 512), (16, 1024, 1024), (32, 4096, 1024), (32, 6144, 4096)],
)
def test_w8a8_linear_matches_reference(m, n, k):
    torch.manual_seed(0)
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    qw = QuantWeight.from_weight(w)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)

    xq, sx = quantize_activation_int8(x)
    ref = (
        (xq.float() @ qw.weight_int8.float().t())
        * sx[:, None]
        * qw.weight_scale.float().view(1, -1)
    ).to(torch.bfloat16)
    out = w8a8_linear(x, qw.weight_int8, qw.weight_scale)

    assert out.shape == (m, n) and out.dtype == torch.bfloat16
    assert (out.float() - ref.float()).abs().max().item() < 0.05
    # 与原始 BF16 的差距来自激活量化，允许更大但仍应高度相关
    bf = F.linear(x, w)
    cos = F.cosine_similarity(out.float().flatten(), bf.float().flatten(), dim=0)
    assert cos.item() > 0.999


def test_quant_linear_w8a8_matches_fallback():
    """QuantLinear(mode=w8a8) 与 PyTorch 反量化回退路径在容差内一致。"""
    torch.manual_seed(0)
    linear = torch.nn.Linear(1024, 4096, bias=False, device="cuda", dtype=torch.bfloat16)
    qlinear = QuantLinear.from_linear(linear, mode="w8a8")
    x = torch.randn(8, 1, 1024, device="cuda", dtype=torch.bfloat16)

    fused = qlinear(x)

    # 回退路径是 W8A16（权重反量化），用来做量级/相关性对照
    import os
    old = os.environ.get("QWEN3_QUANT_GEMM")
    os.environ["QWEN3_QUANT_GEMM"] = "pytorch"
    try:
        fallback = qlinear(x)
    finally:
        if old is None:
            os.environ.pop("QWEN3_QUANT_GEMM", None)
        else:
            os.environ["QWEN3_QUANT_GEMM"] = old

    assert torch.isfinite(fused).all()
    cos = F.cosine_similarity(fused.float().flatten(), fallback.float().flatten(), dim=0)
    assert cos.item() > 0.999
