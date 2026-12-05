"""INT8 dequant-GEMM（阶段 2）：融合 kernel 与 PyTorch 参考对比"""

import pytest
import torch
import torch.nn.functional as F

from qwen3 import QuantLinear, QuantWeight
from qwen3.kernels.dequant_gemm import dequant_gemm

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize(
    "m,n,k",
    [
        (1, 128, 256),
        (8, 256, 512),
        (16, 1024, 1024),
        (32, 4096, 1024),
        (1, 151936, 1024),
        (32, 6144, 4096),
        (8, 4096, 12288),
    ],
)
def test_dequant_gemm_matches_pytorch(m, n, k):
    torch.manual_seed(0)
    device = "cuda"
    weight = torch.randn(n, k, device=device, dtype=torch.bfloat16)
    qw = QuantWeight.from_weight(weight)
    x = torch.randn(m, k, device=device, dtype=torch.bfloat16)

    expected = F.linear(x, qw.dequantize(torch.bfloat16))
    actual = dequant_gemm(x, qw.weight_int8, qw.weight_scale)

    assert actual.shape == expected.shape
    assert actual.dtype == torch.bfloat16
    # bf16 的 GEMM 累加顺序不同，允许小幅数值差；用均值/cosine 锁住“不是乱码”。
    diff = (actual.float() - expected.float()).abs()
    cos = F.cosine_similarity(actual.float().flatten(), expected.float().flatten(), dim=0)
    assert diff.mean().item() < 1e-3, (m, n, k, diff.mean().item())
    assert cos.item() > 0.9999, (m, n, k, cos.item())


def test_quant_linear_dispatch_fused_vs_pytorch(monkeypatch):
    """同一个 QuantLinear：融合 kernel 与 PyTorch 回退路径应数值接近。"""
    torch.manual_seed(0)
    device = "cuda"
    linear = torch.nn.Linear(1024, 4096, bias=False, device=device, dtype=torch.bfloat16)
    qlinear = QuantLinear.from_linear(linear)
    x = torch.randn(8, 1, 1024, device=device, dtype=torch.bfloat16)

    monkeypatch.setenv("QWEN3_QUANT_GEMM", "triton")
    fused = qlinear(x)

    monkeypatch.setenv("QWEN3_QUANT_GEMM", "pytorch")
    fallback = qlinear(x)

    diff = (fused.float() - fallback.float()).abs()
    assert diff.mean().item() < 1e-3
    assert F.cosine_similarity(fused.float().flatten(), fallback.float().flatten(), dim=0).item() > 0.9999
