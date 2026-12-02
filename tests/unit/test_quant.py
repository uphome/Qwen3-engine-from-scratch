"""INT8 per-channel 权重量化：数值、模块替换、tied 共享"""

import torch
import torch.nn.functional as F

import pytest

from qwen3 import (
    Qwen3Config,
    Qwen3ForCausalLM,
    QuantEmbedding,
    QuantLinear,
    is_quantized,
    quantize_int8_per_channel,
    quantize_model,
    quantized_weight_bytes,
)


def test_quantize_int8_per_channel_roundtrip_error():
    """每行反量化误差不超过该行 scale/2。"""
    torch.manual_seed(0)
    w = torch.randn(16, 64)
    w[3] = 0.0                      # 全零行必须安全（不能 NaN/Inf）
    q, scale = quantize_int8_per_channel(w)
    assert q.dtype == torch.int8
    assert q.shape == w.shape
    assert scale.dtype == torch.float16
    assert scale.shape == (16, 1)

    deq = q.float() * scale.float()
    err = (deq - w).abs()
    # FP16 存储 scale 本身会引入一次舍入；误差上界要算上它。
    scale_ref = w.abs().amax(dim=1, keepdim=True) / 127
    bound = scale.float() / 2 + 127 * (scale_ref - scale.float()).abs() + 1e-6
    assert torch.all(err <= bound), (err.max().item(), bound.max().item())
    # 全零行反量化后仍是 0
    assert torch.count_nonzero(deq[3]) == 0
    # 码点范围在 [-127, 127]
    assert q.min() >= -127 and q.max() <= 127


def test_quantize_int8_handles_constant_row():
    """整行同一个非零值时，至少有一个码点顶到 127。"""
    w = torch.full((2, 8), 3.5)
    q, scale = quantize_int8_per_channel(w)
    assert q.abs().max().item() == 127
    assert torch.allclose(q.float() * scale.float(), w, atol=1e-3)


def test_quant_linear_matches_manual_dequant():
    torch.manual_seed(0)
    linear = torch.nn.Linear(32, 24, bias=True)
    qlinear = QuantLinear.from_linear(linear)
    x = torch.randn(3, 5, 32)

    with torch.no_grad():
        expected = F.linear(
            x,
            qlinear.quant_weight.dequantize(x.dtype),
            qlinear.bias,
        )
        actual = qlinear(x)
    assert torch.allclose(actual, expected, atol=1e-6)
    # 与原始 BF16/FP32 线性层只有量化误差
    orig = linear(x)
    assert (actual - orig).abs().mean() < 0.05 * orig.abs().mean()


def _tiny_cfg(tie: bool) -> Qwen3Config:
    return Qwen3Config(
        hidden_size=64, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, num_hidden_layers=2, vocab_size=128,
        intermediate_size=256, rms_norm_eps=1e-6, rope_theta=1e6,
        max_position_embeddings=128, tie_word_embeddings=tie,
    )


def test_quantize_model_replaces_decoder_linears():
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(_tiny_cfg(tie=False)).eval()
    info = quantize_model(model)

    assert info["mode"] == "int8"
    assert info["embedding"] and info["lm_head"]
    assert info["linears"] == 2 * 2 * 2   # 2 层 × (attn 2 + mlp 2)
    assert is_quantized(model)
    assert isinstance(model.model.embed_tokens, QuantEmbedding)
    assert isinstance(model.lm_head, QuantLinear)
    # decoder 里不应再有裸 nn.Linear
    assert not any(isinstance(m, torch.nn.Linear) for m in model.modules())

    ids = torch.arange(6).unsqueeze(0)
    with torch.no_grad():
        logits = model(ids, mode="prefill")
    assert logits.shape == (1, 6, 128)
    assert torch.isfinite(logits).all()


def test_tied_quantization_shares_one_weight():
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(_tiny_cfg(tie=True)).eval()
    info = quantize_model(model)

    assert info["tied"] is True
    embed = model.model.embed_tokens
    head = model.lm_head
    assert isinstance(embed, QuantEmbedding) and isinstance(head, QuantLinear)
    # 同一个 QuantWeight 对象，而不是两份数值相同的副本
    assert embed.quant_weight is head.quant_weight
    assert embed.quant_weight.weight_int8.data_ptr() == head.quant_weight.weight_int8.data_ptr()

    # 共享权重只统计一次
    qw_bytes = embed.quant_weight.storage_bytes()
    assert quantized_weight_bytes(model) == qw_bytes + sum(
        m.quant_weight.storage_bytes()
        for m in model.modules()
        if isinstance(m, QuantLinear) and m is not head
    )


def test_quant_embedding_gather_matches_dequant():
    torch.manual_seed(0)
    emb = torch.nn.Embedding(32, 16)
    qemb = QuantEmbedding.from_embedding(emb)
    ids = torch.tensor([[0, 3, 7, 31]])

    with torch.no_grad():
        expected = F.embedding(ids, qemb.quant_weight.dequantize(torch.float32))
        actual = qemb(ids)
    assert actual.dtype == torch.float32
    assert torch.allclose(actual, expected, atol=1e-6)


def test_quantized_weights_are_about_half_size():
    """INT8 + FP16 scale ≈ 1.06 字节/参数，应小于 BF16 的 60%。"""
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(_tiny_cfg(tie=True)).eval()
    bf16_bytes = sum(m.weight.numel() * m.weight.element_size()
                     for m in model.modules()
                     if isinstance(m, (torch.nn.Linear, torch.nn.Embedding)))
    quantize_model(model)
    # 量化后只统计被替换的权重（tied 共享只算一次）
    quant_bytes = quantized_weight_bytes(model)
    assert quant_bytes < 0.6 * bf16_bytes, (quant_bytes, bf16_bytes)


def test_double_quantize_is_rejected():
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(_tiny_cfg(tie=False)).eval()
    quantize_model(model)
    with pytest.raises(ValueError, match="已经量化"):
        quantize_model(model)
