"""INT8 量化精度门禁（真实 Qwen3 checkpoint，GPU）。

默认用 0.6B；可用环境变量 ``QWEN3_QUANT_TEST_MODEL`` 指向其它模型。
没有 checkpoint / 没有 GPU 时自动跳过，不影响 CI。

门禁不是"逐 bit 相等"，而是：
- 固定文本的 next-token NLL 变化在 ±3% 内；
- 最后一个 token 的 logits cosine > 0.99、top-5 至少重合一多半；
- 模型常驻显存降到 BF16 的 60% 以下。
"""

import math
import os

import pytest
import torch
import torch.nn.functional as F

from qwen3 import (
    KVCachePool,
    PagedKVCache,
    Qwen3Config,
    Qwen3ForCausalLM,
    load_weights_from_safetensors,
    quantized_weight_bytes,
)

MODEL_PATH = os.environ.get("QWEN3_QUANT_TEST_MODEL", "/data/hjt1/Qwen3-0.6B")
PROMPT = (
    "推理引擎的 decode 阶段通常受显存带宽限制，因为每生成一个 token 都要"
    "把全部权重从 HBM 读一遍。量化把权重从 16 bit 降到 8 bit，可以直接"
    "降低这部分带宽需求。请解释 per-channel 与 per-tensor 的区别。"
)


def _footprint_bytes(model) -> int:
    seen = set()
    total = 0
    for t in list(model.parameters()) + list(model.buffers()):
        if id(t) in seen:
            continue
        seen.add(id(t))
        total += t.numel() * t.element_size()
    return total


@torch.no_grad()
def _run(model, ids):
    """prefill + 返回 (last_logits, nll)。"""
    device = ids.device
    pool = KVCachePool(
        num_blocks=(ids.shape[1] + 63) // 16 + 4,
        num_layers=model.config.num_hidden_layers,
        block_size=16,
        num_kv_heads=model.config.num_key_value_heads,
        head_dim=model.config.head_dim,
        device=device,
        dtype=next(model.parameters()).dtype,
    )
    cache = PagedKVCache(pool)
    try:
        logits = model(ids, kv_cache=cache, mode="prefill")
    finally:
        cache.free()
    shift_logits = logits[:, :-1, :].reshape(-1, logits.shape[-1]).float()
    shift_labels = ids[:, 1:].reshape(-1)
    nll = F.cross_entropy(shift_logits, shift_labels).item()
    return logits[0, -1].float(), nll


def _load(device, dtype, quant):
    config = Qwen3Config.from_pretrained(MODEL_PATH)
    model = Qwen3ForCausalLM(config)
    load_weights_from_safetensors(model, MODEL_PATH, device, dtype, quant=quant)
    model.eval()
    return model


@pytest.mark.gpu
@pytest.mark.slow
def test_int8_matches_bf16_on_real_model(gpu_device):
    if not os.path.isdir(MODEL_PATH):
        pytest.skip(f"缺少 checkpoint: {MODEL_PATH}")
    from transformers import AutoTokenizer

    device = torch.device(gpu_device)
    dtype = torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    ids = torch.tensor([tokenizer.encode(PROMPT)], dtype=torch.long, device=device)

    base = _load(device, dtype, "none")
    base_last, base_nll = _run(base, ids)
    base_bytes = _footprint_bytes(base)
    del base
    torch.cuda.empty_cache()

    quant = _load(device, dtype, "int8")
    q_last, q_nll = _run(quant, ids)
    q_bytes = _footprint_bytes(quant)

    # 1) 显存：INT8 + FP16 scale 应明显低于 BF16
    assert q_bytes < 0.6 * base_bytes, (q_bytes, base_bytes)
    assert quantized_weight_bytes(quant) > 0

    # 2) 语言建模损失：允许小幅波动（量化误差可能让 NLL 略升或略降）
    ppl_ratio = math.exp(q_nll - base_nll)
    assert 0.97 < ppl_ratio < 1.03, (base_nll, q_nll, ppl_ratio)

    # 3) 分布形状：cosine + top-5 重合一多半
    cos = F.cosine_similarity(base_last, q_last, dim=0).item()
    assert cos > 0.99, cos
    top5_base = set(torch.topk(base_last, 5).indices.tolist())
    top5_quant = set(torch.topk(q_last, 5).indices.tolist())
    assert len(top5_base & top5_quant) >= 3, (top5_base, top5_quant)
