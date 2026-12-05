"""INT8 量化精度门禁：同一 checkpoint 的 BF16 vs INT8 对比。

用法（建议用空闲 GPU）:
    python scripts/check_quant_accuracy.py --model /data/hjt1/Qwen3-0.6B --device cuda:1
    python scripts/check_quant_accuracy.py --model /data/hjt1/Qwen3-1.7B --json-out results/quant_1.7B.json

指标：
  - 权重/模型常驻显存（parameters + buffers，tied 只算一次）；
  - 固定文本上的 next-token NLL / perplexity；
  - 最后一个 prompt token 的 logits：max/mean abs diff、cosine、top-1/top-5 一致率、KL；
  - 贪心生成 16 token 的逐 token 一致率（可选，--no-generate 关闭）。

阶段 1 的目标是"几乎无损 + 显存减半"，不是提速；脚本也会打印每步耗时，
方便观察反量化带来的额外开销。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qwen3 import (  # noqa: E402
    KVCachePool,
    PagedKVCache,
    Qwen3Config,
    Qwen3ForCausalLM,
    load_weights_from_safetensors,
    quantized_weight_bytes,
)

PROMPT = (
    "深度学习推理引擎需要在延迟、吞吐和显存之间做权衡。"
    "连续批处理把不同请求的 prefill 与 decode 拼在一起，"
    "前缀缓存让多轮对话复用历史 KV，量化则降低权重带宽。"
    "请用三句话解释：为什么 decode 阶段通常受显存带宽限制？"
)


def model_footprint_bytes(model) -> int:
    """模型常驻字节数（参数 + buffer，按张量去重，tied 共享只算一次）。"""
    seen: set[int] = set()
    total = 0
    for t in list(model.parameters()) + list(model.buffers()):
        if id(t) in seen:
            continue
        seen.add(id(t))
        total += t.numel() * t.element_size()
    return total


def topk_overlap(a: torch.Tensor, b: torch.Tensor, k: int = 5) -> float:
    ta = torch.topk(a, k).indices.tolist()
    tb = torch.topk(b, k).indices.tolist()
    return len(set(ta) & set(tb)) / k


@torch.no_grad()
def evaluate(model, ids: torch.Tensor, max_new_tokens: int) -> dict:
    device = ids.device
    torch.cuda.synchronize() if device.type == "cuda" else None

    # 与生产路径一致：prefill 也走 PagedKVCache（GPU 上才能命中 flash/paged
    # 分支，同时避免无 cache 时 standard attention 需要 4D mask 的边界）。
    block_size = 16
    num_blocks = (ids.shape[1] + max_new_tokens + block_size - 1) // block_size + 4
    pool = KVCachePool(
        num_blocks=num_blocks,
        num_layers=model.config.num_hidden_layers,
        block_size=block_size,
        num_kv_heads=model.config.num_key_value_heads,
        head_dim=model.config.head_dim,
        device=device,
        dtype=next(model.parameters()).dtype,
    )
    cache = PagedKVCache(pool)

    t0 = time.perf_counter()
    try:
        logits = model(ids, kv_cache=cache, mode="prefill")   # (1, N, V)
    finally:
        cache.free()
    if device.type == "cuda":
        torch.cuda.synchronize()
    prefill_ms = (time.perf_counter() - t0) * 1000

    # --- 固定文本的 next-token NLL / perplexity ---
    shift_logits = logits[:, :-1, :].reshape(-1, logits.shape[-1]).float()
    shift_labels = ids[:, 1:].reshape(-1)
    nll = F.cross_entropy(shift_logits, shift_labels).item()

    # --- 最后一个 prompt token 的分布对比（由调用方与基线合并）---
    last = logits[0, -1].float()

    # --- 贪心生成（可选）---
    generated = []
    if max_new_tokens > 0:
        from generate import generate
        t0 = time.perf_counter()
        out, _ = generate(
            model, ids, max_new_tokens=max_new_tokens,
            temperature=0.0, top_k=0, top_p=1.0, eos_token_id=-1,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        gen_ms = (time.perf_counter() - t0) * 1000
        generated = out[0, ids.shape[1]:].tolist()
    else:
        gen_ms = 0.0

    return {
        "prefill_ms": prefill_ms,
        "nll": nll,
        "ppl": math.exp(nll),
        "last_logits": last,
        "generated": generated,
        "gen_ms": gen_ms,
        "footprint_bytes": model_footprint_bytes(model),
        "quant_weight_bytes": quantized_weight_bytes(model),
    }


def compare(base: dict, quant: dict) -> dict:
    a, b = base["last_logits"], quant["last_logits"]
    diff = (a - b).abs()
    cos = F.cosine_similarity(a, b, dim=0).item()
    logp_a = F.log_softmax(a, dim=0)
    logp_b = F.log_softmax(b, dim=0)
    kl = F.kl_div(logp_b, logp_a, log_target=True, reduction="sum").item()
    gen_a, gen_b = base["generated"], quant["generated"]
    same = sum(x == y for x, y in zip(gen_a, gen_b))
    n = max(len(gen_a), 1)
    return {
        "logits_max_abs": diff.max().item(),
        "logits_mean_abs": diff.mean().item(),
        "logits_cosine": cos,
        "top1_agree": float(a.argmax() == b.argmax()),
        "top5_overlap": topk_overlap(a, b, 5),
        "kl_base_to_quant": kl,
        "nll_delta": quant["nll"] - base["nll"],
        "ppl_ratio": quant["ppl"] / base["ppl"],
        "gen_tokens": len(gen_a),
        "gen_match": same / n,
    }


def load(model_path: str, device: torch.device, dtype: torch.dtype, quant: str):
    config = Qwen3Config.from_pretrained(model_path)
    model = Qwen3ForCausalLM(config)
    load_weights_from_safetensors(model, model_path, device, dtype, quant=quant)
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser(description="BF16 vs INT8 精度对比")
    parser.add_argument("--model", default="/data/hjt1/Qwen3-0.6B")
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--quant", default="int8", choices=["int8", "w8a8"],
                        help="对比的量化模式：int8（W8A16）或 w8a8")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    if device.type == "cuda":
        torch.cuda.set_device(device)

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    ids = torch.tensor([tokenizer.encode(PROMPT)], dtype=torch.long)
    ids = ids[:, :args.max_seq_len].to(device)

    results = {}
    qmode = args.quant
    for quant in ("none", qmode):
        print(f"\n=== loading {args.model} quant={quant} on {device} ===")
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        model = load(args.model, device, dtype, quant)
        if device.type == "cuda":
            torch.cuda.synchronize()
            alloc = torch.cuda.memory_allocated() / 1024 ** 2
            peak = torch.cuda.max_memory_allocated() / 1024 ** 2
        else:
            alloc = peak = 0.0
        # 预热：触发 Triton JIT / 反量化路径，避免第一次 prefill 的编译时间
        # 污染 BF16 vs INT8 的耗时对比。
        evaluate(model, ids, 0)
        results[quant] = evaluate(model, ids, args.max_new_tokens)
        results[quant]["cuda_allocated_mb"] = alloc
        results[quant]["cuda_peak_mb"] = peak
        print(f"  footprint: {results[quant]['footprint_bytes'] / 1024**2:.1f} MiB "
              f"(quant weights {results[quant]['quant_weight_bytes'] / 1024**2:.1f} MiB)")
        print(f"  cuda allocated/peak: {alloc:.1f} / {peak:.1f} MiB")
        print(f"  NLL: {results[quant]['nll']:.4f}  PPL: {results[quant]['ppl']:.3f}  "
              f"prefill: {results[quant]['prefill_ms']:.1f} ms")
        if results[quant]["generated"]:
            print(f"  generated ids: {results[quant]['generated']}")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    cmp = compare(results["none"], results[qmode])
    base_b = results["none"]["footprint_bytes"]
    q_b = results[qmode]["footprint_bytes"]
    summary = {
        "model": args.model,
        "device": str(device),
        "prompt_tokens": int(ids.shape[1]),
        "fp16_scale": True,
        "quant": qmode,
        "footprint_mib": {"bf16": base_b / 1024**2, qmode: q_b / 1024**2,
                          "ratio": q_b / base_b},
        "prefill_ms": {"bf16": results["none"]["prefill_ms"],
                       qmode: results[qmode]["prefill_ms"],
                       "ratio": results[qmode]["prefill_ms"] / results["none"]["prefill_ms"]},
        "nll": {"bf16": results["none"]["nll"], qmode: results[qmode]["nll"]},
        "perplexity": {"bf16": results["none"]["ppl"], qmode: results[qmode]["ppl"]},
        **cmp,
    }

    print("\n=== summary ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"\nwrote {args.json_out}")


if __name__ == "__main__":
    main()
