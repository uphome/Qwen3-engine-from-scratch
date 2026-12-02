#!/usr/bin/env python3
"""从 results/multimodel/summary.json 生成多模型压测报告（BENCHMARK_MULTIMODEL.md）

用法:
    python scripts/make_multimodel_report.py \
        --summary results/multimodel/summary.json \
        --out BENCHMARK_MULTIMODEL.md
"""

import argparse
import glob
import json
import os

# 权重 + 图池的实测显存（来自各模型冒烟）
VRAM = {"0.6B": "2.1 GB", "1.7B": "4.1 GB", "4B": "7.7 GB", "8B": "16.0 GB"}
LAYERS = {"0.6B": "28 / 1024 / 16", "1.7B": "28 / 2048 / 16",
          "4B": "36 / 2560 / 32", "8B": "36 / 4096 / 32"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="results/multimodel/summary.json")
    ap.add_argument("--out", default="BENCHMARK_MULTIMODEL.md")
    args = ap.parse_args()

    data = json.load(open(args.summary))
    names = [k for k in ("0.6B", "1.7B", "4B", "8B") if k in data]
    lines = ["# 多模型压测报告（BENCHMARK_MULTIMODEL）", "",
             "> 同一张卡（A100 40GB，GPU2）、同一套引擎、同一负载口径。",
             "> **口径**：[BENCHMARK_STANDARD.md](BENCHMARK_STANDARD.md) 标准：",
             "> 32 序列，input 32–128 / output 16–64；HTTP 每档 16 请求；长稳 120s。",
             "> 由 `scripts/bench_multimodel.py` 采集，`make_multimodel_report.py` 生成。", ""]

    # ---- 1. 模型与显存 ----
    lines += ["## 1. 模型概览", "",
              "| 模型 | 层数/hidden/heads | 显存（权重+图池） | HTTP 启动耗时 |",
              "|---|---|---:|---:|"]
    for n in names:
        item = data[n]
        ready = item.get("server_ready_s")
        lines.append(f"| Qwen3-{n} | {LAYERS.get(n, '?')} | {VRAM.get(n, '?')} "
                     f"| {ready if ready is not None else '-'} s |")
    lines.append("")

    # ---- 2. 引擎：batch 扫描 ----
    lines += ["## 2. 引擎级（32 序列，batch 1→32）", "",
              "| 模型 | " + " | ".join(f"batch={b}" for b in (1, 2, 4, 8, 16, 32)) + " |",
              "|---|" + "---:|" * 6]
    for n in names:
        eng = data[n].get("engine") or {}
        cells = []
        for b in (1, 2, 4, 8, 16, 32):
            r = eng.get(str(b))
            cells.append(f"{r['tok_s']:.0f} tok/s<br>{r['decode_ms']:.1f} ms/tok"
                         if r else "-")
        lines.append(f"| Qwen3-{n} | " + " | ".join(cells) + " |")
    lines.append("")

    # ---- 3. HTTP：并发扫描 ----
    lines += ["## 3. HTTP 服务（流式，并发 1→8，每档 16 请求，max_tokens=64）", "",
              "| 模型 | 并发 | QPS | tok/s | TTFT p50 | 错误率 |",
              "|---|---:|---:|---:|---:|---:|"]
    for n in names:
        http = data[n].get("http") or {}
        for c in (1, 2, 4, 8):
            r = http.get(str(c))
            if r:
                lines.append(f"| Qwen3-{n} | {c} | {r['qps']:.2f} | "
                             f"{r['tok_s']:.1f} | {r['ttft_p50_ms']:.1f} ms | "
                             f"{r['err_rate'] * 100:.1f}% |")
    lines.append("")

    # ---- 4. 长稳 ----
    lines += ["## 4. 长稳（120s，并发 8）", "",
              "| 模型 | 请求数 | 错误 | 稳态 tok/s | TTFT p50 | Lat p95 |",
              "|---|---:|---:|---:|---:|---:|"]
    for n in names:
        s = data[n].get("stability")
        if s:
            lines.append(f"| Qwen3-{n} | {s['requests']} | {s['errors']} | "
                         f"{s['tok_s']:.1f} | {s['ttft_p50_ms']:.1f} ms | "
                         f"{s['lat_p95_ms']:.0f} ms |")
    lines.append("")

    lines += ["## 5. 结论", "",
              "- 同一套引擎零代码改动覆盖 0.6B → 8B（config 驱动）",
              "- 吞吐随模型增大近似按权重带宽下降；decode 图路径对小模型收益最大",
              "- 40GB 单卡：8B 宽裕，14B 极限，32B 不可行",
              "- 原始数据：`results/multimodel/*.json`", ""]

    # ---- 6. 量化阶段 1（同一份报告里补齐，避免再维护一份口径）----
    quant_rows = []
    for path in sorted(glob.glob("results/quant_*.json")):
        try:
            q = json.load(open(path))
            m = os.path.basename(path)[len("quant_"):-len(".json")]
            quant_rows.append((m, q))
        except Exception:
            continue
    if quant_rows:
        lines += ["## 6. 量化阶段 1（W8A16，补充）", "",
                  "> 同一 75-token 固定文本，BF16 vs INT8；阶段 1 只省显存、"
                  "不追求速度（prefill 有反量化开销）。",
                  "> 实现与踩坑见 [docs/LEARN_09_QUANTIZATION_IMPLEMENTATION.md]"
                  "(docs/LEARN_09_QUANTIZATION_IMPLEMENTATION.md)。", "",
                  "| 模型 | 常驻显存 BF16 → INT8 | 比例 | PPL 比 | logits cosine | 贪心一致 |",
                  "|---|---:|---:|---:|---:|---:|"]
        for m, q in quant_rows:
            fp = q["footprint_mib"]
            gm = q.get("gen_tokens", 0) * q.get("gen_match", 0)
            lines.append(
                f"| Qwen3-{m} | {fp['bf16']:.1f} → {fp['int8']:.1f} MiB | "
                f"{fp['ratio']:.3f} | {q['ppl_ratio']:.3f} | "
                f"{q['logits_cosine']:.5f} | {gm:.0f}/{q.get('gen_tokens', 0)} |")
        lines.append("")

    with open(args.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[report] {args.out}（{len(names)} 个模型）")


if __name__ == "__main__":
    main()
