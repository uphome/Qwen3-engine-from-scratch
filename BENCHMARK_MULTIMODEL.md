# 多模型压测报告（BENCHMARK_MULTIMODEL）

> 同一张卡（A100 40GB，GPU2）、同一套引擎、同一负载口径。
> **口径**：[BENCHMARK_STANDARD.md](BENCHMARK_STANDARD.md) 标准：
> 32 序列，input 32–128 / output 16–64；HTTP 每档 16 请求；长稳 120s。
> 由 `scripts/bench_multimodel.py` 采集，`make_multimodel_report.py` 生成。

## 1. 模型概览

| 模型 | 层数/hidden/heads | 显存（权重+图池） | HTTP 启动耗时 |
|---|---|---:|---:|
| Qwen3-0.6B | 28 / 1024 / 16 | 2.1 GB | 16.0 s |
| Qwen3-1.7B | 28 / 2048 / 16 | 4.1 GB | 26.0 s |
| Qwen3-4B | 36 / 2560 / 32 | 7.7 GB | 48.1 s |
| Qwen3-8B | 36 / 4096 / 32 | 16.0 GB | 82.1 s |

## 2. 引擎级（32 序列，batch 1→32）

| 模型 | batch=1 | batch=2 | batch=4 | batch=8 | batch=16 | batch=32 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 162 tok/s<br>5.4 ms/tok | 247 tok/s<br>3.1 ms/tok | 423 tok/s<br>1.7 ms/tok | 661 tok/s<br>0.9 ms/tok | 986 tok/s<br>0.6 ms/tok | 2205 tok/s<br>0.3 ms/tok |
| Qwen3-1.7B | 124 tok/s<br>7.2 ms/tok | 216 tok/s<br>3.8 ms/tok | 372 tok/s<br>2.0 ms/tok | 586 tok/s<br>1.1 ms/tok | 702 tok/s<br>0.7 ms/tok | 1561 tok/s<br>0.4 ms/tok |
| Qwen3-4B | 76 tok/s<br>12.1 ms/tok | 136 tok/s<br>6.3 ms/tok | 234 tok/s<br>3.3 ms/tok | 375 tok/s<br>1.9 ms/tok | 503 tok/s<br>1.2 ms/tok | 1140 tok/s<br>0.7 ms/tok |
| Qwen3-8B | 56 tok/s<br>16.8 ms/tok | 104 tok/s<br>8.6 ms/tok | 185 tok/s<br>4.5 ms/tok | 306 tok/s<br>2.5 ms/tok | 454 tok/s<br>1.6 ms/tok | 783 tok/s<br>0.9 ms/tok |

## 3. HTTP 服务（流式，并发 1→8，每档 16 请求，max_tokens=64）

| 模型 | 并发 | QPS | tok/s | TTFT p50 | 错误率 |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 1 | 1.98 | 126.6 | 43.7 ms | 0.0% |
| Qwen3-0.6B | 2 | 3.35 | 214.7 | 57.7 ms | 0.0% |
| Qwen3-0.6B | 4 | 6.01 | 384.7 | 86.1 ms | 0.0% |
| Qwen3-0.6B | 8 | 10.78 | 689.6 | 88.3 ms | 0.0% |
| Qwen3-1.7B | 1 | 1.64 | 104.9 | 45.4 ms | 0.0% |
| Qwen3-1.7B | 2 | 2.90 | 185.6 | 77.4 ms | 0.0% |
| Qwen3-1.7B | 4 | 5.32 | 340.6 | 101.6 ms | 0.0% |
| Qwen3-1.7B | 8 | 9.08 | 581.0 | 100.3 ms | 0.0% |
| Qwen3-4B | 1 | 1.06 | 68.1 | 55.3 ms | 0.0% |
| Qwen3-4B | 2 | 1.93 | 123.3 | 91.8 ms | 0.0% |
| Qwen3-4B | 4 | 3.56 | 227.9 | 153.3 ms | 0.0% |
| Qwen3-4B | 8 | 5.13 | 328.0 | 252.0 ms | 0.0% |
| Qwen3-8B | 1 | 0.78 | 49.8 | 64.5 ms | 0.0% |
| Qwen3-8B | 2 | 1.39 | 89.3 | 131.2 ms | 0.0% |
| Qwen3-8B | 4 | 2.50 | 159.9 | 213.6 ms | 0.0% |
| Qwen3-8B | 8 | 4.49 | 287.4 | 338.1 ms | 0.0% |

## 4. 长稳（120s，并发 8）

| 模型 | 请求数 | 错误 | 稳态 tok/s | TTFT p50 | Lat p95 |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 1215 | 0 | 644.3 | 122.2 ms | 841 ms |
| Qwen3-1.7B | 1059 | 0 | 560.5 | 153.6 ms | 944 ms |
| Qwen3-4B | 712 | 0 | 375.5 | 205.5 ms | 1378 ms |
| Qwen3-8B | 528 | 0 | 277.3 | 373.9 ms | 1846 ms |

## 5. 结论

- 同一套引擎零代码改动覆盖 0.6B → 8B（config 驱动）
- 吞吐随模型增大近似按权重带宽下降；decode 图路径对小模型收益最大
- 40GB 单卡：8B 宽裕，14B 极限，32B 不可行
- 原始数据：`results/multimodel/*.json`

## 6. 量化阶段 1（W8A16，补充）

> 同一 75-token 固定文本，BF16 vs INT8；阶段 1 只省显存、不追求速度（prefill 有反量化开销）。
> 实现与踩坑见 [docs/LEARN_09_QUANTIZATION_IMPLEMENTATION.md](docs/LEARN_09_QUANTIZATION_IMPLEMENTATION.md)。

| 模型 | 常驻显存 BF16 → INT8 | 比例 | PPL 比 | logits cosine | 贪心一致 |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 1156.9 → 589.4 MiB | 0.510 | 0.995 | 0.99915 | 16/16 |
| Qwen3-1.7B | 3301.7 → 1662.4 MiB | 0.503 | 0.994 | 0.99955 | 16/16 |
| Qwen3-4B | 7692.2 → 3858.7 MiB | 0.502 | 1.007 | 0.99939 | 15/16 |
| Qwen3-8B | 15642.6 → 7834.8 MiB | 0.501 | 0.991 | 0.99979 | 16/16 |

