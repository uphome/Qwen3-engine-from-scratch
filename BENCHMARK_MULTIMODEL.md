# 多模型压测报告（BENCHMARK_MULTIMODEL）

> 同一张卡（A100 40GB，GPU2）、同一套引擎、同一负载口径。
> 由 `scripts/bench_multimodel.py` 采集，`make_multimodel_report.py` 生成。

## 1. 模型概览

| 模型 | 层数/hidden/heads | 显存（权重+图池） | HTTP 启动耗时 |
|---|---|---:|---:|
| Qwen3-0.6B | 28 / 1024 / 16 | 2.1 GB | 16.0 s |
| Qwen3-1.7B | 28 / 2048 / 16 | 4.1 GB | 30.0 s |
| Qwen3-4B | 36 / 2560 / 32 | 7.7 GB | 54.1 s |
| Qwen3-8B | 36 / 4096 / 32 | 16.0 GB | 94.1 s |

## 2. 引擎级（32 序列，batch 1→32）

| 模型 | batch=1 | batch=2 | batch=4 | batch=8 | batch=16 | batch=32 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 162 tok/s<br>5.4 ms/tok | 252 tok/s<br>3.2 ms/tok | 384 tok/s<br>1.7 ms/tok | 620 tok/s<br>0.9 ms/tok | 991 tok/s<br>0.6 ms/tok | 2226 tok/s<br>0.3 ms/tok |
| Qwen3-1.7B | 125 tok/s<br>7.2 ms/tok | 221 tok/s<br>3.8 ms/tok | 374 tok/s<br>2.0 ms/tok | 586 tok/s<br>1.1 ms/tok | 882 tok/s<br>0.7 ms/tok | 1891 tok/s<br>0.4 ms/tok |
| Qwen3-4B | 77 tok/s<br>11.9 ms/tok | 138 tok/s<br>6.2 ms/tok | 238 tok/s<br>3.3 ms/tok | 387 tok/s<br>1.8 ms/tok | 499 tok/s<br>1.2 ms/tok | 1154 tok/s<br>0.6 ms/tok |
| Qwen3-8B | 56 tok/s<br>16.8 ms/tok | 103 tok/s<br>8.6 ms/tok | 182 tok/s<br>4.5 ms/tok | 300 tok/s<br>2.5 ms/tok | 450 tok/s<br>1.6 ms/tok | 836 tok/s<br>0.9 ms/tok |

## 3. HTTP 服务（流式，并发 1→8，max_tokens=64）

| 模型 | 并发 | QPS | tok/s | TTFT p50 | 错误率 |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 1 | 1.97 | 125.8 | 46.2 ms | 0.0% |
| Qwen3-0.6B | 2 | 3.32 | 212.3 | 70.0 ms | 0.0% |
| Qwen3-0.6B | 4 | 5.97 | 382.3 | 78.8 ms | 0.0% |
| Qwen3-0.6B | 8 | 9.61 | 615.1 | 141.8 ms | 0.0% |
| Qwen3-1.7B | 1 | 1.56 | 99.9 | 49.0 ms | 0.0% |
| Qwen3-1.7B | 2 | 2.93 | 187.3 | 67.9 ms | 0.0% |
| Qwen3-1.7B | 4 | 5.23 | 334.7 | 102.5 ms | 0.0% |
| Qwen3-1.7B | 8 | 7.90 | 505.7 | 236.3 ms | 0.0% |
| Qwen3-4B | 1 | 1.03 | 66.0 | 56.9 ms | 0.0% |
| Qwen3-4B | 2 | 1.93 | 123.8 | 76.4 ms | 0.0% |
| Qwen3-4B | 4 | 3.49 | 223.6 | 157.3 ms | 0.0% |
| Qwen3-4B | 8 | 5.84 | 373.4 | 201.7 ms | 0.0% |
| Qwen3-8B | 1 | 0.79 | 50.5 | 62.2 ms | 0.0% |
| Qwen3-8B | 2 | 1.47 | 93.8 | 99.7 ms | 0.0% |
| Qwen3-8B | 4 | 2.67 | 170.8 | 159.3 ms | 0.0% |
| Qwen3-8B | 8 | 4.30 | 275.1 | 435.8 ms | 0.0% |

## 4. 长稳（120s，并发 8）

| 模型 | 请求数 | 错误 | tok/s | TTFT p50 | Lat p95 |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 1208 | 0 | 643.6 | 84.7 ms | 843 ms |
| Qwen3-1.7B | 1040 | 0 | 443.5 | 156.4 ms | 958 ms |
| Qwen3-4B | 704 | 0 | 375.1 | 205.0 ms | 1375 ms |
| Qwen3-8B | 544 | 0 | 231.9 | 304.0 ms | 1801 ms |

## 5. 结论

- 同一套引擎零代码改动覆盖 0.6B → 8B（config 驱动）
- 吞吐随模型增大近似按权重带宽下降；decode 图路径对小模型收益最大
- 40GB 单卡：8B 宽裕，14B 极限，32B 不可行
- 原始数据：`results/multimodel/*.json`

## 6. 量化阶段 1（W8A16，补充）

> 同一张卡（GPU1，与其它任务共享）、同一 75-token 固定文本；命令
> `scripts/check_quant_accuracy.py`。原始数据：`results/quant_*.json`。
> 注意：这不是吞吐压测，阶段 1 的目标是显存与精度；速度留给阶段 2 的
> Triton dequant-GEMM。

| 模型 | 常驻显存 BF16 → INT8 | 比例 | PPL 比 | logits cosine | top-1 / top-5 | 贪心一致 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 1156.9 → 589.4 MiB | 0.510 | 0.995 | 0.99915 | 100% / 100% | 16/16 |
| Qwen3-1.7B | 3301.7 → 1662.4 MiB | 0.503 | 0.994 | 0.99955 | 100% / 100% | 16/16 |
| Qwen3-4B | 7692.2 → 3858.7 MiB | 0.502 | 1.007 | 0.99939 | 100% / 100% | 15/16 |
| Qwen3-8B | 15642.6 → 7834.8 MiB | 0.501 | 0.991 | 0.99979 | 100% / 100% | 16/16 |

实现与踩坑见 [docs/LEARN_09_QUANTIZATION_IMPLEMENTATION.md](docs/LEARN_09_QUANTIZATION_IMPLEMENTATION.md)。

