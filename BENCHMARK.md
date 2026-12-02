# 压测报告（BENCHMARK）

> 由 `scripts/make_bench_report.py` 从压测 JSON 自动生成。
>
> **口径**：[BENCHMARK_STANDARD.md](BENCHMARK_STANDARD.md) 标准下的
> 0.6B 明细（32 序列，input 32–128 / output 16–64；HTTP 每档 16 请求）。
> 与 [BENCHMARK_MULTIMODEL.md](BENCHMARK_MULTIMODEL.md) 使用同一套标准，
> 数字可直接对比。

## 1. 连续批处理（bench_batched，引擎级）

> 模型 `/data/hjt1/Qwen3-0.6B`，32 序列，input [32, 128]，output [16, 64]，CUDA Graph=True
>
> **TTFT 口径**：所有请求在同一时刻离线到达，因此 batched 的 TTFT包含在 waiting 中的排队时间（batch 越小排队越长）；serial 为逐请求执行（无排队，TTFT≈prefill 时间）。HTTP 压测的 TTFT 为真实并发视角。

| Mode | Batch | Throughput | TTFT p50 | TTFT p95 | TPOT | Decode ms/tok | Lat p50 | Lat p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| serial | 1 | 30.2 tok/s | 34.6ms | 38.4ms | 32.13ms | 32.10 ms/tok | 25.90s | 46.10s |
| batched | 1 | 161.7 tok/s | 4524.2ms | 8253.3ms | 5.40ms | 5.40 ms/tok | 4.77s | 8.59s |
| batched | 2 | 246.6 tok/s | 3043.1ms | 5322.9ms | 3.14ms | 3.13 ms/tok | 3.24s | 5.75s |
| batched | 4 | 423.4 tok/s | 1461.6ms | 2985.7ms | 1.68ms | 1.67 ms/tok | 1.93s | 3.33s |
| batched | 8 | 661.2 tok/s | 757.0ms | 1744.0ms | 0.94ms | 0.93 ms/tok | 1.28s | 2.07s |
| batched | 16 | 985.8 tok/s | 100.8ms | 981.4ms | 0.60ms | 0.59 ms/tok | 1.05s | 1.42s |
| batched | 32 | 2205.0 tok/s | 167.9ms | 167.9ms | 0.33ms | 0.32 ms/tok | 0.55s | 0.66s |

## 2. HTTP 服务（bench_server）

> 并发梯度，stream=True，max_tokens=64，prompt≈1575 chars

| 并发 | OK/Total | 错误率 | QPS | tok/s | TTFT p50 | TTFT p95 | Lat p50 | Lat p95 | Lat p99 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 16/16 | 0.0% | 2.0 | 126.6 | 43.7ms | 135.9ms | 484ms | 577ms | 794ms |
| 2 | 16/16 | 0.0% | 3.4 | 214.7 | 57.7ms | 100.8ms | 602ms | 614ms | 614ms |
| 4 | 16/16 | 0.0% | 6.0 | 384.7 | 86.1ms | 123.7ms | 664ms | 676ms | 676ms |
| 8 | 16/16 | 0.0% | 10.8 | 689.6 | 88.3ms | 91.6ms | 739ms | 744ms | 744ms |

## 3. 长稳测试

> 时长 120s，并发 8，stream=True

| 请求数 | 错误率 | QPS | 稳态 tok/s | TTFT p50 | TTFT p95 | Lat p50 | Lat p95 | Lat p99 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1215/1215 | 0.0% | 8.1 | 644.3 | 122.2ms | 176.3ms | 785ms | 841ms | 902ms |

> 稳态 tok/s = 120s 窗口内 token / 120s；实际墙钟多出 30.2s 用于排空在途请求。

窗口（每 30s）请求数与 tokens（无衰减 = 稳定）：

| t(s) | 累计请求 | 累计 tokens | 错误 |
|---:|---:|---:|---:|
| 30.0 | 304 | 19456 | 0 |
| 60.1 | 608 | 38912 | 0 |
| 90.1 | 912 | 58368 | 0 |
| 120.1 | 1208 | 77312 | 0 |
| 150.2 | 1215 | 77760 | 0 |

## 曲线

![engine_throughput.png](benchmark/engine_throughput.png)

![engine_ttft.png](benchmark/engine_ttft.png)

![server_qps.png](benchmark/server_qps.png)

![server_latency.png](benchmark/server_latency.png)

![stability.png](benchmark/stability.png)

