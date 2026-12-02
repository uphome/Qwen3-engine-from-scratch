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
| serial | 1 | 31.6 tok/s | 33.5ms | 35.5ms | 30.81ms | 30.79 ms/tok | 24.45s | 43.92s |
| batched | 1 | 162.0 tok/s | 4542.6ms | 8242.2ms | 5.42ms | 5.42 ms/tok | 4.79s | 8.58s |
| batched | 2 | 252.2 tok/s | 2861.3ms | 5180.1ms | 3.19ms | 3.19 ms/tok | 3.06s | 5.62s |
| batched | 4 | 384.3 tok/s | 1824.5ms | 3338.9ms | 1.68ms | 1.67 ms/tok | 2.30s | 3.69s |
| batched | 8 | 619.9 tok/s | 899.6ms | 1890.5ms | 0.95ms | 0.94 ms/tok | 1.42s | 2.22s |
| batched | 16 | 991.0 tok/s | 102.4ms | 975.4ms | 0.59ms | 0.59 ms/tok | 1.04s | 1.41s |
| batched | 32 | 2226.4 tok/s | 161.4ms | 161.4ms | 0.33ms | 0.32 ms/tok | 0.55s | 0.65s |

## 2. HTTP 服务（bench_server）

> 并发梯度，stream=True，max_tokens=64，prompt≈1575 chars

| 并发 | OK/Total | 错误率 | QPS | tok/s | TTFT p50 | TTFT p95 | Lat p50 | Lat p95 | Lat p99 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 16/16 | 0.0% | 2.0 | 125.8 | 46.2ms | 68.0ms | 504ms | 538ms | 561ms |
| 2 | 16/16 | 0.0% | 3.3 | 212.3 | 70.0ms | 103.1ms | 599ms | 623ms | 628ms |
| 4 | 16/16 | 0.0% | 6.0 | 382.3 | 78.8ms | 104.0ms | 669ms | 675ms | 675ms |
| 8 | 16/16 | 0.0% | 9.6 | 615.1 | 141.8ms | 176.9ms | 825ms | 869ms | 873ms |

## 3. 长稳测试

> 时长 120s，并发 8，stream=True

| 请求数 | 错误率 | QPS | tok/s | TTFT p50 | TTFT p95 | Lat p50 | Lat p95 | Lat p99 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1208/1208 | 0.0% | 10.1 | 643.6 | 84.7ms | 122.8ms | 788ms | 843ms | 852ms |

窗口（每 30s）请求数与 tokens（无衰减 = 稳定）：

| t(s) | 累计请求 | 累计 tokens | 错误 |
|---:|---:|---:|---:|
| 30.0 | 296 | 18944 | 0 |
| 60.1 | 600 | 38400 | 0 |
| 90.1 | 904 | 57856 | 0 |
| 120.1 | 1208 | 77312 | 0 |

## 曲线

![engine_throughput.png](benchmark/engine_throughput.png)

![engine_ttft.png](benchmark/engine_ttft.png)

![server_qps.png](benchmark/server_qps.png)

![server_latency.png](benchmark/server_latency.png)

![stability.png](benchmark/stability.png)

