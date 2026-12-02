# 性能记录

> **主文档只保留一套标准数据。** 当前所有吞吐/延迟数字见
> [BENCHMARK_STANDARD.md](BENCHMARK_STANDARD.md)；
> 0.6B 明细 [BENCHMARK.md](BENCHMARK.md)、多模型
> [BENCHMARK_MULTIMODEL.md](BENCHMARK_MULTIMODEL.md)。
>
> 旧版本（v0.1 → v3.5）的性能演进已归档到
> [docs/archive/PERFORMANCE_HISTORY.md](docs/archive/PERFORMANCE_HISTORY.md)。
> 那些数字的序列数、输入/输出长度和实验目的各不相同，
> **只用于解释当时改了什么，不与当前标准横向比较**。

## 当前标准数据

- 硬件：A100 40GB、bf16、CUDA Graph 开
- 负载：32 序列，input 32–128 / output 16–64；HTTP 每档 16 请求；长稳 120s
- 结果：见 [BENCHMARK_STANDARD.md](BENCHMARK_STANDARD.md) §3
- 原始 JSON：`results/multimodel/`

## 版本演进（归档）

| 版本 | 主题 | 归档 |
|---|---|---|
| v0.1 → v3.5 | 分页 KV / PagedAttention / 连续批处理 / CUDA Graph / 量化 | [PERFORMANCE_HISTORY.md](docs/archive/PERFORMANCE_HISTORY.md) |

> 归档文档中的数字不再更新；新实验一律按 BENCHMARK_STANDARD 跑。
