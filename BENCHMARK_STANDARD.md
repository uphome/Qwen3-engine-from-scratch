# 压测标准（BENCHMARK_STANDARD）

> 本文件是**唯一口径**：所有对外数字（README / BENCHMARK / BENCHMARK_MULTIMODEL /
> 学习文档）都必须来自这里定义的负载。不同口径的数字不再并列展示。
>
> 数据版本：2026-11-30（多模型，GPU2）；量化数据 2026-12-02（GPU1）。
> 原始 JSON：`results/multimodel/*.json`、`results/quant_*.json`。

## 1. 为什么需要统一标准

同一套引擎，input 32–128 / output 16–64 与 input 32–256 / output 32–128
是两种完全不同的负载：prefill 成本、decode 步数、排队时间都不同。
把两套数字放在一张表里，读者无法判断“提升”来自优化还是来自更短的请求。
因此本项目只保留一套标准；历史口径只作诊断，不参与横向比较。

## 2. 标准参数

### 2.1 硬件与软件

| 项目 | 取值 |
|---|---|
| GPU | 单张 NVIDIA A100-PCIE-40GB（bf16） |
| 软件 | Python 3.10 / PyTorch 2.2.2+cu118 / Triton 2.2.0 |
| Triton ptxas | `TRITON_PTXAS_PATH=/data/hjt1/anaconda3/envs/cuda_learn/bin/ptxas` |
| 模型 | Qwen3-0.6B / 1.7B / 4B / 8B（同一套代码，config 驱动） |
| decode 加速 | CUDA Graph 开（`QWEN3_CUDA_GRAPH=1`，默认） |
| 采样 | 基准用 greedy（`temperature=0`），不计采样开销 |

> 记录实际使用的 GPU（`cuda:2` 或 `cuda:1`）。共享卡上必须注明
> “与其它任务共享”，绝对数字只作同环境对比；换卡/换负载要重跑。

### 2.2 引擎级（`bench_batched.py`）

| 参数 | 标准值 |
|---|---|
| 序列数 | 32 |
| 输入长度 | 均匀随机 `[32, 128]` |
| 输出长度 | 均匀随机 `[16, 64]` |
| batch 扫描 | 1, 2, 4, 8, 16, 32 |
| seed | 0（固定负载） |
| warmup | 开（`--warmup`，排除首次 kernel/JIT） |
| 缓存 | 每轮前清空前缀缓存（测纯调度/图性能） |

### 2.3 HTTP 服务（`bench_server.py`）

| 参数 | 标准值 |
|---|---|
| 每档请求数 | 16（`--num-requests 16`） |
| 并发档位 | 1, 2, 4, 8 |
| 流式 | `stream=true`（真实首包） |
| 输出上限 | `max_tokens=64` |
| prompt | `--prompt-repeat 35`（≈1575 chars，固定文本） |
| server | `--batch-size 8`，`--max-tokens 64`，默认 `--kv-ratio 0.6` |

### 2.4 长稳（`bench_server.py --duration`）

| 参数 | 标准值 |
|---|---|
| 时长 | 120s |
| 并发 | 8 |
| 流式 / 输出 | `stream=true`，`max_tokens=64` |
| 统计窗口 | 每 30s 一次，累计值差分 |

### 2.5 指标定义

| 指标 | 定义 |
|---|---|
| tok/s | 总输出 token 数 / 总墙钟（`perf_counter + cuda.synchronize`） |
| TTFT | 请求发出 → 第一个 token（引擎级含离线排队；HTTP 为真实首包） |
| TPOT | decode 总时间 / 输出 token 数（扣除首 token 的差异见报告） |
| decode ms/tok | decode 总时间 / 总 token（本项目报告的常用口径） |
| Lat p50/p95/p99 | 端到端请求延迟分位数 |
| 错误率 | 非 2xx / 总请求 |

## 3. 标准结果（2026-11-30，A100 40GB，GPU2）

### 3.1 引擎吞吐（tok/s）

| 模型 | b=1 | b=2 | b=4 | b=8 | b=16 | b=32 | b=32 decode |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 162.0 | 252.2 | 384.3 | 619.9 | 991.0 | **2226.4** | 0.32 ms/tok |
| Qwen3-1.7B | 124.8 | 221.3 | 373.9 | 585.9 | 882.2 | 1890.8 | 0.40 ms/tok |
| Qwen3-4B | 77.3 | 138.5 | 238.4 | 387.2 | 499.2 | 1154.1 | 0.64 ms/tok |
| Qwen3-8B | 55.9 | 102.8 | 182.3 | 299.7 | 450.2 | 835.5 | 0.87 ms/tok |

### 3.2 HTTP 并发梯度（tok/s，括号为 TTFT p50）

| 模型 | c=1 | c=2 | c=4 | c=8 |
|---|---:|---:|---:|---:|
| Qwen3-0.6B | 125.8 (46.2ms) | 212.3 (70.0ms) | 382.3 (78.8ms) | **615.1 (141.8ms)** |
| Qwen3-1.7B | 99.9 (49.0ms) | 187.3 (67.9ms) | 334.7 (102.5ms) | 505.7 (236.3ms) |
| Qwen3-4B | 66.0 (56.9ms) | 123.8 (76.4ms) | 223.6 (157.3ms) | 373.4 (201.7ms) |
| Qwen3-8B | 50.5 (62.2ms) | 93.8 (99.7ms) | 170.8 (159.3ms) | 275.1 (435.8ms) |

### 3.3 长稳（120s，并发 8）

| 模型 | 请求数 | 错误 | tok/s | TTFT p50 | TTFT p95 | Lat p95 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 1208 | 0 | 643.6 | 84.7 ms | 122.8 ms | 843 ms |
| Qwen3-1.7B | 1040 | 0 | 443.5 | 156.4 ms | 188.1 ms | 958 ms |
| Qwen3-4B | 704 | 0 | 375.1 | 205.0 ms | 257.6 ms | 1375 ms |
| Qwen3-8B | 544 | 0 | 231.9 | 304.0 ms | 369.3 ms | 1801 ms |

### 3.4 0.6B 标准明细（引擎）

| batch | tok/s | TTFT p50 | TTFT p95 | TPOT | decode | Lat p95 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 162.0 | 4542.6 ms | 8242.2 ms | 5.42 ms | 5.42 ms/tok | 8.58 s |
| 2 | 252.2 | 2861.3 ms | 5180.1 ms | 3.19 ms | 3.19 ms/tok | 5.62 s |
| 4 | 384.3 | 1824.5 ms | 3338.9 ms | 1.68 ms | 1.67 ms/tok | 3.69 s |
| 8 | 619.9 | 899.6 ms | 1890.5 ms | 0.95 ms | 0.94 ms/tok | 2.22 s |
| 16 | 991.0 | 102.4 ms | 975.4 ms | 0.59 ms | 0.59 ms/tok | 1.41 s |
| 32 | 2226.4 | 161.4 ms | 161.4 ms | 0.33 ms | 0.32 ms/tok | 0.65 s |

> 引擎级 TTFT 含离线排队（32 个请求同时到达），batch 越小排队越长；
> HTTP 的 TTFT 才是真实并发首包。两者不要混用。

## 4. 一键复现

```bash
export TRITON_PTXAS_PATH=/data/hjt1/anaconda3/envs/cuda_learn/bin/ptxas

# 四模型：引擎 + HTTP + 120s 长稳（参数已固化在上面的标准里）
python scripts/bench_multimodel.py --models 0.6B,1.7B,4B,8B \
    --device cuda:2 --outdir results/multimodel

# 生成多模型报告
python scripts/make_multimodel_report.py \
    --summary results/multimodel/summary.json --out BENCHMARK_MULTIMODEL.md

# 0.6B 标准报告（从同一批标准 JSON 生成，不再另跑一套口径）
python scripts/make_bench_report.py \
    --engine-json results/multimodel/engine_0.6B.json \
    --server-json results/multimodel/server_0.6B.json \
    --stability-json results/multimodel/stability_0.6B.json \
    --out BENCHMARK.md --figdir benchmark
```

## 5. 标准未覆盖（需要时单独报告）

以下场景不进入上面的横向表，避免改变主口径；单独跑、单独标注：

| 场景 | 额外参数 | 现有资料 |
|---|---|---|
| 前缀缓存命中 | 同一 prompt 连发两次；记录 `hit_blocks`、TTFT | [docs/LEARN_02_PREFIX_CACHE.md](docs/LEARN_02_PREFIX_CACHE.md) §7.6（历史口径，复测需按本标准） |
| chunked prefill / 长上下文 | 加大 input 到 1k~4k；`QWEN3_CHUNK_SIZE` | [docs/LEARN_03_SCHEDULING.md](docs/LEARN_03_SCHEDULING.md) |
| 量化显存/精度 | `--quant int8`；固定文本 | [docs/LEARN_09_QUANTIZATION_IMPLEMENTATION.md](docs/LEARN_09_QUANTIZATION_IMPLEMENTATION.md) §7 |
| kernel / 消融 | `--no-graph`、`QWEN3_*` 开关 | [PERFORMANCE.md](PERFORMANCE.md) 附录 |

## 6. 历史口径（不再用于对比）

早期 `BENCHMARK.md` 曾使用另一套更长的负载（32 序列，input 32–256 /
output 32–128；HTTP 每档 32 请求），原始数据在
`results/legacy/engine_deep.json`、`server_deep.json`、`stability_deep.json`。
它适合观察长 prompt / 长输出下的行为，但**不与标准表并列**；需要时单独跑、
单独标注。数据地图见 [results/README.md](results/README.md)。

## 7. 文档中的数据分类

| 类型 | 位置 | 能否横向比较 |
|---|---|---|
| **标准吞吐/延迟** | README「压测数据」、[BENCHMARK.md](BENCHMARK.md)、[BENCHMARK_MULTIMODEL.md](BENCHMARK_MULTIMODEL.md)、LEARN_04/07 的示例 | ✅ 可以，全部同一口径 |
| **专项测量** | LEARN_02 §7.6 前缀缓存、LEARN_09 §7 量化、LEARN_05 监控 | ❌ 各有一组固定条件，只和自身前后对比 |
| **历史版本演进** | [PERFORMANCE.md](PERFORMANCE.md)、[ENGINE_COMPARISON.md](ENGINE_COMPARISON.md) §3、CHANGELOG、`results/legacy/` | ❌ 口径随版本不同，只解释“当时改了什么” |
| **原始数据** | `results/multimodel/`（标准）、`results/quant_*.json`（量化）、`results/legacy/`（历史） | 按目录区分 |

> 一句话：**只有第一类能横向比**；其余引用时必须写明“专项/历史口径”。

量化阶段 1 不改变本标准的吞吐口径；显存/精度矩阵见
[BENCHMARK_MULTIMODEL.md](BENCHMARK_MULTIMODEL.md) §6 与
[docs/LEARN_09_QUANTIZATION_IMPLEMENTATION.md](docs/LEARN_09_QUANTIZATION_IMPLEMENTATION.md)。
