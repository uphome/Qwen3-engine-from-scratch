# 压测标准（BENCHMARK_STANDARD）

> 本文件是**唯一口径**：所有对外数字（README / BENCHMARK / BENCHMARK_MULTIMODEL /
> 学习文档）都必须来自这里定义的负载。不同口径的数字不再并列展示。
>
> 数据版本：2026-12-02（GPU2 空闲时重跑）；量化数据同日重跑。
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
| 吞吐口径 | 120s 截止窗口内 tokens / 120s（排空 drain 不计入） |

### 2.5 指标定义

| 指标 | 定义 |
|---|---|
| tok/s | 总输出 token 数 / 总墙钟（`perf_counter + cuda.synchronize`） |
| 稳态 tok/s（长稳） | 120s 截止窗口内的 token 数 / 120s；排空在途请求的 drain 不计入 |
| TTFT | 请求发出 → 第一个 token（引擎级含离线排队；HTTP 为真实首包） |
| TPOT | decode 总时间 / 输出 token 数（扣除首 token 的差异见报告） |
| decode ms/tok | decode 总时间 / 总 token（本项目报告的常用口径） |
| Lat p50/p95/p99 | 端到端请求延迟分位数 |
| 错误率 | 非 2xx / 总请求 |

## 3. 标准结果（2026-12-02，A100 40GB，GPU2 空闲）

### 3.1 引擎吞吐（tok/s）

| 模型 | b=1 | b=2 | b=4 | b=8 | b=16 | b=32 | b=32 decode |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 161.7 | 246.6 | 423.4 | 661.2 | 985.8 | **2205.0** | 0.32 ms/tok |
| Qwen3-1.7B | 124.5 | 216.0 | 371.9 | 585.8 | 701.7 | 1560.7 | 0.40 ms/tok |
| Qwen3-4B | 75.7 | 136.0 | 234.0 | 375.4 | 503.3 | 1139.8 | 0.65 ms/tok |
| Qwen3-8B | 56.4 | 103.8 | 184.8 | 305.5 | 454.4 | 783.3 | 0.87 ms/tok |

### 3.2 HTTP 并发梯度（tok/s，括号为 TTFT p50）

| 模型 | c=1 | c=2 | c=4 | c=8 |
|---|---:|---:|---:|---:|
| Qwen3-0.6B | 126.6 (43.7ms) | 214.7 (57.7ms) | 384.7 (86.1ms) | **689.6 (88.3ms)** |
| Qwen3-1.7B | 104.9 (45.4ms) | 185.6 (77.4ms) | 340.6 (101.6ms) | 581.0 (100.3ms) |
| Qwen3-4B | 68.1 (55.3ms) | 123.3 (91.8ms) | 227.9 (153.3ms) | 328.0 (252.0ms) |
| Qwen3-8B | 49.8 (64.5ms) | 89.3 (131.2ms) | 159.9 (213.6ms) | 287.4 (338.1ms) |

### 3.3 长稳（120s，并发 8）

| 模型 | 请求数 | 错误 | 稳态 tok/s | TTFT p50 | TTFT p95 | Lat p95 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 1215 | 0 | 644.3 | 122.2 ms | 176.3 ms | 841 ms |
| Qwen3-1.7B | 1059 | 0 | 560.5 | 153.6 ms | 185.4 ms | 944 ms |
| Qwen3-4B | 712 | 0 | 375.5 | 205.5 ms | 255.7 ms | 1378 ms |
| Qwen3-8B | 528 | 0 | 277.3 | 373.9 ms | 397.2 ms | 1845 ms |

> 稳态 tok/s = 120s 窗口内 token / 120s；实际墙钟多 30s 左右用于排空在途请求。

### 3.4 0.6B 标准明细（引擎）

| batch | tok/s | TTFT p50 | TTFT p95 | TPOT | decode | Lat p95 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 161.7 | 4524.2 ms | 8253.3 ms | 5.40 ms | 5.40 ms/tok | 8.59 s |
| 2 | 246.6 | 3043.1 ms | 5322.9 ms | 3.14 ms | 3.13 ms/tok | 5.75 s |
| 4 | 423.4 | 1461.6 ms | 2985.7 ms | 1.68 ms | 1.67 ms/tok | 3.33 s |
| 8 | 661.2 | 757.0 ms | 1744.0 ms | 0.94 ms | 0.93 ms/tok | 2.07 s |
| 16 | 985.8 | 100.8 ms | 981.4 ms | 0.60 ms | 0.59 ms/tok | 1.42 s |
| 32 | 2205.0 | 167.9 ms | 167.9 ms | 0.33 ms | 0.32 ms/tok | 0.66 s |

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
| 量化 decode 速度 | 同一标准 decode，对比 BF16 / W8A16 / W8A8 | [LEARN_10](docs/LEARN_10_QUANTIZED_GEMM.md) §6、[LEARN_11](docs/LEARN_11_W8A8.md) §6 |
| kernel / 消融 | `--no-graph`、`QWEN3_*` 开关 | [历史归档](docs/archive/PERFORMANCE_HISTORY.md) 附录 |

## 6. 历史口径（不再用于对比）

早期 `BENCHMARK.md` 曾使用另一套更长的负载（32 序列，input 32–256 /
output 32–128；HTTP 每档 32 请求），原始数据在
`results/legacy/engine_deep.json`、`server_deep.json`、`stability_deep.json`。
它适合观察长 prompt / 长输出下的行为，但**不与标准表并列**；需要时单独跑、
单独标注。数据地图见 [results/README.md](results/README.md)。

2026-11-30 的旧标准四模型数据（以及旧量化 JSON）也已移到
`results/legacy/2026-11-30/`；本文件 §3 是 **2026-12-02 在空闲 GPU2 上重跑**
的新数据。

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
