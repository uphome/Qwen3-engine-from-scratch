# Qwen3-engine-from-scratch

从零构建 Qwen3 推理引擎。纯 PyTorch 手写，理解推理的每一行代码。后续用 Triton 逐算子替换，最终脱离 PyTorch。

## 快速开始

环境要求：Python >= 3.10、NVIDIA GPU（CUDA 11.x/12.x，支持 bf16）。

```bash
git clone https://github.com/uphome/Qwen3-engine-from-scratch.git
cd Qwen3-engine-from-scratch

# 1. 安装依赖（torch 走 cu118 wheel 源）
pip install -r requirements.txt

# 2. 下载 Qwen3-0.6B 权重（约 1.2GB，默认到 models/Qwen3-0.6B）
bash scripts/download_model.sh
# 国内网络可加镜像（HF_ENDPOINT 由 huggingface_hub 自动读取）：
# HF_ENDPOINT=https://hf-mirror.com bash scripts/download_model.sh
# 换模型尺寸：MODEL_ID=Qwen/Qwen3-1.7B bash scripts/download_model.sh models/Qwen3-1.7B

# 3. 运行（交互式：输入 prompt 生成，/quit 退出）
python main.py --model models/Qwen3-0.6B --temperature 0
```

> decode 默认走 CUDA Graph（v3.0）；`--no-graph` 或 `QWEN3_CUDA_GRAPH=0` 关闭。
> 若 `nvidia-smi` 显示驱动 CUDA <= 11.6（如 510.54），需先设置 Triton ptxas（见下方 Benchmark 说明）。

## HTTP API 服务（OpenAI 兼容，零新依赖）

> 完整参数、响应格式、调用示例与错误码见 [API.md](API.md)。

```bash
# 启动服务（后台线程跑 Scheduler 连续批处理，纯标准库 http.server）
python server.py --model /path/to/Qwen3-0.6B --host 127.0.0.1 --port 8000

# 查询模型
curl http://127.0.0.1:8000/v1/models

# Prometheus 指标（请求数 / tokens / KV 占用 / TTFT summary）
curl http://127.0.0.1:8000/metrics

# Chat 补全（OpenAI chat.completion 格式，逐请求独立 temperature/top_k/top_p）
curl -X POST http://127.0.0.1:8000/v1/chat/completions \
     -H "Content-Type: application/json" \
     -d '{"messages":[{"role":"user","content":"你好"}],"max_tokens":128,"temperature":0.7}'
# 思考链默认关闭（空思考块，直接回答）；要开启请加 "enable_thinking": true
# 函数调用：请求带 "tools" 即启用（OpenAI 标准格式，两轮 tool_calls 模式）

# 流式（SSE）：stream=true 逐 token 推送
curl -N -X POST http://127.0.0.1:8000/v1/chat/completions \
     -H "Content-Type: application/json" \
     -d '{"messages":[{"role":"user","content":"你好"}],"max_tokens":64,"stream":true}'

# 纯 prompt 补全
curl -X POST http://127.0.0.1:8000/v1/completions \
     -H "Content-Type: application/json" \
     -d '{"prompt":"1+1=","max_tokens":64}'
```

特性与边界（学习版取舍）：

- `Engine` 后台单线程调度循环（复用 bench_batched 骨架），`queue.Queue` 收作业，
  Scheduler 连续批处理（batch 满 4 时新请求仍能入队，decode 步共享）
- 流式：`stream=true` 返回 SSE（`text/event-stream`），逐 token 推送；
  客户端断开自动取消并归还 KV
- 可观测：`GET /metrics`（Prometheus 文本格式，请求/tokens/KV/TTFT）
- 前缀缓存：KV 跨请求复用（完全命中 + 部分命中；完全命中 TTFT 8.2x，
  2k 历史部分命中 1.3-1.6x；链感知 LRU；
  设计与实测见 [docs/LEARN_02_PREFIX_CACHE.md](docs/LEARN_02_PREFIX_CACHE.md)）
- chunked prefill：长 prompt 切片与 decode 交替（`QWEN3_CHUNK_SIZE`，默认 512），
  短请求 TTFT 改善 2.7x
- 量化（W8A16 / W8A8）：`--quant int8` 权重 INT8（显存 0.5x），
  `--quant w8a8` 权重+激活 INT8（8B decode 比 BF16 快约 1.07x）。
  W8A16 融合 kernel 与 W8A8 激活量化见 LEARN_09/10/11
- 训推同机监控：`qwen3.monitoring.append_snapshot()` 每步写 JSONL
  （同进程直接读引擎），或 `GET /metrics?format=json`
- KV 池按剩余显存自动裁剪（`--kv-ratio`，默认 0.6 留 40% 给 prefill 瞬时激活；
  OOM 就调低，如 `--kv-ratio 0.5`）；推理中途 OOM 会返回 503 且服务不崩
- 池满时新请求返回 503（不排队）
- 参数：`max_tokens`（默认 512）、`temperature`/`top_k`/`top_p` 每请求独立
- 4GB 卡实测参考：单请求 prompt ≤ 1500 tokens 稳定；并发建议 ≤4 个短 prompt
  （显存由 `batch-size`×`kv-ratio` 共同决定，可自行调节）

## 量化（W8A16 / W8A8）

```bash
# 交互式 / HTTP 服务：--quant int8（W8A16）或 --quant w8a8（权重+激活）
python main.py --model /data/hjt1/Qwen3-0.6B --quant int8
python server.py --model /data/hjt1/Qwen3-0.6B --quant w8a8 --port 8000

# BF16 vs INT8 精度/显存对比（输出 JSON 供报告）
TRITON_PTXAS_PATH=/data/hjt1/anaconda3/envs/cuda_learn/bin/ptxas \
python scripts/check_quant_accuracy.py --model /data/hjt1/Qwen3-0.6B \
    --device cuda:1 --json-out results/quant_0.6B.json
```

实现：`qwen3/quant.py`（权重量化/模型替换）、
`qwen3/kernels/dequant_gemm.py`（W8A16 融合 kernel）、
`qwen3/kernels/w8a8_gemm.py`（激活 per-token 量化 + INT8 GEMM）。
原理见 [LEARN_08](docs/LEARN_08_QUANTIZATION.md)，W8A16 见
[LEARN_09](docs/LEARN_09_QUANTIZATION_IMPLEMENTATION.md) /
[LEARN_10](docs/LEARN_10_QUANTIZED_GEMM.md)，W8A8 见
[LEARN_11](docs/LEARN_11_W8A8.md)。

## 项目结构

```
├── main.py               # CLI 入口
├── generate.py           # 自回归生成 + 采样（temperature/top-k/top-p）
├── chat_template.py      # Qwen3 Chat Format（<|im_start|>...）
├── server.py             # OpenAI 兼容 HTTP API（连续批处理后台引擎）
├── bench.py              # 吞吐基准测试 + torch.profiler trace 导出
├── bench_batched.py      # 连续批处理基准（Scheduler 调度，decode 走 CUDA Graph）
├── bench_sampling.py     # GPU 采样微基准
├── bench_server.py       # HTTP 压测（并发梯度 / TTFT / 长稳）
├── bench_server_sampling.py  # HTTP 服务端采样压测（旧）
├── profile_decode.py     # prefill/decode 步 kernel 时间剖析
├── integrations/         # 训练侧集成示例（GRPO 监控）
├── scripts/              # 工具脚本（模型下载 / 压测编排 / 报告生成 / 量化精度门禁）
├── docs/                 # 学习文档（11 篇，结合代码逐段讲解）
├── BENCHMARK_STANDARD.md # 压测唯一口径（硬件/负载/指标/复现）
├── BENCHMARK.md          # 0.6B 标准报告（自动生成）
├── BENCHMARK_MULTIMODEL.md   # 多模型标准报告（0.6B~8B）
├── benchmark/            # 压测曲线（PNG）
├── results/              # 压测数据（multimodel 标准 / quant / legacy，见 results/README.md）
├── tests/                # 正式测试（pytest，CPU/GPU 分层）
└── qwen3/                # 核心模型
    ├── config.py         # Qwen3Config — 纯数据类
    ├── norm.py           # RMSNorm
    ├── rope.py           # RotaryEmbedding（v3.1 预计算表）
    ├── PagedKVcache.py   # 分页 KV（共享池 + GPU 常驻 2D 块表 + row_id 行槽位）
    ├── attention.py      # Qwen3Attention（GQA + QK-Norm + fused QKV）
    ├── mlp.py            # Qwen3MLP（SwiGLU + fused gate/up）
    ├── decoder.py        # Qwen3DecoderLayer（Pre-Norm）
    ├── model.py          # Qwen3Model + Qwen3ForCausalLM（含 forward_decode）
    ├── scheduler.py      # 连续批处理调度器（waiting/running/finished）
    ├── batch.py          # Batch（prefill 右 pad / decode 组装）
    ├── request.py        # Request 状态机
    ├── sampling.py       # GPU 批量采样（batch top-k + Triton Gumbel-max）
    ├── monitoring.py     # 训推同机监控快照（JSONL / HTTP JSON）
    ├── graph_runner.py   # CUDA Graph 图池（decode 整步捕获，2 的幂 bucket）
    ├── kernels/          # Triton kernels（paged attention / flash varlen）
    ├── quant.py          # INT8 per-channel 量化（QuantLinear / QuantEmbedding / tied 共享）
    └── weights.py        # safetensors 权重加载（支持 quant=int8）
```

## 压测命令

标准口径见 [BENCHMARK_STANDARD.md](BENCHMARK_STANDARD.md)；下面的命令默认就是标准。

```bash
# 环境前提：驱动 CUDA <= 11.6 时必须指定兼容 ptxas（见 BENCHMARK_STANDARD.md）
export TRITON_PTXAS_PATH=/data/hjt1/anaconda3/envs/cuda_learn/bin/ptxas

# 一键四模型：引擎 + HTTP + 120s 长稳（参数已固化在标准里）
python scripts/bench_multimodel.py --models 0.6B,1.7B,4B,8B \
    --device cuda:2 --outdir results/multimodel

# 单模型 0.6B：引擎（32 序列，input 32–128 / output 16–64）
python bench_batched.py --model /path/to/Qwen3-0.6B --num-seqs 32 \
    --min-input-len 32 --max-input-len 128 --min-output-len 16 --max-output-len 64 \
    --batch-sizes 1,2,4,8,16,32 --warmup --json-out results/debug/engine_0.6B.json

# HTTP（另开终端起 server；每档 16 请求、流式、max_tokens=64）
python server.py --model /path/to/Qwen3-0.6B --port 8000 --batch-size 8
python bench_server.py --url http://127.0.0.1:8000 --num-requests 16 \
    --concurrency 1,2,4,8 --max-tokens 64 --stream --json-out results/debug/server_0.6B.json

# 120s 长稳（并发 8）
python bench_server.py --url http://127.0.0.1:8000 --duration 120 \
    --concurrency 8 --max-tokens 64 --stream --json-out results/debug/stability_0.6B.json

# 生成 0.6B 标准报告（与多模型报告同口径）
python scripts/make_bench_report.py \
    --engine-json results/multimodel/engine_0.6B.json \
    --server-json results/multimodel/server_0.6B.json \
    --stability-json results/multimodel/stability_0.6B.json \
    --out BENCHMARK.md --figdir benchmark
```

诊断 / 消融（**不属于标准口径，不参与横向对比**）：

```bash
# 串行吞吐 / profiler / kernel 时间分布
python bench.py --model /path/to/Qwen3-0.6B --num-seqs 64
python bench.py --model /path/to/Qwen3-0.6B --profile --profile-output trace.json
python profile_decode.py --model /path/to/Qwen3-0.6B --mode prefill --prompt-len 256

# 关闭 CUDA Graph 的消融
python bench_batched.py --model /path/to/Qwen3-0.6B --batch-size 8 --no-graph
```

已有指标：吞吐（tok/s）、延迟分布（p50/p95/p99）、TTFT/TPOT、VRAM 占用、
Prefill/Decode 占比、算子级 CUDA 耗时排名。

## 压测数据（A100 40GB / bf16 / GPU2）

**唯一口径**见 [BENCHMARK_STANDARD.md](BENCHMARK_STANDARD.md)：
32 序列，input 32–128 / output 16–64；HTTP 每档 16 请求，并发 1/2/4/8；
长稳 120s。README、BENCHMARK、BENCHMARK_MULTIMODEL 的数字全部来自这套标准，
不再并列第二套口径。

原始数据在 `results/multimodel/*.json`；完整报告见
[BENCHMARK.md](BENCHMARK.md)（0.6B 明细）和
[BENCHMARK_MULTIMODEL.md](BENCHMARK_MULTIMODEL.md)（0.6B~8B 全系）。
采集时间：2026-12-02（GPU2 空闲时重跑）；量化数据同日重跑。

### 1. 引擎吞吐（tok/s，CUDA Graph decode）

| 模型 | 显存 | b=1 | b=2 | b=4 | b=8 | b=16 | b=32 | b=32 decode |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 2.1 GB | 161.7 | 246.6 | 423.4 | 661.2 | 985.8 | **2205.0** | 0.32 ms/tok |
| Qwen3-1.7B | 4.1 GB | 124.5 | 216.0 | 371.9 | 585.8 | 701.7 | 1560.7 | 0.40 ms/tok |
| Qwen3-4B | 7.7 GB | 75.7 | 136.0 | 234.0 | 375.4 | 503.3 | 1139.8 | 0.65 ms/tok |
| Qwen3-8B | 16.0 GB | 56.4 | 103.8 | 184.8 | 305.5 | 454.4 | 783.3 | 0.87 ms/tok |

> 吞吐随模型增大近似按权重带宽下降；8B 在 40GB 单卡上仍很宽裕，14B 可跑但受限，32B bf16 装不下。

### 2. HTTP 服务（流式，并发 8，每档 16 请求，max_tokens=64）

| 模型 | QPS | tok/s | TTFT p50 | 错误率 |
|---|---:|---:|---:|---:|
| Qwen3-0.6B | 10.78 | 689.6 | 88.3 ms | 0.0% |
| Qwen3-1.7B | 9.08 | 581.0 | 100.3 ms | 0.0% |
| Qwen3-4B | 5.13 | 328.0 | 252.0 ms | 0.0% |
| Qwen3-8B | 4.49 | 287.4 | 338.1 ms | 0.0% |

### 3. 长稳（120s，并发 8；稳态 tok/s）

| 模型 | 请求数 | 错误 | 稳态 tok/s | TTFT p50 | Lat p95 |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 1215 | 0 | 644.3 | 122.2 ms | 841 ms |
| Qwen3-1.7B | 1059 | 0 | 560.5 | 153.6 ms | 944 ms |
| Qwen3-4B | 712 | 0 | 375.5 | 205.5 ms | 1378 ms |
| Qwen3-8B | 528 | 0 | 277.3 | 373.9 ms | 1845 ms |

### 4. 0.6B 标准明细（引擎，32 序列，input 32–128 / output 16–64）

| Batch | 吞吐 | TTFT p50 | TTFT p95 | TPOT | Decode | Lat p95 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 161.7 tok/s | 4524.2 ms | 8253.3 ms | 5.40 ms | 5.40 ms/tok | 8.59 s |
| 2 | 246.6 tok/s | 3043.1 ms | 5322.9 ms | 3.14 ms | 3.13 ms/tok | 5.75 s |
| 4 | 423.4 tok/s | 1461.6 ms | 2985.7 ms | 1.68 ms | 1.67 ms/tok | 3.33 s |
| 8 | 661.2 tok/s | 757.0 ms | 1744.0 ms | 0.94 ms | 0.93 ms/tok | 2.07 s |
| 16 | 985.8 tok/s | 100.8 ms | 981.4 ms | 0.60 ms | 0.59 ms/tok | 1.42 s |
| 32 | **2205.0 tok/s** | 167.9 ms | 167.9 ms | 0.33 ms | 0.32 ms/tok | 0.66 s |

> 引擎压测的 TTFT 含离线排队（所有请求同时到达），batch 越小排队越长；
> HTTP 压测的 TTFT 才是真实并发首包。

### 5. 0.6B HTTP 并发梯度（流式，每档 16 请求，max_tokens=64）

| 并发 | QPS | tok/s | TTFT p50 | TTFT p95 | Lat p95 | 错误率 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.98 | 126.6 | 43.7 ms | 135.9 ms | 577 ms | 0.0% |
| 2 | 3.35 | 214.7 | 57.7 ms | 100.8 ms | 614 ms | 0.0% |
| 4 | 6.01 | 384.7 | 86.1 ms | 123.7 ms | 676 ms | 0.0% |
| 8 | 10.78 | 689.6 | 88.3 ms | 91.6 ms | 744 ms | 0.0% |

### 6. 量化（阶段 1 显存 + 阶段 2 融合 kernel）

0.6B 实测：常驻显存 **1156.9 → 589.4 MiB（0.51x）**，PPL 比 **0.995**，
logits cosine **0.99915**，贪心生成 **16/16** 一致。1.7B/4B/8B 的完整矩阵
（显存均 0.50~0.51x、PPL 0.991~1.007）见
[BENCHMARK_MULTIMODEL.md §6](BENCHMARK_MULTIMODEL.md) 与
[docs/LEARN_09](docs/LEARN_09_QUANTIZATION_IMPLEMENTATION.md) §7。

> 阶段 2（W8A16 融合 kernel）已实现：8B decode 18.3 ms（阶段1 87.5，
> 4.8x），0.6B 9.4 ms（阶段1 10.8，1.15x），但都还慢于 BF16。
> 阶段 3a（W8A8 decode）：8B **15.6 ms/tok，比 BF16 16.75 快 1.07x**；
> 0.6B 7.5 ms（仍慢于 BF16 5.37）。8B W8A8 贪心 11/16，SmoothQuant 未做；
> 只让 FFN 走 W8A8 可 16/16 但速度退回。
> 详见 [LEARN_10](docs/LEARN_10_QUANTIZED_GEMM.md) /
> [LEARN_11](docs/LEARN_11_W8A8.md)。

## 文档

- [docs/](docs/) — **学习文档（11 篇，结合代码逐段讲解）**：流式 / 前缀缓存 / 调度 / 测试压测 / 训推同机监控 / 块池状态机 / 压测指标 / 量化原理 / W8A16 实现 / W8A16 加速 / W8A8；索引含阅读路线与质量检查
- [API.md](API.md) — OpenAI 兼容 API 与 `/metrics`
- [TESTING.md](TESTING.md) — 测试矩阵与压测复现
- [BENCHMARK_STANDARD.md](BENCHMARK_STANDARD.md) — **压测唯一口径**（硬件/负载/指标/复现）
- [BENCHMARK.md](BENCHMARK.md) — 0.6B 标准明细（引擎/HTTP/长稳）
- [BENCHMARK_MULTIMODEL.md](BENCHMARK_MULTIMODEL.md) — 多模型标准报告（0.6B/1.7B/4B/8B）
- [results/README.md](results/README.md) — 压测数据地图（标准 / legacy）
- [ENGINE_COMPARISON.md](ENGINE_COMPARISON.md) — 与工业级引擎的差距与路线图
- [PERFORMANCE.md](PERFORMANCE.md) — 当前标准入口 + 历史版本归档

## 致谢

- [Qwen3](https://github.com/QwenLM/Qwen3) — Qwen3 模型架构与权重
- [mini-sglang](https://github.com/sgl-project/sglang) — bench.py 参考 mini-sglang 的 benchmark 设计

## License

MIT
