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
- 量化（阶段 1，W8A16）：`--quant int8` 把 Linear/Embedding 权重换成
  INT8 per-channel + FP16 scale，前向用 PyTorch 反量化；0.6B 实测常驻显存
  0.51x、PPL 0.995x、贪心生成一致。设计与实测见
  [docs/LEARN_09_QUANTIZATION_IMPLEMENTATION.md](docs/LEARN_09_QUANTIZATION_IMPLEMENTATION.md)
- 训推同机监控：`qwen3.monitoring.append_snapshot()` 每步写 JSONL
  （同进程直接读引擎），或 `GET /metrics?format=json`
- KV 池按剩余显存自动裁剪（`--kv-ratio`，默认 0.6 留 40% 给 prefill 瞬时激活；
  OOM 就调低，如 `--kv-ratio 0.5`）；推理中途 OOM 会返回 503 且服务不崩
- 池满时新请求返回 503（不排队）
- 参数：`max_tokens`（默认 512）、`temperature`/`top_k`/`top_p` 每请求独立
- 4GB 卡实测参考：单请求 prompt ≤ 1500 tokens 稳定；并发建议 ≤4 个短 prompt
  （显存由 `batch-size`×`kv-ratio` 共同决定，可自行调节）

## 量化（阶段 1：W8A16）

```bash
# 交互式 / HTTP 服务加 --quant int8 即开启；默认 none，基线完全不变
python main.py --model /data/hjt1/Qwen3-0.6B --quant int8
python server.py --model /data/hjt1/Qwen3-0.6B --quant int8 --port 8000

# BF16 vs INT8 精度/显存对比（输出 JSON 供报告）
TRITON_PTXAS_PATH=/data/hjt1/anaconda3/envs/cuda_learn/bin/ptxas \
python scripts/check_quant_accuracy.py --model /data/hjt1/Qwen3-0.6B \
    --device cuda:1 --json-out results/quant_0.6B.json
```

实现：`qwen3/quant.py`（`QuantWeight` / `QuantLinear` / `QuantEmbedding` /
`quantize_model`），加载时在 CPU 上量化后再上 GPU。阶段 1 只省显存，不追求
速度；Triton dequant-GEMM 是阶段 2。原理见
[docs/LEARN_08_QUANTIZATION.md](docs/LEARN_08_QUANTIZATION.md)，实现与实测见
[docs/LEARN_09_QUANTIZATION_IMPLEMENTATION.md](docs/LEARN_09_QUANTIZATION_IMPLEMENTATION.md)。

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
├── docs/                 # 学习文档（9 篇，结合代码逐段讲解）
├── BENCHMARK.md          # 0.6B 深度压测报告（自动生成）
├── BENCHMARK_MULTIMODEL.md   # 多模型完整压测（0.6B~8B）
├── benchmark/            # 压测曲线（PNG）
├── results/              # 压测原始 JSON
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

## Benchmark

```bash
# 环境前提：若 nvidia-smi 显示驱动 CUDA <= 11.6（如 510.54），Triton 自带
# ptxas 12.3 生成的 cubin 加载失败，必须先指定兼容的旧 ptxas（见 PERFORMANCE.md）：
export TRITON_PTXAS_PATH=/data/hjt1/anaconda3/envs/cuda_learn/bin/ptxas

# prefill 注意力默认走 vLLM 风格 varlen flash attention 融合 kernel（QWEN3_FLASH_ATTN=triton）
# 关闭融合走标准实现（消融对比）：export QWEN3_FLASH_ATTN=pytorch

# 基础吞吐测试
python bench.py --model /path/to/Qwen3-0.6B --num-seqs 64

# 带 profiler trace，定位 kernel 级瓶颈
python bench.py --model /path/to/Qwen3-0.6B --profile --profile-output trace.json

# prefill/decode 步 kernel 时间分布（--mode prefill 剖析融合 kernel）
python profile_decode.py --model /path/to/Qwen3-0.6B --mode prefill --prompt-len 256

# 连续批处理基准（batch 1..N 扫描；decode 默认走 CUDA Graph 图池）
python bench_batched.py --model /path/to/Qwen3-0.6B --num-seqs 64 --max-batch 28 --warmup
# 关闭 CUDA Graph（消融对比）：--no-graph 或 export QWEN3_CUDA_GRAPH=0
python bench_batched.py --model /path/to/Qwen3-0.6B --batch-size 8 --no-graph

# 单请求基准（bench.py 串行也走图，与 main.py 同路径）
python bench.py --model /path/to/Qwen3-0.6B --num-seqs 64 --no-graph

# 引擎压测：并发梯度 + TTFT/TPOT + JSON（报告用）
python bench_batched.py --model /path/to/Qwen3-0.6B --num-seqs 32 \
    --batch-sizes 1,2,4,8,16,28 --warmup --json-out results/engine.json

# HTTP 压测：并发梯度 / 流式 TTFT / 错误率（先启动 server.py）
python bench_server.py --url http://127.0.0.1:8000 --num-requests 32 \
    --concurrency 1,2,4,8 --max-tokens 64 --stream --json-out results/server.json

# 长稳测试（每 30s 窗口统计）
python bench_server.py --url http://127.0.0.1:8000 --duration 1800 \
    --concurrency 8 --max-tokens 64 --stream --json-out results/stability.json

# 生成压测报告（Markdown + 曲线图）
python scripts/make_bench_report.py --engine-json results/engine.json \
    --server-json results/server.json --stability-json results/stability.json \
    --out BENCHMARK.md --figdir benchmark
```

已有指标：吞吐（tok/s）、延迟分布（p50/p95/p99）、VRAM 占用、Prefill/Decode 占比、算子级 CUDA 耗时排名。

## 多模型单卡验证（A100 40GB / bf16 / GPU2）

同一套引擎零代码改动跑 Qwen3 全系（dense）。统一口径（**32 序列**，batch 8/32）：
详见 [BENCHMARK_MULTIMODEL.md](BENCHMARK_MULTIMODEL.md)（引擎/HTTP/长稳完整报告）。

| 模型 | 层数/hidden/heads | 显存（权重+图池） | batch=8 | batch=32 | batch=32 decode |
|---|---|---:|---:|---:|---:|
| Qwen3-0.6B | 28 / 1024 / 16 | 2.1 GB | **620 tok/s** | **2226 tok/s** | 0.3 ms/tok |
| Qwen3-1.7B | 28 / 2048 / 16 | 4.1 GB | 586 tok/s | 1891 tok/s | 0.4 ms/tok |
| Qwen3-4B | 36 / 2560 / 32 | 7.7 GB | 387 tok/s | 1154 tok/s | 0.6 ms/tok |
| Qwen3-8B | 36 / 4096 / 32 | 16.0 GB | 300 tok/s | 836 tok/s | 0.9 ms/tok |

> 说明：① 全部 config 驱动（层数/heads/KV heads/head_dim 从 config 读取）；
> ② Qwen3-4B 的 `tie_word_embeddings=True` 需要 lm_head 与 embed 共享权重（已实现）；
> ③ 40GB 卡上 8B 很宽裕，14B 可跑但受限，32B 装不下；
> ④ 原始数据：`results/multimodel/*.json`。

### 量化阶段 1（W8A16，`--quant int8`）

0.6B 实测：常驻显存 **1156.9 → 589.4 MiB（0.51x）**，PPL 比 **0.995**，
logits cosine **0.99915**，贪心生成 **16/16** 一致。1.7B/4B/8B 的完整矩阵
（显存均 0.50~0.51x、PPL 0.991~1.007）见
[BENCHMARK_MULTIMODEL.md §6](BENCHMARK_MULTIMODEL.md) 与
[docs/LEARN_09](docs/LEARN_09_QUANTIZATION_IMPLEMENTATION.md) §7。

> 阶段 1 只省显存，不追求速度（prefill 有反量化开销）；Triton dequant-GEMM
> 是阶段 2。

## 文档

- [docs/](docs/) — **学习文档（9 篇，结合代码逐段讲解）**：流式 / 前缀缓存 / 调度 / 测试压测 / 训推同机监控 / 块池状态机 / 压测指标 / 量化原理 / 量化实现；索引含阅读路线与质量检查
- [API.md](API.md) — OpenAI 兼容 API 与 `/metrics`
- [TESTING.md](TESTING.md) — 测试矩阵与压测复现
- [BENCHMARK.md](BENCHMARK.md) — 压测报告（0.6B 引擎/HTTP/长稳）
- [BENCHMARK_MULTIMODEL.md](BENCHMARK_MULTIMODEL.md) — 多模型完整压测（0.6B/1.7B/4B/8B）
- [ENGINE_COMPARISON.md](ENGINE_COMPARISON.md) — 与工业级引擎的差距与路线图
- [PERFORMANCE.md](PERFORMANCE.md) — 版本性能演进

## 致谢

- [Qwen3](https://github.com/QwenLM/Qwen3) — Qwen3 模型架构与权重
- [mini-sglang](https://github.com/sgl-project/sglang) — bench.py 参考 mini-sglang 的 benchmark 设计

## License

MIT
