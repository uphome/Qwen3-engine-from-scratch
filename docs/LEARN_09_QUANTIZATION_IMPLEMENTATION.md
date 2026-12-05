# 学习篇 09：量化实现 —— INT8 per-channel 从公式到代码

> 对应代码：`qwen3/quant.py`、`qwen3/weights.py`、`main.py` / `server.py`
> （`--quant`）、`tests/unit/test_quant.py`、`tests/model/test_quant_accuracy.py`、
> `scripts/check_quant_accuracy.py`
> 关联文档：[LEARN_08_QUANTIZATION.md](LEARN_08_QUANTIZATION.md)（原理篇）、
> [LEARN_04_TESTING_BENCH.md](LEARN_04_TESTING_BENCH.md)（测试体系）、
> [BENCHMARK_MULTIMODEL.md](../BENCHMARK_MULTIMODEL.md)（量化实测汇总）
>
> 前置阅读：[LEARN_08_QUANTIZATION.md](LEARN_08_QUANTIZATION.md)（原理篇）。
> 本篇讲**阶段 1 真正落地的代码**：只量化 Linear/Embedding 权重，
> 前向时用 PyTorch 反量化回 BF16，再走原来的 GEMM。
>
> 状态（2026-12-02，commit `73585c5`）：阶段 1 已实现并接入 CLI/Server；
> 阶段 2（Triton dequant-GEMM）已实现，见 [LEARN_10](LEARN_10_QUANTIZED_GEMM.md)。

---

## 0. 这篇要回答什么

原理篇回答“量化是什么、为什么能省带宽”；这一篇回答工程问题：

1. 一份 BF16 权重怎样变成 INT8 + scale，误差上界是多少？
2. `--quant int8` 打开后，模型里到底哪些层被替换了？
3. tied embedding（0.6B/1.7B/4B）怎样避免量化两份？
4. 为什么量化放在 CPU 上做？8B 的加载峰值是多少？
5. 量化后 CUDA Graph、前缀缓存、连续批处理还能不能用？
6. 精度怎么验收？实测数字是多少？
7. 这一版为什么**不提速**？阶段 2 怎么做、加速了多少？

---

## 1. 阶段 1 的目标与边界

| 项目 | 阶段 1 的选择 | 原因 |
|---|---|---|
| 量化对象 | 所有 Linear + Embedding 的**权重** | 权重占显存和 decode 带宽的绝大部分 |
| 激活 | 保持 BF16 | 不做校准、不引入激活 outlier 问题，精度风险最低 |
| 粒度 | per-output-channel | 一行一个 scale，硬件友好，精度接近 per-tensor 之上 |
| 数值格式 | 对称 INT8（`[-127, 127]`）+ FP16 scale | 无 zero-point；实现简单、可解释 |
| 反量化位置 | PyTorch，GEMM 之前 | 先验证正确性；不做 kernel 也能跑通全链路 |
| 默认值 | `--quant none` | 现有 100+ 测试与性能基线完全不变 |

**阶段 1 不做**：W8A8、INT4、KV cache INT8、GPTQ/AWQ 权重导入；Triton
dequant-GEMM 是阶段 2，见 [LEARN_10](LEARN_10_QUANTIZED_GEMM.md)。
这些在原理篇 §7 的阶段 2~5，等阶段 1 的精度/显存门禁通过后再逐级做。

验收标准（原理篇 §7.1）：

- 固定文本 perplexity 基本不变（本篇实测 0.995x）；
- 模型常驻显存接近减半（本篇实测 0.51x）；
- 能正常生成，且贪心 token 与 BF16 一致；
- 现有测试不回归。

---

## 2. 一次前向里，量化发生在哪里

```
加载阶段（只做一次）                         推理阶段（每个 token / 每层）
─────────────────────────                   ─────────────────────────────
BF16 weight [out, in]                       hidden_states (BF16)
        │                                            │
        ├─ amax(dim=1) → scale [out,1]               │
        ├─ round(w/scale) → int8 [out,in]            │
        └─ 释放 BF16 权重                            │
                                                     ▼
模型里常驻：int8 + fp16 scale          ┌──────────────────────────────┐
（约 1.06 字节/参数）                  │ QuantLinear.forward          │
                                       │   w_bf16 = int8 * scale      │  ← 临时权重
                                       │   y = F.linear(x, w_bf16)    │
                                       └──────────────────────────────┘
                                                     │
                                                     ▼
                                            logits / 下一层
```

关键点：**常驻显存**是 INT8；**计算精度**还是 BF16。
每层 forward 会临时生成一份 BF16 权重，所以阶段 1 的速度不会变快，
甚至 prefill 会略慢（多了一次反量化读写）。这是用“正确性优先”换来的
可回退基线，阶段 2 再把反量化融进 GEMM。

---

## 3. 数学：对称 per-channel INT8

### 3.1 公式

对权重矩阵 `W` 的每一行（一个输出通道）：

```text
amax_i  = max_j |W[i, j]|
scale_i = max(amax_i / 127, eps)        # 存成 FP16
q[i, j] = clamp(round(W[i, j] / scale_i), -127, 127)   # INT8
```

反量化：

```text
W_hat[i, j] = q[i, j] * scale_i
```

### 3.2 误差上界

舍入误差满足 `|round(x) - x| <= 0.5`，因此

```text
|W_hat - W| = |q - W/scale| * scale <= 0.5 * scale_i
```

即每一行的最大绝对误差不超过该行 `scale/2`。行内动态范围越大，
`scale` 越大，误差也越大；这正是 per-channel 比 per-tensor 好的原因：
不同输出通道的权重量级差异被各自吸收。

> 实测里还要加上 **FP16 存 scale** 的一次舍入。单元测试
> `test_quantize_int8_per_channel_roundtrip_error` 用的上界是
> `scale/2 + 127*|scale_fp32 - scale_fp16| + eps`。

### 3.3 为什么用 `[-127, 127]` 而不是 `[-128, 127]`

- 对称量化不需要 zero-point，反量化只有一次乘法；
- 少用一个码点对 W8A16 的精度影响可以忽略；
- 避免 `-128` 在取绝对值/取负时的边界特例（`abs(-128)` 在 int8 上溢出）。

### 3.4 为什么 scale 存 FP16

- scale 的量级约 `4e-4`（0.6B 实测），FP16 的有效位数足够；
- 每个输出通道只多 2 字节，相对 INT8 权重的开销可忽略；
- 反量化时先转 FP32/BF16 再乘，避免二次舍入。

---

## 4. 代码结构：`qwen3/quant.py`

```
qwen3/quant.py
├── quantize_int8_per_channel(weight) -> (int8, fp16 scale)
├── QuantWeight            # 一份可共享的 int8 + scale
├── QuantLinear            # 替代 nn.Linear
├── QuantEmbedding         # 替代 nn.Embedding（gather int8 行再乘 scale）
├── quantize_model(model)  # 原地替换 + tied 处理 + 统计
├── is_quantized(model)
└── quantized_weight_bytes(model)
```

### 4.1 `QuantWeight`：把“权重”和“使用它的模块”解耦

```python
class QuantWeight(nn.Module):
    def __init__(self, weight_int8, weight_scale):
        self.register_buffer("weight_int8", weight_int8)    # int8
        self.register_buffer("weight_scale", weight_scale)  # fp16, [out, 1]

    def dequantize(self, dtype=None):
        dtype = dtype or self.weight_scale.dtype
        return self.weight_int8.to(dtype) * self.weight_scale.to(dtype)
```

为什么单独抽一层？因为 tied embedding 需要**两个模块共享同一份权重**：

```text
embed_tokens (QuantEmbedding) ─┐
                               ├── 同一个 QuantWeight（一份 int8 + 一份 scale）
lm_head      (QuantLinear)   ──┘
```

如果各自量化一份，0.6B 会多存 `151936 × 1024` 字节（约 148 MiB）的 INT8，
更危险的是两份 scale 可能因为舍入不同而不一致，产生“看起来能跑、数值很怪”的 bug。

> `register_buffer` 的两个细节：
> 1. `model.to(device)` 会把 int8 和 scale 一起搬到 GPU；
> 2. `model.to(dtype=bf16)` 只转换浮点 buffer，**不会**把 int8 权重转成浮点
>    （PyTorch 的 `_apply` 对非浮点张量跳过 dtype 转换）。

### 4.2 `QuantLinear`

```python
class QuantLinear(nn.Module):
    def forward(self, x):
        weight = self.quant_weight.dequantize(x.dtype)
        return F.linear(x, weight, self.bias)
```

- `x.dtype` 在 BF16 模型里就是 BF16，所以反量化结果也是 BF16，GEMM 不变；
- `bias` 仍然保留 FP32/BF16（本项目 Qwen3 的 Linear 都无 bias）；
- `from_linear()` 负责把已加载的 `nn.Linear` 原地转换，测试里可以直接对照。

### 4.3 `QuantEmbedding`

Embedding 只取词表里的少数几行，**不应该**把整个词表反量化：

```python
def forward(self, input_ids):
    q = F.embedding(input_ids, self.quant_weight.weight_int8, self.padding_idx)
    scale = F.embedding(input_ids, self.quant_weight.weight_scale)
    return q.to(self.out_dtype) * scale.to(self.out_dtype)
```

- gather 只读被选中的 INT8 行，带宽是 `num_tokens × hidden`；
- `out_dtype` 在量化时记录（通常是 BF16），避免 `model.to(dtype)` 改掉 scale dtype
  后输出类型不一致；
- `padding_idx` 行在 `nn.Embedding` 初始化时就是全零，量化为全零行，
  反量化仍是 0，语义不变。

### 4.4 `quantize_model`：替换顺序与 tied 分支

```python
def quantize_model(model, mode="int8", *, quantize_embedding=True, quantize_lm_head=True):
    config = getattr(model, "config", None)
    embed = model.model.embed_tokens
    lm_head = model.lm_head
    tied = config.tie_word_embeddings and lm_head.weight is embed.weight

    if tied and (quantize_embedding or quantize_lm_head):
        shared = QuantWeight.from_weight(embed.weight.data)
        model.model.embed_tokens = QuantEmbedding(..., shared, ...)
        model.lm_head = QuantLinear(..., quant_weight=shared)
    else:
        if quantize_embedding:
            model.model.embed_tokens = QuantEmbedding.from_embedding(embed)
        if quantize_lm_head:
            model.lm_head = QuantLinear.from_linear(lm_head)

    info["linears"] = _replace_linears(model.model.layers)   # 只遍历 decoder
```

两个容易写错的点：

1. **判断 tied 不能只看 config**，还要看 `lm_head.weight is embed.weight`。
   如果加载时共享关系已经断了（比如中途换过模块），只看 config 会把两份权重
   错当一份。
2. **只递归 `model.model.layers`**：`embed_tokens` 和 `lm_head` 已经单独处理，
   再从根节点递归会把它们二次替换。

decoder 里被替换的 4 个 Linear：

| 模块 | 形状（0.6B） | per-channel 维度 |
|---|---|---|
| `qkv_proj` | `[4096, 1024]` | 4096 个输出通道（Q+K+V 拼接后的总输出） |
| `o_proj` | `[1024, 2048]` | 1024 |
| `gate_up_proj` | `[6144, 1024]` | 6144（gate+up 拼接） |
| `down_proj` | `[1024, 3072]` | 1024 |

> `qkv_proj` / `gate_up_proj` 是融合后的 GEMM。scale 必须按**融合后的输出维**
> 计算，不能按 head 数或 `intermediate_size` 切一半——这是原理篇 §8 列出的坑之一。

---

## 5. 加载链路：为什么在 CPU 上量化

### 5.1 调用顺序

```text
load_weights_from_safetensors(model, path, device, dtype, quant="int8")
  │
  ├─ 读 safetensors → CPU state_dict（BF16）
  ├─ _fuse_projection_state_dict()         # q/k/v、gate/up 融合
  ├─ model.to(device="cpu", dtype=bf16)    # 模型也留在 CPU
  ├─ model.load_state_dict(...)
  ├─ quantize_model(model)                 # 逐 tensor 量化，BF16 被替换
  └─ model.to(device=device)               # 只把 INT8 + scale 搬上 GPU
```

非量化路径也统一走“CPU 组装 → 一次性搬上 GPU”：原来的实现先把
`state_dict` 搬到 GPU、再 `load_state_dict` 复制进模型，8B 的 GPU 峰值会
出现 `state_dict 16.4GB + 模型 16.4GB`；共享卡上很容易 OOM（本次跑 8B
时就踩到了）。现在两条路径的 GPU 峰值都只有一份模型。

### 5.2 峰值显存账（8B，40GB A100）

如果先上 GPU 再量化：

```text
BF16 权重           16.4 GB
INT8 权重            8.2 GB   ← 量化过程中两份同时存在
临时反量化/激活      若干
────────────────────────────
峰值 > 24.6 GB，再叠加 KV 池，容易 OOM
```

在 CPU 上量化：

```text
GPU 常驻 = INT8 8.2 GB + scale ≈ 8.3 GB
CPU 峰值 = state_dict 16.4 GB + 模型 16.4 GB ≈ 33 GB（本机 251 GB，足够）
```

代价是加载时间变长（CPU 上逐 tensor 量化，8B 主要是读 5 个 shard 的磁盘时间），
但换来 GPU 峰值可控。这是“训练/推理同机、显存紧张”场景下更合理的选择。

### 5.3 CLI 入口

```bash
# 交互
python main.py --model /data/hjt1/Qwen3-0.6B --quant int8

# HTTP 服务
python server.py --model /data/hjt1/Qwen3-0.6B --quant int8 --port 8000

# 基准（对比时保持其它参数一致，只切 --quant）
python bench_batched.py --model /data/hjt1/Qwen3-0.6B --batch-size 8 --quant int8 --warmup
python scripts/check_quant_accuracy.py --model /data/hjt1/Qwen3-0.6B --device cuda:1
```

默认 `none`，所以旧命令、旧测试、旧性能数字都不受影响。

---

## 6. 与现有系统的组合

### 6.1 CUDA Graph

`QuantLinear.forward` 里的反量化是固定形状的逐元素乘 + GEMM，可以被捕获。
`GraphRunner` 在 capture 前会 warmup 3 次，正好让反量化的临时内存池稳定。

实测（0.6B，`--quant int8 --warmup --batch-size 2`）：`GraphRunner` 正常捕获
bucket=1/2，吞吐/解码与 eager 路径一致；说明量化层没有引入 capture 禁区
（没有 `.cpu()` / 动态 shape / Python 分支）。

注意：阶段 1 每步仍会分配一份临时 BF16 权重，图捕获后这部分内存在图池里复用；
它不会让 decode 变快，但也不会破坏 capture。阶段 2 的 Triton kernel 会直接读
INT8、在寄存器里反量化，连这份临时权重都省掉。

### 6.2 前缀缓存 / 连续批处理

量化只改**权重**，不碰 KV 池、块表、哈希链。以下不变量完全不变：

- KV 块仍然是 BF16；
- 前缀命中/COW/淘汰逻辑与权重精度无关；
- 批内不同请求共享同一份量化权重，天然只读。

### 6.3 采样与 logits

`lm_head` 量化后仍输出 `(B, S, vocab)` 的浮点 logits，`sampling.py` 无需改动。
tied 模型里 `lm_head` 与 `embed_tokens` 共享 `QuantWeight`，所以
“输入 embedding”和“输出投影”看到的是同一套量化误差，不会出现两套不一致的权重。

### 6.4 精度门禁脚本

`scripts/check_quant_accuracy.py` 做四件事：

1. 同一 checkpoint 分别以 `quant=none` / `quant=int8` 加载；
2. 固定 75-token 文本，比较 next-token NLL / perplexity；
3. 比较最后一个 token 的 logits（max/mean abs、cosine、top-1/top-5、KL）；
4. 贪心生成 16 token，逐 token 对比。

脚本会先 warmup 一次再计时，避免 Triton JIT 编译时间污染 BF16 vs INT8 的耗时。

### 6.5 HTTP 服务

`server.py --quant int8` 与 BF16 路径共用同一套 Engine/Scheduler/SSE 代码。
实测 0.6B：

```bash
python server.py --model /data/hjt1/Qwen3-0.6B --quant int8 --port 8123
curl -s http://127.0.0.1:8123/v1/models
curl -s -X POST http://127.0.0.1:8123/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"用一句话解释什么是 KV cache。"}],"max_tokens":32,"temperature":0}'
```

返回正常的 `chat.completion`，说明 tokenizer / chat template / 采样 /
KV 池都没有被量化影响（量化只发生在权重加载阶段）。

---

## 7. 测试与实测

### 7.1 单元测试（CPU，秒级）

`tests/unit/test_quant.py`：

| 用例 | 验证什么 |
|---|---|
| `test_quantize_int8_per_channel_roundtrip_error` | 每行误差 ≤ scale/2（含 FP16 scale 舍入），全零行安全 |
| `test_quantize_int8_handles_constant_row` | 常量行至少一个码点到 127 |
| `test_quant_linear_matches_manual_dequant` | `QuantLinear` 与手工反量化 + `F.linear` 一致 |
| `test_quantize_model_replaces_decoder_linears` | decoder 的 8 个 Linear 全部替换，前向有限 |
| `test_tied_quantization_shares_one_weight` | embed/lm_head 共享同一个 `QuantWeight` 对象 |
| `test_quant_embedding_gather_matches_dequant` | gather + scale 与整表反量化一致 |
| `test_quantized_weights_are_about_half_size` | 量化权重 < BF16 的 60% |
| `test_double_quantize_is_rejected` | 重复调用 `quantize_model` 直接报错，避免二次替换 |

真实模型门禁在 `tests/model/test_quant_accuracy.py`（`gpu` + `slow`）：

- 常驻显存 < BF16 的 60%；
- PPL 比在 `0.97 ~ 1.03`；
- logits cosine > 0.99，top-5 至少重合一多半。

### 7.2 实测矩阵（A100 40GB，GPU2 空闲，BF16 vs INT8）

命令：

```bash
TRITON_PTXAS_PATH=/data/hjt1/anaconda3/envs/cuda_learn/bin/ptxas \
python scripts/check_quant_accuracy.py --model /data/hjt1/Qwen3-0.6B \
    --device cuda:2 --json-out results/quant_0.6B.json
```

| 模型 | 常驻显存 BF16 → INT8 | 比例 | PPL 比 | logits cosine | top-1 / top-5 | 生成一致 | prefill 耗时比 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.6B | 1156.9 → 589.4 MiB | **0.510** | 0.995 | 0.99915 | 100% / 100% | 16/16 | 1.071 |
| 1.7B | 3301.7 → 1662.4 MiB | **0.503** | 0.994 | 0.99955 | 100% / 100% | 16/16 | 1.664 |
| 4B | 7692.2 → 3858.7 MiB | **0.502** | 1.007 | 0.99939 | 100% / 100% | 15/16 | 1.242 |
| 8B | 15642.6 → 7834.8 MiB | **0.501** | 0.991 | 0.99979 | 100% / 100% | 16/16 | 2.920 |

> 1.7B / 4B / 8B 的数字由同一脚本生成，原始 JSON 在
> `results/quant_*.json`。GPU1 是共享卡（另一个训练任务占 100% 利用率），
> prefill 耗时比受争用影响，只作量级参考；显存与精度指标不受影响。

0.6B 的结论：

- **显存**：1156.9 → 589.4 MiB，几乎精确减半（INT8 1 字节 + FP16 scale 0.03 字节/参数）；
- **精度**：PPL 从 98.73 降到 98.23（量化误差甚至让固定文本的 NLL 略降，
  属于正常波动），cosine 0.99915，top-1/top-5 全中；
- **生成**：贪心 16 个 token 与 BF16 完全一致；
- **速度**：prefill 慢 7.1%，因为每层多了一次“INT8 → BF16”的读写。
  阶段 1 本来就不追求速度；阶段 2 的 Triton kernel 目标是把这个开销变成收益。

1.7B / 4B / 8B 的规律一致：显存都是 **0.50x**，PPL 变化 <0.9%，cosine >0.999，
top-1/top-5 100%。8B 的贪心 16 个 token 也完全一致；4B 在 16 步里差了 1 步
（15/16），属于“最后一个 token 的 argmax 翻转”，不是整段乱码；这类边界差异在
W8A16 里可接受，阶段 2 会用同一脚本继续盯住。

> 8B 的 prefill 耗时比 2.92x 明显高于 0.6B 的 1.07x，主要因为
> ① 层数/权重更多，每层反量化的临时 BF16 权重更大；
> ② 8B 的 lm_head 不再 tied，需要单独反量化。
> 阶段 1 的速度数字只用于判断“有没有数量级退化”，不作为收益。

### 7.3 怎么读这些指标

- **PPL 比**：最接近“模型变没变笨”的单一指标；权重 only INT8 通常 <1% 变化。
- **logits cosine**：看整个分布的形状，不受 top-1 恰好相同的偶然性影响。
- **top-1 / top-5**：生成任务最关心的排序是否稳定。
- **KL(base‖quant)**：量化后分布与基线的差距；0.005 量级说明几乎重合。
- **生成一致率**：端到端门禁，任何一层实现错了都会在这里暴露。

---

## 8. 踩坑记录

1. **tied embedding 量化两份**
   - 现象：4B 量化后显存没降多少，`lm_head` 与 `embed` 的 scale 不一致。
   - 原因：先替换 `lm_head` 再替换 `embed_tokens`，两者各自 `from_weight`。
   - 解法：先判断 `lm_head.weight is embed.weight`，共享一个 `QuantWeight`；
     单元测试直接断言 `embed.quant_weight is head.quant_weight`。

2. **融合投影的 scale 维度切错**
   - `qkv_proj` 输出是 `[Q; K; V]` 拼接（0.6B 为 4096），
     scale 必须是 4096 行；按 head 数或 hidden 切都会错位。
   - `gate_up_proj` 同理，per-channel 维度是 `2 × intermediate_size`。

3. **FP16 scale 的额外舍入**
   - 只按 `scale/2` 做单元测试会偶发失败；上界要把
     `127 × |scale_fp32 - scale_fp16|` 算进去。

4. **全零行 / 极小行**
   - `amax=0` 时直接除会得到 NaN；用 `clamp_min(1e-8)`，全零行量化后仍是 0。

5. **`model.to(dtype)` 与 INT8 buffer**
   - PyTorch 的 `Module.to(dtype)` 只转换浮点张量，INT8 buffer 不会被转成 BF16；
     但 FP16 scale 会被转。`QuantEmbedding` 因此单独记录 `out_dtype`，
     而不是依赖 `scale.dtype`。

6. **加载峰值**
   - 先上 GPU 再量化会让 BF16 与 INT8 同时存在；8B 峰值 >24GB。
   - 量化路径改为 CPU 加载 + CPU 量化 + 只把 INT8 搬上 GPU。

7. **先 warmup 再计时**
   - 第一次 prefill 包含 Triton JIT 编译；不 warmup 会得到
     “INT8 比 BF16 快 20 倍”的假数据（实测踩过，BF16 首次 1649ms）。

8. **无 KV cache 的 GPU prefill**
   - `model(ids, mode="prefill")` 不传 cache 时，模型会走 standard attention
     并传 `mask=None`，在 GPU 上会报 `Tensor + None`。
   - 生产路径都带 `PagedKVCache`；精度脚本也显式建一个小池，保证走 paged/flash 分支。

---

## 9. 阶段 2：Triton dequant-GEMM（已实现）

阶段 1 的 `QuantLinear.forward` 等价于：

```text
读 INT8 权重 (1 B/param) → 写 BF16 临时权重 (2 B/param) → GEMM 读 BF16 (2 B/param)
```

权重带宽反而变成 `1 + 2 + 2 = 5 B/param` 的读写，所以不会快。
阶段 2（`qwen3/kernels/dequant_gemm.py`）在 kernel 里读 INT8、乘 scale、
直接做 BF16 `tl.dot`，不再生成临时权重。

实测（decode ms/tok）：

| 模型 | batch | 阶段 1 | 阶段 2 | 阶段 2 vs 阶段 1 | 阶段 2 vs BF16 |
|---|---:|---:|---:|---:|---:|
| 0.6B | 1 | 10.80 | 9.39 | 1.15x | 0.57x |
| 8B | 1 | 87.51 | 18.29 | **4.78x** | 0.92x |

结论：阶段 2 消除了阶段 1 的反量化灾难（8B 接近 BF16），但 W8A16 的
净收益仍是显存；只有 lm_head 融合后 8B 比 BF16 快 1.43x。完整设计、微基准、
调度策略与“为什么 0.6B 仍慢”见 [LEARN_10](LEARN_10_QUANTIZED_GEMM.md)。

---

## 10. 动手实验

1. **观察误差上界**：改 `test_quantize_int8_per_channel_roundtrip_error`，
   把某一行的数值放大 100 倍，看 `scale` 和误差怎么变。
2. **关掉 lm_head 量化**：`quantize_model(model, quantize_lm_head=False)`，
   比较 PPL 与显存，理解 0.6B 里 lm_head 占多大比重。
3. **换成 per-tensor**：把 `amax(dim=1)` 改成 `amax()`，观察 PPL 与
   logits cosine 的变化（预期变差，尤其是通道量级差异大的层）。
4. **测加载峰值**：用 `torch.cuda.max_memory_allocated()` 对比
   “GPU 上量化”和“CPU 上量化”两条路径（后者是本篇实现）。
5. **开图跑生成**：`main.py --quant int8` 默认开 CUDA Graph，
   确认量化层能被 capture/replay，输出与 `--no-graph` 一致。

---

## 11. 自测题

1. 为什么对称量化用 `[-127, 127]`，不用 `[-128, 127]`？
2. per-channel 的 `channel` 在这里指输入维还是输出维？为什么？
3. `qkv_proj` 的 scale 为什么是 4096 行，而不是 `num_heads` 行？
4. tied embedding 如果量化两份，除了显存还在哪里埋雷？
5. 阶段 1 为什么 prefill 会变慢？阶段 2 从哪里把这部分拿回来？
6. 为什么 `QuantEmbedding` 不把整个词表反量化再 gather？
7. `model.to(dtype=bf16)` 会不会把 INT8 权重变成 BF16？为什么？
8. 8B 模型“先上 GPU 再量化”的峰值大概是多少？为什么要改到 CPU？
9. 精度门禁里，PPL、cosine、top-5、生成一致率各自能发现什么类型的问题？
10. 如果 `--quant int8` 后生成结果全是乱码，你会先查哪三个地方？

---

## 12. 文件索引

| 文件 | 作用 |
|---|---|
| `qwen3/quant.py` | 量化核心：`QuantWeight` / `QuantLinear` / `QuantEmbedding` / `quantize_model` |
| `qwen3/kernels/dequant_gemm.py` | 阶段 2 融合 dequant-GEMM（decode） |
| `qwen3/weights.py` | 加载链路：`quant="int8"` 时 CPU 量化后再上 GPU |
| `qwen3/__init__.py` | 导出量化 API |
| `main.py` / `server.py` / `bench.py` / `bench_batched.py` | `--quant {none,int8}` 入口 |
| `tests/unit/test_quant.py` | CPU 单元测试（8 个） |
| `tests/model/test_quant_accuracy.py` | 真实模型精度门禁（GPU + slow） |
| `scripts/check_quant_accuracy.py` | BF16 vs INT8 对比脚本 / 报告数据 |
| `results/quant_*.json` | 实测原始数据 |
| `docs/LEARN_08_QUANTIZATION.md` | 原理篇（格式、路线、kernel 设计） |
| `docs/LEARN_10_QUANTIZED_GEMM.md` | 阶段 2 融合 kernel / 调度 / 加速实测 |
