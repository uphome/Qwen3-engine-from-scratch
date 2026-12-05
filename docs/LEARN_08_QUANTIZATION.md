# 学习篇 08：量化原理 —— 从数值格式到 LLM 推理落地

> 本篇是**原理与设计篇**：讲清楚"为什么量化、量化是什么、怎么在自研引擎里落地"。
> 阶段 1（INT8 per-channel 权重）已按本文落地，代码与实测见
> **[LEARN_09_QUANTIZATION_IMPLEMENTATION.md](LEARN_09_QUANTIZATION_IMPLEMENTATION.md)**；
> §7 的后续阶段与 §4.3 的 Triton kernel 仍是计划。
>
> 对应代码：`qwen3/quant.py`、`qwen3/weights.py`、`qwen3/attention.py`、
> `qwen3/mlp.py`、`qwen3/kernels/`（阶段 2 计划）
>
> 关联：[LEARN_07 压测指标](LEARN_07_BENCHMARK_METRICS.md)（怎么衡量收益）、
> [ENGINE_COMPARISON](../ENGINE_COMPARISON.md)（路线图 P1）、
> [PERFORMANCE](../BENCHMARK_STANDARD.md)（当前 bf16 性能基线）。

---

## 0. 先算一笔账：量化到底省什么

### 0.1 推理的两个阶段，瓶颈完全不同

```
prefill：一次处理整段 prompt，矩阵乘的 M 很大（几百~几千）→ compute-bound
decode ：每步只处理 1 个 token/请求，M = batch（1~32）→ memory-bound
```

用 Roofline 近似看一个线性层 `y = xWᵀ`（权重 `W` 有 K×N 个元素）：

```
每个 token 的计算量      ≈ 2KN FLOPs
每个 step 读一次权重     ≈ K·N·w_bytes 字节（batch 内复用）
算术强度 AI ≈ 2B / w_bytes   （B = batch，w_bytes = 每参数字节数）
```

| 精度 | 每参数字节 | decode（B=32）AI | prefill（M=2048）AI |
|---|---:|---:|---:|
| BF16 | 2 | 32 FLOP/B | 2048 FLOP/B |
| INT8 | 1 | 64 FLOP/B | 4096 FLOP/B |
| INT4 | 0.5 | 128 FLOP/B | 8192 FLOP/B |

A100 的 BF16/INT8 Tensor Core 峰值约 312 TFLOPS / 624 TOPS（密集），HBM 带宽 1555 GB/s，
**ridge point ≈ 200（BF16）/ 400（INT8）FLOP/byte**：

- decode（B=32）AI 只有 32~128，**远低于 ridge → 纯带宽瓶颈**；
- prefill（M=2048）AI 上千，**远高于 ridge → 纯算力瓶颈**。

结论：

1. **权重量化（W8A16/W4A16）主要加速 decode**：权重读得少，带宽省一半/4 倍；
2. **prefill 想加速必须用 INT8 Tensor Core（W8A8）**，只压权重存储没用；
3. **KV cache 量化**解决的是另一个瓶颈：长上下文/大 batch 时 KV 读写可能超过权重。

### 0.2 本项目实测：decode 离带宽下限有多远

权重带宽下限 = 权重字节 / 1555 GB/s（忽略 KV、激活、kernel 开销）：

| 模型 | 权重 (BF16) | 读权重下限 | 实测 decode（图，B=1） | 带宽利用率 |
|---|---:|---:|---:|---:|
| 0.6B | 1.19 GB | 0.77 ms/tok | 5.86 ms/tok | 13% |
| 1.7B | 3.44 GB | 2.21 ms/tok | 7.8 ms/tok | 28% |
| 4B | 8.04 GB | 5.17 ms/tok | 12.8 ms/tok | 40% |
| 8B | 16.38 GB | 10.53 ms/tok | 16.8 ms/tok | 63% |

> 实测口径：`BENCHMARK.md`（0.6B）与多模型验证（1.7B/4B/8B）的图 decode，
> 输入/输出长度不完全一致，只用于量级判断。利用率低的原因是权重之外还有
> KV 读写、attention/norm/sampling kernel、启动开销；模型越大，权重占比越高、
> 利用率越高。

这张表说明两件事：

- **小模型 decode 的优化空间很大**（0.6B 只用到 13% 带宽），但瓶颈不全是权重，
  量化收益会被其他 kernel 摊薄；
- **大模型 decode 已经接近带宽墙**，权重量化的收益最确定（8B 权重减半 →
  理论下限 10.5 → 5.3 ms）。

### 0.3 显存账：40GB 卡能跑多大的模型

| 模型 | 参数量 | BF16 | INT8 | INT4 |
|---|---:|---:|---:|---:|
| 0.6B | 0.60B | 1.19 GB | 0.60 GB | 0.30 GB |
| 1.7B | 1.72B | 3.44 GB | 1.72 GB | 0.86 GB |
| 4B | 4.02B | 8.04 GB | 4.02 GB | 2.01 GB |
| 8B | 8.19B | 16.38 GB | 8.19 GB | 4.10 GB |
| 32B（参考） | ~32B | ~64 GB ❌ | ~32 GB（紧张） | ~16 GB ✅ |

40GB 单卡上：

- BF16 8B 是舒适上限（16.4GB 权重 + KV + 激活）；
- INT8 让 14B 级别变得从容；
- **INT4 让 32B 级别"能装进 40GB"**（权重 ~16GB，剩余给 KV/激活）——
  这是量化最直接的价值，也是本项目的远景目标（需先验证精度与下载成本）。

### 0.4 KV 账：长上下文时它可能比权重还大

本项目 KV 布局：`[block, layer, kv_head, block_size, head_dim]`，BF16：

```
每 token 每层字节 = 2(K,V) × kv_heads × head_dim × 2
                 = 2 × 8 × 128 × 2 = 4 KB
每 token 总字节   = 4KB × 层数 = 112KB（28 层）/ 144KB（36 层）
```

| 场景 | 0.6B/1.7B（28 层） | 4B/8B（36 层） |
|---|---:|---:|
| 1 token | 112 KB | 144 KB |
| 8k 上下文，单序列 | 0.88 GiB | 1.13 GiB |
| 32k 上下文，单序列 | 3.50 GiB | 4.50 GiB |
| 32k 上下文，batch=8 | 28 GiB | 36 GiB |
| 一个 16-token 块 | 1.75 MiB | 2.25 MiB |

> 计算：112KB × 32768 = 3.5GiB；×8 = 28GiB。40GB 卡在 32k×8 时 KV 已经放不下
> （还要扣权重和激活）。**KV INT8 直接把这张表减半**，是长上下文场景的关键优化。

所以完整的量化拼图是：

```
权重量化  → 省显存 + 加速 decode（带宽）
KV 量化   → 省显存 + 支撑长上下文/大 batch
激活量化  → 用 INT8 Tensor Core 加速 prefill（W8A8，最难）
```

---

## 1. 数值格式：先搞清楚"存什么、算什么"

### 1.1 浮点格式的分工

浮点数 = 符号位 + 指数位（决定动态范围）+ 尾数位（决定相对精度）。

| 格式 | 位宽 | 指数 | 尾数 | 动态范围 | 相对精度（约） | 典型用途 |
|---|---:|---:|---:|---|---:|---|
| FP32 | 32 | 8 | 23 | ±3.4e38 | 2⁻²⁴ ≈ 6e-8 | 参考/累加 |
| TF32 | 19 | 8 | 10 | 同 FP32 | 2⁻¹¹ ≈ 5e-4 | Tensor Core 输入 |
| BF16 | 16 | 8 | 7 | ±3.4e38 | 2⁻⁸ ≈ 0.4% | 训练/推理主力 |
| FP16 | 16 | 5 | 10 | ±65504 | 2⁻¹¹ ≈ 0.05% | 推理（注意溢出） |
| FP8 E4M3 | 8 | 4 | 3 | ±448 | 2⁻⁴ ≈ 6% | Hopper+ 权重/激活 |
| FP8 E5M2 | 8 | 5 | 2 | ±57344 | 2⁻³ ≈ 12% | 梯度（范围优先） |
| INT8 | 8 | — | — | 256 个均匀格点 | 取决于 scale | 权重/激活/KV |
| INT4 | 4 | — | — | 16 个均匀格点 | 取决于 scale/group | 权重（GPTQ/AWQ） |

三个容易混淆的点：

1. **BF16 精度比 FP16 低，但范围大**：LLM 权重/激活的动态范围大，BF16 不易溢出，
   所以是训练和推理的默认格式；FP16 精度高但 max 只有 65504，需要 loss scaling。
2. **FP8 的两种格式分工不同**：E4M3 精度高、范围小，适合权重/激活（配合 per-tensor
   scaling）；E5M2 范围大、精度低，适合梯度。A100 **没有** FP8 Tensor Core，
   FP8 在 A100 上只能"存 FP8、算 BF16"——省带宽，不省算力。
3. **INT8/INT4 是均匀量化**：格点等距，必须配 scale（和可选的 zero-point）才能
   映射回真实数值；离开 scale 谈 INT8 没有意义。

### 1.2 存储格式 ≠ 计算格式

这是理解量化的关键：

```
W8A16：权重存 INT8（1 字节），反量化成 BF16 后做 BF16 GEMM
       → 省显存/带宽；计算仍走 BF16 Tensor Core，用不上 INT8 TC
W8A8 ：权重 INT8 + 激活 INT8，直接做 INT8 GEMM（IMMA）
       → 省显存/带宽，还能用 INT8 TC（A100 上约 2× BF16）
```

所以"量化了几位"只说明**存储**；能加速多少，取决于**计算路径**和**瓶颈类型**。

---

## 2. 量化的数学：scale、zero-point、粒度

### 2.1 仿射量化（最通用的形式）

把浮点区间 `[min, max]` 映射到整数格点 `[qmin, qmax]`：

```
scale s = (max - min) / (qmax - qmin)
zero  z = round(qmin - min / s)

量化：  q = clamp(round(x / s) + z, qmin, qmax)
反量化：x̂ = s × (q - z)
```

**对称量化**是 `z = 0` 的特例（权重常用）：

```
s = max(|x|) / qmax
q = clamp(round(x / s), -qmax, qmax)
x̂ = s × q
```

- INT8 对称：`qmax = 127`，范围 `[-127, 127]`（-128 通常不用，保持对称）
- INT4 对称：`qmax = 7`，范围 `[-7, 7]`
- 舍入误差上界：`|x - x̂| ≤ s/2`（round-to-nearest）

**一个具体例子**（一行权重 `[-0.012, 0.030, -0.008, 0.050]`）：

```
s = 0.050 / 127 = 3.937e-4
q = [-30, 76, -20, 127]
x̂ = [-0.01181, 0.02992, -0.00787, 0.05000]
误差 ≤ 1.97e-4（= s/2）
```

注意：误差上界是**绝对**的；对接近 0 的权重，相对误差可能很大。这就是
"per-channel / per-group 有用"的根本原因——把大权重和小权重分开定 scale。

### 2.2 粒度：per-tensor → per-channel → per-group

| 粒度 | scale 数量（权重 N×K） | 优点 | 缺点 | 典型场景 |
|---|---|---|---|---|
| per-tensor | 1 | 开销最小 | 一个 outlier 毁掉全体 | 激活（动态 per-tensor） |
| per-channel | N（输出通道） | 吸收通道间差异 | 通道内 outlier 仍敏感 | INT8 权重（底线） |
| per-group | N × K/G | 吸收局部 outlier | scale 开销随 G 减小 | INT4 权重（必须） |
| per-token | M（batch） | 适应每个 token 的激活幅度 | 需动态计算 | W8A8 激活 |

**scale 的显存开销**（假设 scale 用 FP16 存，2 字节）：

```
每参数字节开销 = 2 / G   （G = 每组元素数；per-channel 时 G = K）
```

| 方案 | 有效位宽 | 说明 |
|---|---:|---|
| INT8 per-tensor | ~8.00 | scale 可忽略 |
| INT8 per-channel（N=4096） | 8.004 | 几乎无开销 |
| INT4 per-channel | 4.004 | 精度通常不够（通道内 outlier） |
| INT4 group=128（对称） | 4.125 | 常用起点 |
| INT4 group=128（非对称） | 4.25 | scale + zero-point |
| INT4 group=64（非对称） | 4.5 | 精度更好、更贵 |
| INT4 group=32（非对称） | 5.0 | 接近 INT8 开销，收益变小 |

> 真实实现还有 pack 对齐、FP16 scale 的 subnormal 等问题；上表是量级估算。

**为什么 INT4 必须 group**：4 bit 只有 16 个格点，若 4096 个权重共用一个 scale，
一个 5σ outlier 会让其余权重量化步长过大，误差爆炸。group=128 相当于"局部自适应
量程"，是精度与开销的折中（GPTQ/AWQ 的默认配置通常是 128）。

### 2.3 怎么定 min/max：clipping 是门手艺

`min/max` 直接取极值时，**一个 outlier 会拉大量程**，让正常值挤在少数格点上。
常见做法：

| 方法 | 做法 | 特点 |
|---|---|---|
| min-max | 取真实极值 | 简单；对 outlier 敏感 |
| percentile | 取 99.9% 分位裁剪 | 更稳；分位数是超参 |
| MSE 搜索 | 枚举裁剪阈值，最小化重建 MSE | GPTQ 的 clip search；更慢 |
| 学习/搜索 | AWQ 搜索 per-channel scale | 需要校准集 |

LLM 权重近似正态、outlier 相对少，**per-channel INT8 用 min-max 就够**；
INT4 用 group + MSE/percentile 裁剪更稳。激活则完全不同（见 §3）。

### 2.4 舍入：RTN 与误差补偿

- **RTN（round-to-nearest）**：逐元素独立舍入，实现最简单；
- **随机舍入**：按小数部分概率上/下取整，无偏，但增加噪声，推理少用；
- **误差补偿（GPTQ）**：量化一列后，把误差按 Hessian 逆传播给后续列，
  让"整层输出误差"最小，而不是"单个权重误差"最小。

INT8 下 RTN + per-channel 通常已经接近无损；INT4 下 RTN 与 GPTQ 的差距明显，
这是后面要不要引入 GPTQ/AWQ 的核心判断点。

---

## 3. 权重量化 vs 激活量化：难点不在权重

### 3.1 四条技术路线

| 路线 | 权重 | 激活 | 计算 | 难度 | 收益 |
|---|---|---|---|---|---|
| W8A16 | INT8 | BF16 | BF16 GEMM | 低 | 显存 2×、decode 带宽 2× |
| W4A16 | INT4 | BF16 | BF16 GEMM（kernel 内反量化） | 中 | 显存 4×、decode 带宽 4× |
| W8A8 | INT8 | INT8 | INT8 GEMM（IMMA） | 高 | 显存/带宽 2× + prefill 算力 2× |
| KV INT8 | — | — | attention 内反量化 | 高 | KV 显存/带宽 2×（长上下文） |

### 3.2 为什么激活量化难：outlier

LLM 激活里存在**通道级、持续存在的巨大 outlier**（LLM.int8() 的经典观察：
少数特征维度的幅度是其余维度的几十倍）。这带来两个问题：

1. per-tensor 激活 scale 被 outlier 撑大 → 正常值只剩几个格点；
2. per-token 动态 scale 能缓解，但 outlier 通道本身仍会溢出/失真。

主流解法：

**LLM.int8()（混合精度分解）**

```
检测幅度 > 阈值（如 6.0）的特征维度
  → 这些维度用 FP16 算
  → 其余维度用 INT8 算
  → 结果相加
```

不需要校准，但实现复杂、混合 kernel 有开销；它证明了"outlier 是激活量化的核心矛盾"。

**SmoothQuant（把难度从激活迁移到权重）**

```
Y = X·Wᵀ = (X / s) · (s·W)ᵀ
s_j = max|X_j|^α / max|W_j|^(1-α)     （α≈0.5，逐通道）
```

激活除以 `s` 压平 outlier，权重乘以 `s` 保持数学等价；需要校准集估计
`max|X_j|`。这是 W8A8 最常用的前置技巧。

**AWQ（激活感知的权重量化）**

观察到"激活大的通道对应的权重列更重要"，于是对显著权重列做 per-channel 缩放
保护（`W·s`、`X/s`），再量化；不需要反向传播，校准成本低，4bit 效果通常优于
朴素 RTN/GPTQ。

**GPTQ（逐层误差补偿）**

对每层最小化 `||WX - ŴX||²`：逐列量化，用 Hessian 逆 `H⁻¹`（`H = 2XXᵀ`）
把当前列的量化误差补偿到尚未量化的列上。需要校准集（128~1024 条），
4bit 精度好，是 W4A16 的主流离线方案。

| 方法 | 类型 | 需要校准 | 解决什么 | 本项目取舍 |
|---|---|---|---|---|
| RTN + per-channel | PTQ | 否 | INT8 权重 | ✅ 阶段 1 |
| GPTQ | PTQ | 是 | INT4 权重精度 | 阶段 5 可选 |
| AWQ | PTQ | 是（轻量） | INT4 显著通道保护 | 阶段 5 可选 |
| SmoothQuant | PTQ | 是 | W8A8 激活 outlier | 阶段 5 可选 |
| LLM.int8() | 混合 | 否 | 激活 outlier | 概念参考 |
| QAT | 训练 | 是 | 极低比特（2-4bit） | 不做（无训练资源） |

### 3.3 本项目的选择逻辑

- **先 W8A16**：不需要校准、精度风险最低、直接省显存和 decode 带宽，
  是"性价比最高的一步"；
- **再 W4A16**：显存收益从 2× 到 4×，但 0.6B 小模型对 4bit 更敏感，
  需要 group=128 + 精度门禁，必要时混合精度（部分层保留 BF16）；
- **KV INT8**：与权重量化正交，长上下文收益最大；
- **W8A8 最后**：只有 prefill 成为主要矛盾时才值得做（需要激活校准 +
  outlier 处理 + INT8 kernel），否则复杂度/收益比不划算。

---

## 4. 硬件与 kernel：量化怎么真正变快

### 4.1 A100 的能力边界

| 能力 | A100 | 说明 |
|---|---|---|
| BF16 Tensor Core | ✅ ~312 TFLOPS | 当前引擎的计算路径 |
| INT8 Tensor Core（IMMA） | ✅ ~624 TOPS | `torch._int_mm` 可用（本项目已验证） |
| FP8 Tensor Core | ❌ | Hopper（H100）起才有 |
| INT4 Tensor Core（IMMA s4/u4） | ✅（A100 支持） | 但 W4A16 是混合精度，用不上；W4A4 精度风险大 |

因此：

- **W8A16 用不上 INT8 TC**：`tl.dot(int8, bf16)` 没有对应指令，必须先把权重
  转成 BF16 再乘；省的是带宽，不是算力。
- **W8A8 才能吃到 2× INT8 算力**：两个操作数都是 INT8，累加 INT32。
- **W4A16 同样用不上 INT4 TC**：激活还是 BF16，4bit 权重在 kernel 内反量化后
  走 BF16 Tensor Core；只有 W4A4（激活也 4bit）才能用 INT4 IMMA，
  但精度通常不可接受，工程上很少这么做。
- **FP8 在 A100 上只是存储格式**：省一半带宽，计算仍转 BF16。

### 4.2 反量化放在哪里：两种实现路径

| 方案 | 做法 | 显存 | 带宽 | 适用 |
|---|---|---|---|---|
| 预反量化 | 先 `W_bf16 = q * s`，再 cuBLAS | 临时多一份 BF16（一层） | 读 INT8 + 写/读 BF16，净收益打折 | 正确性验证、prefill 回退 |
| kernel 内反量化 | GEMM 的 K-loop 里 load INT8 → 转 BF16 → dot | 只存 INT8 | 只读 INT8，收益完整 | decode 主路径 |

预反量化的临时峰值可控（逐层反量化、用完即弃），适合**阶段 1 验证正确性**；
但要拿到真实带宽收益，必须做 **kernel 内反量化**（阶段 2）。

### 4.3 Triton dequant-GEMM 的设计要点

目标：`y = x · dequant(W)ᵀ`，其中 `W` 以 INT8/INT4 存储，`x` 是 BF16。

```python
# 伪代码：每个 program 负责输出的一块 (BLOCK_M, BLOCK_N)
acc = zeros((BLOCK_M, BLOCK_N), fp32)
for k in range(0, K, BLOCK_K):
    x = load(x_ptr, BLOCK_M, BLOCK_K)            # BF16
    q = load(w_ptr, BLOCK_N, BLOCK_K)            # INT8，按行连续
    s = load(scale_ptr + n_offsets)              # 每个输出通道一个 scale
    w = q.to(bf16) * s[:, None]                  # 反量化
    acc += tl.dot(x, w.T)                        # BF16 Tensor Core
store(acc.to(bf16))
```

关键设计点：

1. **权重布局**：保持 `(N, K)` 行主序（与 `nn.Linear.weight` 一致），
   每个输出通道一行连续；加载 `(BLOCK_N, BLOCK_K)` 后转置给 `tl.dot`，
   global load 沿 K 连续，合并访存好。
2. **scale 广播**：per-channel 时 `s` 沿 K 广播；group 量化时，
   若 `BLOCK_K ≤ G` 且块对齐组边界，一个 K-block 只对应一个 group scale，
   可以直接 `s[n, k_start // G]`，避免逐元素查表。
3. **INT4 pack**：沿 K 方向两个 nibble 打包进一个 uint8；加载
   `(BLOCK_N, BLOCK_K/2)` 后拆成低/高 4bit，再转 BF16。要求 `BLOCK_K` 偶数、
   group 边界与 pack 对齐。
4. **累加精度**：`tl.dot` 用 FP32 累加，输出再转 BF16；不要用 BF16 累加。
5. **小 M 的并行度**：decode 时 M ≤ 32，若 N 也小（如 `down_proj` 的 N=hidden），
   网格可能只有几个 block，打不满 108 个 SM → 需要 **split-K**（沿 K 切分，
   多 block 归约）或 persistent kernel。
6. **尾块处理**：N/K 不整除 `BLOCK` 时用 mask；本项目所有维度都能被 128 整除
   （hidden 1024/2048/2560/4096，intermediate 3072/6144/9728/12288，
   vocab 151936 = 128×1187），但仍要写通用 mask 以防未来模型。
7. **CUDA Graph**：量化 kernel 形状固定、无动态分配，可以进图；捕获前要 warmup，
   避免首次编译发生在 capture 内。

性能判断标准：**和"BF16 cuBLAS + 每层预反量化"对比**，而不是和理论峰值对比。
若 Triton kernel 在 decode 小 M 下打不过 cuBLAS，就保留预反量化路径（显存收益仍在），
不要为了"用了 Triton"而硬上。

### 4.4 可选：W8A8 与 `torch._int_mm`

```python
# 激活 per-token 对称量化（动态）
s_x = x.abs().amax(dim=1, keepdim=True) / 127
q_x = torch.round(x / s_x).clamp(-127, 127).to(torch.int8)

# 权重 per-channel 预量化（加载时）
# q_w: (N, K) int8, s_w: (N,)

y_i32 = torch._int_mm(q_x, q_w.t())        # (M, N) INT32 累加
y = y_i32.to(torch.bfloat16) * s_x * s_w   # 反量化回 BF16
```

要点：

- `_int_mm` 是 PyTorch 私有 API（2.2 可用，已验证），生产可用性需评估；
  备选是自写 Triton INT8 GEMM。
- 输入要求 2D、INT8、维度对齐（K 通常需为 8 的倍数）；权重转置后可能非连续，
  需要提前存成 `(K, N)` 连续布局，避免每步 `.contiguous()` 拷贝。
- INT32 累加溢出边界：`K × 127 × 127 < 2³¹` → K < ~133k，本项目最大 K=12288，
  安全。
- 精度风险集中在激活 outlier；不做 SmoothQuant 的裸 W8A8 在部分模型上会明显掉点，
  所以列为可选阶段。

---

## 5. KV cache 量化：长上下文的第二战场

### 5.1 为什么 KV 量化与权重量化互补

decode 每步的显存流量 = 权重（每步必读）+ KV（随上下文线性增长）：

```
短上下文（<1k）：权重占主导 → 权重量化收益大
长上下文（32k）：KV 可能超过权重 → KV 量化收益大
大 batch：KV 随 batch 线性增长 → KV 量化决定能放多少并发
```

以 8B、32k、batch=8 为例：KV 约 36GiB（BF16），权重 16.4GB——KV 是权重的 2 倍多。
此时只量化权重，显存瓶颈仍在 KV。

### 5.2 量化粒度：K 和 V 的脾气不一样

| 张量 | 误差敏感度 | 推荐粒度 | 原因 |
|---|---|---|---|
| K | 高（影响 attention logits/softmax） | per-channel（沿 head_dim）或 per-token-per-head | K 存在通道级 outlier |
| V | 较低（误差在加权求和中被平均） | per-token-per-head | V 的 outlier 更多在 token 维 |

KIVI（2024）的结论是 **K 用 per-channel、V 用 per-token**；工程上更简单的
起点是 **K/V 都用 per-token-per-head**（每个 token 的每个 head 一个 scale），
实现容易、精度通常可接受，后续再针对 K 做 per-channel。

### 5.3 在现有块池里怎么放

当前 `PagedKVcache.py` 的存储：

```python
k_buffer: [num_blocks, num_layers, kv_heads, block_size, head_dim]  # BF16
v_buffer: 同上
```

INT8 版本需要：

```python
k_buffer: int8，同形状
v_buffer: int8
k_scale:  [num_blocks, num_layers, kv_heads, block_size]  # 每 token/head 一个
v_scale:  同上
```

写入路径（`update`）：对新 token 的 K/V 求 `amax` → 量化 → 存 INT8 + scale；
读取路径（attention）：load INT8 → 乘 scale → BF16 参与 QKᵀ / PV。

与现有机制的交互（容易漏的坑）：

- **前缀缓存**：块复制（`copy_blocks`）、COW 必须同时复制 scale；
  每块字节数减半 → 同样显存能缓存的块数翻倍，容量/淘汰指标要同步；
- **块池不变量**：`free + cached + active == total` 不变，但"字节"口径变了；
- **图捕获**：形状不变，多几个 scale 指针；
- **短上下文**：KV 很小，反量化/scale 的额外开销可能不划算 → 建议加开关，
  或只在超过阈值（如 4k）时启用（计划）。

### 5.4 精度预期

- INT8 KV 通常接近无损（per-token/per-channel + FP32 softmax）；
- FP8 E4M3 KV 在 Hopper 上是更自然的选择（精度好、硬件支持）；
  A100 上只能存 FP8 算 BF16，收益主要是带宽；
- INT4 KV 风险明显更高（尤其 K），一般需要残差/分组，暂不做。

验收：2k/8k/32k 固定 prompt 的 logits 对比 + PPL 变化 + 长文生成一致性；
若 K per-token 精度不够，再升级到 per-channel。

---

## 6. 怎么评估量化好不好

量化评估必须分三层，缺一不可：

```
数值层：权重重建误差（快，指导调参）
模型层：logits / PPL / 生成一致性（核心门禁）
性能层：显存、decode/prefill、吞吐（最终收益）
```

### 6.1 数值层：权重重建

对每个量化权重矩阵算：

```
MSE       = mean((W - Ŵ)²)
余弦相似度 = cos(W, Ŵ)
相对误差   = ||W - Ŵ||₂ / ||W||₂
max 误差   = max|W - Ŵ| / max|W|
```

用途：快速比较 per-channel / group=128 / group=64、不同 clipping 的效果；
但**不能替代端到端评估**（误差会在层间传播、也可能被后续层补偿）。

### 6.2 模型层：logits 与生成

本项目最实用的方法（不需要下载数据集）：

1. 固定一段 prompt（如 512 token），BF16 与量化模型各跑一次 prefill；
2. 比较所有位置的 logits：

```
mean|Δlogit|、max|Δlogit|、cosine(logits)
KL( softmax(bf16) || softmax(quant) )
top-1 一致率、top-5 重叠率
```

3. 贪心生成 64 token，记录**首次分歧位置**与逐 token 一致率；
4. PPL：把仓库文档拼成一段固定文本（2k~4k token），滑窗算 NLL，
   比较 `PPL_quant / PPL_bf16`。

> 注意：BF16 基线本身也可能因 attention 实现/批形状不同产生数值差异。
> 对比时必须保持**同一引擎路径、同一 batch 形状、同一 prompt**，先测出
> "BF16 vs BF16" 的噪声底，再判断量化误差是否显著。

建议的初始门禁（经验起点，实测后校准）：

| 指标 | INT8 权重 | INT4 group=128 | KV INT8 |
|---|---|---|---|
| top-1 一致率 | ≥ 99% | ≥ 95% | ≥ 99% |
| mean\|Δlogit\| | ≤ 1% × std(logits) | ≤ 5% × std | ≤ 1% × std |
| KL | ≤ 1e-3 | ≤ 1e-2 | ≤ 1e-3 |
| PPL 变化 | ≤ 0.5% | ≤ 3% | ≤ 0.5% |
| 贪心 64 token | 完全一致 | 语义连贯、分歧晚 | 完全一致 |

不达标时的降级顺序：group 128 → 64 → 32；K per-token → per-channel；
个别敏感层（首/末层、`down_proj`、`lm_head`）保留 BF16。

### 6.3 性能层：怎么测才算数

| 指标 | 方法 | 注意 |
|---|---|---|
| 权重显存 | `memory_allocated` 差值 / 权重字节 | 量化权重 + scale 都要算 |
| decode | batch=1..32 的 ms/tok | 同卡、warmup、重复 3 次取中位 |
| prefill | 固定输入长度的 ms | W8A16 可能略慢（反量化开销） |
| 吞吐 | `bench_batched` / `bench_server` | 口径见 LEARN_07 |
| 长上下文 | 4k/8k/32k 的显存与 ms/tok | KV 量化的主战场 |

**不要**拿"权重字节减半"直接推算吞吐翻倍：decode 时间里还有 KV、attention、
norm、采样、启动开销；0.6B 的权重带宽利用率只有 13%，减半权重可能只带来
20-30% 的端到端提升（假设，待阶段 2 实测）。8B 利用率 63%，收益会更接近理论上限。

### 6.4 回归测试（量化也必须带测试）

- 量化/反量化 roundtrip：`dequant(quant(x))` 的误差 ≤ s/2；
- per-channel / group 的 scale 索引正确（尤其最后一组/尾块）；
- INT4 pack/unpack 的符号与顺序；
- Triton kernel vs PyTorch 参考（fp32 容差）；
- 量化模型 logits vs BF16 的门禁（GPU 用例）；
- 量化 + CUDA Graph、量化 + 前缀缓存、量化 + 流式的组合冒烟。

---

## 7. 本项目的落地方案（阶段 1/2 已实现，阶段 3+ 计划）

### 7.1 阶段划分

| 阶段 | 内容 | 状态 | 验收 |
|---|---|---|---|
| 0 | 原理/设计（本篇） | ✅ | 文档 |
| 1 | INT8 per-channel 权重 + PyTorch 反量化 | ✅ 已实现（[LEARN_09](LEARN_09_QUANTIZATION_IMPLEMENTATION.md)） | 精度门禁、显存 2×、可生成 |
| 2 | Triton dequant-GEMM（INT8） | ✅ 已实现（[LEARN_10](LEARN_10_QUANTIZED_GEMM.md)） | decode 提速数据、图兼容 |
| 3 | INT4 group=128（packed） | ⏳ | 显存 4×、精度门禁 |
| 4 | KV cache INT8 | ⏳ | 长上下文显存/精度 |
| 5 | W8A8 / FP8 存储 / GPTQ 导入 | [~] W8A8 decode 已实现（[LEARN_11](LEARN_11_W8A8.md)）；FP8/GPTQ 待做 | 视需求 |

阶段 1 先用"预反量化 + 现有 BF16 GEMM"把**正确性和精度**跑通；
阶段 2 再换 kernel 内反量化，消除临时 BF16 权重。实测阶段 2 相对阶段 1
在 8B 上快 3~5x，但相对 cuBLAS BF16 仍未全面胜出——W8A16 的主收益是显存。

### 7.2 与现有代码的接口

| 模块 | 现状 | 量化改动（计划） |
|---|---|---|
| `qwen3/weights.py` | safetensors 加载、tied 补齐 | 逐 tensor 加载 → 量化 → 存 INT8+scale；控制 CPU/GPU 峰值 |
| `qwen3/attention.py` | `qkv_proj`/`o_proj` 是 `nn.Linear` | 替换为 `QuantLinear`（权重+scale+forward 分派） |
| `qwen3/mlp.py` | `gate_up_proj`/`down_proj` | 同上（fused gate_up 的 per-channel 维度是 2×intermediate） |
| `qwen3/model.py` | `lm_head`、tied embedding | lm_head 量化；tied 时与 embedding **共享同一份**量化权重/scale |
| `qwen3/kernels/` | attention/update 等 Triton kernel | 新增 `dequant_gemm.py`、INT4 unpack、量化工具 |
| `qwen3/PagedKVcache.py` | BF16 K/V buffer | 可选 int8 buffer + scale；块复制/COW 同步 scale |
| `qwen3/graph_runner.py` | CUDA Graph 捕获 | 量化 kernel 进图；捕获前 warmup |
| `server.py` / `bench_batched.py` | 模型构建入口 | `--quant {none,int8,int4}`、`--kv-quant {none,int8}` |
| `tests/` | 100 用例 | 新增 `tests/quant/`：roundtrip、kernel、精度、组合 |

### 7.3 关键设计决策

1. **在线 PTQ，不依赖外部量化工具**：加载 BF16 权重时量化（per-channel INT8 /
   group INT4），零新依赖、完全可控；后续再考虑导入 GPTQ/AWQ 预量化权重。
2. **只量化 Linear 权重**：RMSNorm、RoPE、softmax、残差保持 BF16/FP32；
   attention 的 QKᵀ 在 BF16/FP32 下做（KV 量化时再在 kernel 内反量化）。
3. **scale 用 FP16 存储、FP32 计算**：scale 很小（4e-4 量级），FP16 足够；
   累加和反量化乘用 FP32，避免二次舍入。
4. **tied embedding 只量化一次**：0.6B/1.7B/4B 的 config 是
   `tie_word_embeddings=True`，8B 是 False。量化前先按 config 建好共享关系，
   否则会出现"embedding 与 lm_head 各存一份 INT8 + 两份 scale"，显存和数值都对不上。
5. **lm_head 值得量化**：0.6B 的 lm_head 是 1024×151936 ≈ 1.56 亿参数（311MB BF16），
   占模型 1/4；decode 每步都要读它。INT8 化收益明显，但 logits 精度要单独门禁。
6. **默认关闭，显式开启**：`--quant` 默认 `none`，保证现有 109 个测试和基线不变；
   量化路径单独跑精度/性能门禁。

### 7.4 量化决策树（面试可复用）

```
目标是什么？
├─ 省显存 / 加速 decode（带宽）
│   ├─ 精度优先 → W8A16 per-channel（几乎无损）
│   └─ 显存优先 → W4A16 group=128（+ 精度门禁/混合精度）
├─ 加速 prefill（算力）
│   └─ W8A8 + SmoothQuant（需要校准 + INT8 kernel）
├─ 长上下文 / 大 batch
│   └─ KV INT8（K per-channel / V per-token）或 FP8（Hopper）
└─ 硬件没有 FP8 TC（A100）
    └─ FP8 只能省带宽，别指望算力收益
```

---

## 8. 踩坑预判（实现时逐条验证）

1. **加载峰值**：先把 8B BF16 权重搬上 GPU 再量化，峰值 16.4+8.2GB，
   叠加 KV 池可能 OOM。应在 CPU 上逐 tensor 量化，只把 INT8 结果搬上 GPU。
2. **tied embedding 双份**：4B 修复过 tied 共享；量化时若先建 `lm_head` 再建
   `embed_tokens`，可能量化两份、scale 不一致。测试要锁 `lm_head.weight is
   embed_tokens.weight` 的量化版本。
3. **fused QKV 的 scale 维度**：`qkv_proj` 输出是 `[Q;K;V]` 拼接（4096），
   per-channel scale 必须按 4096 个输出通道，不能按 head 数或 hidden 切错。
4. **group 对齐**：本项目所有 K 维都能被 128 整除（1024/2048/2560/3072/4096/
   6144/9728/12288），但要 assert；未来模型可能不整除，尾组要单独处理。
5. **INT4 符号**：packed uint8 拆 nibble 后要映射到 `[-8,7]` 或 `[-7,7]`，
   符号扩展写错会得到"看似能跑、数值全错"的结果；用固定向量做单测。
6. **Triton 小 M 性能**：`down_proj` 的 N=hidden（1024~4096），batch=1 时
   block 数不足；先测 split-K 开关，不要假设"kernel 内反量化一定更快"。
7. **图捕获**：量化 kernel 首次运行会 JIT 编译；必须在 capture 前 warmup，
   否则 capture 到编译过程会失败或捕获错误指针。
8. **KV scale 与块复制/COW**：前缀缓存的 `copy_blocks` 只拷 K/V 不拷 scale，
   会读到别的块的 scale；必须一起拷贝并加测试。
9. **精度评估基线**：BF16 在不同 batch 形状下也可能有 1e-3 级差异；
   先测 BF16 vs BF16 的噪声底，再定门禁，避免"把噪声当量化损失"。
10. **0.6B 的 INT4 更敏感**：小模型容量小，4bit 掉点通常比 7B/8B 明显；
    如果 group=128 不达标，优先 group=64 或保留 `lm_head`/首末层 BF16，
    而不是直接放弃 INT4。
11. **KV 量化不是所有场景都赚**：短上下文（<2k）时反量化开销可能盖过收益；
    做成可开关，并按上下文长度/显存压力启用。
12. **指标口径**：量化后每块 KV 字节数变了，前缀缓存的 `cached_blocks`、
    `capacity_blocks`、`evictions` 都会变；报告里要注明"块数"还是"字节数"。

---

## 9. 术语表

| 术语 | 含义 |
|---|---|
| PTQ / QAT | 训练后量化 / 量化感知训练 |
| RTN | round-to-nearest，最朴素的舍入量化 |
| per-channel / per-group | 每个输出通道 / 每组权重一个 scale |
| W8A16 / W4A16 | 权重 8/4bit，激活 16bit |
| W8A8 | 权重和激活都 8bit（可用 INT8 Tensor Core） |
| zero-point | 非对称量化的零点偏移 |
| clipping | 裁剪极值以缩定量程 |
| ridge point | Roofline 中算力/带宽的分界算术强度 |
| IMMA | INT8 矩阵乘累加指令（INT8 Tensor Core） |
| GPTQ / AWQ / SmoothQuant | 三种主流量化算法（误差补偿/激活感知/通道缩放） |
| KIVI | KV cache 量化方法（K per-channel、V per-token） |

---

## 10. 动手实验

1. **验证显存账**：跑 `scripts/check_quant_accuracy.py --model /data/hjt1/Qwen3-0.6B`，
   手算 `0.6B × (1 + 2/1024) 字节` 与输出里的 `footprint_mib` 是否对得上。
2. **per-tensor vs per-channel**：把 `quantize_int8_per_channel` 的
   `amax(dim=1)` 改成 `amax()`，在 0.6B 上重跑精度脚本，比较 PPL/cosine；
   再想想为什么通道间量级差异大的层会先崩。
3. **反量化开销**：在 `QuantLinear.forward` 里临时缓存一份 BF16 权重
   （第一次反量化后复用），对比 prefill/decode 耗时与显存，理解
   “省显存”和“省带宽”不是同一件事。
4. **Roofline 对照**：用 `profile_decode.py` 看 decode 每步的显存读写量，
   估算 INT8 权重后的理论下限，与阶段 2 的 Triton kernel 目标对照。
5. **边界向量**：构造一行全零、一行常量、一行只有 `1e-7` 的权重，
   观察 scale、码点和反量化结果，验证 `clamp_min` 与 FP16 下溢的行为。

---

## 11. 自测问题

1. 为什么 decode 是 memory-bound，而 prefill 是 compute-bound？用算术强度解释。
2. W8A16 为什么用不上 INT8 Tensor Core？它省的是什么？
3. per-channel INT8 为什么通常接近无损，而 per-channel INT4 往往不够？
4. 对称量化和非对称量化分别适合权重还是激活？为什么？
5. group=128 的 INT4 实际每参数占多少 bit？group=64 呢？
6. 激活量化的核心难点是什么？LLM.int8()、SmoothQuant、AWQ 各自怎么应对？
7. GPTQ 的误差补偿在最小化什么？为什么需要校准集？
8. KV cache 量化为什么 K 比 V 更敏感？per-channel 和 per-token 分别用在哪？
9. 为什么 8B 的权重量化收益比 0.6B 更确定？（提示：带宽利用率）
10. 量化后 prefix cache 的块复制需要多拷什么？漏了会怎样？
11. 如果 Triton dequant-GEMM 在 batch=1 打不过 cuBLAS，应该怎么决策？
12. 40GB 卡上，INT4 为什么能让 32B 模型"能跑"？还需要注意什么？

---

## 12. 代码地图与参考

### 11.1 当前相关代码（阶段 1 已实现）

| 内容 | 位置 |
|---|---|
| 量化核心（QuantWeight / QuantLinear / QuantEmbedding） | `qwen3/quant.py` |
| 权重加载 / tied 处理 / CPU 量化入口 | `qwen3/weights.py` |
| Linear 层（qkv/o/gate_up/down/lm_head） | `qwen3/attention.py`、`mlp.py`、`model.py` |
| KV 池 / 块布局 / 复制 / COW | `qwen3/PagedKVcache.py`、`prefix_cache.py` |
| Triton kernel 目录 | `qwen3/kernels/` |
| 图捕获 | `qwen3/graph_runner.py` |
| 压测入口 | `bench_batched.py`、`bench_server.py` |
| 指标口径 | `docs/LEARN_07_BENCHMARK_METRICS.md` |
| 阶段 1 实现与实测 | `docs/LEARN_09_QUANTIZATION_IMPLEMENTATION.md` |
| 阶段 2 融合 kernel | `qwen3/kernels/dequant_gemm.py` |
| 阶段 2 实现与实测 | `docs/LEARN_10_QUANTIZED_GEMM.md` |

### 11.2 参考论文

| 主题 | 论文 |
|---|---|
| GPTQ | *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*，arXiv:2210.17323 |
| AWQ | *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration*，arXiv:2306.00978 |
| SmoothQuant | *SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models*，arXiv:2211.10438 |
| LLM.int8() | *8-bit Matrix Multiplication for Transformers at Scale*，arXiv:2208.07339 |
| FP8 格式 | *FP8 Formats for Deep Learning*，arXiv:2209.05433 |
| KIVI（KV 量化） | *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache*，arXiv:2402.02750 |

### 11.3 下一步

阶段 1（INT8 per-channel + PyTorch 反量化）已完成，
实测（显存、PPL、logits、生成一致性、prefill 开销）与踩坑见
[LEARN_09](LEARN_09_QUANTIZATION_IMPLEMENTATION.md)。

阶段 2（Triton dequant-GEMM）已完成，实测与结论见
[LEARN_10](LEARN_10_QUANTIZED_GEMM.md)：

- 阶段 2 相对阶段 1：8B decode 快 3~5x，0.6B 快 1.1~1.15x；
- 相对 BF16：8B 约 0.92x（接近），0.6B 0.57~0.64x；lm_head 8B 快 1.43x；
- 结论：W8A16 继续优化 kernel 很难全面胜出 BF16；下一步是 W8A8/INT8 TC。
