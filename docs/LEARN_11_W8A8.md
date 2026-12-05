# 学习篇 11：W8A8 —— 激活量化、INT8 Tensor Core 与 SmoothQuant

> 前置：[LEARN_08](LEARN_08_QUANTIZATION.md)（量化原理）、
> [LEARN_09](LEARN_09_QUANTIZATION_IMPLEMENTATION.md)（W8A16 显存）、
> [LEARN_10](LEARN_10_QUANTIZED_GEMM.md)（W8A16 融合 kernel）。
>
> 本篇回答三个问题：
> 1. W8A8 和 W8A16 到底差在哪？
> 2. 激活怎么量化？per-tensor / per-token / per-channel 怎么选？
> 3. 为什么 W8A8 的精度会被 outlier 卡住，SmoothQuant 怎么救？
>
> 状态（2026-12-05）：W8A8 decode 已实现（激活 per-token 动态量化 +
> `torch._int_mm` INT8 GEMM）；8B 比 BF16 快约 5~7%，但贪心生成 11/16；
> SmoothQuant 还没做，见 §7。

---

## 0. 一句话版本

- **W8A16**：只量化权重，激活保持 BF16；省显存，算力仍用 BF16 Tensor Core。
- **W8A8**：权重和激活都量化成 INT8；省显存，还能用 **INT8 Tensor Core**
  （A100 上 INT8 算力约为 BF16 的 2x）。代价是激活 outlier 会直接伤精度。
- 本项目实测：**8B decode W8A8 15.6 ms/tok，BF16 16.75 ms（约 1.07x）**；
  0.6B 仍慢于 BF16（7.5 vs 5.37）。8B 贪心生成 11/16 一致，
  需要 SmoothQuant 才能既快又稳。

---

## 1. 量化基础（先把符号统一）

### 1.1 仿射量化

把一个浮点张量 `X` 映射到整数：

```text
q = clamp(round(X / s) + z, q_min, q_max)
X_hat = (q - z) * s
```

- `s`：scale（浮点）；
- `z`：zero-point（整数，非对称量化才有）；
- `[q_min, q_max]`：INT8 是 `[-128, 127]` 或对称的 `[-127, 127]`。

本项目权重用**对称**量化（`z=0`）：

```text
s_i = max_j |W[i,j]| / 127
q[i,j] = clamp(round(W[i,j] / s_i), -127, 127)
W_hat[i,j] = q[i,j] * s_i
```

对称量化的好处：反量化只有一次乘法、没有 zero-point 的额外存储/计算；
代价是少一个码点（`-128` 不用），误差上限仍是 `s/2`。

### 1.2 粒度：per-tensor / per-channel / per-token / per-group

| 粒度 | scale 数量 | 适合 | 备注 |
|---|---|---|---|
| per-tensor | 1 | 早期/简单 | 一个 outlier 会毁掉整个张量 |
| per-channel | 输出通道数（权重） | **权重量化标准做法** | 每行一个 scale，硬件友好 |
| per-token | token 数（激活） | **激活量化标准做法** | 每个 token 一个 scale，抑制 token 间差异 |
| per-group | 每 G 个元素一个 | INT4 权重 | group=128 常见；INT8 一般不需要 |

本项目：

- 权重：per-output-channel（INT8）；
- 激活：per-token（动态，推理时现算）；
- 输出：`Y[m,n] = acc[m,n] * s_x[m] * s_w[n]`（两个 scale 的外积）。

---

## 2. W8A16 vs W8A8：差的不只是“少 8 bit”

### 2.1 数据流

```text
W8A16:
  X (BF16) ──┐
             ├─ BF16 Tensor Core GEMM ──> Y (BF16)
  W_int8 ──> dequant to BF16 ──┘

W8A8:
  X (BF16) ──> quantize per-token ──> X_int8 ──┐
                                               ├─ INT8 Tensor Core GEMM ──> INT32
  W_int8 ──────────────────────────────────────┘
                                               └─ * s_x * s_w ──> Y (BF16)
```

### 2.2 硬件收益

A100 的峰值（量级）：

```text
BF16 Tensor Core : ~312 TFLOP/s
INT8 Tensor Core : ~624 TOPS   （2x）
```

所以：

- **decode**：权重带宽受限，W8A8 和 W8A16 都省权重带宽；W8A8 额外把激活也压成
  INT8，但 decode 的激活很小，收益主要来自“INT8 算力/更小的权重读”。
- **prefill**：compute-bound，INT8 Tensor Core 的 2x 算力才是 W8A8 的主战场；
  W8A16 在 prefill 上基本没有算力收益。
- **代价**：每层多一次激活量化（读 BF16、写 INT8），以及 outlier 带来的精度问题。

### 2.3 为什么 W8A8 的精度更脆弱

权重是**静态**的，可以离线看分布、慢慢调 scale；激活是**动态**的，每个 token
的分布不同，而且 LLM 激活常有**极端 outlier**：

```text
某个 token 的 hidden: [0.1, 0.2, ..., 120.0, ...]
per-token amax = 120
scale = 120/127 ≈ 0.945
大部分正常值（~0.2）被量化成 0 或 ±1  → 信息大量丢失
```

这就是 SmoothQuant 要解决的问题。

---

## 3. 激活量化：per-token 动态

### 3.1 公式

对激活 `X[M,K]` 的每一行（一个 token）：

```text
amax_m = max_k |X[m,k]|
s_x[m] = max(amax_m / 127, eps)
X_int8[m,k] = clamp(round(X[m,k] / s_x[m]), -127, 127)
```

### 3.2 为什么是 per-token 而不是 per-tensor

- per-tensor：所有 token 共用一个 scale，一个 outlier token 会让整批精度崩；
- per-token：每个 token 自己定 scale，outlier 只影响自己；
- per-channel（激活的 K 维）：更细，但 GEMM 的 INT8 Tensor Core 通常要求
  一个 token 一个 scale（或 group），per-channel 会把 GEMM 拆成多段，复杂。

### 3.3 输出 scale

权重 per-channel `s_w[N]`，激活 per-token `s_x[M]`，INT8 GEMM 得到 INT32：

```text
acc[m,n] = sum_k X_int8[m,k] * W_int8[n,k]
Y[m,n]   = acc[m,n] * s_x[m] * s_w[n]
```

注意是**外积**，不是只乘一个标量；写错会得到“整体缩放但相对大小错”的结果。

---

## 4. INT8 Tensor Core 与 kernel 约束

### 4.1 `tl.dot` / `_int_mm`

- Triton：`tl.dot(x_int8, w_int8.T, acc_int32, out_dtype=tl.int32)`；
- PyTorch：`torch._int_mm(x_int8, w_int8.T)` 走 cuBLASLt INT8。

### 4.2 形状约束（踩坑）

- `tl.dot` 要求 **M/N/K 都 >= 16**；
- `torch._int_mm` 要求 **M > 16**（M=16 也报错！）；
- decode 的 M=1/8/16 需要 **pad 到 17 行**，算完切回；
- 本项目的 Triton 2.2 在“int8 `tl.dot` + `tl.trans(w)` + 循环累加”组合下会
  触发 `unsupported layout conversion` 编译崩溃，所以当前用 `torch._int_mm`
  作为 GEMM 后端；`quantize_activation_int8` 仍是 Triton kernel。

### 4.3 为什么不用 `tl.dot` 的 W8A8 kernel（暂时）

```text
Triton 2.2: int8 dot + trans + loop -> ConvertLayoutOpToLLVM crash
```

这是编译器限制，不是数学错误；等 Triton 升级或换布局（预转置权重）再试。
当前接口 `w8a8_linear()` 不变，后端可以替换。

---

## 5. 本项目的实现

### 5.1 文件

| 文件 | 作用 |
|---|---|
| `qwen3/kernels/w8a8_gemm.py` | 激活量化 kernel + `w8a8_linear`（`_int_mm`） |
| `qwen3/quant.py` | `QuantLinear(mode="w8a8")` 调度 |
| `scripts/check_quant_accuracy.py --quant w8a8` | 精度/生成门禁 |
| `bench_batched.py --quant w8a8` | 端到端速度 |

### 5.2 调度策略

```python
if self.mode == "w8a8" and S == 1:      # 只对 decode 走 W8A8
    x_int8, s_x = quantize_activation_int8(x)
    acc = torch._int_mm(pad(x_int8), w_int8.t())
    y = acc * s_x * s_w
else:
    # prefill 走 W8A16（KV 必须准，否则后续 decode 会沿错误 KV 发散）
```

两个关键取舍：

1. **prefill 不走 W8A8**：实测 W8A8 prefill 会让 KV 带误差，后续 decode
   沿着错误 KV 一路发散（0.6B 贪心 1/16）。prefill 先用 W8A16，保证 KV 质量。
2. **lm_head 不走 W8A8**：lm_head 对 logits 最敏感；W8A8 lm_head 会让
   8B 贪心从 11/16 进一步变差。W8A8 模式里 lm_head 仍用 W8A16 融合 kernel。

### 5.3 可选：只让 FFN 走 W8A8

```bash
QWEN3_W8A8_SCOPE=ffn python main.py --quant w8a8 ...
```

- `all`（默认）：attention + FFN 都 W8A8，最快但 8B 生成 11/16；
- `ffn`：只 FFN W8A8，8B 生成 16/16，但速度退回到接近 W8A16（18.5 ms/tok）。

这是“精度优先”与“速度优先”的开关，不是免费午餐。

---

## 6. 实测结果

### 6.1 精度（0.6B / 8B）

| 模式 | 模型 | PPL 比 | logits cosine | 贪心生成 |
|---|---|---:|---:|---:|
| W8A16（阶段2） | 0.6B | 0.995 | 0.99915 | 16/16 |
| W8A8（decode） | 0.6B | 0.995 | 0.99915 | 16/16 |
| W8A16（阶段2） | 8B | 0.991 | 0.99979 | 16/16 |
| W8A8（all） | 8B | 0.991 | 0.99979 | **11/16** |
| W8A8（ffn） | 8B | 0.991 | 0.99979 | **16/16** |

> PPL/cosine 是 prefill 指标（W8A16 prefill），所以和 W8A16 一样；
> 差异体现在 decode 的逐 token 漂移。8B all 的 11/16 说明激活 outlier
> 已经影响到贪心路径，SmoothQuant 是下一步。

### 6.2 速度（decode ms/tok，A100 40GB）

| 模型 | batch | BF16 | W8A16 阶段2 | W8A8 | W8A8 vs BF16 |
|---|---:|---:|---:|---:|---:|
| 0.6B | 1 | 5.37 | 9.39 | 7.50 | 0.72x |
| 0.6B | 8 | 0.93 | 1.49 | 1.21 | 0.77x |
| 0.6B | 32 | 0.32 | 0.50 | 0.41 | 0.78x |
| 8B | 1 | 16.75 | 18.29 | **15.63** | **1.07x** |
| 8B | 8 | 2.52 | 2.76 | **2.44** | **1.03x** |
| 8B | 32 | 0.86 | 1.00 | **0.83** | **1.04x** |

读法：

- **8B 是 W8A8 的甜点**：decode 比 BF16 快 3~7%，比 W8A16 阶段2 快 15~17%；
- **0.6B 不适合 W8A8**：小 GEMM 的激活量化/`_int_mm` 启动开销超过算力收益；
- **8B ffn**：精度 16/16，但速度 18.5/2.8/1.0，和 W8A16 差不多——
  说明“精度优先”会把 W8A8 的加速吃掉。

---

## 7. SmoothQuant：下一步的正确方向

### 7.1 核心思想

激活 outlier 是逐通道的（某些 hidden 维度特别大），而权重是按输入通道组织的。
SmoothQuant 做一次**等价变换**，把激活的 outlier “搬”到权重上：

```text
Y = X W^T
  = (X diag(s)^{-1}) (diag(s) W^T)
  = X' W'^T
```

其中 `s_j` 是输入通道 j 的平滑系数：

```text
s_j = max|X[:, j]|^alpha / max|W[:, j]|^(1-alpha)     # alpha 常取 0.5
X'[:, j] = X[:, j] / s_j
W'[:, j] = W[:, j] * s_j
```

- 激活除以 `s_j` → outlier 被压小；
- 权重乘以 `s_j` → 数学等价，但权重量化误差略增；
- 一般 `alpha=0.5`，让两侧的难度均衡。

### 7.2 需要什么

1. **校准集**：几十~几百条 prompt，统计每层输入的 `max|X[:,j]|`；
2. **逐层 hook**：在量化前跑一遍 forward，收集每个 Linear 的输入 amax；
3. **改权重**：`W' = W * s[None,:]`，再 per-channel 量化；
4. **改前向**：`x' = x / s[None,:]`，再做 per-token 激活量化；
5. **精度门禁**：PPL/cosine/贪心，重点看 8B。

### 7.3 预期

- 8B 的 W8A8 all 从 11/16 回到 16/16 附近；
- 速度基本不变（只多一次逐通道乘）；
- 这是 W8A8 从“能跑”到“可用”的关键一步。

---

## 8. 踩坑记录

1. **`_int_mm` 要求 M>16**：M=16 也报错；decode 要 pad 到 17。
2. **Triton int8 `tl.dot` 布局崩溃**：`unsupported layout conversion`；
   当前用 `_int_mm`，不要误以为 kernel 写错了。
3. **prefill W8A8 会污染 KV**：KV 是从量化后的激活算出来的，后续 decode
   会沿错误 KV 发散；所以 prefill 先 W8A16。
4. **lm_head 最敏感**：W8A8 lm_head 会让 8B 贪心更差；保持 W8A16。
5. **per-token scale 是外积**：`s_x[m] * s_w[n]`，不是只乘一个。
6. **激活量化 kernel 本身有开销**：每层一次 kernel；0.6B 层多、矩阵小，
   开销占比高，所以 0.6B 不适合 W8A8。
7. **clipping 不是万能**：把 amax 乘 0.25/0.5（`QWEN3_W8A8_CLIP`）反而让
   8B 生成更差（4/16、11/16）；outlier 要用 SmoothQuant 迁移，不是简单裁剪。
8. **CUDA Graph**：激活量化 + `_int_mm` 要在 capture 前 warmup；否则
   capture 到 cuBLAS workspace 分配会失败。

---

## 9. 动手实验

1. **看 outlier**：在 8B 某一层打印 `x.abs().amax(dim=0)`（按 hidden 维），
   找出最大的几个通道；再看对应 `W[:,j]` 的量级。
2. **改 alpha**：实现 `s_j` 时试 `alpha=0.3/0.5/0.7`，看 8B 贪心一致率。
3. **只 W8A8 attention / 只 FFN**：用 `QWEN3_W8A8_SCOPE` 的变体，
   比较精度与速度，理解“哪一部分对 outlier 更敏感”。
4. **关掉 lm_head W8A8**：确认 lm_head 对 logits 的影响（本项目已默认关）。
5. **对比 `_int_mm` 与 Triton**：如果 Triton 升级后 int8 dot 可用，
   替换后端，比较 kernel 级延迟。

---

## 10. 自测问题

1. W8A8 为什么能用 INT8 Tensor Core，而 W8A16 不能？
2. per-tensor、per-channel、per-token 分别适合权重还是激活？为什么？
3. 写出 W8A8 的输出反量化公式；为什么是外积？
4. 为什么 `_int_mm` 要求 M>16？decode 怎么处理？
5. 为什么 prefill 的 W8A8 会让后续 decode 发散？
6. SmoothQuant 的等价变换怎么推导？`s_j` 为什么能压 outlier？
7. 为什么 8B 适合 W8A8，0.6B 不适合？
8. 如果老板要求“8B 延迟降 10% 且生成不变”，你会怎么选？

---

## 11. 文件索引

| 文件 | 作用 |
|---|---|
| `qwen3/kernels/w8a8_gemm.py` | 激活 per-token 量化 + `_int_mm` W8A8 线性层 |
| `qwen3/quant.py` | `mode="w8a8"` 调度、prefill/lm_head 回退、FFN scope |
| `tests/kernels/test_w8a8_gemm.py` | 激活量化/GEMM/调度一致性 |
| `scripts/check_quant_accuracy.py --quant w8a8` | 精度/生成门禁 |
| `results/quant_gemm/*w8a8*.json` | 实测原始数据 |
| `docs/LEARN_08` / `09` / `10` | 量化原理 / W8A16 显存 / W8A16 加速 |
