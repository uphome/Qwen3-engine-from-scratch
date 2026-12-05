# 学习篇 10：量化加速篇 —— Triton dequant-GEMM（阶段 2）

> 前置：[LEARN_08](LEARN_08_QUANTIZATION.md)（原理）、
> [LEARN_09](LEARN_09_QUANTIZATION_IMPLEMENTATION.md)（阶段 1：INT8 权重 + PyTorch 反量化）。
> 本篇讲阶段 2：把反量化融进 GEMM 的 Triton kernel，并用实测回答
> **“量化到底能不能加速”**。
>
> 状态（2026-12-05）：阶段 2 已实现；结论是“相对阶段 1 明显加速，
> 但相对 cuBLAS BF16 仍未全面胜出”，详见 §6。

---

## 0. 先给结论

- **阶段 1 的问题**：每层 forward 先把 INT8 权重整表反量化成 BF16，再做 GEMM。
  显存省了，但权重带宽变成 `读 INT8 + 写 BF16 + GEMM 读 BF16`，decode 反而更慢。
- **阶段 2 做的事**：在 Triton kernel 里读 INT8、在寄存器里乘 scale、直接做
  BF16 `tl.dot`，不再生成临时 BF16 权重。
- **实测（decode ms/tok，A100 40GB）**：

| 模型 | batch | BF16 | 阶段 1 | 阶段 2 | 阶段 2 vs 阶段 1 | 阶段 2 vs BF16 |
|---|---:|---:|---:|---:|---:|---:|
| 0.6B | 1 | 5.37 | 10.80 | 9.39 | **1.15x** | 0.57x |
| 0.6B | 32 | 0.32 | 0.56 | 0.50 | **1.12x** | 0.64x |
| 8B | 1 | 16.75 | 87.51 | 18.29 | **4.78x** | 0.92x |
| 8B | 32 | 0.86 | 3.94 | 1.00 | **3.94x** | 0.86x |

- 也就是说：**阶段 2 把阶段 1 的“反量化灾难”救回来了**，8B 已经接近 BF16；
  但 W8A16 的净收益仍然是**显存**，不是全面加速。
- 唯一明显快过 BF16 的是 **lm_head**（8B：0.87 → 0.61 ms，1.43x）——因为它
  权重最大、decode 每步必读，融合 kernel 的带宽收益能盖过 tile 开销。
- 想要“量化全面加速”，下一步是 **W8A8 + INT8 Tensor Core**（compute-bound
  的 prefill 也受益），而不是继续磨 W8A16。W8A8 已实现，见
  [LEARN_11_W8A8.md](LEARN_11_W8A8.md)。

---

## 1. 为什么 W8A16 很难全面加速

decode 的时间可以粗分成：

```text
decode_step = 权重读 + attention/KV + 激活/归一化 + kernel 启动
```

W8A16 只把“权重读”从 2 字节/参数降到 1 字节/参数。以 8B 为例：

```text
BF16 权重 16.4 GB；A100 带宽 ~2 TB/s → 单步权重读 ~8.2 ms
INT8 权重  8.2 GB；                    → 单步权重读 ~4.1 ms
```

理论上省 ~4 ms；但 8B 实际 decode 16.75 ms，其中还有 attention、norm、
启动等大量固定开销。要把 4 ms 拿到手，必须满足：

1. 反量化不额外读写 HBM（阶段 2 做到了）；
2. kernel 的 tile/occupancy 足够好，不把省下的带宽又吐回去；
3. batch 不能太大，否则权重被摊薄，瓶颈转到计算/激活。

0.6B 的权重只有 1.2 GB，单步权重读 ~0.6 ms，而实际 decode 5.37 ms；
权重占比更小，所以量化的加速空间更小，反量化/启动开销反而更显眼。

---

## 2. kernel 设计

文件：`qwen3/kernels/dequant_gemm.py`

```text
Y[M, N] = X[M, K] @ W_hat[N, K]^T
W_hat[n, k] = W_int8[n, k] * scale[n]
```

每个 program 算一个 `(BLOCK_M, BLOCK_N)` 输出块，沿 K 循环累加：

```python
@triton.jit
def _dequant_gemm_kernel(x_ptr, w_ptr, s_ptr, y_ptr, M, N, K, ...):
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        x = tl.load(x_ptrs, mask=..., other=0.0)          # BF16
        w = tl.load(w_ptrs, mask=..., other=0)            # INT8
        s = tl.load(s_ptr + offs_n, mask=..., other=0.0)  # FP16
        w = w.to(tl.bfloat16) * s[:, None].to(tl.bfloat16)  # 寄存器内反量化
        acc = tl.dot(x, tl.trans(w), acc)                  # BF16 Tensor Core
        x_ptrs += BLOCK_K * stride_xk
        w_ptrs += BLOCK_K * stride_wk
    tl.store(y_ptrs, acc.to(tl.bfloat16), mask=...)
```

关键选择：

| 选择 | 原因 |
|---|---|
| `W` 按 `(BLOCK_N, BLOCK_K)` 连续加载，再 `tl.trans` | 保持权重行连续，避免转置存储/非合并访问 |
| scale 按 `BLOCK_N` 广播到 K 维 | per-output-channel 的定义 |
| `BLOCK_M = 16/32/64` | `tl.dot` 要求 M>=16；decode 的 M 很小，多余行算完丢弃 |
| `BLOCK_K = 128` | 减少 K 循环次数；K 都是 128 的倍数（1024/2048/.../12288） |
| `num_warps=4, num_stages=3` | 实测小 M 下比 8 warps 稳，shared memory 够用 |
| 输出 FP32 累加，最后转 BF16 | 与 `F.linear` 的累加精度对齐 |

`BLOCK_M=16` 会把 M=1 的 GEMV 当成 16 行 GEMM 算，浪费 16x 计算。但 decode
是带宽受限，权重读占主导，这点计算浪费通常比“专门写 GEMV”更划算；
实测 lm_head 仍能打到 BF16 的 1.0~1.4x。

---

## 3. 调度策略：不是所有层都值得融合

小矩阵上 Triton 的 tile 启动/占用不如 cuBLAS。实测 0.6B 的 qkv/o/down
（N·K ≈ 2~6M）融合反而比阶段 1 慢，所以 `_use_fused` 加了两道门：

```python
# 只对 decode 生效：序列维 S == 1；prefill 的 S>1 回退阶段 1
if x.dim() < 2 or x.shape[-2] != 1:
    return False
# 只对大权重层：默认 N*K >= 16M（lm_head / 8B 的大层）
return self.out_features * self.in_features >= min_elems
```

- `QWEN3_QUANT_GEMM=pytorch`：强制回退阶段 1，做消融；
- `QWEN3_QUANT_GEMM_MAX_M`：decode batch 上限（默认 64）；
- `QWEN3_QUANT_GEMM_MIN_ELEMS`：融合的最小权重元素数（默认 16M）。

这个策略让 0.6B 只融合 lm_head（156M 元素），8B 融合所有大层；
1.7B/4B 只融合 lm_head 和 gate_up/down 等大层。

---

## 4. 正确性

### 4.1 kernel 单测

`tests/kernels/test_dequant_gemm.py`：

- 7 组 `(M,N,K)`，从 `(1,128,256)` 到 `(32,6144,4096)`、`(8,4096,12288)`；
- 与 `F.linear(x, dequantize(W))` 对比：mean abs diff < 1e-3、cosine > 0.9999；
- 同一个 `QuantLinear` 在 `QWEN3_QUANT_GEMM=triton/pytorch` 下输出一致。

### 4.2 端到端精度

`scripts/check_quant_accuracy.py` 的 16-token 贪心生成会走 decode 融合路径：

| 模型 | 显存 BF16→INT8 | PPL 比 | cosine | 生成一致 |
|---|---:|---:|---:|---:|
| 0.6B | 1156.9→589.4 MiB | 0.995 | 0.99915 | 16/16 |
| 8B | 15642.6→7834.8 MiB | 0.991 | 0.99979 | 16/16 |

与阶段 1 的精度完全一致（量化误差来自权重，不来自 GEMM 实现）。

---

## 5. 微基准：哪些层值得融合

`scripts/bench_quant_gemm.py`（A100 40GB，M=1/8/32，单位 ms）：

| 形状 | M | BF16 | 阶段 1 | 阶段 2 | vs 阶段 1 | vs BF16 |
|---|---:|---:|---:|---:|---:|---:|
| 0.6B qkv (4096×1024) | 32 | 0.026 | 0.062 | 0.140 | 0.45x | 0.18x |
| 0.6B lm_head (151936×1024) | 1 | 0.238 | 1.619 | 0.234 | **6.90x** | **1.01x** |
| 8B qkv (6144×4096) | 1 | 0.054 | 0.294 | 0.144 | **2.04x** | 0.38x |
| 8B gate_up (12288×4096) | 1 | 0.093 | 0.558 | 0.182 | **3.06x** | 0.51x |
| 8B down (4096×12288) | 1 | 0.093 | 0.555 | 0.272 | **2.04x** | 0.34x |
| 8B lm_head (151936×4096) | 1 | 0.865 | 6.424 | 0.606 | **10.60x** | **1.43x** |

读法：

- 阶段 2 相对阶段 1 全面更快（1.4~10.6x），说明“消除临时 BF16 权重”是有效的；
- 相对 BF16，只有 lm_head 赢；8B 大层仍慢 2~3x，0.6B 小层更差；
- 因此调度策略必须按“层大小”分流，不能一刀切全融合。

---

## 6. 端到端：加速了多少

`bench_batched.py --quant int8`，标准负载（32 序列，input 32–128 / output 16–64），
只看 **decode ms/tok**（去掉 prefill 噪声）：

| 模型 | batch | BF16 | 阶段 1 | 阶段 2 | 阶段 2 vs 阶段 1 | 阶段 2 vs BF16 |
|---|---:|---:|---:|---:|---:|---:|
| 0.6B | 1 | 5.37 | 10.80 | 9.39 | 1.15x | 0.57x |
| 0.6B | 8 | 0.93 | 1.69 | 1.49 | 1.13x | 0.62x |
| 0.6B | 32 | 0.32 | 0.56 | 0.50 | 1.12x | 0.64x |
| 8B | 1 | 16.75 | 87.51 | 18.29 | **4.78x** | 0.92x |
| 8B | 8 | 2.52 | 12.46 | 2.76 | **4.51x** | 0.91x |
| 8B | 32 | 0.86 | 3.94 | 1.00 | **3.94x** | 0.86x |

结论：

1. **阶段 2 是必要的**：没有它，8B 量化后 decode 慢 5x（87.5 vs 16.75），
   根本不可用；有了它，8B 只慢 ~9~16%（batch 越大差距略增）。
2. **W8A16 不是“免费加速”**：0.6B 的小层 stage1 反量化仍占主导，
   量化后 decode 只有 BF16 的 0.57~0.64x；如果你要 0.6B 的低延迟，
   应该用 BF16，或者只量化 lm_head（牺牲显存收益换速度）。
3. **lm_head 是例外**：权重最大、每步必读，融合 kernel 8B 比 BF16 快 1.43x；
   这也是 8B 端到端能接近 BF16 的主要原因。
4. **显存仍是主收益**：0.50x 常驻显存；速度上 8B 接近 BF16，0.6B 明显变慢。

---

## 7. 踩坑

1. **`BLOCK_M` 至少 16**：`tl.dot` 不接受 M<16；M=1 时按 16 行算，
   计算浪费但带宽主导，lm_head 仍划算。
2. **小矩阵不要盲目融合**：0.6B qkv/o/down 融合比阶段 1 还慢；
   必须按 `N*K` 设阈值，否则整体退化。
3. **prefill 不能走 M 阈值判断**：prefill 的 S 可能 <=64，但它是 compute-bound，
   融合会拖慢；要用“序列维 S==1”判断 decode，而不是只看 flatten 后的 M。
4. **`tl.trans` 的布局**：W 按 `[N,K]` 连续加载再转置，比按 `[K,N]` 跨步读更稳；
   如果以后要再快，可考虑量化时存转置布局，但会牺牲 embedding 的 gather。
5. **scale 广播**：per-channel 是“每个输出通道一个 scale”，广播到 K 维；
   写成按 K 或按 head 都会数值错误。
6. **CUDA Graph**：融合 kernel 要在 capture 前 warmup（GraphRunner 已 warmup 3 次）；
   否则会捕获 JIT 编译过程。
7. **`torch.empty` 输出**：kernel 内部只分配输出，不分配临时权重；这是阶段 2
   相对阶段 1 的核心区别。

---

## 8. 下一步：如果目标是“量化全面加速”

W8A16 的天花板已经看到：显存 2x、速度接近 BF16（8B），但很难全面胜出。
要真正加速，需要 **W8A8**：

- 激活也量化成 INT8（per-token 动态 scale）；
- 用 INT8 Tensor Core（`tl.dot` int8 → int32，再乘 scale）；
- prefill（compute-bound）和 decode 都能受益；
- 代价：激活 outlier、校准/动态 scale、精度门禁更复杂。
- 这正是 LEARN_08 §3/§4 里的 W8A8 + SmoothQuant 路线；
  当前 W8A8 实现与实测见 [LEARN_11_W8A8.md](LEARN_11_W8A8.md)。

另一个方向是 **只量化 lm_head/大层** 的混合策略：显存收益变小，但速度接近 BF16；
适合“延迟优先、显存次要”的场景。

---

## 9. 动手实验

1. **改阈值**：`QWEN3_QUANT_GEMM_MIN_ELEMS=0` 让所有层融合，重跑 0.6B
   `bench_batched`，观察 decode 反而变慢。
2. **只量化 lm_head**：改 `quantize_model` 跳过 decoder，测 0.6B 的速度/显存，
   理解“显存 vs 延迟”的取舍。
3. **换 tile**：把 `BLOCK_N` 改成 32/128，重跑 `bench_quant_gemm.py`，
   看 lm_head 和 8B qkv 的最优点是否不同。
4. **对比 graph**：`--no-graph` 下融合 kernel 的收益是否还在？
5. **写 GEMV**：给 M=1 写一个 `tl.sum` 版本，和当前 `tl.dot` 版本比
   0.6B qkv 的延迟，理解“算力浪费 vs 带宽”的权衡。

---

## 10. 自测问题

1. 阶段 1 为什么 decode 反而慢？阶段 2 省掉了哪次 HBM 读写？
2. 为什么 `BLOCK_M` 最小是 16？M=1 时多算的 15 行为什么可能值得？
3. 为什么 0.6B 小层融合比阶段 1 慢，而 8B 大层融合更快？
4. 为什么 prefill 不能按“flatten 后的 M<=64”判断走融合？
5. lm_head 为什么是量化的最大受益层？
6. W8A16 为什么用不上 INT8 Tensor Core？W8A8 才能加速什么？
7. 如果老板要求“0.6B 延迟降低 20%”，你会选 W8A16、W8A8，还是 BF16 + kernel 融合？

---

## 11. 文件索引

| 文件 | 作用 |
|---|---|
| `qwen3/kernels/dequant_gemm.py` | 融合 dequant-GEMM kernel + wrapper |
| `qwen3/quant.py` | `QuantLinear._use_fused` 调度、阶段 1 回退 |
| `tests/kernels/test_dequant_gemm.py` | kernel 数值 / 调度一致性 |
| `scripts/bench_quant_gemm.py` | 微基准（bf16 / stage1 / fused） |
| `scripts/check_quant_accuracy.py` | 端到端精度/生成门禁 |
| `results/quant_gemm/*.json` | 微基准 + 端到端原始数据 |
| `docs/LEARN_09_QUANTIZATION_IMPLEMENTATION.md` | 阶段 1（显存/精度） |
