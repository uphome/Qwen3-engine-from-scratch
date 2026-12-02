> 历史归档：v3.0 时代的 64 序列压测，口径与当前标准不同，**不与 BENCHMARK_STANDARD 横向比较**。
> 当前标准见 [BENCHMARK_STANDARD.md](../../BENCHMARK_STANDARD.md)。

# 引擎性能快照（2026-08，v3.0）

> **以下数字是历史快照（64 序列），只说明当时的优化效果，不与当前标准横向比较。**
> 最新基准：唯一口径 [BENCHMARK_STANDARD.md](../../BENCHMARK_STANDARD.md)；
> 0.6B 明细 [BENCHMARK.md](../../BENCHMARK.md)；多模型 [BENCHMARK_MULTIMODEL.md](../../BENCHMARK_MULTIMODEL.md)。

> 环境：单卡 A100-40GB / CUDA 11.8 / PyTorch 2.2.2 / bf16 / 真实墙钟口径（synchronize）
> 模型：Qwen3-0.6B（0.75B, 28 层, hidden=1024, Q heads=16, KV heads=8）
> 对比参考：vLLM 数据来自 test/bench.py（模型/卡数未确认），仅作量级参考

### 3.1 单请求串行（bench.py，64 序列，GPU 空闲）

| 版本 | Decode (ms/tok) | Prefill (ms) | Throughput (tok/s) | VRAM |
|---|---|---|---|---|
| v0.1 Naive cat | 24.3 | 60.0 | 40.72 | 3.90 GB (fp32) |
| v0.2 分页存储+重建 | 34.6 | 562.0 | 27.13 | 3.89 GB (fp32) |
| v1.0 Triton decode | 34.6 | 864.6 | 27.16 | 2.06 GB |
| v1.1 标准 prefill | 33.7 | 35.0 | 29.58 | 2.06 GB |
| v2.2 无图 | 31.8 | 35.3 | 31.3 | 2.06 GB |
| **v3.0 CUDA Graph** | **7.3** | **35.6** | **129.82** | **2.06 GB** |

（v3.0 起 generate() 也走图——main.py/bench.py 默认开，--no-graph 关闭；
串行 decode 32.0 → 7.3 ms/tok，4.2x；图路径单请求走批 kernel）

### 3.2 连续批处理（bench_batched.py，64 序列，GPU 空闲）

| Mode | Batch | Throughput | Decode | vs serial |
|---|---|---|---|---|
| serial | 1 | 30.7 tok/s | 32.0 ms/tok | 1.00x |
| batched (无图) | 8 | 215.8 | 4.3 ms/tok | ~7x |
| batched (无图) | 28 | 443.1 | 1.9 ms/tok | ~14x |
| batched (图) | 1 | **147.7** | **6.3 ms/tok** | **4.74x** |
| batched (图) | 8 | **688.2** | **1.1 ms/tok** | **21.95x** |
| batched (图) | 16 | **1033.7** | **0.6 ms/tok** | **33.14x** |
| batched (图) | 28 | **1500.4** | **0.4 ms/tok** | **48.10x** |

CUDA Graph 收益（同环境消融）：batch=8 无图 215.8 / 图 688.2（**3.2x**），
batch=28 无图 443.1 / 图 1500.4（**3.4x**）；CPU 提交开销（每步 ~33 次启动）归零。

### 3.3 瓶颈分析（batch=8，v3.0 图路径后 profile）

| 指标 | v2.2 无图 | v3.0 图 | 说明 |
|---|---|---|---|
| 墙钟 | 39.9 ms/步 | ~2.0 ms/tok | CUDA Graph 消除 CPU 提交 |
| GPU 纯 kernel | 16.6 ms/步 | ~0.9 ms/tok | 图内仍是同样 kernel，但零启动间隙 |
| GPU 空等 CPU | ~23.3 ms | ~0 | **CPU 提交瓶颈已消除** |

v2.2 时代 top kernel（每步）：
- `unrolled_elementwise`: 1.55ms × 169（激活/归一化）
- GEMM（q/k/v 投影 + o_proj）: 1.42ms × 84
- `paged_attn_decode_kernel`: 1.14ms × 28（真正 attention ~6.8%）
- `update_kv_batch_kernel`: 0.16ms × 28（Triton K/V 写入，v2.2 新增）

**关键结论**：块表常驻 + Triton update（v2.2）消除 `index_elementwise`（448→0 次），
墙钟 91 → 39.9ms；CUDA Graph（v3.0）再消除 CPU 提交间隙（~23.3ms 空等），
batch=8 decode 墙钟 ~40 → 2ms 量级。剩余瓶颈转向纯 GPU kernel 时间
（权重带宽 0.75ms/步理论下限，当前 batch=28 已 0.4ms/tok < 单请求带宽下限，
批并行已充分摊薄）。

### 3.4 硬件上限估算（当前硬件下的天花板）

```
0.6B bf16 权重 = 1.5 GB；A100 带宽 ≈ 2 TB/s
decode 每步读一遍全部权重 → 理论下限 ≈ 0.75 ms/步（单请求）
当前 batch=28: 0.4 ms/tok（权重分摊后低于单请求下限 → 已达带宽效率区）
下一步上限：权重分区（TP/张量并行）或多卡 → 单请求逼近 0.75ms
```

**B=1 图路径 6.3ms 的构成分解**（提升空间分析）：

| 构成 | 估计 | 说明 |
|---|---|---|
| 权重读（理论下限） | ~0.75ms | 1.5GB / 2TB/s，无法避免 |
| kernel 启动/间隙 | ~1-2ms | 28 层 × ~12 个 kernel ≈ 330 次发射，图内每次 ~1-3µs |
| GEMM 计算 | ~1-2ms | 小 GEMM 切块开销大，cuBLAS 吃不满 |
| norm/rope/attention 杂项 | ~2-3ms | q/k/v 三独立投影、逐层中间量读写 |

→ 距 0.75ms 下限还有 ~8x 空间，按性价比：**kernel 融合（P0）→ INT8 权重（P1）→ TP（P2）**；
量化/TP 对满并发场景收益反而更大（权重读被 batch 摊薄后，剩余是计算/启动开销）。
```

### 3.5 已修复的问题

- `scheduler.py` prefill 补位超编 bug：`min(batch_size, waiting)` 未减 running 已有
  人数 → running 可超 batch_size → decode 切片饿死队尾；改为 `min(batch_size - len(running), waiting)`
- weights.py / norm.py dtype bug（v1.0 修复，见 [历史归档](PERFORMANCE_HISTORY.md)）
- 计时口径：统一真实墙钟（synchronize），废弃 CPU 提交时间
- `reserve_next` 页分配 bug：旧条件 `seq_len%16==0` 在页已存在时仍重复分配（v2.2）
- 块表每层 Python 重建 + HtoD 拷贝（v2.2 改为 GPU 常驻 2D 表 + row_id 行号寻址）

---

