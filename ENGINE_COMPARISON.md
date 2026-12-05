# 引擎对比：当前实现 vs 工业级推理引擎

> 本文件记录本项目（手写 Qwen3 引擎）与工业级推理引擎（vLLM / SGLang 等）
> 的架构与性能差距，**所有差距项即未来的 TODO 工作清单**，作为优化路线图。
> 更新日期: 2026-08-17
> 图例: [ ] = 未开始（TODO） | [x] = 已完成

---

## 0. TODO 总览（未来工作清单）

### 已完成
- [x] Continuous batching 基础（Scheduler + Request + Batch，batch 扫描 1-4）
- [x] prefill 补位超编 bug 修复（scheduler.py）
- [x] 计时口径统一为真实墙钟
- [x] prefill FlashAttention 融合（vLLM 风格 varlen kernel，v2.1）
- [x] 块表 GPU 常驻 + 28 层共享（block_table_2d + seq_lens 常驻张量，v2.2）
- [x] 块表缓存 / 仅申请新页时重建（reserve_next 层循环外预留，v2.2）
- [x] KV 块清零（alloc 复用页清零，zero-initialized KV cache，v2.2）
- [x] K/V 写入合并为 Triton 单 kernel（update_kv_batch_kernel，v2.2）
- [x] batch 16/32 扫描找吞吐拐点（v2.2 后 batch 8/16/28 = 194.6/330.8/513.7 tok/s）
- [x] CUDA Graph decode（GraphRunner 图池，2 的幂 bucket + 哑行占位，v3.0）
- [x] 批路径 decode 跳过 mask/position 构造（Triton 路径本就 None）
- [x] decode 的 cos/sin RoPE 计算移入图（v3.1，预计算表 + 图内查表）
- [x] QKV/MLP 投影融合（v3.2，qkv_proj / gate_up_proj，3→1/2→1 GEMM）
- [x] GPU 内采样（v3.3，batch topk + Triton Gumbel-max，batch=28 采样提速 75x）
- [x] SSE 流式（stream=true，逐 token 推送 + 客户端断开取消）
- [x] `/metrics` 可观测（Prometheus 文本格式，含 TTFT summary）
- [x] 容量不足时强制淘汰缓存（`QWEN3_CACHE_EVICT_ON_DEMAND`，可用性优先）
- [x] 训推同机监控（JSONL 快照 + `/metrics?format=json`）
- [x] 多模型单卡验证（0.6B/1.7B/4B/8B，config 驱动，零代码改动）
- [x] tied embedding 兼容（Qwen3-4B 无 `lm_head.weight`）

### 工程流水线（P0，收益最大）

### 调度层（P1-P2）
- [x] chunked prefill：长 prompt 切片（prefill/decode 交替，短请求 TTFT 2.7x）
- [ ] 优先级调度 + 抢占（短请求优先 / 长请求让步）
- [ ] 精确内存账本 + watermark 水位管理
- [x] prefix caching 阶段 1：块哈希链 + ref/LRU + 完全命中快速路径（TTFT 8.24x）
- [x] prefix caching 阶段 2：部分命中（后缀 prefill + attention 读历史 KV，TTFT 1.3-1.6x @2k）
- [x] prefix caching 阶段 3：链感知 LRU（优先淘汰链尾，避免前缀链被切断）

### Kernel 层（P2-P3）
- [ ] split-K decode kernel（页并行，长上下文 SM 利用率）
- [ ] fp8 KV cache（带宽减半）
- [ ] 算子融合（RMSNorm/RoPE 进 kernel）
- [ ] prefill 写入用 Triton（变长 + 跨页，PagedKVCache.update 仍是 PyTorch）

### 工程层（P3）
- [ ] 换出 (swap)：GPU↔CPU KV 块超卖显存

---

## 1. 当前引擎架构（已实现）

```
┌─────────────────────────────────────────────────────────┐
│  调度层  Scheduler（贪心 + 防饥饿）                        │
│    waiting → prefill 批 → running → decode 批 → finished  │
│    （FIFO 队列，无混批，无优先级）                          │
├─────────────────────────────────────────────────────────┤
│  存储层  PagedKVCache（共享物理池 + GPU 常驻 2D 块表）      │
│    k_buffer: [num_blocks, num_layers, Hkv, block_size, D] │
│    block_table_2d / seq_lens 常驻 GPU，row_id 行槽位寻址   │
│    块按需申请、完成即归还（池复用，复用页清零）             │
├─────────────────────────────────────────────────────────┤
│  计算层  三段式 attention                                  │
│    prefill  → varlen FlashAttention（cu_seqlens 变长）     │
│    decode   → CUDA Graph（GraphRunner 图池，v3.0）          │
│                ├ 图内: Triton decode + Triton update        │
│                └ 图外: reserve/advance/pos/rows（驱动循环） │
│    兜底     → PyTorch 逐页版（CPU/非 bf16）                │
├─────────────────────────────────────────────────────────┤
│  基准     bench.py（真实墙钟）/ bench_batched.py（批扫描）  │
└─────────────────────────────────────────────────────────┘
```

**已具备的工业级骨架**：共享池 + 常驻块表 + 请求级句柄、状态机校验、
防饥饿调度、KV 块归还复用 + 清零、连续批处理（batch_size 可扫）、
prefill 融合 + decode 工程优化（v2.1/v2.2）+ CUDA Graph 图池（v3.0）。

---

## 2. 逐层差距对比

### 2.1 调度层

| 能力 | 当前实现 | vLLM / 工业级 | 影响 |
|---|---|---|---|
| 调度策略 | 贪心 + FIFO | 优先级队列（公平/吞吐可配）+ 抢占 | 长请求可拖死短请求（无抢占） |
| 混批 | ✅ chunked prefill（切片 + 交替；未同批混算） | ✅ chunked prefill：切片与 decode 同批混合 | 交替版 decode 仍有 chunk 步开销 |
| 内存账本 | 只检查 prefill 块数 | 精确的 seq→块映射 + watermark 水位 | 极端负载可能 OOM |
| 前缀复用 | ✅ 完全 + 部分命中（块哈希 + ref/LRU + 后缀 prefill） | ✅ prefix caching：任意前缀块共享 | 长历史收益显著，短历史自动回退 |
| 换出 (swap) | ❌ | ✅ GPU↔CPU KV 块换出 | 无法超卖显存 |
| 批成员 | 固定 batch_size 上限 | 动态：完成即出、到达即进 | 相同（我们也有，但无抢占） |

### 2.2 Kernel 计算层

| 能力 | 当前实现 | vLLM / 工业级 | 影响 |
|---|---|---|---|
| decode kernel | Triton，grid = B×Hkv，页循环串行 | CUDA，split-K 页并行 + warp 级优化 | 长上下文时 SM 利用率低 |
| prefill kernel | varlen FlashAttention（v2.1 融合） | FlashAttention-2/3（更优 tiling） | 已融合，仍有优化空间 |
| CUDA Graph | ✅ GraphRunner 图池，decode 步零 Python 启动（v3.0） | ✅ 整步捕获成图，replay 单次启动 | **已对齐**：decode 墙钟 ~40 → 2ms 量级（batch=8） |
| KV 精度 | bf16 | fp8 KV cache（带宽减半） | 长上下文内存压力 |
| 算子融合 | 无 | RMSNorm/RoPE 融合进 kernel | kernel 启动次数 |
| 块表寻址 | ✅ GPU 常驻 2D 表 + row_id 行号寻址（v2.2） | GPU 常驻块表 / kernel 内寻址 | 已对齐 |

### 2.3 工程层

| 能力 | 当前实现 | vLLM / 工业级 | 影响 |
|---|---|---|---|
| KV 块清零 | ✅ alloc 复用页清零（v2.2） | ✅ zero-initialized KV cache | 已对齐（数据泄漏防护） |
| 精度控制 | bf16 存储 + fp32 累积 | 同款 + fp8 支持 | 相同哲学 ✓ |
| 采样 | ✅ GPU 内采样（v3.3 batch topk + Triton Gumbel-max） | ✅ CUDA kernel 内采样 | 已对齐 |
| 流式输出 | ✅ SSE（stream=true，逐 token + 断开取消） | ✅ SSE | 已对齐 |
| 可观测性 | ✅ `/metrics`（Prometheus，含 TTFT summary） | ✅ Prometheus + Grafana | 基础对齐 |
| 后端 | 单 NVIDIA CUDA | 多后端（ROCm/CPU/FPGA） | 可移植性 |
| 模型支持 | Qwen3 专用 | 全模型族（AutoModel 架构） | 通用性 |

---

## 3. 实测性能

> 当前性能只看唯一口径 [BENCHMARK_STANDARD.md](BENCHMARK_STANDARD.md)；
> v3.0 历史快照（64 序列）已归档到
> [docs/archive/ENGINE_PERF_2026-08.md](docs/archive/ENGINE_PERF_2026-08.md)，
> 归档数字不与标准横向比较。

## 4. 差距根因总结

```
算法层差距（较小）:
  - prefill 无 FlashAttention（已融合 v2.1）
  - decode kernel 无 split-K / warp 优化
  - 无 chunked prefill / prefix caching 部分命中（阶段 1 完全命中已落地）

工程层差距（v3.0 后已基本消除）:
  - ✅ CUDA Graph：decode 步整图捕获，replay 单次启动（v3.0）
  - ✅ decode 批路径 mask/position 构造跳过（Triton 路径本就 None）
  - prefill 的 K/V 写入仍是 PyTorch（decode 已 Triton，prefill 未覆盖）
```

---

## 5. 优化路线图（按性价比排序 = 未来执行顺序）

> 与第 0 节 TODO 清单一一对应，每项完成一个就在两处同时勾选。
> 建议顺序：先 P0 工程流水线（GPU 利用率 42% → 80%+），再 P1 调度，
> 最后 P2/P3 kernel 与高级特性。

| 优先级 | 优化 | 预期收益 | 难度 | 状态 |
|---|---|---|---|---|
| P0 | CUDA Graph 捕获 decode 步 | 39.9 → 2ms/步（~20 倍，已落地） | 高 | [x] |
| P0 | decode 跳过 mask/position 构造 | 砍掉无用 kernel | 低 | [x] |
| P0 | decode 的 cos/sin 移入图 | 省每步 rotary_emb / copy_ | 低 | [x] |
| P0 | QKV/MLP 投影融合（3→1 kernel） | decode 每 token +4.6%~6.0% | 中 | [x] |
| P1 | prefill K/V 写入 Triton（变长+跨页） | 消除 PyTorch scatter | 中 | [ ] |
| P1 | prefix caching 阶段 1（完全命中） | TTFT 54.8 → 6.7ms（8.24x） | 中 | [x] |
| P1 | prefix caching 阶段 2（部分命中） | 多轮对话：历史前缀复用（59.5→45.6ms） | 高 | [x] |
| P1 | SSE 流式输出 + 断开取消 | OpenAI 兼容 + TTFT 可测 | 中 | [x] |
| P1 | `/metrics` 可观测性 | Prometheus 指标（含 TTFT） | 低 | [x] |
| P1 | 权重 INT8 量化 | 带宽需求减半（0.75 → 0.4ms 下限） | 高 | [~] 阶段 1/2/3a 完成：W8A16 显存 + 融合 kernel + W8A8 decode（[LEARN_11](docs/LEARN_11_W8A8.md)）；8B W8A8 1.07x BF16，SmoothQuant 待做 |
| P2 | split-K decode kernel | 长上下文 decode 提速 | 中 | [ ] |
| P2 | chunked prefill | 长 prompt 切片，短请求 TTFT 2.7x | 高 | [x] |
| P2 | 优先级调度 + 抢占 | 短请求不饿死 | 中 | [ ] |
| P2 | TP 张量并行 | 权重分卡带宽×N；B=1 通信占比高，大 batch 收益大 | 高 | [ ] |
| P3 | fp8 KV cache | 带宽减半 | 中 | [ ] |
| P3 | 采样进 GPU kernel | batch=28 采样 18.7 → 0.25 ms/step | 中 | [x] |
| P3 | 换出 (swap) | 显存超卖 | 高 | [ ] |

（已完成项见第 0 节：块表常驻 / 块表缓存 / KV 清零 / 吞吐拐点扫描 /
prefill FlashAttention / Triton K/V 写入 / CUDA Graph——v2.1/v2.2/v3.0
均已落地。）

---

## 6. 一句话定位

**当前引擎 = 结构完整的 continuous batching 教学引擎**：调度器、共享池、
GPU 常驻块表、Triton kernel（decode + prefill flash + K/V 写入）、批处理
全部到位且功能正确；v2.1/v2.2 已把 prefill 融合、块表常驻、KV 清零落地，
decode 墙钟从 91ms 降到 39.9ms。剩余差距集中在
**CUDA Graph（CPU 提交瓶颈）** 与**高级调度（混批 / 前缀复用 / 抢占）**。
GPU 算力用到约 42%，优化空间明确——**第 0 节 TODO 清单就是接下来的工作路线**。
