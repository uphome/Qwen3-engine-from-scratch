# 学习篇 07：压测指标的含义与解读

> 对应代码：`bench_batched.py`、`bench_server.py`、`server.py`（`/metrics`）、
> `qwen3/monitoring.py`、`scripts/make_bench_report.py`、`scripts/make_multimodel_report.py`
> 关联数据：[BENCHMARK_STANDARD.md](../BENCHMARK_STANDARD.md)（唯一口径）、
> [BENCHMARK.md](../BENCHMARK.md)、[BENCHMARK_MULTIMODEL.md](../BENCHMARK_MULTIMODEL.md)

---

## 0. 先建立框架：压测到底在回答什么

任何推理引擎的压测结果都回答三类问题：

```
① 快不快   → 吞吐（tok/s、QPS）、延迟（TTFT、TPOT、E2E）
② 稳不稳   → 错误率、长稳衰减、显存泄漏、队列积压
③ 贵不贵   → 显存占用、KV 池利用率、单位 token 成本
```

**关键认知**：吞吐和延迟是**一对矛盾**。batch 越大吞吐越高、单请求延迟越差；
batch 越小延迟越低、吞吐越低。看到任何数字都要先问：

> 这个数字是在什么并发/什么输入输出长度/什么口径下测的？

本文按"吞吐 → 延迟 → 资源 → 可靠性 → 缓存 → 口径陷阱"的顺序解释。

---

## 1. 吞吐指标

### 1.1 tok/s（Output Throughput）

**定义**：单位墙钟内生成的**输出 token** 数。

```
tok/s = 总输出 tokens / 总墙钟时间
```

代码：`bench_batched.py` 报告里 `n_tokens / total_s`；
`bench_server.py` 里 `tokens_per_s = n_tokens / wall`。

| 特征 | 说明 |
|---|---|
| 只算输出 | 输入 token（prefill）不计入；长 prompt 会拉低"有效"吞吐 |
| 越高越好 | 离线批处理的核心指标 |
| 受 batch 影响大 | 0.6B：batch=1 161.7 → batch=32 **2205.0** tok/s（32 序列） |
| 受模型大小影响 | 8B batch=32 只有 0.6B 的 ~36%（783.3 vs 2205.0） |

常见误读：

- 用**串行**的 tok/s 和**并发**的 tok/s 直接比（不同负载，不可比）
- 忘记 total_s 含 prefill（短输出时 prefill 占比高，吞吐被拉低）
- 把"输入+输出"都算进 tok/s（应只算输出）

### 1.2 QPS（Requests Per Second）

**定义**：单位时间完成的**请求数**。

```
QPS = 完成请求数 / 墙钟
```

- QPS 高 ≠ tok/s 高：输出很短的请求 QPS 高但 tok/s 低
- 本项目 HTTP 压测（64 输出 token）：0.6B 并发 8 时 QPS 10.78、tok/s 689.6
- 用于容量规划（"每秒能接多少请求"）和成本估算

### 1.3 Prefill / Decode 拆分

引擎压测会分别记录：

```
prefill_ms = 所有 prefill 步总时间
decode_ms  = 所有 decode 步总时间
```

- prefill 是 compute-bound（大 GEMM），decode 是 memory-bound（权重带宽）
- 两者比例决定优化方向：prefill 占比高的负载适合 chunked prefill；
  decode 占比高的负载适合 kernel 融合/量化/TP

---

## 2. 延迟指标（最容易搞错的一类）

### 2.1 TTFT（Time To First Token）

**定义**：从请求"到达"到**第一个生成 token** 的时间。

本项目的 TTFT 有两种**计时视角**，必须区分（负载口径是统一的，见
[BENCHMARK_STANDARD.md](../BENCHMARK_STANDARD.md)）：

| 场景 | 计时起点 | 代码 | 含义 |
|---|---|---|---|
| 引擎压测（离线批到达） | 所有请求**同时到达**（t=0） | `bench_batched.run_batched` 的 `ttfts` | 含**排队时间**（batch 越小排队越长） |
| HTTP 压测（在线并发） | 请求真正发出 | `bench_server` 的流式首帧 | 真实用户视角 |
| 串行（generate） | 上一个请求完成后 | `run_serial` 的 prefill 步时间 | 无排队 |

**为什么引擎压测的 TTFT 会很大**：

32 个请求同时到达、batch=1 时，第 32 个请求要等前 31 个逐个 prefill：
标准口径下 `BENCHMARK.md` 里 batch=1 的 TTFT p50 约 **4.5s**——这是真实的
排队延迟，不是"引擎慢"。

> 所以 `BENCHMARK.md` 顶部专门注明：TTFT 含离线排队，batch 越小越夸张。

**怎么用**：

- 在线服务看 **HTTP 流式 TTFT**（0.6B 并发 8：88.3ms）
- 优化 TTFT：减少排队（更大并发/调度）、chunked prefill、prefix cache
- 不要把不同口径的 TTFT 直接对比

### 2.2 TPOT（Time Per Output Token）

**定义**：decode 阶段**每个输出 token 的平均间隔**（不含首 token）。

```
TPOT ≈ (E2E 延迟 - TTFT) / (输出长度 - 1)
```

- 反映 decode 的"流畅度"：流式输出时用户感受到的 token 间隔
- 与 batch 强相关：batch=32 时每个请求每步只摊到 1/32 的 GPU 时间
- 本项目引擎报告里：`decode_ms / (n_tokens - batch_size)`（去掉每请求首 token）

**注意与 decode ms/tok 的区别**：

| 指标 | 分母 | 是否含首 token/排队 |
|---|---|---|
| decode ms/tok | **总输出 tokens** | 不含 TTFT/排队 |
| TPOT | 总 tokens - 每请求 1 个首 token | 不含 TTFT/排队 |
| E2E 延迟 | 每请求 1 | 含排队 + prefill + decode |

三者数值接近但在短输出时差异明显（首 token 占比大）。

### 2.3 E2E 延迟与分位数

**定义**：单个请求从发出到完整返回的时间。

报告 p50/p95/p99：

- **p50**：中位数，典型用户体验
- **p95**：95% 请求在此之内；长尾的主要观察点
- **p99**：极端尾部（OOM/调度抖动/长请求）
- **平均值**会被长尾拉偏，通常不用

**为什么不能对分位数取平均**：

```
实例 A p50=100ms，实例 B p50=300ms
平均 p50=200ms 是错的（真实合并分布不是这个）
```

多实例时要**分别记录**，或对原始延迟样本合并后重算分位数。

### 2.4 延迟与并发的权衡（本项目实测）

| 并发 | tok/s | TTFT p50 | E2E p50 |
|---:|---:|---:|---:|
| 1 | 126.6 | 43.7 ms | ~484 ms |
| 4 | 384.7 | 86.1 ms | ~664 ms |
| 8 | 689.6 | 88.3 ms | ~739 ms |

- 吞吐随并发上升，但 TTFT/E2E 也上升（排队 + 批内分摊）
- 没有"又高吞吐又低延迟"的配置；要按业务 SLA 选工作点

---

## 3. 资源指标

### 3.1 显存（VRAM）

本项目的显存构成：

```
总显存 ≈ 权重（bf16，2B/param）
       + KV 池（num_blocks × 每块字节）
       + CUDA Graph 图池（buckets × 层数相关）
       + prefill 激活（长 prompt 的中间量，峰值 1-3GB）
       + 框架开销（~1-2GB）
```

实测（权重+图池）：

| 模型 | 显存 |
|---|---:|
| 0.6B | 2.1 GB |
| 1.7B | 4.1 GB |
| 4B | 7.7 GB |
| 8B | 16.0 GB |

**看什么**：`torch.cuda.memory_allocated`（进程级，含训练+推理）与
`max_memory_allocated`（峰值）。降显存优先：KV 池大小（`--kv-ratio`）→
图 bucket 数 → 量化。

### 3.2 KV 池指标

`/metrics` 与 JSON 快照：

| 指标 | 含义 |
|---|---|
| `engine_kv_used_ratio` | 已用物理块 / 总块 |
| `engine_kv_free_blocks` | 空闲块（可分配） |
| `engine_kv_total_blocks` | 总块数 |
| `prefix_cache.cached_blocks` | 缓存保留块（ref=0） |
| `prefix_cache.evictions` | 容量压力下强制淘汰块数 |

**解读**：

- `used_ratio → 1`：新请求开始 503（`Scheduler.add` 拒绝）
- `cached_blocks` 高：prefix cache 生效；`evictions` 增长说明容量紧张
- `free + cached + active == total`（池不变量，测试锁定）

### 3.3 调度指标（背压信号）

| 指标 | 含义 |
|---|---|
| `scheduler.running` | 正在 decode 的请求数（并发度） |
| `scheduler.waiting` | 等待调度的请求数（**持续增长 = 提交过快/调度跟不上**） |
| `scheduler.last_batch_size` | 最近一步的批大小 |
| `scheduler.steps` | 调度步数 |

训练/压测侧可据此做背压：`waiting > 阈值` 时降低提交速率。

---

## 4. 可靠性与长稳

### 4.1 错误率

```
error_rate = 失败请求数 / 总请求数
```

失败来源：

- HTTP 4xx（参数错误）、503（容量不足）、超时
- 推理异常（OOM、kernel 错误）——服务不崩，该请求置错

**看什么**：错误率是否随并发升高（容量瓶颈）、是否有错误样本
（`bench_server` 的 `error_samples`）。

### 4.2 长稳（稳定性）

`bench_server.py --duration N` 每 30s 记录窗口（累计请求/tokens/错误）：

- 每窗口的 tokens 增量应**基本恒定**（无衰减）
- 错误数应保持 0（或稳定低值）
- 显存应回到基线（无泄漏）

本项目 120s（并发 8）：0.6B 1215 请求 / 1.7B 1059 / 4B 712 / 8B 528，
**全部 0 错误**，窗口吞吐无衰减；稳态 tok/s 分别 644.3 / 560.5 / 375.5 / 277.3。

> 更长（30min+）主要抓：显存泄漏、连接泄漏、极端长尾、日志膨胀。

---

## 5. 前缀缓存指标

| 指标 | 含义 |
|---|---|
| `hits_total` | 实际复用命中的请求数 |
| `hit_blocks_total` | 复用的块数 |
| `cached_blocks` | 当前可复用缓存块（ref=0） |
| `capacity_blocks` | 缓存上限（75%） |
| `evictions_total` | 容量压力下强制淘汰块数 |

**命中率**（需要自己算）：

```
命中率 = hits_total / requests_total        # 请求级
块命中率 ≈ hit_blocks_total / (prompt 总块数)  # 块级
```

**解读**：

- 命中率高 → prefill 省算力 → TTFT/吞吐改善（完全命中 8.24x、部分 1.3-1.6x）
- `evictions` 增长 → 缓存被挤掉，后续命中下降（LRU 链断裂风险）
- `cached_blocks` 长期接近 `capacity` → 池容量紧张，考虑调大池

---

## 6. 口径与公平对比（压测最容易踩的坑）

### 6.1 负载口径必须一致

对比两组数字前确认：

| 项 | 说明 |
|---|---|
| 并发模型 | 离线同批到达 vs 在线固定并发 |
| 输入长度分布 | 例如 32-128 与 32-256 的 prefill 成本不同（本项目标准固定 32-128） |
| 输出长度分布 | 16-64 与 32-128 的 decode 成本不同 |
| 采样参数 | greedy vs temperature（影响生成长度） |
| 是否 warmup | 首次 kernel 编译/图捕获会虚高延迟 |
| 是否清缓存 | prefix cache 命中会虚高吞吐（bench 每轮清理） |
| 同一张卡 | 多卡机器要固定 GPU，避免其他任务干扰 |

本项目只用一套标准（[BENCHMARK_STANDARD.md](../BENCHMARK_STANDARD.md)）：

- 32 序列，input 32-128 / output 16-64
- HTTP 每档 16 请求，并发 1/2/4/8，stream + max_tokens=64
- 长稳 120s、并发 8

`BENCHMARK.md`（0.6B 明细）与 `BENCHMARK_MULTIMODEL.md`（四模型）来自同一批
标准 JSON，数字可直接对比。早期更长的负载（input 32-256 / output 32-128）
只保留在 `results/legacy/` 作诊断，不再并列展示。

### 6.2 冷启动噪声

首次跑某个 batch 形状时，Triton kernel 编译/内存池扩展会让 prefill 变慢：

- 实测：0.6B 首次 batch=32 明显偏慢，warmup 后稳定在 2205 tok/s
- 对策：`--warmup`、每档重复 2-3 次取中位数、报告注明单次/多次

### 6.3 吞吐与延迟不能同时优化

| 目标 | 手段 | 代价 |
|---|---|---|
| 高吞吐 | 大 batch、连续批处理、图 | 延迟变差 |
| 低 TTFT | 小 batch、chunked prefill、prefix cache | 吞吐下降 |
| 低 TPOT | kernel 融合/量化/TP | 复杂度/精度 |

---

## 7. 怎么读本项目的 JSON

### 7.1 引擎（`bench_batched --json-out`）

```json
{
  "meta": {"model": "...", "num_seqs": 32, "input_len": [32,128], "output_len": [16,64], "graph": true},
  "results": [
    {"mode": "batched", "batch_size": 8,
     "n_tokens": 1478, "total_s": 2.38,
     "prefill_ms": 900, "decode_ms": 1480,
     "n_prefill_steps": 15, "n_decode_steps": 120,
     "ttfts": [0.7, ...], "latencies": [1.2, ...]}
  ]
}
```

计算：

- 吞吐 = `n_tokens / total_s`
- decode ms/tok = `decode_ms / n_tokens`
- TPOT = `decode_ms / (n_tokens - batch_size)`
- TTFT p50/p95 = `ttfts` 排序取分位（含排队）

### 7.2 HTTP（`bench_server --json-out`）

```json
{"results": [{"concurrency": 8, "ok": 16, "errors": 0, "error_rate": 0.0,
  "qps": 10.78, "tokens_per_s": 689.6,
  "ttft_p50_ms": 88.3, "lat_p50_ms": 739, "lat_p95_ms": 744, "lat_p99_ms": 744}]}
```

- `ttft_*` 是流式首帧时间（真实 TTFT）
- `lat_*` 是端到端延迟（含排队 + prefill + decode + 网络）

### 7.3 实时指标（`/metrics?format=json` / 训练快照）

```json
{"requests": {"total": 1206, "finished": 1206, "failed": 0, "tokens": 77184},
 "scheduler": {"running": 0, "waiting": 0, "steps": 8120},
 "kv": {"used_ratio": 0.42, "free_blocks": 155, "total_blocks": 267},
 "ttft_s": {"p50": 0.081, "p95": 0.121, "count": 1198},
 "prefix_cache": {"hits": 120, "hit_blocks": 1536, "evictions": 0}}
```

训练侧差分：`tokens_per_s = Δtokens / Δuptime`、`error_rate = Δfailed / Δtotal`。

---

## 8. 常见误区清单（10 条）

1. **把包含排队的 TTFT 当成"首包慢"**（引擎压测 batch=1 的 TTFT 约 4.5s 是排队）
2. **用串行吞吐对比并发吞吐**（不同负载）
3. **把 decode ms/tok 和 TPOT 混用**（分母不同）
4. **跨报告直接对比数字**（输入/输出长度不同）
5. **忽略 warmup**（首次 kernel 编译虚高）
6. **单次测量当结论**（批大小切换有噪声，建议重复取中位）
7. **分位数做平均**（多实例时错误）
8. **只看看吞吐不看错误率**（高并发下 503 可能被忽略）
9. **认为吞吐越高越好**（延迟 SLA 可能先崩）
10. **忘记前缀缓存命中会虚高吞吐**（bench 每轮清缓存的原因）

---

## 9. 动手实验

1. **找吞吐拐点**：`bench_server.py --concurrency 1,2,4,8,16 --stream`，
   把 QPS、TTFT p95、错误率画在同一张图，标出“吞吐还在涨但 p95 开始陡增”的点。
2. **流式 vs 非流式**：同一并发下各跑一次，比较 TTFT（首包）与 E2E；
   非流式的“TTFT”其实等于 E2E，不能混用。
3. **前缀缓存对照**：多轮对话负载下，分别关闭/开启前缀缓存
   （清空池 vs 复用），对比 `hit_blocks`、TTFT 与 tok/s，验证收益不是噪声。
4. **制造 503**：把 `--kv-ratio` 调小或把并发拉高，观察 `error_rate` 与
   `kv.used_ratio` 的关系；确认客户端重试不会把失败算成成功。
5. **读 JSON**：用 `jq` 把 `results/multimodel/server_0.6B.json` 的 `results[]`
   摊平，手算一遍 QPS / TPOT / p95，和报告里的数字对上。

---

## 10. 自测问题

1. TTFT 在引擎压测和 HTTP 压测里分别怎么计时？为什么差很多？
2. TPOT 和 decode ms/tok 的分子分母有什么区别？
3. 为什么 p95 比平均值更能反映体验？
4. `kv.used_ratio` 接近 1 时会发生什么？怎么提前发现？
5. `waiting` 持续增长说明什么？训练/压测侧该怎么处理？
6. 为什么引擎 batch=1 的 TTFT（约 4.5s）不能当成在线服务的首包延迟？
7. 前缀缓存命中率怎么算？命中率高一定好吗？
8. 单次 batch=32 的吞吐比其他档低，可能是哪些原因？

---

## 11. 代码地图

| 指标来源 | 位置 |
|---|---|
| 引擎压测（TTFT/TPOT/吞吐/延迟） | `bench_batched.py::run_batched`、`run_serial` |
| HTTP 压测（QPS/TTFT/错误率） | `bench_server.py::summarize`、`run_level` |
| Prometheus 文本指标 | `server.py::render_metrics` |
| JSON 快照（训练监控） | `qwen3/monitoring.py::snapshot` |
| 报告生成（口径说明） | `scripts/make_bench_report.py`、`scripts/make_multimodel_report.py` |
