# 学习文档（docs）

十一篇，围绕“从零实现 Qwen3 推理引擎”的**真实代码与实测数据**。每篇可独立阅读，
也可以按下面的路线读。所有文档以中文写作，代码片段来自仓库当前实现。

## 1. 读哪几篇（按目标）

| 目标 | 建议顺序 | 说明 |
|---|---|---|
| 第一次通读 | 01 → 02 → 03 → 04 | 流式 / 前缀缓存 / 调度 / 测试，四篇覆盖一条请求的完整生命周期 |
| 想调性能 | 07 → 04 → 02 / 06 | 先懂指标口径，再看压测与缓存/块池；避免“数字变大但体验变差” |
| 想学量化 | 08 → 09 → 10 → 11 | 08 原理，09 W8A16 显存，10 融合 kernel，11 W8A8/激活量化 |
| 面试复习 | 每篇 §0 + 自测题 + 代码地图 | 重点数字：02 §7.6、07 §2/§6、09 §7 |
| 排查线上问题 | 06 → 02 → 03 → 07 | 块池状态机 → 前缀缓存 → 调度 → 指标，按“状态/命中/排队/观测”顺序 |

## 2. 文档索引

| 序号 | 文档 | 讲什么 | 对应代码 | 状态 |
|---|---|---|---|---|
| 01 | [LEARN_01_STREAMING.md](LEARN_01_STREAMING.md) | SSE 协议、跨线程 token 队列、增量解码、断开取消 | `server.py` | ✅ 已实现 |
| 02 | [LEARN_02_PREFIX_CACHE.md](LEARN_02_PREFIX_CACHE.md) | 块哈希链、ref/链感知 LRU、完全/部分命中、COW、**规格/实测/边界** | `qwen3/prefix_cache.py`、`PagedKVcache.py`、`scheduler.py` | ✅ 已实现 |
| 03 | [LEARN_03_SCHEDULING.md](LEARN_03_SCHEDULING.md) | 状态机、组批、chunked prefill、容量记账 | `qwen3/scheduler.py`、`request.py`、`batch.py` | ✅ 已实现 |
| 04 | [LEARN_04_TESTING_BENCH.md](LEARN_04_TESTING_BENCH.md) | 四层测试、CI、TTFT/TPOT 口径、压测与长稳 | `tests/`、`bench_*.py`、`scripts/` | ✅ 已实现 |
| 05 | [LEARN_05_TRAINING_MONITORING.md](LEARN_05_TRAINING_MONITORING.md) | 训推同机监控：快照接口、JSONL、GRPO 集成 | `qwen3/monitoring.py`、`integrations/` | ✅ 已实现 |
| 06 | [LEARN_06_BLOCK_POOL_STATE_MACHINE.md](LEARN_06_BLOCK_POOL_STATE_MACHINE.md) | 块池四态、ref 计数、COW、淘汰、不变量 | `qwen3/PagedKVcache.py`、`scheduler.py` | ✅ 已实现 |
| 07 | [LEARN_07_BENCHMARK_METRICS.md](LEARN_07_BENCHMARK_METRICS.md) | 压测指标：吞吐/延迟/资源/可靠性/缓存口径与陷阱 | `bench_batched.py`、`bench_server.py`、`monitoring.py` | ✅ 已实现 |
| 08 | [LEARN_08_QUANTIZATION.md](LEARN_08_QUANTIZATION.md) | 量化原理：格式/粒度、W8A16/W4A16/W8A8、GPTQ/AWQ/SmoothQuant、dequant-GEMM、KV INT8 | `qwen3/quant.py`、`weights.py`、`attention.py`、`mlp.py`、`kernels/`（阶段 2 计划） | 📐 原理/设计；阶段 1 已落地 |
| 09 | [LEARN_09_QUANTIZATION_IMPLEMENTATION.md](LEARN_09_QUANTIZATION_IMPLEMENTATION.md) | 量化实现：对称 INT8 per-channel、QuantLinear/QuantEmbedding、tied 共享、CPU 量化、精度门禁与实测 | `qwen3/quant.py`、`weights.py`、`tests/unit/test_quant.py` | ✅ 阶段 1 |
| 10 | [LEARN_10_QUANTIZED_GEMM.md](LEARN_10_QUANTIZED_GEMM.md) | 量化加速：Triton dequant-GEMM、tile/调度策略、微基准与端到端结论 | `qwen3/kernels/dequant_gemm.py`、`scripts/bench_quant_gemm.py` | ✅ 阶段 2 |
| 11 | [LEARN_11_W8A8.md](LEARN_11_W8A8.md) | W8A8：激活 per-token 量化、INT8 Tensor Core、outlier/SmoothQuant、实测 | `qwen3/kernels/w8a8_gemm.py`、`tests/kernels/test_w8a8_gemm.py` | ✅ 阶段 3a |

## 3. 每篇的结构

统一的骨架（05/07/08 也在逐步补齐）：

```text
对应代码 / 关联文档
0. 这篇讲什么（读完能回答的问题）
正文：概念 → 代码逐段 → 为什么这样设计
踩过的坑（真实发生过的）
动手实验（能自己复现/验证）
自测问题
代码地图
```

写作约定：

- **数字必须可追溯**：带模型、硬件、命令或 commit；测速统一用
  `perf_counter + torch.cuda.synchronize` 的墙钟。
- **代码片段来自真实实现**：改动代码时同步文档；过期的“计划”要标出来。
- **不重复造轮子**：同一主题只留一篇主文档，其他位置给链接
  （例如 `PREFIX_CACHE.md` 已并入 LEARN_02）。
- **状态标记**：✅ 已实现 / 📐 设计或原理 / ⏳ 计划。

## 4. 质量检查（2026-12-05）

本次整理做了以下检查：

| 检查项 | 结果 |
|---|---|
| Markdown 本地链接 | 25 个 `.md`，**0 个断链** |
| 测试数量/状态 | 126 个用例（CPU 98 / GPU 28），与 TESTING/LEARN_04 一致 |
| 量化数据 | W8A16 的 `results/quant_*.json` 与 W8A8 的 `results/quant_gemm/*w8a8*` 均已入库，和 README/LEARN_09/10/11 一致 |
| 代码引用 | `quant.py`、`kernels/dequant_gemm.py`、`kernels/w8a8_gemm.py`、`weights.py`、`--quant`、测试文件均存在 |
| 过期表述 | 修正 LEARN_02 头部重复链接、LEARN_08 “100 个测试”、TESTING “e2e 待建”等 |

### 逐篇简评

| 文档 | 强项 | 主要短板 |
|---|---|---|
| 01 流式 | 两个线程 + 队列讲得透，三种结束/取消闭环有真实代码 | 对 SSE 协议本身的背景可再补一点 |
| 02 前缀缓存 | 规格 + 实测 + 边界最完整，完全/部分命中与 COW 讲透 | 716 行偏长，建议配 LEARN_06 一起读 |
| 03 调度 | 状态机、组批、chunked prefill 的“为什么”清楚 | 优先级/抢占未实现，只能讲现状 |
| 04 测试压测 | 四层测试 + 指标口径 + 报告链路完整 | 数字依赖本机环境，换卡要重跑 |
| 05 监控 | 同进程直读 vs HTTP、JSONL 取舍讲清楚 | 篇幅最短，缺真实训练任务截图 |
| 06 块池状态机 | 1012 行，四态/迁移/不变量/COW 最深入 | 初学者容易迷路，先读 02 再看 |
| 07 指标 | 口径与误区（10 条）非常实用 | 缺“同一份 JSON 手算”的完整示例 |
| 08 量化原理 | 从 Roofline 到 GPTQ/AWQ/kernel 设计，覆盖面广 | §4.3 kernel 是设计稿，性能数字是估算 |
| 09 量化实现 | 公式→代码→加载→实测→踩坑，可追溯到 JSON/commit | 只覆盖阶段 1 的显存/精度 |
| 10 量化加速 | 融合 kernel 设计、按层调度、微基准+端到端，结论诚实 | W8A16 仍难全面胜出 BF16 |
| 11 W8A8 | 激活量化/INT8 TC/SmoothQuant 理论+实现+实测 | 8B 贪心 11/16，SmoothQuant 未做 |

> 结论：01/02/03/06 是“机制讲解”的主力，04/07 是“怎么证明”的主力，
> 08/09/10/11 是“量化从原理到 W8A16/W8A8”的连续阅读。整体质量足以作为求职作品集，
> 但 05 偏短、08 的 kernel 章节仍是设计稿，这两处最值得后续补强。

已知缺口（不是错误，是下一步可补的内容）：

- **05 监控篇**相对短；已补“动手实验”，但没有真实训练任务的端到端截图。
- **07 指标篇**的实测数字来自 2026-12-02 的标准重跑；换卡/换负载要重跑。
- **08 原理篇 §4.3** 的 Triton dequant-GEMM 已在 LEARN_10 实现；但 W8A16
  仍难全面胜出 BF16，W8A8/INT8 Tensor Core 还没做。
- **10 量化加速** 的结论是“相对阶段 1 快、相对 BF16 8B 接近”，0.6B 仍慢；
  真正的净加速需要 W8A8 或更优 kernel。
- **02/06** 的块池/前缀缓存数据是历史压测结果；如果改了淘汰/COW 逻辑，
  必须重跑 `tests/unit/test_prefix_cache.py` 与 `bench_batched.py`。
- 性能数字以 [BENCHMARK_STANDARD.md](../BENCHMARK_STANDARD.md) 为唯一口径，
  `BENCHMARK.md` / `BENCHMARK_MULTIMODEL.md` 都是它的切片，学习文档只引用、
  不另造一套口径。

## 5. 维护清单（改代码时）

```bash
# 1. 链接与格式
python - <<'PY'   # 本地链接检查（无输出 = 全部可达）
import os,re
for d,_,fs in os.walk('docs'):
    for f in fs:
        if not f.endswith('.md'): continue
        p=os.path.join(d,f)
        for m in re.finditer(r'\]\(([^)#]+)',open(p,encoding='utf-8').read()):
            t=os.path.normpath(os.path.join(d,m.group(1)))
            if not m.group(1).startswith(('http','#')) and not os.path.exists(t):
                print('BROKEN',p,m.group(1))
PY

# 2. 测试与 lint
ruff check .
pytest -m "not gpu" -q
CUDA_VISIBLE_DEVICES=1 pytest -q      # 共享 GPU 机器

# 3. 文档提到的关键数字
cat results/quant_*.json | head
```

## 6. 配套文档

- [TESTING.md](../TESTING.md)：测试矩阵与复现命令
- [BENCHMARK_STANDARD.md](../BENCHMARK_STANDARD.md)：压测唯一口径（硬件/负载/指标/复现）
- [BENCHMARK.md](../BENCHMARK.md)：0.6B 标准明细（引擎/HTTP/长稳）
- [BENCHMARK_MULTIMODEL.md](../BENCHMARK_MULTIMODEL.md)：多模型标准报告（0.6B~8B）+ 量化补充
- [results/README.md](../results/README.md)：压测数据地图（标准 / legacy 分类）
- [CHANGELOG.md](../CHANGELOG.md)：工程变更记录
- [ENGINE_COMPARISON.md](../ENGINE_COMPARISON.md)：与工业级引擎的差距与路线图
- [PERFORMANCE.md](../PERFORMANCE.md)：当前标准入口 + [历史版本归档](archive/PERFORMANCE_HISTORY.md)
- 归档：[PERFORMANCE_HISTORY.md](archive/PERFORMANCE_HISTORY.md)（v0.1→v3.5）、[ENGINE_PERF_2026-08.md](archive/ENGINE_PERF_2026-08.md)
- [API.md](../API.md)：OpenAI 兼容 API 与 `/metrics`
