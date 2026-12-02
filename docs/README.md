# 学习文档（docs）

结合代码讲清楚九个核心机制。建议按顺序读，每篇都可以独立阅读。

| 序号 | 文档 | 讲什么 | 对应代码 |
|---|---|---|---|
| 01 | [LEARN_01_STREAMING.md](LEARN_01_STREAMING.md) | SSE 协议、跨线程 token 队列、增量解码、断开取消 | `server.py` |
| 02 | [LEARN_02_PREFIX_CACHE.md](LEARN_02_PREFIX_CACHE.md) | 块哈希链、ref/链感知 LRU、完全/部分命中、COW、**规格/实测/边界** | `qwen3/prefix_cache.py`、`PagedKVcache.py`、`scheduler.py` |
| 03 | [LEARN_03_SCHEDULING.md](LEARN_03_SCHEDULING.md) | 状态机、组批、chunked prefill、容量记账 | `qwen3/scheduler.py`、`request.py`、`batch.py` |
| 04 | [LEARN_04_TESTING_BENCH.md](LEARN_04_TESTING_BENCH.md) | 四层测试、CI、TTFT/TPOT 口径、压测与长稳 | `tests/`、`bench_*.py`、`scripts/` |
| 05 | [LEARN_05_TRAINING_MONITORING.md](LEARN_05_TRAINING_MONITORING.md) | 训推同机监控：快照接口、JSONL、GRPO 集成 | `qwen3/monitoring.py`、`integrations/` |
| 06 | [LEARN_06_BLOCK_POOL_STATE_MACHINE.md](LEARN_06_BLOCK_POOL_STATE_MACHINE.md) | 块池四态、ref 计数、COW、淘汰、不变量 | `qwen3/PagedKVcache.py`、`scheduler.py` |
| 07 | [LEARN_07_BENCHMARK_METRICS.md](LEARN_07_BENCHMARK_METRICS.md) | 压测指标：吞吐/延迟/资源/可靠性/缓存口径与陷阱 | `bench_batched.py`、`bench_server.py`、`monitoring.py` |
| 08 | [LEARN_08_QUANTIZATION.md](LEARN_08_QUANTIZATION.md) | 量化原理：格式/粒度、W8A16/W4A16/W8A8、GPTQ/AWQ/SmoothQuant、dequant-GEMM、KV INT8 | `qwen3/weights.py`、`attention.py`、`mlp.py`、`kernels/`（计划） |
| 09 | [LEARN_09_QUANTIZATION_IMPLEMENTATION.md](LEARN_09_QUANTIZATION_IMPLEMENTATION.md) | 量化实现：对称 INT8 per-channel、QuantLinear/QuantEmbedding、tied 共享、CPU 量化、精度门禁与实测 | `qwen3/quant.py`、`weights.py`、`tests/unit/test_quant.py` |

每篇的结构：**概念 → 代码逐段 → 为什么这样设计 → 踩过的坑 → 动手实验 → 自测问题**。

相关文档：

- [TESTING.md](../TESTING.md)：测试矩阵与复现命令
- [BENCHMARK.md](../BENCHMARK.md)：0.6B 深度压测报告
- [BENCHMARK_MULTIMODEL.md](../BENCHMARK_MULTIMODEL.md)：多模型完整压测（0.6B~8B）
- [CHANGELOG.md](../CHANGELOG.md)：工程变更记录
- [ENGINE_COMPARISON.md](../ENGINE_COMPARISON.md)：与工业级引擎的差距与路线图
- [PERFORMANCE.md](../PERFORMANCE.md)：版本性能演进（v0.1 → v3.4）
