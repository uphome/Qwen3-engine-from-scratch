# results 数据地图

> 唯一标准见 [BENCHMARK_STANDARD.md](../BENCHMARK_STANDARD.md)。
> 本目录只保留两类数字：**标准数据** 与 **历史/诊断数据（legacy）**，不要混用。

## 标准数据（可直接横向比较）

| 路径 | 内容 | 生成方式 |
|---|---|---|
| `multimodel/summary.json` | 四模型汇总（引擎/HTTP/长稳） | `scripts/bench_multimodel.py` |
| `multimodel/engine_*.json` | 各模型引擎 batch 1→32 | `bench_batched.py`（标准参数） |
| `multimodel/server_*.json` | 各模型 HTTP 并发 1/2/4/8（每档 16 请求） | `bench_server.py` |
| `multimodel/stability_*.json` | 各模型 120s 长稳（并发 8） | `bench_server.py --duration 120` |
| `quant_*.json` | 量化 BF16 vs INT8（显存/PPL/logits/生成） | `scripts/check_quant_accuracy.py` |
| `quant_gemm/*.json` | 阶段 2/3 微基准 + 端到端（W8A16/W8A8、精度） | `scripts/bench_quant_gemm.py`、`bench_batched.py`、`check_quant_accuracy.py` |

报告入口：

- `BENCHMARK.md`：0.6B 标准明细（从 `multimodel/{engine,server,stability}_0.6B.json` 生成）
- `BENCHMARK_MULTIMODEL.md`：四模型标准报告（从 `multimodel/summary.json` 生成）

## 历史 / 诊断数据（禁止横向比较）

`legacy/` 下是不同口径的旧数据，只用于解释历史版本或做单项诊断：

| 文件 | 旧口径 |
|---|---|
| `legacy/2026-11-30/multimodel/` | 2026-11-30 的旧标准四模型数据（已被 2026-12-02 重跑取代） |
| `legacy/2026-11-30/quant_*.json` | 旧量化数据（等待重跑） |
| `legacy/engine_deep.json` / `server_deep.json` / `stability_deep.json` | 0.6B，input 32–256 / output 32–128，HTTP 每档 32 请求 |
| `legacy/engine_1.7b.json` / `engine_4b.json` / `engine_8b.json` | 早期单模型验证 |
| `legacy/engine_qwen3_*.json` | 更早的多模型扫描 |
| `legacy/quant_w8a8_experiments/` | W8A8 prefill/clipping 等失败/对照实验，证据保留，不参与结论 |

这些文件不会再被 README / BENCHMARK* / 学习文档引用为标准数字；
需要引用时请明确写“历史口径”。CHANGELOG 里提到的旧路径已统一移到 `legacy/`。

## 约定

- 新压测一律按 [BENCHMARK_STANDARD.md](../BENCHMARK_STANDARD.md) 的参数跑。
- 单模型调试输出建议放 `results/debug/`，不要覆盖 `multimodel/` 的标准数据。
- 提交前确认报告里没有把 `legacy/` 的数字混进标准表。
