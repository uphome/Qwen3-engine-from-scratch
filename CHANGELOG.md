# 更新记录（CHANGELOG）

本文件记录工程侧的重大变更（功能 / 测试 / 工程规范）。
当前性能标准见 [BENCHMARK_STANDARD.md](BENCHMARK_STANDARD.md)；
历史版本演进见 [docs/archive/PERFORMANCE_HISTORY.md](docs/archive/PERFORMANCE_HISTORY.md)，
架构差距见 [ENGINE_COMPARISON.md](ENGINE_COMPARISON.md)。

---

## 2026-12-05 — 量化阶段 3a：W8A8（激活 per-token + INT8 GEMM）

- 新增 `qwen3/kernels/w8a8_gemm.py`：Triton per-token 激活量化 +
  `torch._int_mm`（cuBLASLt INT8）GEMM；输出按 `s_x[m]*s_w[n]` 反量化
- `--quant w8a8`：decode 走 W8A8；prefill 和 lm_head 保持 W8A16
  （W8A8 prefill 会让 KV 带误差、8B 贪心崩到 1/16；lm_head 对 logits 最敏感）
- `QWEN3_W8A8_SCOPE=ffn`：只让 FFN 走 W8A8，8B 精度 16/16，但速度退回
- 实测（decode ms/tok，A100）：
  - 8B：BF16 16.75 → W8A8 **15.63（1.07x）**；阶段2 18.29
  - 0.6B：BF16 5.37 → W8A8 7.50（仍慢，小 GEMM 开销）
  - 8B W8A8 all 贪心 11/16；FFN-only 16/16
- 文档：`docs/LEARN_11_W8A8.md`（激活量化/INT8 TC/outlier/SmoothQuant/实测）；
  LEARN_08/09/10、docs 索引、README、TESTING、ENGINE_COMPARISON 同步
- 测试：`tests/kernels/test_w8a8_gemm.py`（9 个 GPU 用例），全量 126
- 下一步：SmoothQuant（校准 + 逐通道平滑），目标 8B 16/16 且保持 1.05x+

---

## 2026-12-05 — 量化阶段 2：Triton dequant-GEMM

- 新增 `qwen3/kernels/dequant_gemm.py`：INT8 权重在 Triton 寄存器内反量化，
  直接做 BF16 `tl.dot`，不再生成临时 BF16 权重
- `QuantLinear` 增加 decode 调度：序列维 S==1 且权重大小达到阈值时走融合
  kernel；prefill/CPU/小层回退阶段 1；`QWEN3_QUANT_GEMM=pytorch` 可强制回退
- 测试：`tests/kernels/test_dequant_gemm.py`（8 个 GPU 用例）；全量 117 个
  （CPU 98 / GPU 19）
- 微基准 `scripts/bench_quant_gemm.py` + 端到端 `bench_batched --quant int8`：
  - 相对阶段 1：8B decode **4.5~4.8x**，0.6B 1.1~1.15x；
  - 相对 BF16：8B decode 0.86~0.92x（接近），0.6B 0.57~0.64x；
  - lm_head 8B 融合后 **1.43x** 于 BF16；
  - 结论：W8A16 净收益仍是显存，全面加速需 W8A8/INT8 Tensor Core
- 文档：`docs/LEARN_10_QUANTIZED_GEMM.md`（设计/调度/微基准/端到端/踩坑）；
  LEARN_08/09、docs 索引、README、TESTING、ENGINE_COMPARISON 同步

---

## 2026-12-02 — 统一压测标准

- 新增 `BENCHMARK_STANDARD.md`：硬件/负载/指标/复现的唯一口径
  - 引擎：32 序列，input 32–128 / output 16–64，batch 1/2/4/8/16/32
  - HTTP：每档 16 请求，并发 1/2/4/8，stream，max_tokens=64
  - 长稳：120s，并发 8
- `BENCHMARK.md` 改为标准口径下的 0.6B 明细（由
  `results/multimodel/{engine,server,stability}_0.6B.json` 生成），
  与 `BENCHMARK_MULTIMODEL.md` 可直接对比
- README 删除“两套口径并列”的表，全部改用标准数据；0.6B 明细更新为
  b=1/2/4/8/16/32，HTTP 梯度改为每档 16 请求
- TESTING / LEARN_04 / LEARN_07 同步标准参数、复现命令与“唯一口径”说明；
  早期长负载（input 32–256 / output 32–128）只留作历史诊断
- **数据重跑**：2026-12-02 22:06 GPU2 空闲后，按标准重跑四模型
  （0.6B/1.7B/4B/8B）；旧 2026-11-30 数据整体移到
  `results/legacy/2026-11-30/`，主文档不再引用
- 量化同日重跑：`results/quant_*.json` 更新为 2026-12-02 数据
- 长稳指标改为**稳态 tok/s**（120s 窗口内 token / 120s，排空 drain 不计），
  避免 30s drain 把吞吐稀释 ~20%；`bench_server.py` 输出
  `steady_tok_s` / `drain_s`，报告脚本同步
- 报告生成脚本同步标准头（`make_bench_report.py`）与量化节
  （`make_multimodel_report.py`），重新生成不会丢口径说明
- 数据分层：`results/legacy/` 收纳旧口径 JSON；新增 `results/README.md`
  数据地图；单模型调试输出改到 `results/debug/`
- `BENCHMARK_STANDARD.md` 增加「文档中的数据分类」：标准 / 专项 / 历史 / 原始，
  明确只有标准类可横向比较

---

## 2026-12-02 — README 补充压测数据

- README 新增「压测数据」：多模型引擎吞吐（b=1/4/8/16/32）、
  HTTP 并发 8（QPS/tok/s/TTFT）、120s 长稳、0.6B 深度（batch 1~28 的
  TTFT/TPOT/decode）、0.6B HTTP 并发梯度（1/2/4/8）
- 数据来自既有 `results/*.json` 与 `BENCHMARK.md` /
  `BENCHMARK_MULTIMODEL.md`，标明两套负载口径不可直接混比
- `## Benchmark` 命令段改名「压测命令」，与「压测数据」分开

---

## 2026-12-02 — 学习文档整理与质量检查

- `docs/README.md` 重写为**索引 + 阅读路线 + 文档约定 + 质量检查/逐篇简评**，
  明确 9 篇的状态（✅ 已实现 / 📐 设计）与已知缺口
- 统一文档头：LEARN_09 改为“学习篇 09”，补“对应代码 / 关联文档”；
  LEARN_08 补对应代码与阶段状态
- 补齐 05/07/08 缺失的「动手实验」小节；修正 LEARN_02 头部重复链接、
  05/07/08 的章节编号
- 同步测试/状态：LEARN_08 “100 个测试” → 109；TESTING 的 e2e “待建”
  → `tests/e2e/`，补量化测试命令与 `check_quant_accuracy.py`；
  LEARN_04 增加量化测试小节与共享 GPU 提示
- 补量化数据入口：README 量化摘要、`BENCHMARK_MULTIMODEL.md` §6、
  `PERFORMANCE.md` v3.5（显存/精度，不含吞吐收益）
- 校验：19 个 Markdown、0 个本地断链；`ruff` 通过；CPU 98 passed；
  全量 109 passed（`CUDA_VISIBLE_DEVICES=1`）

---

## 2026-12-02 — 量化阶段 1：INT8 per-channel 权重（W8A16）

- 新增 `qwen3/quant.py`：对称 INT8 per-channel 量化
  （`[-127,127]` + FP16 scale）、`QuantWeight` / `QuantLinear` /
  `QuantEmbedding`、tied embedding 共享一份量化权重、`quantize_model()`
- 加载链路：`load_weights_from_safetensors` / `load_weights_from_hf`
  支持 `quant="int8"`；权重统一在 CPU 上组装、加载后再整体搬到 GPU
  （非量化路径也改为如此，避免 8B 的 "state_dict + 模型" 双份显存峰值）
- CLI：`main.py` / `server.py` / `bench.py` / `bench_batched.py`
  新增 `--quant {none,int8}`（默认 none，旧基线与测试不变）
- 测试：`tests/unit/test_quant.py`（8 个 CPU 用例）+
  `tests/model/test_quant_accuracy.py`（GPU 精度门禁）；CPU 98 passed
- 新增 `scripts/check_quant_accuracy.py`：BF16 vs INT8 的显存、PPL、
  logits（cosine/top-k/KL）、贪心生成一致性对比，输出 JSON
- 0.6B 实测（GPU1）：常驻显存 1156.9 → 589.4 MiB（0.51x），
  PPL 比 0.995，logits cosine 0.99915，贪心 16/16 一致；
  prefill 1.09x（阶段 1 反量化开销，符合预期）
- 全模型矩阵（0.6B/1.7B/4B/8B）：显存均 0.50~0.51x，PPL 比 0.991~1.007，
  cosine ≥ 0.99915，top-1/top-5 100%，贪心生成 16/16（4B 15/16）
- 冒烟：0.6B `--quant int8` 可正常捕获 CUDA Graph（bucket 1/2），
  并通过 `server.py --quant int8` 的 `/v1/chat/completions`
- 文档：`docs/LEARN_09_QUANTIZATION_IMPLEMENTATION.md`（实现篇）；
  LEARN_08 阶段 1 标记完成；README / docs 索引 / ENGINE_COMPARISON 同步
- 阶段 2（Triton dequant-GEMM）待做

---

## 2026-12-02 — 新增量化原理篇（LEARN_08）

- `docs/LEARN_08_QUANTIZATION.md`：量化原理/设计篇——Roofline 与显存账、
  数值格式、scale/粒度、W8A16/W4A16/W8A8、GPTQ/AWQ/SmoothQuant/LLM.int8()、
  Triton dequant-GEMM、KV INT8、评估门禁与分阶段落地方案
- docs 索引（8 篇）/README 文档入口同步；ENGINE_COMPARISON 路线图 P1 更新为
  “原理/设计完成，实现待做”
- 阶段 0（原理/设计）完成；阶段 1（INT8 per-channel）起待实现

---

## 2026-11-27 — 文档：补充 LRU 顺序与淘汰语义

- `docs/LEARN_06_BLOCK_POOL_STATE_MACHINE.md` §8.1.1：
  `_cached_lru` 头旧尾新、match 移出、最后释放回尾；
  淘汰是“最旧的可淘汰叶节点”，不是全局最旧；`clear_prefix_cache()` 例外
- `docs/LEARN_02_PREFIX_CACHE.md` §3.5、`PREFIX_CACHE.md` §2.2/§6：
  摘要与交叉链接同步

---

## 2026-11-27 — 块池四态查询接口与注释对齐

- 新增 `KVCachePool.block_state(block_id)`：只读派生
  `BLOCK_FREE / BLOCK_OWNED / BLOCK_SHARED / BLOCK_CACHED`
  （不新增存储字段，避免多份真相不一致）
- 新增常量 `BLOCK_*`；`alloc/match/release/evict` 的注释与 docstring
  统一为四态描述
- 测试：`tests/unit/test_kv_pool.py::test_block_state_reports_four_runtime_states`
  构造四态共存并验证互斥/覆盖
- 文档：LEARN_06 增加 `block_state()` 与检查器说明；TESTING 用例数同步

---

## 2026-11-27 — 文档：块池运行时四态模型

- 把 `active` 拆成两个运行时状态：
  `OWNED`（ref>0，未进 `_prefix_index`，不可共享）与
  `SHARED`（ref>0，已进索引，可被其他请求命中/共享）
- 四态为 `FREE / OWNED / SHARED / CACHED`；补充迁移规则：
  没有 OWNED→SHARED 直达、SHARED 在 ref>0 时自迁移
- `docs/LEARN_06` 的不变量/`check_pool`/实验改为四态；
  LEARN_02、PREFIX_CACHE、docs 索引同步

---

## 2026-11-27 — 修复 COW/回滚释放导致父链退化

- `KVCachePool.release_block` 的 `existing == block_id` 分支不再用调用方
  `parent_hash`（COW/回滚默认 0）覆盖已登记父链；只恢复 LRU
- 新增回归测试：`tests/unit/test_prefix_cache.py::test_cow_release_keeps_parent_chain`
- `docs/LEARN_06_BLOCK_POOL_STATE_MACHINE.md` 记录该踩坑

---

## 2026-11-27 — 学习文档 06：KV 块池状态机

- `docs/LEARN_06_BLOCK_POOL_STATE_MACHINE.md`：块表 vs 状态机、2×2 三态模型、
  `alloc/match/release/evict` 全部迁移、COW/共享/容量淘汰、行槽位、
  不变量检查器、动手实验与自测题
- `docs/README.md` 索引、README 文档入口、LEARN_02 交叉链接同步

---

## 2026-11-30 — 新增《压测指标的含义与解读》（LEARN_07）

- `docs/LEARN_07_BENCHMARK_METRICS.md`：吞吐/延迟/资源/可靠性/缓存指标定义、
  计算方式、口径（离线排队 vs 在线并发）、常见误区与 JSON 解读
- 结合本项目实测数据（0.6B~8B、TTFT/TPOT、长稳、前缀缓存）
- docs 索引/README 同步（学习文档 7 篇）

---

## 2026-11-30 — 合并 PREFIX_CACHE.md 到学习文档

- `PREFIX_CACHE.md` 与 `docs/LEARN_02` 重复度过高：规格/实测/指标/边界/路线图/
  vLLM 对比并入 LEARN_02 §7.6，删除原文件
- 更新引用（README 能力列表/文档索引、docs 索引）；测试表补 `test_cache_eviction`

---

## 2026-11-30 — 文档一致性整理

- README 多模型表统一为 **32 序列口径**（与 BENCHMARK_MULTIMODEL 一致，去掉 16 序列重复数字）
- BENCHMARK.md 顶部注明"0.6B 深度报告 + 与多模型报告口径不可直接对比"
- TESTING.md：标题去掉过期的 W1、补 `test_tied_embedding`（3）、标注总数（100：CPU 90/GPU 10）
- API.md / LEARN_05：JSON 快照示例补 `prefix_cache.evictions`
- PERFORMANCE.md：版本表补 v3.4（工程化代际）、2.2 表标注历史口径并指向 BENCHMARK*
- ENGINE_COMPARISON.md：补 4 项完成（容量淘汰/监控/多模型/tied）、3.x 数据标注历史快照
- README 结构补 monitoring/integrations/docs/BENCHMARK_MULTIMODEL；docs 索引补链接
- LEARN_04 参考数字更新为最新多模型口径；LEARN_02 与 LEARN_06 互链

---

## 2026-11-30 — 多模型完整压测（引擎 / HTTP / 长稳，统一 GPU2）

- 新增 `scripts/bench_multimodel.py`：一键编排 4 个模型的
  ① 引擎 32 序列 batch 1→32 扫描 ② HTTP 并发 1/2/4/8（流式 TTFT）
  ③ 120s 长稳（并发 8）
- 新增 `scripts/make_multimodel_report.py` → `BENCHMARK_MULTIMODEL.md`
- 结果（全部 0 错误）：
  · 引擎 batch=32：0.6B **2168** / 1.7B **1891** / 4B **1154** / 8B **836** tok/s
  · HTTP 并发 8：0.6B **615.1** / 1.7B **505.7** / 4B **373.4** / 8B **275.1** tok/s
  · 长稳 120s：0.6B 1208 / 1.7B 1040 / 4B 704 / 8B 544 请求，0 错误
- 修正一次冷启动噪声（0.6B 首次 batch=32 的 prefill 327ms → 重跑 171ms）
- 原始数据：`results/multimodel/*.json`

---

## 2026-11-30 — 多模型单卡验证（0.6B / 1.7B / 4B / 8B，统一 GPU2）

- 同一套引擎、同一负载口径（16 序列，batch 1/2/4/8）跑通 4 个尺寸
- batch=8 吞吐：0.6B **694.4** / 1.7B **619.5** / 4B **403.8** / 8B **271.9** tok/s
- 单请求 decode（图）：5.4 / 7.3 / 11.9 / 16.8 ms/tok
- 显存（权重+图池）：2.1 / 4.1 / 7.7 / 16.0 GB
- 8B 加载 ~136s（5 个分片、CPU 内存/磁盘瓶颈，可后续优化流式加载）
- 原始数据：`results/engine_qwen3_{0.6B,1.7B,4B,8B}.json`
- README 增加"多模型单卡验证"表

---

## 2026-11-27 — Qwen3-4B 验证 + tied embedding 修复

- **发现兼容性 bug**：Qwen3-4B 的 `tie_word_embeddings=True`，HF 权重里没有
  `lm_head.weight`；旧代码会让 lm_head 保持随机初始化（输出错误）
- 修复：
  · `Qwen3ForCausalLM`：tied 时 `lm_head.weight = embed_tokens.weight`（共享参数）
  · `load_weights_from_safetensors`：用 embed 引用补齐 lm_head，避免 missing 警告
  · 顺带省 778MB 显存（4B 的 vocab×hidden 权重）
- 测试：`tests/unit/test_tied_embedding.py`（3）：共享 Parameter / 独立对照 / logits 手工核对
- 4B 实测（36 层 / hidden 2560 / 32 heads / 8 KV heads）：
  · 加载 19.4s，显存 7.7GB（修复前 8.5GB）
  · 图 decode **12.8 ms/tok**；batch=8 **399.7 tok/s**
  · 真实文本输出正常（"你好，我叫通义千问…"）
  · 数据：`results/engine_4b.json`

---

## 2026-11-27 — Qwen3-1.7B 单卡验证（config 驱动，零代码改动）

- 同一套引擎直接跑 `Qwen3-1.7B`（28 层 / hidden 2048 / 16 heads / 8 KV heads）
- 权重加载 7.3s，显存 4.1GB；图池捕获正常
- 单请求 decode：图路径 **7.8 ms/tok**（无图 41.4）
- 批处理（16 序列，batch 1/2/4/8）：**615.5 tok/s @batch=8**（0.6B 为 683）
- 原始数据：`results/engine_1.7b.json`
- `scripts/download_model.sh`：支持 `PYTHON` 指定解释器；README 补镜像用法

---

## 2026-11-27 — 容量不足时强制淘汰缓存（可用性优先）

- `KVCachePool.evict_cache_for(n)`：容量压力下按链感知淘汰 ref=0 缓存块
- `Scheduler._ensure_capacity`：容量不足时先淘汰再重试分配；
  `QWEN3_CACHE_EVICT_ON_DEMAND=0` 可退回"直接拒绝"（可预测性优先）
- 指标：`engine_prefix_cache_evictions_total` / JSON 快照 `prefix_cache.evictions`
- 测试：`tests/unit/test_cache_eviction.py`（6）
- 文档：PREFIX_CACHE / LEARN_02 / API / TESTING

---

## 2026-11-27 — 训推同机监控接口

- 新增 `qwen3/monitoring.py`：`snapshot` / `append_snapshot` / `write_snapshot`
  - 同进程训练（GRPO）每个 step 采集一次引擎状态，JSONL 追加落盘
  - 字段：requests / scheduler / kv / ttft / prefix_cache / gpu
  - 与 `/metrics` 文本同口径（TTFT nearest 分位数）
- `GET /metrics?format=json`：外部进程直接拿到同样结构的 JSON
- `integrations/grpo_example.py`：可运行的训练侧示例（fake engine 生成 JSONL）
- `tests/unit/test_monitor.py`（5）：结构、JSONL、分位口径、duck typing
- 文档：`docs/LEARN_05_TRAINING_MONITORING.md`；API/README/TESTING 同步

---

## 2026-11-25 — 学习文档（4 篇）

- `docs/LEARN_01_STREAMING.md`：SSE 协议、跨线程 token 队列、增量解码、断开取消
- `docs/LEARN_02_PREFIX_CACHE.md`：块哈希链、ref/链感知 LRU、完全/部分命中、COW
- `docs/LEARN_03_SCHEDULING.md`：状态机、组批、chunked prefill、容量记账
- `docs/LEARN_04_TESTING_BENCH.md`：四层测试、CI、TTFT/TPOT 口径、压测与长稳
- 每篇：概念 → 代码逐段 → 设计取舍 → 踩坑复盘 → 动手实验 → 自测问题
- `docs/README.md` 索引；README 增加文档入口

---

## 2026-11-25 — 功能补齐：流式增量解码 / 链感知 LRU / chunked prefill

### HTTP 流式增量解码

- 之前每 token 对**累计 ids** 全量 decode（O(n²)）；改为只 decode 未输出 token
- BPE 跨 token 的 UTF-8 字节：decode 出现 U+FFFD 时暂存，待补齐再输出
  （e2e 断言无替换字符）；8 token 上限防异常卡死

### 前缀缓存：链感知 LRU

- 淘汰时优先选**叶节点**（无子块），避免淘汰链头后整条前缀无法命中
- 维护 `hash -> 子块集合 / 块 -> 父 hash`；测试：A→B→C 链 + 无关块、
  上限 3 时淘汰 C，保留 A/B（命中 2 块而非 0）

### chunked prefill（长 prompt 切片）

- `Scheduler(chunk_size=512)`（`QWEN3_CHUNK_SIZE` 可调，0 = 关闭）
- 长 prompt 分多个调度步 prefill，**prefill chunk 与 decode 交替**，
  长 prefill 不再让已运行请求停顿整段
- 中间 chunk 不采样（避免伪 token）；TTFT 只在最后一个 chunk 记录
- 复用阶段 2 的 paged prefill（chunk 读历史 KV）+ position offset
- 实测（2048 长 prompt + 短请求并发，禁用前缀缓存隔离）：
  · 短请求 TTFT **182.5 → 66.9ms（2.73x）**
  · 短请求完成时间 382 → 413ms（0.92x，decode 与 chunk 交替的权衡）
  · 长请求 TTFT 182 → 239ms（0.76x，chunk 间插入 decode）
  · 输出与整段 prefill 完全一致（测试覆盖）

---

## 2026-11-25 — 压测体系（引擎 / HTTP / 长稳 / 报告）

### 新增

- `bench_batched.py`：TTFT（含离线排队，注明口径）、TPOT、`--json-out`、
  `--batch-sizes`（按梯度而非全扫描）；每轮 run 前清空前缀缓存（防污染）；
  修复 `--batch-sizes` 未参与池容量计算导致的 OOM
- `bench_server.py`：HTTP 压测（零依赖）
  - 并发梯度、QPS、tok/s、流式精确 TTFT、端到端延迟、错误率
  - 长稳模式（`--duration` + 每 30s 窗口统计，逐请求实时上报）
- `scripts/make_bench_report.py`：JSON → `BENCHMARK.md` + 曲线图（matplotlib）
- `BENCHMARK.md`：首次完整报告（引擎/HTTP/长稳 + 5 张图）
  - 引擎 32 序列：batch=28 **1592.8 tok/s**、TTFT p50 167.8ms、TPOT 0.51ms
  - HTTP 并发 1→8：131.8 → **668.5 tok/s**，0 错误，TTFT 42.7 → 88.1ms
  - 长稳 120s（并发 8）：**1206 请求 0 错误**、514 tok/s、窗口吞吐无衰减

---

## 2026-11-24 — 工程化：测试地基 + /metrics + SSE 流式

### 新增：前缀缓存（Prefix Cache，阶段 1+2：完全 / 部分命中）

- 块哈希链（`qwen3/prefix_cache.py`）：`h_i = blake2b(h_{i-1}, tokens[块])`
- 块池状态机：引用计数 + 缓存块（ref=0 保留 K/V）+ LRU 淘汰
- 完全命中快速路径：块对齐且全部命中 → 跳过 prefill，直接 decode
- COW 最后一个块（重算 prompt 末 token 的 logits，不写共享块）
- 实测（0.6B / 256-token prompt）：TTFT **54.8ms → 6.7ms（8.24x）**，输出一致
- 指标：`engine_prefix_cache_*`（命中数 / 复用块 / 缓存占用）
- 文档：`PREFIX_CACHE.md`（已并入 `docs/LEARN_02_PREFIX_CACHE.md`）；测试：`tests/unit/test_prefix_cache.py`（8）
#### 阶段 2：部分命中（多轮对话）

- 最长前缀匹配（`match_prefix_partial`）：复用前 N 个完整块
- `Request.prefill_offset` + `Batch` 只送未命中后缀（position_ids 带偏移）
- attention 历史路径：`paged_attention_prefill_from_history`（q=后缀，KV=历史+后缀，
  因果 mask 按全局位置）；`get_kv_all` 层前一次性 gather 历史（消除逐层小算子）
- 短历史回退：`QWEN3_PREFIX_PARTIAL_MIN`（默认 1024）以下走全量 prefill
  （实测交叉点 ~1k tokens，避免负收益）
- flash varlen kernel 支持 q/kv 长度分离（`cu_seqlens_k` + causal offset），
  历史路径 Triton 实现已就绪并通过数值测试（阶段 3 切换）
- 容量记账：命中块从新块需求扣除；完全命中 COW 私有块计新块；
  `Scheduler.add` 接收 `reserved_blocks` 防批内超卖

实测（0.6B，2048 前缀 + 16 后缀）：TTFT 59.8 → 40.1ms（1.49x）；
sweep 交叉点：hist 1024 = 1.04x，hist 2048 = 1.57x。
已知：bf16 下部分命中与全量 prefill 可能有个别贪心 token 翻转（数值差异）；
CPU fp32 精确测试 max diff < 1e-4。

### 阶段 2 代码审查修复

- **bench_batched 缓存污染**：同一组 prompt 在 batch 扫描中会命中上一轮缓存，
  吞吐数据失真；每轮 `run_batched` 前 `pool.clear_prefix_cache()`
- `clear_prefix_cache` 修复：清空时必须同时从 LRU 移除（否则块重复计数，
  池不变量 `free+cached+active == total` 被破坏）
- **server HTTP 层容量预检删除**：按全量 prefill 预检会误拒可命中的请求
  （503）；容量交给 Scheduler 精确裁决
- **历史 KV 预取回退为逐层读取**：一次性 gather 所有层会让显存翻倍
  （2k 历史 ≈ 235MB/请求），改为每层 fast gather（峰值 ~8MB）
- 旧 `test/test_batched.py` / `profile_decode.py` 显式传 `mode`：
  自动推断在 decode 输入带 `input_lens` 时会误判 prefill（mask=None 崩溃）
- 完全命中且复用块为 0（单块 prompt）时 metrics 仍计命中；
  warmup 不计入
- Scheduler 容量错误消息与检查口径统一（含 decode 空间）

### 代码审查修复（前缀缓存 / SSE 交互）

- `bench_batched.py` / `test/test_batched.py`：池闭环断言计入前缀缓存块
  （`free + cached == total - 图预留`）——修复缓存块导致的"池未归还"误报
- 流式请求被容量拒绝时补推 `token_queue` 哨兵：否则 HTTP handler 会挂到
  600s 超时
- TTFT summary 加锁：避免 `/metrics` 线程排序时与 Engine 线程 append 竞争
- `KVCachePool.free()` 防御性清理缓存索引（防外部误 free 缓存块后悬空）
- 前缀缓存 COW 分配失败时归还已匹配块（防御性回滚）

### 新增：pytest 测试体系（61 用例）

- `tests/unit/`（46）：config / rope / kv_pool / request / batch / scheduler /
  chat_template / metrics / stream_engine
- `tests/kernels/`（3, gpu）：`update_kv_batch` 连续 + fused-qkv 非连续切片
  回归（锁定 v3.2 stride bug）+ 跨页写入
- `tests/model/`（2, gpu+slow）：CUDA Graph 图池 vs eager 逐 step logits 一致
- `tests/e2e/`（3, gpu+slow）：真实 server SSE —— 流式 == 非流式、chunk 格式、
  客户端断开取消
- `conftest.py`：无 GPU 自动跳过、多卡自动选最空闲、微型模型 fixture
- `TESTING.md`：分层 / 标记 / 运行方式 / 用例矩阵 / 约定

### 新增：`/metrics`（Prometheus，零依赖）

- 请求/完成/失败、tokens、调度步、批大小、`running`/`waiting`
- KV 池占用率 / 空闲块 / 总块
- TTFT summary：滑动窗口 256 样本，p50/p95/p99 + count/sum
- 口径：启动 warmup（request_id=-1）不计入请求指标

### 新增：SSE 流式（`stream=true`，OpenAI 兼容）

- `POST /v1/chat/completions` / `POST /v1/completions` 支持 `stream`
- `text/event-stream` 逐 token 推送：首 chunk（role）→ content deltas →
  finish_reason →（可选 `stream_options.include_usage`）→ `data: [DONE]`
- 增量解码：累计 ids decode 后取后缀，多字节 UTF-8 不跨 token 拆坏
- 客户端断开 → `BrokenPipe` → 标记取消 → Engine 下一轮清理并归还 KV 块
- Engine：`Job.token_queue` 逐 token 推送（`None` 为结束哨兵）

### 修复：多卡环境 Triton 误报 "cpu tensor?"

- 现象：server 在 cuda:1 启动时 GraphRunner 捕获崩溃
  `Pointer argument (at 0) cannot be accessed from Triton (cpu tensor?)`
- 原因：Triton launch 按**当前 CUDA device**（默认 0）校验指针，与 cuda:1
  上的张量不匹配
- 修复：`main.py` / `server.py` / `bench_batched.py` / `profile_decode.py`
  统一 `torch.cuda.set_device`；Engine 后台线程入口同样显式设置

### 工程规范

- `requirements.txt` / `requirements-dev.txt` / `pyproject.toml`（pytest markers、ruff）
- `LICENSE`（MIT）、`scripts/download_model.sh`（Qwen3-0.6B）
- `.gitignore`：`models/`、`traces/`、`results/raw/`、pytest/ruff 缓存
- GitHub Actions CI：CPU torch + `ruff check` + `pytest -m "not gpu"`
- README 快速开始改为 3 条命令（安装 → 下载模型 → 运行）
- 全仓 ruff 清理（20 处：f-string 前缀、未使用导入/变量）

---

## 2026-11-16 — v3.3 GPU 采样

- `qwen3/sampling.py`：batch top-k + Triton Gumbel-max 采样
  （batch=28 采样从 18.7ms/步 → 0.25ms/步）
- 每请求独立 temperature / top_k / top_p

## 2026-09 — v3.1 / v3.2

- v3.1：RoPE 预计算表 + 图内查表（decode 每步省一次 rotary_emb）
- v3.2：QKV/MLP 投影融合（qkv_proj / gate_up_proj，decode 每 token ~5%）
