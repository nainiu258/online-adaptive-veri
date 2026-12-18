# Qwen3-8B + DSpark 测试总结

日期：2026-11-18
工作目录：`/data/workspace/chenpengfei/dspark_longbench`

## 1. 环境与模型

- Target：`/data/hf_models/Qwen3-8B`（BF16，36 层）
- Draft：`/data/hf_models/dspark_qwen3_8b_block7`
  - `Qwen3DSparkModel`，block_size=7，target_layer_ids=[1,9,17,25,33]
  - 含 `markov_head`（rank=256）和训练好的 `confidence_head.proj`
- vLLM：本仓库 editable 安装（Python 3.12，torch 2.14+cu130），单卡 H100
- 全程使用空闲 GPU（主要是 GPU 6），测试前用 `nvidia-smi` 确认

## 2. LongBench-v2 接受长度基准

数据：`/data/workspace/chenpengfei/datasets/LongBench-v2/data.json`
选 30 条（6 个 domain，context 10k–31k tokens），官方模板 + Qwen3 chat
template（enable_thinking=False），greedy，每请求 256 token，max_model_len=40960。

| 指标 | 值 |
|---|---|
| 加权平均接受长度（含 bonus，上限 8） | **4.039** |
| draft token 接受率 | **0.434** |
| 每 prompt 接受长度 mean / median | 4.225 / 3.924 |
| min / max / std | 3.036 / 6.293 / 0.935 |
| 总 request-step | 1915 |

每步接受 0..7 个 draft 的占比：
`[0.172, 0.191, 0.139, 0.119, 0.080, 0.075, 0.052, 0.173]`
—— 明显双峰（17% 全拒、17% 全收）。

按 domain：

| domain | n | steps | 接受长度 |
|---|---|---|---|
| Code Repository Understanding | 3 | 229 | 3.362 |
| Long In-context Learning | 7 | 437 | 4.119 |
| Long Structured Data Understanding | 1 | 61 | 4.279 |
| Long-dialogue History Understanding | 7 | 372 | 4.876 |
| Multi-Document QA | 6 | 428 | 3.624 |
| Single-Document QA | 6 | 388 | 3.966 |

单请求下 adaptive verification 几乎不生效（1915 步仅 4 步 verified 7→3），
baseline 与 adaptive 的 `per_step_accepted` 完全一致。

## 3. Confidence head 校准（batch=1）

| 指标 | 值 |
|---|---|
| mean conf vs 实际接受率 | 0.822 vs 0.786（+0.036） |
| ECE(10 bins) | 0.038 |
| Brier | 0.130 |
| 预测 EL vs 实际 EL | 4.396 vs 4.039（+9%） |
| 逐 step Pearson r | 0.729 |
| 逐 prompt 平均 Pearson r | 0.961 |

- 0.9–1.0 桶校准良好（0.974→0.959）
- 0.6–0.8 桶过自信最明显（0.65→0.56、0.75→0.64）

64/256 并发下乐观更明显：逐位置 gap +0.067，ECE 0.067，
reach 预测 0.337 vs 实际 0.218。

## 4. Adaptive verification 高并发效果

120 条互不相同的短 prompt（1.8k–3.6k tokens），每请求 200 token，greedy，
fp8 KV，warm prefix cache 后测 3 次（std 很小）。

| 并发 | 模式 | wall | 吞吐 | 接受长度 | verified/drafted |
|---|---|---|---|---|---|
| 64 | baseline | 1.555 s | 8231 tok/s | 3.728 | 100% |
| 64 | adaptive | **1.377 s** | **9298 tok/s (+13.0%)** | 3.784 | 75.0% |
| 256 | baseline | 5.241 s | 9769 tok/s | 3.812 | 100% |
| 256 | adaptive | **4.572 s** | **11198 tok/s (+14.6%)** | 3.640 | 64.1% |

## 5. 269 并发：精确 batch step（加了 execute_model 计数器）

269 个提交请求、每请求 200 token、3 次重复。batch step = 引擎实际
`execute_model` 次数；decode = 其中带 spec token 的 verify 步。

| 配置 | wall | 吞吐 | batch steps (decode) | ms/batch step | ms/decode step | EL | verified |
|---|---|---|---|---|---|---|---|
| raw，无插桩 | 4.773 s | 11271 tok/s | 83 (82) | 57.51 | 58.21 | 3.639 | 63.9% |
| GPU hooks-only (lr=0) | 4.780 s | 11255 tok/s | 83 (82) | 57.59 | 58.29 | 3.639 | 63.9% |
| GPU 全校准 (budget=cal) | 4.893 s | 10995 tok/s | 85.3 (84.3) | 57.34 | 58.02 | 3.558 | 58.6% |
| GPU 混合 (budget=raw) | 4.967 s | 10832 tok/s | 84.3 (83.3) | 58.90 | 59.61 | 3.642 | 64.1% |
| Python 全校准 | 5.985 s | 8989 tok/s | 86.0 (85.0) | 69.60 | 70.42 | 3.563 | 59.2% |

相对 raw：

| 配置 | wall 变化 | batch step 变化 | 每 step 时间变化 |
|---|---|---|---|
| GPU hooks-only | +0.14% | 0% | +0.14% |
| GPU 全校准 | +2.51% | +2.8% | −0.3% |
| GPU 混合 | +4.05% | +1.6% | +2.4% |
| Python 全校准 | +25.4% | +3.6% | +21% |

注意：269 请求不是每步都同时活跃（平均每 decode step 约 182 个请求），
所以实际 batch decode step 是 82–85 个，而不是 request-step/269 的 ~56。
每 batch step 时间约 57.5 ms（不是之前误算的 86 ms）。

## 6. 逐 step / 逐 request 分析

文件：

- `step_tables.tsv` / `step_tables.md`：raw 版本，8 个代表 step
- `step_tables_calibrated.tsv` / `step_tables_calibrated.md`：校准版本，
  额外带 `raw_conf/raw_survival/raw_cond/raw_exante` 对照列

列：`call, req, sched, ver, acc, trim, reach, cond, exante, mconf, conf,
survival, raw_*`

关键统计（64 并发，3410 个 mapped request-step）：

- reach=True 743（21.8%），**reach=False 2667（78.2%）**
- 发生裁剪的 request-step：2055
  - reach=True（裁剪可能造成损失）：278（13.5%），条件损失合计 184.49
  - reach=False（裁剪损失为 0）：1777（86.5%）
- 实际条件期望损失 ≈ **2.88 draft/request**（占实际接受量 1.94%）
- 先验期望损失 5.29/request（head 乐观 + 包含未到达裁剪点的概率）
- 单 step 示例：call 3 里 req 111（ver=3, acc=3, trim=4）
  cal conf `[0.629,...,0.862]`，cond=2.094，exante=0.597；
  raw cond=2.509，exante=0.908

## 7. 在线校准

实现：每步用 target 的验证结果更新逐位置偏差
`b[j] ← b[j] + lr·(cum_mean(raw[j]-y) - b[j])`，
再把置信度改成 `clip(raw - b[j])`。

| 方案 | 校准精度 | 每 step 开销 | 269 端到端 |
|---|---|---|---|
| Python 逐 label EMA | ECE 0.066→0.030 | +21%/step | −25% |
| GPU 向量化（bias/raw/cap 全在 GPU） | ECE 0.066→0.030 | **+0.3–0.5%** | −2.5%（step 多 2.8%） |
| GPU 混合（raw 预算 + 校准 admission） | ECE 0.063→0.028 | +0.4% | −4.0%（每 step 慢 2.4%） |

- GPU 版最终 bias 与实测 `mean(raw-y)` 几乎一致；
  `mean(cal-y)` 基本在 0 附近（pos5 略过冲）
- 校准本身几乎免费，但校准后预算变小 → EL 下降 → step 数增加
- 混合模式恢复 EL/step 数，但 admission 排序更集中，每 step 变贵
- **纯吞吐最优仍是 raw**；校准后的 confidence 更适合观测/损失估计，
  或配合修正后的 cost model

## 8. Trace 与开销

- `trace_decode_step_256.json`：一个 decode step（target verify + 采样 + draft）
- `trace_draft_to_step_end.json`：draft → inter-step 调度 → 下一步 verify → step 结束
  - draft 阶段：128 kernels，13.2 ms
  - target verify step：451 kernels，48.9 ms
  - `_assign_draft_token_budget_kernel`：1 次，**0.016 ms**
- host 侧 `get_num_tokens` + `reallocate_drafts` + `record_confidences`
  ≈ 2.1 ms/step（0.83 + 0.89 + 0.35）
- Perfetto 上大量 `python_function` 是 `with_stack=True` 的堆栈记录产物，
  不是真实并行工作；inter-step 120ms 被 profiler 放大，
  生产 host/engine 约 20–30 ms/step

## 9. 核心结论

1. Adaptive verification 在高并发下有效：64 并发 +13%，256 并发 +14.6%，
   代价是接受长度小幅下降（~1–5%）。
2. Confidence head 排序好（逐 prompt r=0.96）、绝对值偏乐观
   （逐位置 +0.036~+0.067，ECE 0.038~0.067）。
3. 校准能显著改善 ECE（→0.03），但不会提升吞吐：
   预算变小 → step 数增加，端到端反而略降。
4. 大多数裁剪没有实际损失：86.5% 的被裁 request-step 在裁剪点之前
   已经拒绝；实际损失约 2–3% 的接受量。
5. Cost model 存在请求形状与 KV 长度相关的预测偏差，但不能据此断言
   它是唯一瓶颈，或 raw 的乐观恰好抵消成本偏差。续测表明，修准成本
   预测并没有稳定提高吞吐；269 请求下仍以 raw 为最佳已测方案（见 §12）。
6. GPU 在线校准本身可做到 <0.5%/step，是“几乎免费”的准确度改进；
   问题在于它会改变预算行为，而不是计算开销。

## 10. 下一步建议（优先级）

### P0：修 cost model
- 用真实序列长度/KV 长度重新 profile verify 成本（二维成本表）；
- 让 admission 排序感知序列长度，避免验证集中到长上下文 request；
- 用实测 step time 重新拟合 `argmax accepted/cost`。

### P1：真实 serving 指标 + 任务准确率
- `vllm serve` + `vllm bench serve` 测 TTFT/TPOT/P50/P99；
- LongBench-v2 上算答案准确率，确认裁剪不改变输出质量；
- 对比 raw / 校准 / 混合的真实并发表现。

### P2：校准方案改进
- 试 temperature scaling / 全局单一 bias（保序性更好）；
- 校准只用于观测/损失估计，预算路径继续用 raw；
- 在线 EMA 加 warmup/tail 抑制；
- 在 temperature>0 / probabilistic draft 下验证。

### P3：workload/模型多样性
- 非 greedy 采样；
- 不同 draft checkpoint / block size；
- 64K–128K 长上下文、全唯一 prompt（无 prefix 共享）；
- Qwen3-32B/MoE、TP/DP 多卡、512 并发；
- 对比 DFlash/EAGLE/MTP 的 adaptive verification。

### P4：工程化与可观测性
- 把 GPU 在线校准做成正式 hook（raw/cal 可配置）；
- 用单个 Triton kernel 融合 bias 更新；
- trace 增加 target forward / sampling / draft 的显式 annotation，或用 nsys；
- 生产中加入 per-step budget/verified/reach 指标。

## 11. 文件索引

脚本：
`prepare_longbench.py`、`build_short_prompts.py`、`run_eval.py`、`analyze.py`、
`run_concurrency.py`、`step_breakdown.py`、`step_breakdown_calib.py`、
`per_request_loss.py`、`run_online_calib.py`、`run_gpu_calib.py`、
`dump_step_tables.py`、`dump_step_tables_calib.py`、`profile_step.py`、
`profile_draft_step.py`

数据/结果：
`prompts.jsonl`、`short_prompts.jsonl`、`results_baseline.jsonl`、
`results_adaptive.jsonl`、`conc_*.json`、`online_calib_*.json`、
`gpu_calib_*.json`、`steps_*.json`、`per_request_loss.json`、
`step_breakdown.json`、`step_breakdown_calib.json`

表格：
`step_tables.tsv/.md`、`step_tables_calibrated.tsv/.md`

Trace：
`trace_decode_step_256.json`、`trace_draft_to_step_end.json`、
`trace_decode_step_256.summary.txt`、`*.meta.json`

## 12. P0 续测：成本模型诊断与受控测量（2026-11-18）

### 12.1 范围与方法

只扩展本目录的 `run_concurrency.py`，未修改 vLLM 正式代码。
沿用 greedy、ignore_eos、fp8 KV、warm prefix cache，每请求 200 token，
每组独立初始化模型后测 3 次。269 请求重复使用 120 条短 prompt；
长上下文组取 `prompts.jsonl` 前 16 条，10,145–24,352 token，
平均 13,905 token；该组 max_model_len=40960，其余吞吐组为 4096。
GPU 6 用于端到端对照，GPU 0 用于受控成本网格，均先确认空闲。

新增实验选项：`--cost-diagnostics`、`--profile-context-len`、
`--cost-overhead-ms`、`--cost-fit`、`--cost-grid-contexts`、`--prompts`。
CUDA 事件按完整 forward/draft 配对，运行结束统一取时；
没有 draft 的尾步不强行对齐到完整计时样本。

### 12.2 真实 step 的成本预测偏差

269 请求的默认成本诊断，按实际活跃请求数分组：

| 活跃请求组 | step 数 | 平均活跃请求 | 预测 verify | 实测 forward | 预测 draft | 实测 draft |
|---|---|---|---|---|---|---|
| 1–64 | 21 | 23.3 | 16.74 ms | 8.75 ms | 2.46 ms | 2.30 ms |
| 65–128 | 4 | 96.0 | 41.75 ms | 22.59 ms | 6.00 ms | 5.83 ms |
| 129–200 | 8 | 162.9 | 49.50 ms | 36.72 ms | 9.80 ms | 9.02 ms |
| 201–269 | 49 | 263.7 | 56.87 ms | 53.80 ms | 14.04 ms | 14.07 ms |

偏差主要在 verify，尤其是 batch 收尾阶段；draft 预测接近实测。
原成本表只有总 target token 数这个索引，而 dummy profiling 的请求数
接近 min(token 数, max_seqs)，与真实多 token/request 的验证形状不同。
因此，不能把所有偏差都归因于上下文长度，更不能直接当成边际成本偏差。

该次测量 wall=4.762 s，forward 合计 3.398 s，draft 合计 0.851 s；
剩余 wall 时间约 6.18 ms/batch step。这个差值包含 sampling、调度、
同步与其他未计时部分，不是纯 host 开销，也不等同于 profiler 的分段时长。

### 12.3 实测成本拟合与吞吐对照

实验成本模型按 FULL / non-FULL 分开拟合：

`C_verify = a + b × target_tokens + c × sum(KV_tokens)/1000`

FULL 路径按实际 capture size padding。系数对非负约束下的活跃子集
逐一做最小二乘选择；另加实测 wall residual 6.18 ms/step。
训练来源为 `cost_diag_default_269.json`；另一条运行轨迹
`cost_context2700_269.json` 用于误差验证，仍属于相同短 prompt 家族，
不应称为独立 workload 泛化。参数及来源保存在 `cost_fit_short.json`。

| 路径 | 原表验证轨迹 MAE | 拟合验证轨迹 MAE |
|---|---|---|
| FULL | 5.55 ms | 0.41 ms |
| non-FULL | 5.35 ms | 1.20 ms |

269 请求端到端对照，以下均不记录逐 step CUDA timing events：

| 配置 | wall mean ± std | 吞吐 tok/s | 相对 raw | batch steps | EL | verified/drafted |
|---|---|---|---|---|---|---|
| raw | 4.767 ± 0.006 s | 11285 | — | 82 | 3.642 | 64.2% |
| profile context=2700 | 4.755 ± 0.009 s | 11315 | +0.27% | 84 | 3.591 | 61.0% |
| 默认表 + 固定 6 ms 开销 | 4.809 ± 0.005 s | 11187 | −0.87% | 83 | 3.655 | 65.5% |
| token/KV 实测拟合 | 4.832 ± 0.004 s | 11133 | −1.34% | 83 | 3.689 | 68.1% |

初始化 profiling 本身有波动；每组内 3 次的 std 不覆盖模型重新初始化
带来的成本表变化。context=2700 的 +0.27% 不足以宣称稳定提速。
实验拟合 hook 为保留原预算对照，仍先算原预算再重选预算，存在额外
Python 工作；以上数字是当前实验实现的端到端结果。

其他 workload 的初步对照：

| workload | raw wall | 拟合 wall | 相对吞吐 | raw / 拟合 EL | raw / 拟合 verified |
|---|---|---|---|---|---|
| 64 短 prompt 请求 | 1.379 s | 1.368 s | +0.83% | 3.783 / 3.765 | 75.6% / 71.9% |
| 16 长 prompt 请求 | 1.475 s | 1.449 s | +1.78% | 3.357 / 3.454 | 93.4% / 78.6% |

长 prompt 两组都启用相同 CUDA timing hooks；拟合预测 forward 的 MAE
约 1.74 ms。上述小幅收益没有覆盖更广 workload，且默认 FP8 输出轨迹
存在差异，不能据此断言同一输出下的稳定性能收益。

### 12.4 受控 KV / 验证长度网格

已测 16/64/128/256 请求，query_len=1/2/4/6/8，
context=2700/8192/16384，共 60 个形状，每个 5 个计时样本。
每个形状先 warmup，保持请求数、query_len 和 context 不变，记录中位数。

合成 FULL graph 试验中，部分改变 KV context 的行耗时完全不变，
不能证明其捕获 attention metadata 代表期望形状。
`cost_grid.json` 已标记不可用于成本拟合；不从这些行推导生产成本。
最终可用网格为 `cost_grid_eager.json`，强制 eager target forward，
并断言每个样本的请求数/token 数与计划一致、full_cudagraph=False。

64 请求（以下形状无需复用 KV blocks）的受控结果：

| context | query_len=4 | query_len=8 | 增加 4 个 query token/request 的成本 |
|---|---|---|---|
| 2700 | 13.38 ms | 16.45 ms | 3.07 ms |
| 8192 | 22.03 ms | 24.99 ms | 2.96 ms |

固定 64 请求、query_len=4，context 2700→8192 增加约 8.65 ms；
但 query_len 4→8 的增量在这两种 context 下接近。
这说明需要区分 batch 的 KV 基础成本和额外验证 token 的边际成本，
不能简单按每个 draft 的 KV 长度线性收费或排序。

注意：eager 成本不等于生产 FULL graph 成本；小 batch 可被 host launch
开销主导。部分大 batch/长 context 的合成块表超过 cache pool，会复用
KV blocks，结果不能当作全唯一上下文 serving。记录包含 pool 大小与
每组需要的 blocks，后续应过滤复用组合，并测真实 FULL graph 请求。

### 12.5 输出与验证

- 默认 FP8、未启用 batch invariance 时，raw vs 拟合的输出差异请求数：
  269 请求为 9，64 请求为 12，16 长请求为 15。不能声称输出完全一致。
- 单独用 `VLLM_BATCH_INVARIANT=1` + BF16 KV（`--kv-cache-dtype auto`）
  复测相同 16 个长请求，raw / 拟合的全部 3200 个生成 token 完全一致。
  该验证不能替代 FP8 下的 LongBench-v2 答案准确率评测。
- 所有已完成结果满足 aggregate accepted ≤ verified ≤ drafted，
  并生成 num_reqs × max_tokens 个 token。
- `.venv/bin/python -m pytest tests/v1/spec_decode/test_adaptive_verification.py -q`：
  `26 passed in 30.49s`。
- `ruff check`、`ruff format` 和 `.venv/bin/python -m py_compile` 检查通过。

### 12.6 当前结论与后续方向

成本预测可以明显修准，但这不等于吞吐提升。269 请求仍不应替换 raw；
本轮不把实验拟合 hook 合入正式 vLLM。

下一步应先在真实请求/真实 FULL graph 上固定 KV、改变每请求 draft cap，
采集验证长度分布与 kernel/graph 桶切换，再联合验证 expected yield 和成本。
优先检查边际收益估计及 query packing，而不是直接对长 context 请求降权。
稳定输出的性能对照与 FP8 任务准确率评测仍待补齐。

本轮结果文件：
`cost_diag_default_269.json`、`cost_fit_short.json`、
`cost_raw_269.json`、`cost_context2700_269*.json`、`cost_overhead6_269.json`、
`cost_fitted_269*.json`、`cost_raw_64.json`、`cost_fitted_64.json`、
`cost_long_raw_16.json`、`cost_long_fitted_16.json`、
`cost_invariant_raw_16.json`、`cost_invariant_fitted_16.json`、
`cost_grid_eager.json`，以及对应 `cost_*.log`。

从 vLLM 工作目录复现实验示例：

~~~bash
CUDA_VISIBLE_DEVICES=6 .venv/bin/python ../dspark_longbench/run_concurrency.py   --mode adaptive --num-reqs 269 --max-seqs 272 --max-tokens 200 --repeat 3   --cost-fit ../dspark_longbench/cost_fit_short.json --out /tmp/cost_fitted.json

CUDA_VISIBLE_DEVICES=6 .venv/bin/python ../dspark_longbench/run_concurrency.py   --mode adaptive --num-reqs 64 --max-seqs 272 --max-model-len 40960   --max-tokens 32 --cost-grid-contexts 2700,8192,16384 --out /tmp/cost_grid_eager.json
~~~

## 13. Decode-only 五档并发对照（2026-11-18）

### 13.1 配置与计时范围

- 三组：baseline = DSpark 固定验证 7 个 draft，adaptive 关闭；
  raw = 当前原始 confidence + 原始成本表；
  fitted = token/KV 实测拟合，使用 `--fit-decode-only` 将 wall_overhead_ms 置 0。
- 并发/提交请求数 = max_num_seqs = 16/32/64/128/256。
  同一单卡 H100，所有组在空闲 GPU 6 上串行测试，greedy、fp8 KV，
  max_model_len=4096、max_num_batched_tokens=8192，每请求生成 200 token。
- 使用同一批 120 条短 prompt，取前 N 条，N>120 时循环；
  各并发输入长度平均约 2700 token。每组独立初始化，warm prefix cache
  后重复 3 次；共 15 组、45 次正式测量。
- `--decode-timing` 为 baseline/raw/fitted 安装相同 CUDA event hooks，
  只累加无 prefill 请求的 decode batch 中 target forward + draft forward。
  每次正式测量排除 1 个 prefill batch；另显式排除零 token 的空调用。
  支持无 draft 的尾步单独计入 target 时间，本轮正式测量没有此类尾步。
- 不使用端到端 wall time、wall/step 或 wall residual 评价性能；
  不计 sampling、预算选择、inter-step 调度及其他非 forward 阶段。
  CUDA event 区间在 eager 路径仍可能包含 host launch 造成的 GPU 空洞，
  不是 profiler 统计的纯 kernel duration 总和。

### 13.2 累计 decode GPU 成本

单位 ms，mean ± std；降低比例 = 1 − 该组累计成本 / baseline 累计成本，
不是端到端吞吐提升比例。

| 并发 | baseline | raw adaptive | raw 降低 | decode-only fitted | fitted 降低 |
|---|---|---|---|---|---|
| 16 | 743.47 ± 0.18 | 709.92 ± 0.04 | 4.51% | 738.46 ± 0.26 | 0.68% |
| 32 | 902.00 ± 0.36 | 820.63 ± 0.38 | 9.02% | 886.63 ± 0.82 | 1.70% |
| 64 | 1369.63 ± 1.19 | 1202.70 ± 0.97 | 12.19% | 1165.54 ± 2.63 | 14.90% |
| 128 | 2410.00 ± 1.00 | 2048.74 ± 5.09 | 14.99% | 2030.54 ± 4.75 | 15.75% |
| 256 | 4522.99 ± 4.29 | 3879.36 ± 2.22 | 14.23% | 3908.75 ± 8.07 | 13.58% |

### 13.3 每步成本与步数

以下均含 batch 收尾的较小活跃请求数步骤，不是始终满 batch。
每步 = target + draft，单位 ms；步数为真实纯 decode batch 数。

| 并发 | baseline 每步 | raw 每步 | fitted 每步 | baseline/raw/fitted 步数 |
|---|---|---|---|---|
| 16 | 9.783 | 9.725 | 9.979 | 76 / 73 / 74 |
| 32 | 11.714 | 11.723 | 11.367 | 77 / 70 / 78 |
| 64 | 17.787 | 16.939 | 16.416 | 77 / 71 / 71 |
| 128 | 29.753 | 25.609 | 25.068 | 81 / 80 / 81 |
| 256 | 55.158 | 47.893 | 48.256 | 82 / 81 / 81 |

target / draft 分解，单位 ms/step：

| 并发 | baseline target/draft | raw target/draft | fitted target/draft |
|---|---|---|---|
| 16 | 7.758 / 2.024 | 7.686 / 2.038 | 7.889 / 2.090 |
| 32 | 9.402 / 2.312 | 9.367 / 2.356 | 9.038 / 2.329 |
| 64 | 14.424 / 3.364 | 13.472 / 3.467 | 12.987 / 3.429 |
| 128 | 24.305 / 5.448 | 20.018 / 5.591 | 19.433 / 5.635 |
| 256 | 45.366 / 9.792 | 37.969 / 9.924 | 38.365 / 9.892 |

### 13.4 接受长度与局限

| 并发 | baseline EL | raw EL | fitted EL | raw verified/drafted | fitted verified/drafted |
|---|---|---|---|---|---|
| 16 | 3.761 | 3.639 | 3.651 | 98.9% | 74.8% |
| 32 | 3.770 | 3.761 | 3.576 | 80.1% | 68.6% |
| 64 | 3.728 | 3.785 | 3.684 | 75.5% | 64.7% |
| 128 | 3.835 | 3.575 | 3.473 | 58.8% | 52.8% |
| 256 | 3.812 | 3.640 | 3.690 | 64.0% | 66.9% |

- baseline verified/drafted 均为 100%；所有组 accepted ≤ verified ≤ drafted，
  输出长度为 N × 200；所有 forward 步都有计时记录，汇总与逐步累加一致。
- 未启用 batch-invariant。各并发 raw / fitted 相对 baseline 的输出差异
  请求数依次为：16→16/16，32→10/31，64→64/64，128→128/128，256→19/12。
  其中部分组首个差异较早，不能未经验证就一律归因于数值舍入。
  这些数字描述相同输入/输出 token 配额下的实际轨迹成本，不能宣称
  相同输出或任务质量下的性能提升；上一轮 BF16 确定性验证不覆盖
  本轮所有并发及零 wall 成本预算。准确率/差异原因不在本轮计时范围内。
- baseline 与 adaptive 的图执行路径会不同；这是当前配置的实际执行差异。
  每组内重复 std 不覆盖重新初始化 cost profiling、workload 与环境变化。

### 13.5 结论与验证

1. raw adaptive 在五档并发的累计 decode 成本均低于固定七 draft baseline，
   64–256 并发降低约 12–15%，主要来自 target verify 成本降低。
2. 零 wall 拟合相对 raw：16/32 并发分别更贵 4.02%/8.04%；
   64/128 并发分别降低 3.09%/0.89%；256 并发更贵 0.76%。
   因此不应把它作为所有并发的统一替代。
3. 32 并发 raw 的每步成本几乎没变，累计收益主要来自更少 batch steps；
   fitted 单步更便宜但步数变多，说明不能只看 ms/step。
4. 正式 vLLM 代码未修改。本轮脚本 lint/format/语法检查通过；
   `CUDA_VISIBLE_DEVICES=2 .venv/bin/python -m pytest tests/v1/spec_decode/test_adaptive_verification.py -q`：
   `26 passed in 28.68s`。

结果：`decode_sweep_summary.json` 为汇总；
`decode_sweep_{baseline,raw,fitted}_{16,32,64,128,256}.json` 含完整配置、
三次重复、逐步 GPU 时间、首轮输出 token IDs，另有对应 `.log`。

从 vLLM 目录复现单组示例（N 依次取 16/32/64/128/256）：

~~~bash
N=64
CUDA_VISIBLE_DEVICES=6 .venv/bin/python ../dspark_longbench/run_concurrency.py --mode baseline --num-reqs $N --max-seqs $N --max-model-len 4096 --kv-cache-dtype fp8 --max-tokens 200 --repeat 3 --decode-timing --out /tmp/decode_baseline.json
CUDA_VISIBLE_DEVICES=6 .venv/bin/python ../dspark_longbench/run_concurrency.py --mode adaptive --num-reqs $N --max-seqs $N --max-model-len 4096 --kv-cache-dtype fp8 --max-tokens 200 --repeat 3 --decode-timing --out /tmp/decode_raw.json
CUDA_VISIBLE_DEVICES=6 .venv/bin/python ../dspark_longbench/run_concurrency.py --mode adaptive --num-reqs $N --max-seqs $N --max-model-len 4096 --kv-cache-dtype fp8 --max-tokens 200 --repeat 3 --decode-timing --cost-fit ../dspark_longbench/cost_fit_short.json --fit-decode-only --out /tmp/decode_fitted.json
~~~

## 14. 在线 confidence 校准 × decode 成本拟合（2026-11-18）

### 14.1 实验配置与实现

重新测量五组，不直接拿 §13 的历史数值作为本轮参考：

| 组别 | Confidence | 验证成本预测 |
|---|---|---|
| baseline | 不做 adaptive | 固定验证 7 个 draft |
| raw | 原始 head | 原成本表 |
| calibrated | GPU 在线逐位置 bias 校准 | 原成本表 |
| fitted | 原始 head | token/KV 拟合，wall 项=0 |
| combined | GPU 在线逐位置 bias 校准 | token/KV 拟合，wall 项=0 |

沿用 §13 的五档并发 16/32/64/128/256，同一个空闲 H100 GPU 6 串行运行。
每请求 200 token，greedy、fp8 KV、max_model_len=4096、max_seqs=N，
同一组 120 条平均约 2700 token 的短 prompt，N>120 循环取样。
warm prefix cache 后每组测 3 次，共 25 组、75 次正式测量。
64 并发的两组校准试验先验证通过后纳入本轮，其余组按并发串行测量。

在线算法：`bias[j] += 0.05 * (累计 mean(raw[j]-y) - bias[j])`，
`cal = clip(raw - bias, 0, 1)`。不是直接对单步 label 做 EMA；
bias 和累计统计从 warmup 延续到三个正式重复，不在重复间清零。
预算读延迟的 CPU calibrated confidence 副本，admission 使用当前 GPU
calibrated confidence，沿用原来的 D2H 双缓冲流程。成本拟合系数不在线更新。

复用 `run_gpu_calib.py` 的状态和更新算法，提取 `update_calibration`；
标签只包含实际 verified cap 内的接受前缀及首个拒绝，未验证位置不标负，
cap=0 与 prefill 行无标签；未观测位置不更新 bias。
更新使用固定长度 mask 而非动态 boolean gather。
所有改变限于实验目录，正式 vLLM 代码未改。

### 14.2 计时范围

只看纯 decode GPU event 区间，总成本 = target forward + draft forward +
校准新增 capacity/update/publish 三段。prefill/mixed batch 和零 token 空调用
排除；sampling、CPU 预算选择、inter-step 调度与原有 confidence D2H 不计。

- capacity：记录每请求实际 admitted cap 的 GPU 状态维护。
- update：读取前一 proposal 的 raw/cal 与验证标签，更新累计误差和 bias。
- publish：新 proposal 的 confidence 减 bias/clip，并存储 raw/cal 状态。

三段与 target/draft 计时不重叠；所有 75 次测量验证逐步分段之和等于汇总。
校准误差在测量结束后取 GPU labels，计算 ECE/Brier，不计入 decode 时间。
CUDA event 时间仍可能含 eager kernel launch 造成的 GPU 空洞，
不等于纯 kernel duration 求和，也不使用 wall 或 wall/step 推导结果。
拟合预算目标分母仍为 target verify + draft；校准开销计入本轮实测总成本，
但尚未作为显式项加入预算成本模型。这是两条现有路径的直接组合，
不是对全部校准开销重新拟合后的最优预算。

### 14.3 累计 decode 成本

单位 ms，mean ± std，包含新增校准 GPU 开销：

| 并发 | baseline | raw | 仅校准 | 仅拟合 | 校准+拟合 |
|---|---|---|---|---|---|
| 16 | 743.37 ± 0.05 | 709.41 ± 0.06 | 729.33 ± 11.86 | 738.49 ± 0.23 | 802.79 ± 3.49 |
| 32 | 901.82 ± 0.69 | 820.25 ± 0.66 | 830.62 ± 0.40 | 886.03 ± 1.06 | 956.60 ± 3.48 |
| 64 | 1368.67 ± 0.56 | 1191.40 ± 1.86 | 1213.21 ± 2.97 | 1163.01 ± 4.12 | 1231.48 ± 4.25 |
| 128 | 2411.72 ± 2.76 | 2052.80 ± 3.02 | 2063.61 ± 0.88 | 2033.43 ± 2.79 | 2066.12 ± 8.62 |
| 256 | 4520.96 ± 8.24 | 3897.66 ± 4.67 | 3929.59 ± 8.79 | 3907.65 ± 6.79 | 3929.92 ± 1.88 |

| 并发 | 组合相对 raw 成本增加 | 组合相对 baseline 成本变化 |
|---|---|---|
| 16 | +13.16% | +7.99% |
| 32 | +16.62% | +6.07% |
| 64 | +3.36% | −10.02% |
| 128 | +0.65% | −14.33% |
| 256 | +0.83% | −13.07% |

累计纯 decode batch 步数（3 次平均，可能非整数）：

| 并发 | baseline | raw | 仅校准 | 仅拟合 | 组合 |
|---|---|---|---|---|---|
| 16 | 76 | 73 | 70 | 74 | 75.67 |
| 32 | 77 | 70 | 68 | 78 | 81.33 |
| 64 | 77 | 71 | 69.67 | 71 | 73 |
| 128 | 81 | 80 | 82 | 81 | 83 |
| 256 | 82 | 83 | 84 | 81 | 83 |

### 14.4 校准开销与误差

| 并发 | 仅校准开销 ms/step | 组合校准开销 ms/step | 组合原始→校准 ECE(10 bins) |
|---|---|---|---|
| 16 | 0.418 | 0.432 | 0.0584 → 0.0293 |
| 32 | 0.419 | 0.409 | 0.0579 → 0.0353 |
| 64 | 0.428 | 0.447 | 0.0666 → 0.0465 |
| 128 | 0.446 | 0.464 | 0.0556 → 0.0415 |
| 256 | 0.553 | 0.488 | 0.0626 → 0.0427 |

ECE 为每组 3 次平均，raw/cal 比较使用同一组已观测验证标签，
不是把 raw 组与组合组不同 trajectory 的标签混算。
这些标签受裁剪/reach 选择影响，不能当成全 block 的无偏校准评价。
Brier 同样改善，详见 `cal_decode_summary.json`。

校准新增开销主要在 update（约 0.39–0.51 ms/step），capacity/publish
状态维护较小。当前实现不能沿用此前“校准 <0.5%/step”的结论：
本轮组合新增校准约占总 decode 成本的 4.1%/3.5%/2.7%/1.9%/1.0%。
该数字含本轮状态记录、标签统计与多次 GPU kernel launch，非纯数学校准算子。

以 128 并发为例：raw target=1604.67 ms，组合 target=1501.59 ms，
省约 103 ms；但 draft 448.13→526.02 ms，加上校准 38.52 ms，
最终累计 2052.80→2066.12 ms。只看 verify 会得出错误结论。

### 14.5 结论与限制

1. 在线 confidence 校准与 decode-only 成本拟合可以正确接通，校准概率
   同时进入预算和 admission，且观察到 ECE/Brier 改善。
2. 目前组合在五档并发均未优于 raw；16/32 甚至高于固定七 draft baseline。
   64/128 的最低实测成本仍是仅拟合；16/32/256 则是 raw。
   不把组合方法作为默认性能优化合入正式 vLLM。
3. 仅校准也未优于 raw。其 target 时间有降低，但 draft、新增校准及
   decode 步数变化抵消收益。后续若继续，可先融合 update kernel，
   或让校准仅用于观测/损失估计；若目标是性能，需联合检查收益估计。
4. 默认 FP8 没有 batch invariance，组合相对 raw 的首轮输出不同请求数
   在五档并发分别为 16/29/11/7/6。本轮只证明相同输入/输出配额下的
   trajectory 成本与观测校准误差，不证明相同输出或任务质量下的效果。
5. GPU 原始验证标签与最终 request metrics 口径不同：scheduler 会忽略
   已结束/陈旧请求的异步输出，因此 GPU 正标签总量可大于请求 accepted
   总量。不能用二者必须相等来验证校准；本轮直接验证 cap/accept/reject
   标签结构、每位置累计计数增量和概率取值范围。
6. 每组三个重复共享演进的 bias；std 不代表独立重初始化或独立 workload
   下的稳定性。没有为获得更优结论调参、重设 lr 或更换 prompt。

验证：25 组/75 次全部通过计时与指标合约；真实 `InputBatch` GPU 小测试
验证 cap=0、首个拒绝、全接受、prefill 排除及未观测 bias 不变。
`pytest tests/v1/spec_decode/test_adaptive_verification.py -q`：
`26 passed in 31.63s`；两脚本 ruff check/format 和 py_compile 通过。

结果汇总：`cal_decode_summary.json`；
原始配置/三次统计/逐步计时/首轮输出/校准 ECE/Brier/bias：
`cal_decode_{baseline,raw,calibrated,fitted,combined}_{16,32,64,128,256}.json`，
各组有对应完成日志（64 校准组完成日志为 `_retry.log`）。

复现组合单组（从 vLLM 目录运行）：

~~~bash
N=64
CUDA_VISIBLE_DEVICES=6 .venv/bin/python ../dspark_longbench/run_concurrency.py --mode adaptive --num-reqs $N --max-seqs $N --max-model-len 4096 --kv-cache-dtype fp8 --max-tokens 200 --repeat 3 --decode-timing --online-calibration --calibration-lr 0.05 --cost-fit ../dspark_longbench/cost_fit_short.json --fit-decode-only --out /tmp/cal_decode_combined.json
~~~

## 15. 融合校准与精简预算：已验证的 decode GPU 正收益（2026-11-23）

### 15.1 改动与正确性

本轮不改 lr（仍 0.05）、逐位置累计偏差更新公式或原拟合系数；
只优化本目录实验实现，并将实测校准 GPU 成本加入预算分母。

- `run_gpu_calib.py` 新增 Triton fused update：一个 kernel 同时完成
  raw/cal 标签读取、累计 bias 更新、ECE/Brier 的充分统计。
- fused publish：一个 kernel 完成 confidence 减 bias/clip 及 raw/cal 状态写入。
- 直接读取 input_batch.cu_num_logits 的差分作为实际 verified cap，
  去掉额外 capacity copy。保留未验证位置无标签、首个拒绝一个负标签的契约。
- 不保存逐步完整 GPU label tensors 再做 CPU 拼接；融合统计与参考
  ECE/Brier 一致，避免观测逻辑增加 kernel launch 与 GPU tensor 分配。
- 拟合预算不再先计算原预算然后重新计算；每步只计算一次
  confidence survival、排序、expected yield 与 fitted cost。
- update kernel 的 BLOCK 固定为配置最大请求数对应的 2 次幂，
  避免新的尾部 batch 大小在正式测量中触发 JIT。
- 最终验证使用 `--fit-calibration-ms 0.02`：这是 GPU 校准开销，
  不是 wall/调度开销；`--fit-decode-only` 仍将 wall 项置零。

真实 InputBatch 的 N=1/2/3/16/32/64/128/255/256 随机 mask/重映射
验证通过：fused bias、累计统计与参考差异 ≤1e-9，ECE/Brier 差异
≤1e-7，calibrated probability 发布与参考精确相等。包含 prefill、
cap=0、首个拒绝、全接受和未观测 bias 保持不变的情况。

### 15.2 隔离实现开销

同一 GPU、相同 64 并发、fp8、lr、拟合模型、0.02 ms 校准成本项，
参考实现 / fused 实现各测 5 次：

| 指标 | 参考 PyTorch 校准 | 融合校准 |
|---|---|---|
| 校准 GPU 开销/step | 0.42292 ms | 0.02125 ms |
| 累计 decode GPU 时间 | 1208.56 ms | 1190.23 ms |

校准实现开销下降 **94.98%（约 19.9 倍）**；该对照首轮所有
12,800 个输出 token IDs 与最终 bias 精确一致。说明融合收益不需要
更改校准数学或关闭校准。注意三个阶段的事件计时仍包含 CPU 发射
kernel 造成的 GPU 空洞，不是纯 kernel duration 之和。

### 15.3 相对 raw 的独立复核

计时包含纯 decode target forward + draft + 全部新增校准 GPU 时间；
排除 prefill/mixed、sampling、CPU 预算选择及 inter-step 调度。
不报告端到端吞吐，也不以 wall/step 推导 GPU 成本。
这里的有效吞吐提升定义为同一输出 token 配额下 `T_raw/T_fused - 1`，
成本降低定义为 `1 - T_fused/T_raw`，二者百分比不同。

所有最终配对使用同一卡、同一配置；保留全部正式重复，无剔除异常
运行以提高数字。每请求 200 token，greedy、fp8、max_model_len=4096。
初期 fused 在 gpu-util=0.9 扩容 KV cache 时 OOM，因此所有最终对照
统一使用 0.8；这只为预留显存，不把不同 gpu-util 组用于配对。

128 并发独立重新初始化按 raw→fused→fused→raw（ABBA）复核；
每个初始化测 7 次。64/256 额外使用 prompt-offset=60，各测 7 次。
offset 仅改变同一 120 条 prompt 的顺序，不是完全独立的 held-out 数据集。

| 并发/复核 | raw 累计 GPU ms ± std | fused 累计 GPU ms ± std | decode GPU 有效吞吐提升 |
|---|---|---|---|
| 64，offset=60 | 1235.64 ± 2.35 | 1209.31 ± 10.44 | **+2.18%** |
| 128，AB 第一次初始化 | 2030.72 ± 9.40 | 1997.09 ± 12.14 | **+1.68%** |
| 128，BA 第二次初始化 | 2060.49 ± 4.72 | 2011.23 ± 10.25 | **+2.45%** |
| 256，offset=60 | 3861.09 ± 3.43 | 3818.77 ± 11.32 | **+1.11%** |

初始短 prompt offset=0、5 次重复的收益分别为
64 +1.44%、128 +2.37%、256 +1.58%；最终确认采用修复 JIT 后且包含
GPU 校准成本项的上述系列，不用初始数据替代最终验证。
最终校准 GPU 开销约 **0.021 ms/step**，约占累计 decode 成本
的 0.05–0.14%；校准仍在更新，observed ECE 仍改善：
64 offset=60 约 0.0549→0.0408，128 约 0.0558→0.0420，
256 offset=60 约 0.0605→0.0425（各重复均使用同一 observed labels 对比）。

### 15.4 不适用场景与负结果

不能把以上结果说成所有并发/所有模型都提速：

- 修复 JIT 后，16 并发 raw/fused=726.79/755.92 ms，
  有效吞吐 −3.85%；32 并发=803.35/908.52 ms，−11.58%。
  校准开销已经仅约 0.018–0.019 ms/step，但小 batch 的预算仍过于保守，
  更多 decode steps 抵消裁剪收益。未新增小并发手工策略或改变 lr 掩盖退化。
- 独立长 prompt workload（10k–24k，16 请求）仍退化：
  raw/fused=1268.58/1397.47 ms。当前成本系数不适合所有上下文分布。
- `VLLM_BATCH_INVARIANT=1` 下，用同卡比较 raw/fused：
  BF16 KV 和 FP8 KV 两种配置首轮均 64×200 个输出 token 完全一致；
  但开启确定性模式后的执行成本不同，旧拟合模型不适配，性能仍退化。
  FP8 确定性组=1532.64/1827.74 ms。
- 默认非 batch-invariant 的高并发正收益组存在输出轨迹差异：
  raw vs fused 的首轮不同请求数为 64(offset60)=17、128=7、256(offset60)=10。
  因而只证明默认运行配置下同一输入/生成配额的 GPU 成本正收益，
  不证明任务准确率相等下的收益。确定性输出验证用于正确性，不把该模式
  的性能与默认模式混算。
- 初始 `optcal80_fused_32.json` 的 run2 在 N=2 尾步发生约 355.68 ms
  JIT launch；该原始文件保留，不用于 steady-state 结论。最终 fixed-BLOCK
  小并发全量重测，所有校准分段均 <0.1 ms，没有以删除该次重复修饰结果。
- ECE 来自自适应验证观察到的 label，仍有裁剪选择偏差；
  7 次重复共享演进中的 bias，不作为独立统计样本给出置信区间。

### 15.5 验证与复现

已验证所有 final-series 逐步覆盖、target/draft/calibration 分段总和、
accepted≤verified≤drafted、生成配额、计数一致性、ECE 改善及无运行中 JIT。
`pytest tests/v1/spec_decode/test_adaptive_verification.py -q`：
`26 passed in 29.40s`；两脚本 ruff/format/py_compile 通过。
正式 vLLM 代码未修改；保留参考实现用于校准数学对照。

汇总：`optcal_summary.json`；原始结果：`optcal_final_*.json` 和对应日志。
初始系列、长上下文与 BF16 确定性负结果为 `optcal80_*.json`、
`optcal_long_*.json`、`optcal_invariant_*.json`；首轮实现对照和 bias
完整保存在 `optcal_final_implementation_{reference,fused}_64.json`。

从 vLLM 目录复现优化组合（先确认所选 GPU 空闲）：

~~~bash
CUDA_VISIBLE_DEVICES=6 .venv/bin/python ../dspark_longbench/run_concurrency.py --mode adaptive --num-reqs 128 --max-seqs 128 --gpu-util 0.8 --max-tokens 200 --repeat 7 --decode-timing --online-calibration --fused-calibration --calibration-lr 0.05 --cost-fit ../dspark_longbench/cost_fit_short.json --fit-decode-only --fit-calibration-ms 0.02 --out /tmp/optcal128.json
~~~

## 16. 步数根因与防饥饿验证优化（2026-11-23）

### 16.1 为什么拟合+校准的 step 可能更多

“拟合成本后验证 token 数一定不小于 raw”不是当前算法的性质。
预算是 argmax 预计接受量/预计成本，没有 raw 下界；成本曲线的基线、
边际斜率和 CUDA graph 切换改变，最优 budget 可以向任一方向变化。
在线校准还会降低 confidence survival 的累积乘积，进一步降低预算。

同一 128 并发运行轨迹、同一 CPU stale proposal 状态的四项反事实诊断
（81 个纯 decode batch，诊断同步开销不用于性能评价）：

| Confidence / 成本 | 平均 draft budget |
|---|---|
| raw / 原表 | 379.65 |
| raw / 拟合 | 352.94 |
| 校准 / 原表 | 334.40 |
| 校准 / 拟合 | 326.20 |

raw+拟合在 30/81 个状态低于 raw+原表；校准+拟合在 31/81 个状态低于
raw+原表。预算诊断使用额外双缓冲 raw confidence，与 calibrated stale
副本按同一时刻对齐，不把两个独立运行的 batch 当成相同状态。

另一个诊断直接比较 GPU actual caps 与 NumPy stable global top-k：
相同 total budget 时，raw/calibrated admission 仍有 921 个 request-step
分配不同。例如某个满 128 请求 batch，二者预算均384，但27个请求
的 cap 不同，其中12个请求比 raw 分到更短前缀。
总验证 token 更多并不意味着每个请求都验证得更多。

还需要区分“更准确”的含义：校准修正的是概率估计，不提高 target
验证正确性或 draft 模型本身的 token 预测能力。ECE 更小不保证
全局 survival 排序或每次 rollout 的接受长度更好。
即使同一步每请求验证前缀都更长，也只支持在相同候选下的即时
接受量不降低；未来 proposal 的位置和 block 边界会变，不能直接
推导整个生成过程的步数单调减少。

原目标优化 batch 内 expected token/cost，是吞吐局部目标；
引擎 batch-step 则由最慢请求与异步调度/收尾决定，二者不等价。
只提高全局 budget 会把名额集中给高 survival 请求，不一定加速 straggler。

### 16.2 新策略

保留 fused 在线校准和 fitted cost，增加可独立对照的实验选项：

1. `--min-drafts 2`：每请求先保留最多2个实际可用 draft 的验证前缀，
   防止低 confidence 请求长期每步仅前进一个 token；剩余预算仍按
   calibrated survival 排序。CPU expected yield 与 GPU admission 使用
   相同强制前缀，不把预留名额当作接受概率1。
2. `--tail-full-requests 32`：活跃请求 ≤32 时验证全部当前可用 draft，
   利用低并行度阶段较低的边际成本减少收尾步数。不是增加 drafting 长度。
3. `--yield-slack 0.01`：主体预算从预测效率距最优不超过约1%的候选中
   选择预计接受量最大的预算，而不是只取 argmax 单一预算。
   该约束是模型预测约束，不能保证实际成本只增加1%；收尾全验证策略
   是另一个显式分支，不受这个 slack 保证。

在256并发中1%松弛会增加 verify 时间，故单独测试 slack=0。
这不是根据请求ID调参；所有请求都使用相同的前缀、活跃数和成本规则。
这些是 opt-in 实验参数，默认仍为0，不直接修改线上默认策略。

### 16.3 排除初始化和计时误差

新增 `--paired-policies raw,zero,yield,yield,raw`：同一个 LLM 实例
与相同 startup profile/capture sizes 下分别跑 raw、旧融合组合和新策略。
每种策略独立 warmup，开始前清零学习 bias/累计误差；每种策略重复7次，
重复内保持在线更新。原表与拟合之间的区别保留，模型权重/KV/缓存配置
不变。raw 关闭校准与 floor，zero 使用原来的融合校准+拟合选择，
yield 启用新参数。记录真实纯 decode batch-step 和每请求 step，
避免将不同初始化导致的 raw 步数波动归功于新算法。

最终 inclusive 系列还保守地计入新 floor-admission kernel 的全部
GPU event 时间（约0.011–0.018 ms/step），并计入 update/publish。
原有 raw admission 与此前相同不计入范围，因而对新策略是更严格的
成本比较。target、draft、新增 admission/校准分段无重复计时。
prefill/mixed、sampling、CPU 预算选择与 inter-step 调度不计，
不从 wall time 推导 GPU decode 成本。最终三档共105次正式测量。

### 16.4 最终结果

以下对 raw/yield 各两组×7次合并取平均，zero 为7次平均；同引擎
重复不是独立统计样本。累计 verify=target forward，单位ms。

| 并发 | 策略 | decode batch步数 | 累计 verify | 总 decode（含新增开销） |
|---|---|---|---|---|
| 64，offset60 | raw | 78.00 | 982.89 | 1235.27 |
| 64，offset60 | 旧融合组合 | 77.29 | 961.67 | 1220.92 |
| 64，offset60 | 新策略 | **74.71** | **955.09** | **1209.11** |
| 128 | raw | 82.00 | 1613.65 | 2063.06 |
| 128 | 旧融合组合 | 82.86 | 1555.37 | 2020.08 |
| 128 | 新策略 | **79.86** | 1579.10 | 2037.43 |
| 256，offset60，slack0 | raw | 83.00 | 3078.88 | 3878.93 |
| 256，offset60，slack0 | 旧融合组合 | **80.57** | **3036.88** | **3835.26** |
| 256，offset60，slack0 | 新策略 | 82.00 | 3048.69 | 3852.19 |

64新策略相对raw：batch-step少3.29、verify累计少2.83%、总decode少2.12%。
独立初始化再次复核得到相同74.71 vs raw78步，并同时降低verify/总成本。
128新策略相对旧组合少3步；verify比旧组合增加约24ms，
但仍比raw低2.14%，总成本仍比raw低1.24%。这是用少量验证成本换步数
的明确权衡，不宣称同时优于旧组合的所有指标。
256原组合已经更优，新策略虽比raw步数/成本低，但没有胜过旧组合，
建议该范围保留原策略，而非统一替换。

独立初始化的128反例也保留：`stepgoal_final_b_128.json` 中
raw=79步、旧组合=83.14、新策略=79.86，仍比raw多0.86步；
但比旧组合少3.29步、verify和总成本仍低于raw。因此目前不能保证
新策略在所有初始化/workload 下 batch steps ≤raw。

### 16.5 Step口径、负结果与验证

- 优化的是引擎 completion/makespan 的 batch-step。累计 request-step
  不一定低于raw：64为 raw3338、新3400.57；128为 raw7181、新7434。
  新策略能让最慢请求提前结束，但多数请求平均接受长度仍可能低于raw。
  例如64最慢请求77→73.71步，batch78→74.71；不能把这说成所有请求
  都少走了步骤或平均接受长度超过raw。
- 单独增大slack、单独tail full或单独floor均不稳定：
  5%slack的128试验减少步数却增加verify/总成本；
  256使用1%slack也显著增大verify。所有探索结果保留在
  `stepgoal_pilot_*`、`stepgoal_tail*`、`stepgoal_floor*`、
  `stepgoal_joint_*`、`stepgoal_balanced_*`，不只保留正结果。
- 在FP8 + VLLM_BATCH_INVARIANT=1下，同引擎raw/zero/yield首轮
  128×200个生成token全部相同。该模式只作为输出正确性验证，
  不把其性能与默认非确定性模式混算。默认最终测量raw/new仍有
  不同输出请求（64=12、128=5、256=8），不能据此断言质量等价收益。
- Floor kernel通过N=1/16/128/256、floor=0/1/2的随机容量/预算测试：
  稳定top-k分配、精确budget、容量上界及最低可用前缀均正确。
  真实LLM诊断确认GPU caps与NumPy参考完全一致。
- 最终105次全部通过time覆盖/分段总和、accepted≤verified≤drafted、
  输出配额、request-step求和、最慢请求步数和observed ECE改善检查。
  `pytest tests/v1/spec_decode/test_adaptive_verification.py -q`：
  `26 passed in 30.09s`；ruff/format/py_compile通过。

汇总：`stepgoal_summary.json`，最终原始数据：`stepgoal_inclusive_*.json`；
预算/分配根因数据：`stepgoal_diagnostic_128.json`、
`stepgoal_allocation_diagnostic_128.json`、`stepgoal_floor_diagnostic_128.json`；
确定性验证：`stepgoal_invariant_128.json`。修改仍仅在实验仓库，
本轮没有提交或推送新的改动。

从vLLM目录复现64并发配对（先检查GPU空闲）：

~~~bash
CUDA_VISIBLE_DEVICES=6 .venv/bin/python ../dspark_longbench/run_concurrency.py --mode adaptive --num-reqs 64 --max-seqs 64 --prompt-offset 60 --gpu-util 0.8 --max-tokens 200 --repeat 7 --decode-timing --online-calibration --fused-calibration --cost-fit ../dspark_longbench/cost_fit_short.json --fit-decode-only --fit-calibration-ms 0.02 --min-drafts 2 --tail-full-requests 32 --yield-slack 0.01 --paired-policies raw,zero,yield,yield,raw --out /tmp/stepgoal64.json
~~~

## 17. 预计接受长度、survival 与实际 reach 直接观测（2026-11-24）

### 17.1 观测定义与对照

新增 run_concurrency.py 的 `--survival-diagnostics`，在每个真实纯 decode
verify 后、更新 bias 与覆盖下一 proposal 前，记录被验证 proposal 的 raw/cal
confidence、实际 verified cap、num_sampled、scheduled 数和 request IDs。
另记录预算当前读到的 CPU stale calibrated confidence；GPU 快照不逐步
同步，运行结束后统一取回。分析在 analyze.py 的 `--survival-files` 路径。
不将新增观测插桩的时间作为 decode 性能结论，不改预算或校准数学。

设 A 是实际接受的 draft 个数，j为1起始的位置：
- `S_j=prod(confidence_1..j)` 预测 `P(A≥j)`，即连续接受前j个draft。
- 到达并验证第j个draft的概率为 `P(A≥j-1)=S_(j-1)`，R_1=1。
  不能把 S_j 与 reach_j 直接比较，它们错开一位。
- 已分配cap内预计接受长度=`1+sum(S_j,j≤cap)`；实际长度=`1+A`。
  1表示 bonus/correction。GPU num_sampled 是本次验证原始结果，
  与 scheduler 最终丢弃已完成请求输出后的 metrics 口径可不同。
- 如果已经在cap内拒绝，后续前缀接受/reach可以判定为0；
  若接受了全部cap而cap<7，剩余位置是删失未知，不能当成拒绝。
  全block EL对这类step只报告实际上下界，不能将cap EL当完整block EL。

五组均同一空闲 GPU 6，greedy/fp8、200 token/request、同批短prompt
约2700输入token、max_model_len=4096、gpu-util=0.8，每组warmup后3次：
64/128原融合组合；128新策略(min-drafts2、tail32、slack1%)；
64/128强制所有7 draft全验证并继续在线校准，作为无admission删失参考。
强制全验证的轨迹与自适应轨迹不同，不能把它的结果当成每个被裁剪
原proposal的未验证真值，也不能混作相同输出下的性能对照。
纳入样本要求pure decode、scheduled=7、cap>0、num_sampled>0；
64原组合另排除3个cap0步骤，128原组合排除187个cap0步骤。

### 17.2 预计与实际接受长度

按相同request-step、相同实际cap计算，包含bonus，所有3次合并：

| 对照 | request-steps | raw预计EL | 校准预计EL | 实际EL | stale校准预计EL |
|---|---|---|---|---|---|
| 64 原组合 | 10763 | 4.180 | 3.573 | 3.684 | 3.439 |
| 128 原组合 | 22799 | 3.766 | 3.345 | 3.457 | 3.171 |
| 128 新策略 | 22545 | 3.850 | 3.397 | 3.502 | 3.301 |
| 64 全验证 | 10248 | 4.504 | 3.785 | 3.869 | 3.842 |
| 128 全验证 | 20127 | 4.487 | 3.845 | 3.928 | 3.906 |

校准显著消除了raw的平均乐观：128全验证偏差+0.559→−0.082；
64全验证+0.634→−0.085。两档残余平均EL低估接近，
不能凭之前verify时间差宣称128校准明显差于64。
逐step的噪声仍大：128全验证MAE raw1.426/校准1.425，
Pearson raw0.712/校准0.711，主要改善偏差而非逐step预测能力。

### 17.3 128全验证的逐位置survival/reach

20127个完整验证request-step，无删失；以下S_j与实际A≥j直接对照。
最后一列actual reach_j用于说明一位偏移，不与同一行S_j比误差：

| j | raw S_j | 校准 S_j | 实际 P(A≥j) | 实际 reach_j=P(A≥j−1) |
|---|---|---|---|---|
| 1 | 0.8718 | 0.8154 | 0.8138 | 1.0000 |
| 2 | 0.7291 | 0.6259 | 0.6263 | 0.8138 |
| 3 | 0.5809 | 0.4734 | 0.4819 | 0.6263 |
| 4 | 0.4565 | 0.3464 | 0.3568 | 0.4819 |
| 5 | 0.3567 | 0.2595 | 0.2790 | 0.3568 |
| 6 | 0.2763 | 0.1853 | 0.2093 | 0.2790 |
| 7 | 0.2155 | 0.1394 | 0.1605 | 0.2093 |

前三位置基本对齐，后段校准后略偏保守：第7draft的到达概率预测
R_7=S_6=0.1853，实际0.2093；7个全接受概率预测0.1394，实际0.1605。
64全验证同样存在尾部低估：S_7=0.1352，实际0.1531。

即使均值接近，桶内也不完全校准：128全验证S_7预测在0.6–0.7的
1346个步骤，平均预测0.6524，实际7个全接受概率0.8514。
说明逐位置统一bias可以改善平均误差，但不能保证高survival子群准确；
该证据支持进一步评估survival/reliability校准，不证明相关性或某一因素
是步数增加的唯一原因。

无删失survival汇总ECE(10 bins)：64 raw0.0906→校准0.0363，
128 raw0.0799→校准0.0329；conditional head ECE分别
64 0.0649→0.0413、128 0.0569→0.0366。
128在相同全验证观测口径下没有明显劣于64。

### 17.4 自适应选择偏差和stale预测

128原组合40.87%的request-step在cap处全接受但剩余tail未验证，
完整block接受长度无法直接观察。其完整block实际EL均值边界
[3.457,5.217]，校准预测3.814落在这个区间；
不能用完整预测EL3.814减cap内实际EL3.457声称过度乐观。
64原组合删失比例20.44%，128新策略33.34%；JSON中逐位置
记录known/censored数量、全样本概率上下界及observed-only metrics。

128原组合挑选出来的cap=7子群（3514步）校准预计EL5.994，实际6.752，
低估0.758；这个子群明显比全验证总体更容易接受，说明全局bias
对admission选中的高接受请求可能过于保守。该子群不是无偏随机样本。

另发现预算的延迟概率副本有额外预测问题：128原组合的当前
calibrated cap-EL MAE0.987、r=0.839；stale版本MAE1.270、r=0.642；
平均低估−0.112扩大为−0.286。全验证128当前cal r=0.711，
stale r=0.343，即使其均值偏差很小(−0.022)，单步预测仍不准。
这些是直接同验证结果对照，不是端到端时间推断。
不能据此断言移除stale必然提速，需在不引入每步同步的条件下做因果对照。

### 17.5 当前结论与验证

1. 校准确实改善全局EL偏差、conditional与survival ECE；
   “128校准不够准确导致verify更贵”不是现有数据支持的笼统结论。
2. 存在可定位的残余误差：高接受子群/后段概率被低估，
   以及预算使用的stale概率降低了单步预测质量。
3. 下一步若优化，应分别验证survival/reliability保序校准及
   无同步stale预算补偿，不能只追逐逐位置平均raw-y=0；
   本轮只是观测分析，没有为提高指标改lr或预算默认行为。
4. 原始GPU采样计数可包含scheduler随后丢弃的已完成请求输出，
   本节EL不与此前最终request metrics强行等同。重复共享在线学习
   与相同prompt，不给独立样本置信区间，也不声称模型准确率收益。

独立标量重算验证了五组cap-EL、实际接受、位置success及删失标记；
合成边界测试覆盖早拒绝、cap全接受未验证tail、全部7接受、
以及reach与survival一位偏移。已有回归：26 passed in 28.20s；
两实验脚本ruff/format/py_compile通过。

结果：`survival_diag_summary.json`；逐step原始预测和GPU结果：
`survival_diag_{combined_64,combined_128,new_128,full_64,full_128}.json`；
对应采集日志及`survival_diag_analysis.log`。代码变更仅在实验目录，
本轮未提交或推送。

从vLLM目录复现128完整验证概率对照：

~~~bash
CUDA_VISIBLE_DEVICES=6 .venv/bin/python ../dspark_longbench/run_concurrency.py --mode adaptive --num-reqs 128 --max-seqs 128 --gpu-util 0.8 --max-tokens 200 --repeat 3 --decode-timing --online-calibration --fused-calibration --cost-fit ../dspark_longbench/cost_fit_short.json --fit-decode-only --fit-calibration-ms 0.02 --tail-full-requests 128 --survival-diagnostics --out /tmp/survival_full128.json
.venv/bin/python ../dspark_longbench/analyze.py --survival-files /tmp/survival_full128.json --out /tmp/survival_analysis.json
~~~

## 18. 保序survival深度校准：概率更准，不保证步数下降（2026-11-24）

### 18.1 方法与接入

不是把深层survival直接乘任意系数。先沿用原在线逐位置bias：
`c_j=clip(raw_j-bias_j,0,1)`，`S_j=prod(c_1..c_j)`；
再用全验证标签拟合前缀概率本身的reliability映射：

```text
Z_j = sigmoid(1.4 * logit(S_j) + offset_j)
S_new,j = min(S_new,j-1, Z_j), S_new,0 = 1
q_new,j = S_new,j / S_new,j-1（previous为0时取0）
```

保留S=0和S=1端点，q比值显式clip到[0,1]。offset从浅到深是
`[-0.49237,-0.17786,0.06266,0.19678,0.38713,0.57652,0.63079]`。
这是一种逐深度保序logit校准：不是保证每个深层样本都抬高；
高置信与低置信子群会分别调整，目标是匹配真实前缀概率，而不是
制造更乐观的分数。累积最小值保证深度越深survival不增加。

用修正survival的相邻比值作为发布给vLLM的条件概率，使CPU stale
预算与GPU admission都通过原cumprod路径获得相同修正曲线；
单个Triton publish kernel完成七层映射，未增加逐步CPU同步。
保留RAW_BY_STATE/CAL_BY_STATE的原始conditional概率给在线bias更新
与ECE统计，不把新的q当作原head概率反向污染学习。
`--survival-profile survival_depth_profile.json`显式开启；未传参数
时仍使用之前的累计乘积，不更改线上vLLM源码或默认策略。

### 18.2 拟合与留出验证

训练仅使用 `survival_diag_full_128.json` 第0轮的6709个完整
验证request-step。对scale网格1.0–2.0拟合逐位置offset，使各深度
预计接受前缀均值匹配实际标签，按投影后训练Brier最小选择scale=1.4。
通过 `analyze.py --fit-survival-profile ... --train-run 0 --out ...`
可以精确复现scale/offset。训练数据不包含自适应删失位置。

留出原128数据的第1/2轮，并在64全验证数据上验证：

| 验证集 | 原校准预计EL | 新预计EL | 实际EL | 原→新survival ECE |
|---|---|---|---|---|
| 128留出后两轮 | 3.8398 | 3.9084 | 3.9277 | 0.03284 → 0.02611 |
| 64全验证 | 3.7848 | 3.8491 | 3.8694 | 0.03631 → 0.02750 |

Brier也分别由0.12452→0.12131、0.12291→0.11914。
这些验证使用同一prompt家族；64输入与128输入有重叠，后两轮也
共享相同生成轨迹与在线演进状态，不是严格独立的held-out benchmark。
曾测试raw/base survival凸混合，其均值更准但留出ECE变差，
因此没有采用该版本，不只按平均EL调高深度概率。

### 18.3 重新运行全验证的直接概率对照

重新采集128/64全验证各3轮及自适应轨迹各3轮，统一fp8、
约2700输入token、200输出token、gpu-util=0.8。以下128全验证
20127个request-step在同标签上对照base/修正值：

| 深度j | 原S_j | 修正S_j | 实际P(A≥j) |
|---|---|---|---|
| 1 | 0.8154 | 0.8126 | 0.8138 |
| 2 | 0.6259 | 0.6235 | 0.6263 |
| 3 | 0.4734 | 0.4792 | 0.4819 |
| 4 | 0.3464 | 0.3523 | 0.3568 |
| 5 | 0.2595 | 0.2764 | 0.2790 |
| 6 | 0.1853 | 0.2099 | 0.2093 |
| 7 | 0.1394 | 0.1607 | 0.1605 |

第7层保守偏差基本消除；full EL从3.8453→3.9146，实际3.9277；
平均低估0.0825→0.0131，逐step MAE1.4252→1.3441。
survival ECE0.03285→0.02626、Brier0.12451→0.12136。
64全验证也更接近实际：S7原0.1352→新0.1570，实际0.1531；
EL3.7848→3.8491，实际3.8694，仍需观察跨workload泛化。

自适应运行中，修正预测更接近cap内实际EL（128 base3.3898→
新3.5379，实际3.5043；64 base3.5250→新3.6509，实际3.6370），
部分后段observed-only均值则偏乐观。不能将其与全验证总体的
概率直接混算：自适应选择改变可观测样本，cap全接受未验证tail
仍是删失。本轮分析明确记录了known/censored及上下界。

### 18.4 实际decode性能与限制

另用空闲GPU5做同引擎raw/base/修正/修正/base配对，不开
survival诊断快照；未增加min-drafts、tail full或yield slack。
每个策略段重复5次，base和修正各合计10次；calibration学习状态
开始前归零，重复内在线更新。性能不采用有观测插桩的诊断运行。

| 并发 | 原校准+拟合步数 | 修正后步数 | 原总decode GPU ms | 修正后总decode GPU ms |
|---|---|---|---|---|
| 64 | 71.7 | 73.4 | 1166.07 | 1170.68（+0.40%） |
| 128 | 83.0 | 85.0 | 2002.83 | 2009.19（+0.32%） |

GPU校准/发布总开销仍小：64约0.02125→0.02248 ms/step，
128约0.02116→0.02251 ms/step，新增约1.3微秒/step。
表中包括target、draft与全部校准GPU event区间；
排除prefill/mixed、sampling、CPU预算与inter-step调度。
这个小幅退化处于组内波动量级，不宣称显著劣化；但实际步数确实
没有改善，不能将“survival校准更准”宣传成“吞吐更好”。
概率保序不意味着跨深度/跨请求排序保持原样；修正会改变budget和
admission，整体步数是由后续proposal与慢请求决定。
只修正survival不能消除stale副本的时效误差，也没有直接优化
completion/makespan或执行成本模型。

因此该参数是概率诊断/实验选项，目前不作为默认性能替代方案。
参数仅校准过当前Qwen3-8B DSpark/短prompt家族，不应直接用于
其他模型或长上下文。没有为了得到更好成本结果调整拟合系数或lr。

### 18.5 正确性与复现

- GPU/NumPy在N=1/2/16/64/128/255/256验证：概率严格[0,1]、
  depth survival非递增、原raw/base-cal状态隔离、端点保留。
- 实际四组采集数据逐step重算曲线，最大绝对误差约3.30e-7，
  小于1e-6阈值。50次最终性能测量通过时序覆盖/累计时间和指标合约。
- `VLLM_BATCH_INVARIANT=1`、fp8的64并发，raw/原校准/修正
  首轮所有64×200输出token IDs一致。该模式不用于默认性能提升结论。
  默认fp8配对原校准vs修正首轮64/128分别有12/7个请求输出不同。
- 原v1发布比值出现少量1+float32 epsilon；最终显式clamp修复，
  保留原始文件且重新采集v2，不通过放松数据断言掩盖范围越界。
- 首次GPU2配对因外部进程释放显存使startup profile失败，
  无结果纳入分析；完整配对在检查空闲的GPU5上重新执行。
- 回归测试26 passed in 29.54s；三脚本ruff/format/py_compile通过。

汇总 `survival_correction_summary.json`，参数 `survival_depth_profile.json`；
直接概率对照 `survival_corrected_v2_analysis.json`，原始快照为
`survival_corrected_v2_{full,adaptive}_{64,128}.json`；
成本与步数 `survival_corrected_v2_paired_{64,128}.json`；
确定性输出 `survival_corrected_v2_invariant_64.json`。
本轮全部改动仍在dspark_longbench，未提交或推送。

拟合及使用示例（vLLM工作目录，先确认GPU空闲）：

~~~bash
.venv/bin/python ../dspark_longbench/analyze.py --fit-survival-profile ../dspark_longbench/survival_diag_full_128.json --train-run 0 --out /tmp/survival_depth_profile.json
CUDA_VISIBLE_DEVICES=6 .venv/bin/python ../dspark_longbench/run_concurrency.py --mode adaptive --num-reqs 128 --max-seqs 128 --gpu-util 0.8 --max-tokens 200 --repeat 3 --decode-timing --online-calibration --fused-calibration --cost-fit ../dspark_longbench/cost_fit_short.json --fit-decode-only --fit-calibration-ms 0.02 --survival-profile /tmp/survival_depth_profile.json --out /tmp/survival_corrected128.json
~~~

## 19. 选回原组合：baseline/raw/拟合+校准五档对照（2026-11-24）

### 19.1 配置与计时口径

用户选择原组合，本轮仅通过现有实验参数重新测量；不修改算法默认值，
不删除已实现的survival修正与步数优化实验，也未修改正式vLLM源码。

- Baseline：DSpark固定生成/验证7 draft，不启用adaptive verification。
- Raw：raw confidence、原adaptive verification成本表，无在线bias校准。
- 拟合+校准（原组合）：GPU融合逐位置在线bias校准，lr=0.05；
  `cost_fit_short.json` 固定token/KV成本拟合；wall项=0，
  预算额外计入0.02ms校准GPU成本。
- 明确关闭：survival profile、min-drafts、tail-full、yield-slack；
  也关闭survival/budget诊断，避免其快照/同步干扰性能。
- 同一空闲H100 GPU6串行运行N=16/32/64/128/256，max_seqs=N，
  每请求greedy生成200token，fp8 KV、max_model_len=4096、
  max_batched_tokens=8192、gpu_util=0.8。使用同批120条短prompt
  平均约2700输入token；取前N条，N>120循环，prompt-offset=0。
- 每组独立初始化模型和startup profile，warm prefix cache后测5次。
  共15组、75次正式测量。calibration bias从warmup延续到正式重复，
  五次重复不当作独立初始化样本。

只统计pure decode的target forward + draft proposal +新增校准GPU事件
区间；排除prefill/mixed、零token调用、sampling、CPU预算与inter-step
调度。累计decode成本不是wall/step，事件耗时也不是纯kernel求和。
等效吞吐=N×200生成token配额/平均累计decode GPU秒数；
不等同于端到端serving吞吐，也不能用这个分母宣称TTFT/TPOT收益。

### 19.2 本轮decode GPU配额等效吞吐

单位tok/s，按累计decode均值计算，最后列为相对raw的吞吐比变化。

| 并发 | Baseline | Raw | 原拟合+校准 | 原组合相对Raw |
|---|---|---|---|---|
| 16 | 4304 | 4401 | 4233 | −3.84% |
| 32 | 7090 | 7791 | 7932 | +1.81% |
| 64 | 9350 | 10663 | 10782 | +1.11% |
| 128 | 10584 | 12127 | 12566 | +3.62% |
| 256 | 11304 | 13131 | 13250 | +0.90% |

原组合相对固定7draft baseline，五档吞吐比变化依次为
−1.65%、+11.87%、+15.32%、+18.73%、+17.21%。
这些是本轮实际运行轨迹结果，不能直接作为其他初始化/环境下的保证。

### 19.3 累计成本、步数和分段

累计decode GPU时间单位ms，mean ± std：

| 并发 | Baseline | Raw | 原拟合+校准 |
|---|---|---|---|
| 16 | 743.58 ± 0.18 | 727.05 ± 0.13 | 756.04 ± 1.60 |
| 32 | 902.64 ± 0.64 | 821.47 ± 1.00 | 806.89 ± 2.92 |
| 64 | 1369.01 ± 3.40 | 1200.42 ± 1.39 | 1187.19 ± 3.32 |
| 128 | 2418.75 ± 6.54 | 2110.94 ± 6.13 | 2037.23 ± 7.19 |
| 256 | 4529.34 ± 9.88 | 3899.04 ± 5.35 | 3864.16 ± 6.52 |

| 并发 | Baseline batch步数 | Raw batch步数 | 原组合batch步数 | 原组合target/draft/cal累计ms |
|---|---|---|---|---|
| 16 | 76 | 73 | 75.8 | 596.42 / 158.23 / 1.39 |
| 32 | 77 | 70 | 69.2 | 639.88 / 165.70 / 1.31 |
| 64 | 77 | 71 | 72.6 | 933.93 / 251.73 / 1.54 |
| 128 | 81 | 85 | 83.6 | 1563.54 / 471.91 / 1.79 |
| 256 | 82 | 83 | 82.6 | 3050.62 / 811.75 / 1.79 |

原组合calibration约0.0183/0.0190/0.0212/0.0214/0.0217ms/step，
仍是融合后的低开销版本。64原组合步骤比raw多，
但target verify累计便宜，最终仍有正收益；不把步数本身当作吞吐。

### 19.4 结论、限制与验证

- 本轮原组合在32/64/128/256比raw更低的累计decode成本；
  16仍退化，建议不要宣称原组合覆盖所有并发收益。
- 32/128的结果和此前实验有波动。特别是32此前组合曾退化，
  本轮则有正收益；每组独立startup profiling改变成本表与预算选择，
  默认FP8数值/执行形状改变输出轨迹，当前这张表不是稳定增益保证。
  组内5次std不包含重新初始化、不同数据分布或外部资源竞争波动。
- 本轮对照保持同一输入/输出token配额，但默认非batch-invariant
  FP8下原组合vs raw首轮输出不同请求数为16/30/7/10/9。
  不宣称相同输出或任务准确率下的性能收益；之前的确定性验证
  不自动替代本轮数据的模型质量评测。
- 75次全部核验参数、生成配额、accepted≤verified≤drafted、
  分步覆盖、target/draft/cal累计时间、request-step求和与累计
  calibration label数的更新。各组日志有对应wrote完成证据。
- 脚本ruff/format/py_compile检查通过，本轮没有改脚本代码，
  没有提交、推送或部署，也没有将后续实验参数设为默认。

结果汇总：`original_compare_summary.json`，包含输入/脚本SHA256、
配置、所有均值/std、步数、EL、验证比例和输出差异；
原始数据与完成日志：`original_compare_{baseline,raw,combined}_{16,32,64,128,256}.{json,log}`。

原组合复现示例（vLLM目录，先确认GPU空闲）：

~~~bash
N=128
CUDA_VISIBLE_DEVICES=6 .venv/bin/python ../dspark_longbench/run_concurrency.py --mode adaptive --num-reqs $N --max-seqs $N --gpu-util 0.8 --max-model-len 4096 --max-batched-tokens 8192 --kv-cache-dtype fp8 --max-tokens 200 --repeat 5 --prompt-offset 0 --decode-timing --online-calibration --fused-calibration --calibration-lr 0.05 --cost-fit ../dspark_longbench/cost_fit_short.json --fit-decode-only --fit-calibration-ms 0.02 --min-drafts 0 --tail-full-requests 0 --yield-slack 0 --out /tmp/original_combined128.json
~~~


## 20. 新策略：512预算上限 vs 单个1024 FULL graph（2026-11-24）

### 20.1 实验与实现

同一H100 GPU6串行，128请求/max_seqs128，相同short prompts（offset=60、
约2700输入token），greedy/ignore_eos，每请求200输出，FP8 KV、model_len4096、
batched_tokens8192、gpu_util0.8。新策略固定min_drafts2、tail_full_requests32、
yield_slack0.01，融合在线校准lr0.05及decode成本拟合/0.02ms预测校准成本；
不使用survival修正。这是新策略的专项实验，不更改用户此前选择的原组合默认。

三组：控制组（FULL<=512、预算不设上限）、Cap512（pure decode target总量<=512）、
Single1024（预算不设上限、保留原FULL桶且仅新增1024）。各两次独立初始化，
每次warmup后5轮；第二轮反向执行，共30次正式测量。

只修改外部run_concurrency.py，通过运行时patch扩展adaptive target图网格；
未修改vLLM源码。新增--decode-target-token-cap、--extra-target-full-capture-token、
--record-graph-plan。cap在预算优化前限制候选量，含非draft token，prefill/mixed豁免；
tail override不能绕过cap，最低前缀不满足时显式报错。真实capture计划核验：
原28个target FULL图->29个，仅新增1024；piecewise和draft捕获计划完全一致。
没有额外捕获640/768/896图。预算padding同步真实FULL桶，513–1024均按1024估价。

指标为pure decode target CUDA事件+draft proposal CUDA事件+全部新增校准/admission事件；
排除prefill/mixed、独立target sampling阶段、CPU预算及调度、初始化/capture。
draft proposal区间含draft侧准备/融合采样，不称为纯draft forward或纯kernel时间。
等效吞吐=25600*1000/累计decode均值，不是serving吞吐。

### 20.2 独立初始化对照

两次初始化各5轮合并均值；时间ms，std只是组内/合并描述，不是稳定收益保证。

| 方案 | Decode累计ms | target/draft/cal累计ms | Decode步数 | FULL比例 | 等效tok/s |
|---|---:|---|---:|---:|---:|
| 新策略原样 | 2069.90 ± 8.90 | 1597.25/469.73/2.92 | 83.30 | 90.76% | 12368 |
| target<=512 | 2062.69 ± 9.22 | 1577.39/482.37/2.93 | 84.40 | 100.00% | 12411 |
| 单个额外1024图 | 2052.33 ± 6.17 | 1576.30/473.28/2.74 | 83.70 | 100.00% | 12474 |

Single1024相对Cap512等效吞吐+0.505%，省10.36ms；两次初始化分别+0.301%/+0.708%。
相对原样控制组，Cap512+0.350%，Single1024+0.856%。新增图不是明显大幅提速。

新增图时>512的步骤每轮只有3次，实际全为1024 target token并FULL重放。
这是图桶padding改变成本估计/预算选择后的结果，不是把原7.7次非FULL验证
原封不动换成更快的graph；图执行与预算轨迹同时改变。1024 FULL成本使用原<=512
拟合系数外推，实测新增桶预测MAE约1.50/1.75ms，未重新拟合或改写训练来源。

### 20.3 同引擎复核与干扰排除

首次额外配对graph_compare_paired_128.json出现2051–2989ms突增，
GPU6另有外部进程，组内std377–404ms；整组保留原始记录但排除性能结论。
未停止/修改其他用户进程。GPU空闲后补做两次同引擎交错对照，顺序分别
cap512/yield/yield/cap512和yield/cap512/cap512/yield，各block5轮，共40次。
两策略共享模型、startup成本表和capture计划，block前重置bias并独立warmup。
Cap512在该复核中也已capture1024但不使用它，隔离预算/实际执行差异；
显存部署代价仍取独立初始化对照。约2s采样GPU进程/时钟/功耗，48/49次采样
未观察到外部GPU6进程；监测不是GPU独占锁。

| 同引擎复核 | target<=512 | 使用额外1024图 |
|---|---:|---:|
| 累计decode ms | 2063.14 | 2060.01 |
| 累计target ms | 1577.59 | 1582.87 |
| 累计draft ms | 482.68 | 474.44 |
| 累计cal/admission ms | 2.87 | 2.71 |
| decode步数 | 84.70 | 83.75 |

该复核Single1024仅领先0.152%，约省3.13ms；
两次初始化分别+0.063%/+0.240%。graph相对cap实际多花5.28ms target，但少花
8.24ms draft和0.16ms校准，少约0.95步，净收益极小。并非FULL比例100%就必然更快。

### 20.4 显存、结论与验证

独立初始化总capture显存约1.24->1.99GiB，增加约0.75GiB；capture时间约
11–12->13s（不计入decode指标）。各组KV容量充足、正式5轮均仅排除1个prefill/mixed
步骤，日志无preemption/OOM证据。启动allocator保留量本身有变化，不把KV容量差异
当作提速原因。默认FP8首轮相对control_a输出不同请求数：cap512为7，graph为6；
同一控制组重新初始化也有4个不同请求。不声称质量等价，未做任务准确率评测。

结论：两种方法几乎打平，单个1024图在本次验证中微弱领先，但收益不够大，
不能证明值得固定增加0.75GiB capture显存。若优先简单与显存，倾向Cap512；
若优先减少step且显存宽裕，Single1024可保留为可选实验。结论仅覆盖128并发、
该prompt批次与单个1024桶，不外推其他并发或多桶捕获。

70次有效正式测量全部核验128*200输出配额、accepted<=verified<=drafted、
逐步CUDA计时与汇总求和、cap以及capture模式/计划；新增admission成本全部计入。
预算边界检查覆盖48个可行情形、prefill豁免及不可行最低前缀拒绝；既有adaptive
pytest为26 passed，ruff/format/语法检查通过。未提交、推送或部署。

汇总：graph_compare_summary.json。原始独立初始化：
graph_compare_{control,cap512,graph1024}_{a,b}_128.{json,log}；
无干扰配对：graph_compare_paired_{clean_a,clean_b}_128.{json,log,telemetry.json}。


## 21. Torch Profiler + Perfetto decode trace（2026-11-30）

复用并更新profile_step.py，调用现有run_concurrency.py的第三种配置：
融合在线校准＋成本拟合＋min_drafts2＋tail32＋slack0.01＋仅新增1024 FULL桶。
128并发/200输出/offset60/FP8 KV/model_len4096/batched_tokens8192/gpu_util0.8。
一次完整generation warmup后，在正式generation首个纯decode batch启动profiler，
抓取连续10步；CPU＋CUDA活动、不采集shape/stack/memory额外快照。

完整step跨GPUModelRunner.execute_model及sample_tokens，不能只抓前者：
后者还执行target采样、校准、draft proposal和confidence发布。trace标注有
budget_cpu、admission_floor、target_FULL、target_sampling、calibration_update、
calibration_publish、draft_proposal、decode_step以及final_capture_flush。
包含inter-step调度与独立sampling，故本trace范围比论文decode计时更广；
profiling有扰动，CPU/GPU区间嵌套和重叠，不直接用来宣称吞吐。

首次GPU7抓取在初始化时遇到其他进程释放显存造成profiling assertion，
没有绕过检查，也没有停止其他进程。切换空闲H100 GPU3后按原0.8配置成功，
在Perfetto内显示逻辑GPU0对应物理GPU3。生成配额128*200完成。

主trace：trace_gacv1024_decode128.json（11.58 MB，31,089事件）；
压缩版：trace_gacv1024_decode128.json.gz（约0.59 MB，解压内容一致）。
有6,066 CUDA kernel、10个CPU decode_step标注，前2步target1024、后8步512，
全部FULL。update_fused/publish_fused实际GPU kernels存在。
meta.json保存配置/step/capture计划，summary.json保存验证摘要，
run.json为本次instrumented运行结果，不纳入性能实验表。

Perfetto官方v59.1 trace_processor_shell实际导入成功，二进制SHA256匹配官方
manifest；查询确认10步、6,066 kernel、6,738 flow links及2/8次FULL1024/512。
导入器提示1,664个slice_spill_overlapping_complete_event：GPU/CPU完整区间
有交叠，移入overflow轨道显示，导入器明确说明未丢失数据。保留原始trace，
不删事件来伪造无警告结果。导入检查见trace_gacv1024_decode128.perfetto.txt。

查看：在 https://ui.perfetto.dev 选择Open trace file，打开上述json；也可使用
json.gz。搜索dspark/target_FULL查看两个捕获桶，搜索dspark/calibration查看
融合校准，展开GPU stream7看实际kernels。选中CPU算子可沿flow定位GPU工作。
final_capture_flush是抓取结束时显式synchronize，不是新增的每步算法开销。

本地复核命令（临时工具路径，不上传trace）：

~~~bash
/tmp/dspark-perfetto/trace_processor_shell trace_gacv1024_decode128.json -Q "SELECT count(*) FROM slice WHERE category='kernel';"
~~~

脚本ruff/format/py_compile通过，真实GPU运行核验trace事件及输出配额；
未提交、推送或上传到外部文稿/trace服务。


## 22. Gemma4迁移与当前资源阻塞（2026-12-01）

本地目标Gemma4-12B-it（Unified文本路径）和Gemma4DSparkModel block7已加载运行。
为避免直接使用Qwen token IDs，build_short_prompts.py新增--model/--out，
重建120个Gemma4 tokenizer输入，约1799–3600token、平均2700，来自30个样本。
run_concurrency.py新增--model、--draft-model、--language-model-only及
--draft-kv-cache-dtype，Qwen默认不变；raw也可记录capture计划。

Gemma4 draft在H100使用FP8 KV遇到已知非因果attention准确性保护：
SM90 FP8 MMA noncausal full attention has known accuracy errors。
不绕过该保护；保持target FP8、draft改BF16 KV后成功。无模型权重修改。
该配置与Qwen实验draft KV不完全相同，不能跨模型直接比较绝对速度。

已完成raw64/128各2次warmup后测量，累计target+draft decode约
2138.57/3506.05ms（64/128输出配额分别12800/25600）；无在线校准，
不是完整方法收益。随后在空闲GPU3实际捕获仅新增1024 FULL图，raw128
2次为3583.90ms/90步；固定7draft baseline128独立初始化3次为
3947.71ms/78步。最后两组有GPU进程监测，未观察到外部GPU进程，
输出配额、accepted<=verified<=drafted、逐步计时求和均通过。

analyze.py新增三特征非负最小二乘成本拟合，枚举活跃系数子集、无SciPy依赖。
训练使用repeat0、repeat1留出（同工作负载而非独立分布），含实际1024图。
cost_fit_gemma4_graph.json的FULL/non-FULL训练样本246/6，
留出MAE1.686/1.670ms。non-FULL样本很少，泛化尚不充分；没有复用Qwen系数。
合成数据精确系数恢复/留出误差检查通过，既有adaptive pytest26 passed，
修改脚本ruff/format/py_compile通过。

完整方法（融合校准、最低前缀2、tail32、slack.01和1024图）及同引擎对照
仍未验收：多次启动时确认空闲，但其他任务随后进入相同GPU；其中一次OOM，
其余检测到共享负载后只终止自身测量。用户选择保留GPU3后仍发生3次外部占用，
包括最后一次在capture后/校准warmup阶段中断，不能拿partial log当作完成。
未停止其他任务、未跳过安全检查、未发布方法提速结论。

进度/有效结果/排除记录见gemma4_experiment_status.json；原始成本和baseline
JSON及telemetry保留。Gemma4正式方法结果尚不能写入论文主结果表。


## 23. Gemma4完整对照：负结果（2026-12-10）

在利用率为0的空闲GPU3上完成Gemma4完整配对对照。常驻进程占约16GB，
gpu_util降至0.6避免OOM；时钟1980MHz正常。三块有效运行前均确认利用率0，
运行中监测未发现外部进程进入。GPU7曾因时钟仅375-495MHz导致所有执行慢约3倍，
GPU6/GPU3早前OOM/外部进程运行全部排除，不纳入结论。

128并发、每请求200输出、Gemma4 tokenizer输入（平均2700token）、
greedy/ignore_eos。target KV为FP8，draft KV为BF16（H100对draft FP8非因果
attention有已知准确性保护，不绕过）。成本拟合使用Gemma4专属轨迹，
包括实际捕获的1024 FULL图，FULL留出MAE1.69ms；没有复用Qwen系数。
配对在同一引擎/同一成本表下进行，顺序raw/zero/yield/yield/raw。

解码GPU成本（target+draft+新增校准/admission；排除prefill/独立sampling/CPU）：

| 策略 | 累计decode ms | 步数 | 等效tok/s |
|---|---:|---:|---:|
| 固定7draft baseline（独立初始化3次） | 2737.49 | 82.33 | 9352 |
| 同引擎raw adaptive（合并6次） | 2566.01 | 87.17 | 9977 |
| 同引擎zero：融合校准＋成本拟合（3次） | 2572.48 | 86.00 | 9951 |
| 同引擎yield：完整方法＋1024图（合并6次） | 2601.93 | 86.50 | 9839 |

配对顺序为raw/zero/yield/yield/raw，每块3次，首尾raw存在漂移（首块2505.69ms、
尾块2626.32ms），因此以合并6次raw为基准更稳健：zero退化约0.25%，
完整方法退化约1.38%。若只取首块raw比较，方法退化约3.4%，但这会夸大
顺序效应；两种口径都显示Gemma4上没有收益。步数基本持平或略增，
验证与draft耗时并未下降。Qwen3-8B上有效的收益未迁移到Gemma4-12B。

结论：当前方法不具备跨模型普适性。Gemma4专属成本拟合已排除"复用Qwen
系数"解释，退化更可能来自逐位置confidence与成本收益关系在两种drafter/
架构间不迁移。投稿论文不能把Gemma4写成正面结果；建议作为负结果/局限性，
并补充跨模型校准诊断后再考虑泛化主张。结果见gemma4_final_summary.json。


## 24. Profiler对比：Qwen vs Gemma4为何无收益（2026-12-10）

在空闲GPU0（利用率0、时钟1980MHz）抓取Gemma4完整方法的CPU+CUDA trace，
与已有Qwen GACV-1024 trace对比。两者均为128请求、10个decode step、完整
target/sampling/校准/draft/scheduling标注。trace用于看kernel构成与预算形状，
不作为吞吐测量（profiler本身有显著开销）。

| 指标 | Qwen3-8B | Gemma4-12B |
|---|---:|---:|
| 指标（排除mixed步后） | Qwen3-8B | Gemma4-12B |
|---|---:|---:|
| kernel总耗时（profiled） | 286ms（10步纯decode） | 555ms（8步纯decode） |
| GEMM占比 | 52.0% | 39.0% |
| attention占比 | 39.9% | 51.2% |
| 验证桶 | 1024x2+512x8 | 1024x5+512x3（纯decode） |

更正：初次对比把Gemma4的mixed step0/1（target=8192/2385，含prefill残留）
算进decode kernel，不公平。排除后Gemma4为8步纯decode。
**性能实验数字不受影响**：run_concurrency.py:771只统计pure_decode步，
prefill/mixed从不进入decode成本，raw/zero/yield的负结果成立。

关键发现：
1. Qwen预算落在捕获桶内且全部FULL，1024步约41ms、512步约30ms，稳定。
   Gemma4纯decode步的budget=896（每请求7个draft的上限）、target=1024 FULL，
   还有一次2385 token的eager step，但它不是"预算选出来"的：
   该步是mixed step（含chunked-prefill残留），target=non_draft(1636)+budget(749)，
   non_draft是强制喂给target的prefill token，预算无权裁剪；1636+749=2385
   超过捕获上限1024，所以走NONE/eager。这是prefill边界效应，
   不是成本模型主动选择大验证。Gemma4的1024步在profiler下从71ms到231ms
   剧烈波动，512步稳定54ms。
2. Gemma4出现Qwen没有的FA4 cutlass FlashAttention forward kernel（58ms），
   以及更大GEMM tile（320x128，232ms）。attention占比从39%升到49%，
   目标验证随预算增长呈超线性。
3. 成本拟合在已测形状上MAE约1ms、校准ECE1.7%，都准确；问题不在估计精度，
   而在估计驱动Gemma4进入验证昂贵区间，而accepted在raw/zero/yield几乎相同，
   多验证不换来有效输出，所以没有收益。
4. Qwen的收益来自把验证维持在廉价捕获桶并减少不划算验证；Gemma4的架构
   （异构head 256/512、FA4、draft读target KV）使同样预算规则落入高成本区。

trace_gemma4_gacv_decode128_full3.json为有效满批对比；v1/v2/v3为调试残留，
v4为93请求tail trace，均不作为满批对比。结论：这是方法不跨架构泛化的
kernel级证据，支持把Gemma4写成论文负结果与局限性。详见
trace_model_comparison.json。未提交、未推送。
