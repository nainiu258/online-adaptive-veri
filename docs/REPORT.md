# Qwen3-8B + DSpark on LongBench-v2：接受长度与 confidence head 输出测试

日期：2026-11-17

## 配置

- Target：`/data/hf_models/Qwen3-8B`（BF16，36 层，vocab 151936）
- Draft：`/data/hf_models/dspark_qwen3_8b_block7`（`Qwen3DSparkModel`，block_size=7，
  target_layer_ids=[1,9,17,25,33]，含 `markov_head` / `confidence_head.proj`）
- vLLM：本仓库 editable 安装（`0.33.0rc1.dev1718+g8ca766326`），单卡 H100
- 解码：`temperature=0`（greedy），`max_tokens=256`，`ignore_eos=True`，
  `max_model_len=max_num_batched_tokens=40960`，`max_num_seqs=1`
- `num_speculative_tokens=7` → 每步最多 7 个 draft + 1 个 bonus，接受长度上限 8
- 数据：LongBench-v2（`/data/workspace/chenpengfei/datasets/LongBench-v2/data.json`）中
  30 条、context 10.0k–31.0k tokens（全部 `short` 类，覆盖 6 个 domain），
  prompt 使用官方模板 + Qwen3 chat template（`enable_thinking=False`）
- 共 1915 个 verify step，7404 个 (confidence, accepted) 样本

两种模式：

1. `baseline`：DSpark 推测解码，关闭 adaptive verification（confidence head 不参与）。
2. `adaptive`：`enable_adaptive_verification=true`，confidence head 打开，其输出同时被
   逐 step 捕获并与真实接受结果对齐。

> confidence 捕获方式：`VLLM_ENABLE_V1_MULTIPROCESSING=0` 下对
> `DSparkSpeculator.propose` 做进程内 monkeypatch，读取
> `draft_token_confidence_probs`，用下一个 decode step 的 `num_sampled-1` /
> `per_step_accepted` 对齐验证。对齐校验：sampled-derived accepted 与
> `per_step_accepted` 完全一致（30/30 prompt，0 失败）。

## 接受长度（baseline）

| 指标 | 值 |
|---|---|
| 加权平均接受长度（1 + accepted/steps） | **4.039**（上限 8） |
| draft token 接受率 accepted/drafted | **0.434** |
| 每 prompt 接受长度 mean / median | 4.225 / 3.924 |
| 每 prompt 接受长度 min / max / std | 3.036 / 6.293 / 0.935 |

每步接受 0..7 个 draft 的占比：
`[0.172, 0.191, 0.139, 0.119, 0.080, 0.075, 0.052, 0.173]`
—— 明显双峰：17.2% 的 step 一个都不接受，17.3% 的 step 7 个全接受。

按 domain：

| domain | n | steps | 接受长度 |
|---|---|---|---|
| Code Repository Understanding | 3 | 229 | 3.362 |
| Long In-context Learning | 7 | 437 | 4.119 |
| Long Structured Data Understanding | 1 | 61 | 4.279 |
| Long-dialogue History Understanding | 7 | 372 | 4.876 |
| Multi-Document QA | 6 | 428 | 3.624 |
| Single-Document QA | 6 | 388 | 3.966 |

按 context 长度：<15k → 3.775；15k–25k → 4.612；>25k → 3.903（非单调，任务构成不同）。

## adaptive verification / confidence head

- baseline 与 adaptive 的 `per_step_accepted` **完全相同**（30/30 prompt），
  接受长度仍为 4.039。单请求 batch 下 adaptive verification 几乎不裁剪预算：
  1915 步中只有 4 步把 verified 从 7 降到 3。也就是说，该设置下 confidence head
  不影响接受长度，可直接用于观察其输出。

### confidence 值分布（7404 个位置）

mean 0.822，p10 0.521，p50 0.893，p90 0.999，max 1.000；整体偏乐观。

### 校准（conditional acceptance）

| position | n | mean conf | empirical accept | gap | Brier |
|---|---|---|---|---|---|
| 0 | 1915 | 0.866 | 0.828 | +0.038 | 0.1056 |
| 1 | 1585 | 0.810 | 0.770 | +0.040 | 0.1325 |
| 2 | 1220 | 0.801 | 0.782 | +0.019 | 0.1335 |
| 3 | 954 | 0.806 | 0.762 | +0.044 | 0.1515 |
| 4 | 727 | 0.805 | 0.788 | +0.016 | 0.1274 |
| 5 | 573 | 0.808 | 0.750 | +0.058 | 0.1551 |
| 6 | 430 | 0.813 | 0.770 | +0.043 | 0.1437 |

整体：mean conf 0.8219 vs 经验接受率 0.7861（bias +0.036），
Brier 0.130，log-loss 0.399，**ECE(10 bins) 0.038**。

分桶可靠性：

| bin | n | mean conf | empirical |
|---|---|---|---|
| [0.1,0.2) | 18 | 0.172 | 0.111 |
| [0.2,0.3) | 71 | 0.254 | 0.352 |
| [0.3,0.4) | 200 | 0.358 | 0.355 |
| [0.4,0.5) | 370 | 0.455 | 0.457 |
| [0.5,0.6) | 465 | 0.554 | 0.525 |
| [0.6,0.7) | 699 | 0.652 | 0.562 |
| [0.7,0.8) | 848 | 0.751 | 0.642 |
| [0.8,0.9) | 1118 | 0.853 | 0.809 |
| [0.9,1.0) | 3615 | 0.974 | 0.959 |

中高置信区间（0.6–0.8）过自信最明显（0.65→0.56、0.75→0.64），
0.9 以上基本校准。

### 预测接受长度 vs 实际

每步用 `1 + Σ cumprod(conf[0..6])` 预测：

- 预测 4.396 vs 实际 4.039，**偏乐观 +0.357**，MAE 1.363，RMSE 1.724
- 逐 step Pearson r = 0.729
- 逐 prompt 平均后：r = **0.961**，MAE 0.370

即 confidence head 能很好地排序不同 prompt 的接受长度，但整体高估约 9%。

## Adaptive verification 效果（高并发 A/B）

单请求（batch=1）下 adaptive verification 几乎不生效，因此另做高并发对照：

- 120 条互不相同的 LongBench-v2 prompt（1.8k–3.6k tokens，从 30 条长样本截断 context 得到）
- 每请求生成 200 token（greedy），`kv_cache_dtype=fp8`，`gpu_memory_utilization=0.9`
- 先跑一次 warmup 填满 prefix cache，再连续测 3 次取 mean±std（std < 0.01 s，非常稳定）
- 并发 64（64 个不同 prompt）与并发 256（120 unique prompt 循环填充）

| 并发 | 模式 | 耗时 (s) | 吞吐 (tok/s) | 接受长度 | verified/drafted | 预算生效的 step |
|---|---|---|---|---|---|---|
| 64 | baseline | 1.555 | 8231 | 3.728 | 100% | 0% |
| 64 | adaptive | **1.377** | **9298** | 3.784 | **75.0%** | 88.6% |
| 256 | baseline | 5.241 | 9769 | 3.812 | 100% | 0% |
| 256 | adaptive | **4.572** | **11198** | 3.640 | **64.1%** | 96.3% |

- 端到端吞吐：并发 64 **+13.0%**，并发 256 **+14.6%**
- 每生成 1 个 token 所需验证的 draft 数：64 → 1.89 降到 1.40（−26%）；256 → 1.85 降到 1.24（−33%）
- 接受长度：并发 64 基本不变（3.784 vs 3.728），并发 256 下降 4.5%（3.640 vs 3.812）
  —— 因为预算外的 draft 被直接跳过，其中一部分本来会被接受
- 并发 256 时 243 次调度中 234 次预算生效，平均只验证 797/1240 个 draft

结论：**batch=1 时 adaptive verification 无效果（也不会拖慢）**；并发 ≥64 时它开始把验证预算集中到
生存概率高的 draft 上，用约 4.5% 的接受长度换取 13%–15% 的端到端吞吐提升。这正是它设计的目标场景
（高并发下避免为低接受概率的 draft 浪费 target 算力）。

产物：`short_prompts.jsonl`、`conc_{baseline,adaptive}_{64,256}_r3.json`、`run_concurrency.py`。

## 文件

- `prepare_longbench.py` — 采样 LongBench-v2、tokenize、生成 `prompts.jsonl`
- `run_eval.py` — baseline / adaptive 运行器（adaptive 内含 confidence 捕获与对齐）
- `analyze.py` — 汇总与校准分析
- `pilot_conf.py` — 对齐逻辑的 pilot（chunked prefill / 最后一步截断等边界）
- `prompts.jsonl`、`results_baseline.jsonl`、`results_adaptive.jsonl`（逐 step 原始 confidence）

复现（空闲 GPU）：

```bash
cd /data/workspace/chenpengfei/vllm
.venv/bin/python -I /data/workspace/chenpengfei/dspark_longbench/code/prepare_longbench.py
CUDA_VISIBLE_DEVICES=<idle> .venv/bin/python -I \
  /data/workspace/chenpengfei/dspark_longbench/code/run_eval.py --mode baseline \
  --out /data/workspace/chenpengfei/dspark_longbench/results/results_baseline.jsonl
CUDA_VISIBLE_DEVICES=<idle> .venv/bin/python -I \
  /data/workspace/chenpengfei/dspark_longbench/code/run_eval.py --mode adaptive \
  --out /data/workspace/chenpengfei/dspark_longbench/results/results_adaptive.jsonl
.venv/bin/python -I /data/workspace/chenpengfei/dspark_longbench/code/analyze.py
```
