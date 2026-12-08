# dspark-eval-scripts

DSpark 投机解码（speculative decoding）评测脚本集：在线（`vllm serve` + HTTP）与离线（单进程 `vllm.LLM`）两条路径，
用于测量 **接受长度（AL, acceptance length）**、**逐位置接受率** 与 **吞吐**。

> 所有模型/数据路径均已脱敏为 `/path/to/...` 占位符，通过环境变量覆盖即可使用（见下文）。

---

## 目录结构

```
scripts/
├── start_treedspark.sh      # vllm serve 启动器（TP / 投机 / cudagraph / 确定性 env）
├── offline_tree_bench.py    # 离线评测本体（单进程 vllm.LLM，输出 AL + per-position + 吞吐）
├── lib/                     # 框架核心（实验脚本只写任务清单）
│   ├── common.sh            #   env 自动加载、run 目录初始化、后台运行 core_bg、TSV→CSV 汇总
│   ├── paths.sh             #   统一输出目录（编号目录 + meta.env + env.txt + log/ + results/）
│   ├── online_core.sh       #   online_start/stop/warmup/eval/summarize/run_tasks
│   └── offline_core.sh      #   offline_run/summarize/run_tasks
├── exp/                     # 正式任务（薄壳：source lib + 任务清单）
│   ├── online_35w_swa.sh
│   ├── offline_35w_swa.sh
│   ├── online_285b.sh
│   ├── online_285b_opensource.sh
│   ├── online_35w_decay12_enzh.sh
│   ├── offline-linear-vs-tree-20261204.sh   # 统一口径基线(batch=1)：线性 vs 树(best_first) × 9 开源数据集
│   └── offline-batch4-linear-vs-tree-20261208.sh  # 同基线但 batch=4（饱和批处理）：dspark vs MageTree，含吞吐/TTFT·TPOT·E2E
└── tmp/                     # 实验/诊断（一次性验证与历史口径复现，见 tmp/README.md）
    ├── dump_token_seq.py    #   dump input/output token 与文本，定位分叉点
    ├── compare_chat_template.py
    ├── verify_al_repeat.sh  #   同一服务内连跑 N 遍，看 AL 是否可复现
    └── offline-magetree-gsm8k-repro-20261204.sh   # 复现 MageTree gsm8k AL=8.102
```

设计约定：`lib/` 承载全部逻辑，`exp/` 只声明「草稿 × 数据集 × think」的清单；
`tmp/` 是实验/排查脚本，命名规则 `<功能>-<日期>.sh`。`start_treedspark.sh` 与
`offline_tree_bench.py` 是 `lib/` 的两个运行时依赖（在线起服务、离线跑 bench），因此一并收录。

### 输出目录（所有日志/结果只有一个根）

每次运行脚本 = 一个 **run 目录**，编号从 `0001` 自增、永不复用：

```
$RUN_ROOT/                     # 默认 ${WORK_ROOT}/runs
├── exp/                       # 任务（scripts/exp/*）
│   └── 0001_online_35w_swa/
│       ├── meta.env           # 脚本 / 命令 / git commit / 主机 / 时间
│       ├── env.txt            # 完整环境变量快照（口径留档）
│       ├── log/
│       │   ├── online_35w_swa-<ts>.log   # 后台总日志
│       │   └── vllm/                     # vllm serve 日志
│       └── results/           # 各子任务目录 + online_summary.csv / offline_summary.csv
└── tmp/                       # 实验（scripts/tmp/*）
    └── 0001_offline-magetree-gsm8k-repro-20261204/
        └── ...（同上）
```

常用：`RUN_ID=0007 bash scripts/exp/xxx.sh bg` 复用指定编号目录（追加新日志）；
`RUN_ROOT=/path` 换根目录。找日志：`ls -t $RUN_ROOT/{exp,tmp}/*/log/*.log | head`。

---

## 离线 batch（并发）：`MAX_NUM_SEQS`

离线 bench（`offline_tree_bench.py`）一次性提交全部 prompt，队列常满，所以 **`MAX_NUM_SEQS` 就是 batch 大小**，不需要额外配客户端并发。

| 变量 | 默认 | 含义 |
|---|---|---|
| `MAX_NUM_SEQS` | `1` | 调度器同时在跑的请求数 = batch。`1` = 单请求串行（**bit 级可复现，AL 权威口径**）；`>1` = 饱和连续批处理 |
| `MAX_NUM_BATCHED_TOKENS` | `8192` | prefill 分块 token 上限 |
| `BATCH_SUBMIT` | `0` | `1` = 每批 `MAX_NUM_SEQS` 条提交、跑完再提交下一批（等价在线「客户端并发 = batch」→ 延迟不含排队、跨批 prefill 不交错；吞吐偏低） |
| `CUDAGRAPH_SIZES_OVERRIDE` | 空 | 显式覆盖捕获尺寸，如 `"7,8,12,13,15,16,32,64"`；留空则自动推导（batch>1 时自动补 `k*(每请求每步 token)` 的 decode 形状，避免退回 eager） |

```bash
# batch=1（默认，既有基线口径不变）
bash scripts/exp/offline_35w_rollout_enzh.sh bg

# 饱和 batch=4：测吞吐
MAX_NUM_SEQS=4 bash scripts/exp/offline_35w_rollout_enzh.sh bg

# batch=4 且每批提交：拿无排队的单请求延迟
MAX_NUM_SEQS=4 BATCH_SUBMIT=1 bash scripts/exp/offline_35w_rollout_enzh.sh bg
```

### 算子级阶段时延（固定形状 profile）

端到端吞吐/延迟受调度与 prefill 交错影响、跨次有噪声；要拿**可比较的定论**用算子级 median：

```bash
# batch=4 固定形状，dspark(线性) vs MageTree(best_first)，各 3 遍，产出对齐 magetree-experiment.md 第二节的表
bash scripts/tmp/profile-batch4-stages-20261208.sh bg

# 退回 batch=1（与旧文档同量纲）
PROFILE_BATCH=1 bash scripts/tmp/profile-batch4-stages-20261208.sh bg
```

- 形状固定三要素：`PROFILE_BATCH` 条相同 prompt + `ignore_eos`/`min_tokens`（等长输出）+ `MAX_NUM_SEQS>=PROFILE_BATCH`（自动抬）
- `scripts/parse_stage_timing_v2.py`（**batch>1 / TP≠4 用这个**）：自动从 Embedding 形状识别 vocab 分片与 hidden 维，
  按 `_combine_sampled_and_draft_tokens_kernel` 切 cycle，阶段 = cycle 内相邻 anchor 的墙钟 span，不完整 cycle 整段丢弃；
  解析不到 cycle 时退出码 2 并打印推断值与 anchor 命中数。
- `scripts/parse_stage_timing.py`（v1）保留给历史 batch=1 / TP=4 的 CSV（其 anchor 写死 vocab 分片 32768）
  输出 median + p10/p90，`--skip-steps` 丢掉 prefill 污染，**解析到 0 步会退出码 2 并打印期望形状/命中数**
- 报告同时给 `ms/step(batch=N)` 与 `ms/step(单请求等效 = 合计/N)`，并可选用 `MEASURED_JSON` 做「算子 vs 实测」一致性校验

batch=4 的完整对照（dspark 线性 vs MageTree，9 个开源数据集，产出与
`data-summary/magetree-experiment.md` 同结构的 report.md）：

```bash
bash scripts/exp/offline-batch4-linear-vs-tree-20261208.sh bg
# 复刻旧文档三行（线性 / beam / best_first）
MODES="linear tree:best_first tree:beam" bash scripts/exp/offline-batch4-linear-vs-tree-20261208.sh bg
# batch>1 非 bit 级，重复 3 遍看离散度
REPEAT=3 bash scripts/exp/offline-batch4-linear-vs-tree-20261208.sh bg
```

bench 现在还会打印单请求延迟（从 `RequestOutput.metrics` 汇总）：

```
延迟: TTFT p50=…ms p90=…ms p99=…ms | TPOT … | E2E …  (n=…)
```

`BATCH_SUBMIT=0` 时 `arrival_time` 都相同 → **TTFT 含排队等待**；`BATCH_SUBMIT=1` 时基本不含。

> **batch>1 是新口径**：AL 会低于 batch=1（prefill 分块交错 / 抢占）、且不再 bit 级可复现，
> 不能与 batch=1 的历史数（如 gsm8k 8.291 / agent_telechat 4.0536）混比。
> 跑之前先确认 KV 够：`grep -m2 -E "GPU KV cache size|Maximum concurrency" <bench.log>`。

---

## 确定性口径：`DETERMINISM`

AL 对确定性 env 敏感（矩阵乘 K 维洗牌/位移会改累加顺序 → 贪心解码下 AL 偏移），所以把它做成显式参数：

| 取值 | 设置的变量 | 用途 |
|---|---|---|
| `strict4`（**默认**） | `HCCL_DETERMINISTIC=true` + `LCCL_DETERMINISTIC=1` + `ATB_MATMUL_SHUFFLE_K_ENABLE=0` + `CLOSE_MATMUL_K_SHIFT=1` | 2026-12-04 起的统一口径 |
| `legacy` | 仅 `HCCL_DETERMINISTIC=strict`（其余三个清掉） | **对齐历史基线**（如 gsm8k MageTree AL=8.102；strict4 下是 8.291） |

```bash
# 默认（strict4）
bash scripts/exp/offline-linear-vs-tree-20261204.sh bg

# 对齐历史基线（legacy）
DETERMINISM=legacy bash scripts/exp/offline-linear-vs-tree-20261204.sh bg
```

离线 bench（`offline_tree_bench.py`）和在线启动器（`start_treedspark.sh`）都读这个变量，
`lib/*_core.sh` 负责透传；报告 `report.md` 头部会标注本次用的是哪套。
**两套口径数值不同（gsm8k 500 题差 2.3%），跨口径不可直接比。**

---

## 快速开始

### 1. 准备路径

所有路径都用环境变量覆盖，默认值是占位符：

```bash
export MODEL_PATH=/path/to/target-model-29b
export DATASET_DIR=/path/to/datasets          # 目录下需有 <dataset>.jsonl
export WORK_ROOT=/path/to/work               # 日志与结果根目录
export EVAL_PY=/path/to/speculators/scripts/evaluate/evaluate.py   # 在线评测入口
export VENV_PY=/path/to/venv/bin/python
```

草稿路径按实验脚本里的变量名覆盖，例如：

```bash
export D35W=/path/to/drafts/35w
export DSWA=/path/to/drafts/swa
```

### 2. 跑实验

```bash
# 在线：起服务 → 预热 → 逐任务评测 → 停服务 → 汇总 CSV
bash scripts/exp/online_35w_swa.sh bg
tail -f $WORK_ROOT/logs/treedspark/online_35w_swa-*.log

# 离线：单进程，bit 级确定（注意需先停掉在线服务，两者都要占满 NPU）
bash scripts/exp/offline_35w_swa.sh bg
```

汇总结果：`$RESULTS_ROOT/online_summary.csv`、`$RESULTS_ROOT/offline_summary.csv`。

---

## 关键环境变量

| 变量 | 默认 | 说明 |
|---|---|---|
| `NUM_SPEC` | 7 | 投机深度，需与草稿 config 的 `block_size` 一致 |
| `SPEC_MODE` | linear | `linear`=纯链式 dspark；`tree`=beam 树 |
| `MAX_TOKENS` | 2048 | 生成上限 |
| `MAX_MODEL_LEN` | 262144 | 上下文上限 |
| `TP` | 16 | 张量并行度 |
| `MAX_NUM_SEQS` | 1 | 服务端并发 |
| `MAX_CONCURRENCY` | 1 | 客户端并发 |
| `REPEAT` | 1 | 每任务重复遍数 |
| `PER_TASK_RESTART` | 0 | 1=每任务独立重启服务 |
| `WARMUP_MODE` | curl | `curl`=固定 prompt；`eval`=evaluate.py 同数据集 |
| `ENABLE_PREFIX_CACHING` | 1 | **见下方「已知坑」** |
| `FORCE` | 0 | 1=忽略已完成结果强制重跑 |
| `TREE_SPEC` | 0 | 1=传 `tree_spec_config`（部分 vLLM 版本不支持） |

确定性相关（`start_treedspark.sh` 内已导出）：
`HCCL_DETERMINISTIC=true`、`LCCL_DETERMINISTIC=1`、`ATB_MATMUL_SHUFFLE_K_ENABLE=0`、`CLOSE_MATMUL_K_SHIFT=1`。

---

## 已知坑（重要）

### 1. prefix caching 会让 AL 漂移 → 要确定值就关掉

开着 `enable_prefix_caching` 时，**同一服务/实例内跑第二遍，AL 会漂 ~1%**，
部分请求甚至输出长度都变（实测 6/10 条分叉）。原因是命中的 KV block 是在另一个 batch 上下文里
算出来的，复用时与「重新 prefill」有末位差异，near-tie 位置 argmax 翻转。

关掉后 **10/10 逐 bit 一致**（离线与在线都验证过）：

```bash
ENABLE_PREFIX_CACHING=0 bash scripts/exp/online_35w_swa.sh bg
ENABLE_PREFIX_CACHING=0 bash scripts/exp/offline_35w_swa.sh bg
```

代价：**吞吐会下降**（共享长前缀不再复用，en/zh 这类多轮对话的 system prompt 很占 prefill）。
所以「要 AL 的确定值」和「要生产吞吐」建议分开测。

### 2. 跨模式 token id 不可比

离线 `output_ids` 来自 vLLM 的 `outputs[0].token_ids`（`<think>` 等是单个特殊 token）；
在线服务端只回文本，`output_ids` 是把文本**重新 tokenize**得到的，BPE 切分必然不同。
`tmp/dump_token_seq.py` 因此给每条记录打了 `output_ids_source`，只在来源相同时才比 token id，
否则标「不可比」并**始终比对文本**。

### 3. 少跑几次会误判「稳定」

并发/长 prompt 场景下，3 次重复常常碰巧挤在一起、看起来 CV < 1%，**10 次才稳定暴露**。
做结论前建议 `REPEAT=10` 并报 mean ± std。

### 4. 低并发抖动更大

实测吞吐 CV：conc=1 约 9.9%、conc=2 约 19.7%，conc≥8 收敛到 <0.7%。
串行（`MAX_NUM_SEQS=1`）不是消除抖动的手段。

---

## 依赖

- vLLM（V1 engine，含 dspark 投机支持）+ Ascend NPU 环境
- 在线评测：`guidellm==0.6.0`、以及 `EVAL_PY` 指向的 speculators `evaluate.py`
- 离线评测：`offline_tree_bench.py` 额外用到 `math_verify`（可选，用于判分）
