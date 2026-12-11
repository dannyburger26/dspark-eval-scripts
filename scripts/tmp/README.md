# scripts/tmp —— 诊断工具 & 口径复现脚本

一次性排查/验证用，**不参与正式评测**。正式实验走 `scripts/exp/` + `scripts/lib/`。

## 命名规则（新增脚本必须遵守）

**`<功能>-<日期>.sh`**，日期用 `YYYYMMDD`。功能用小写连字符描述「测什么」，例如：

- `offline-magetree-gsm8k-repro-20261204.sh` —— 离线复现某次历史结果
- `verify-al-repeat-20261203.sh` —— 可复现性验证

目的：脚本多了以后，**看文件名就知道「干什么 + 什么时候定的口径」**，避免「测过一次就找不到」。
新增脚本同时在本文件下面的表里登记一行（用途 + 期望值 + 口径来源），口径来源写清是哪个记录/笔记。

## 现有脚本

| 脚本 | 用途 | 用法 |
|---|---|---|
| `dump_token_seq.py` | dump 每条 prompt 的 input/output token 与文本，定位分叉点 | `MODE=offline\|online\|compare\|compare2` |
| `compare_chat_template.py` | 比对离线/在线 chat template 的 token ids 是否一致 | 直接跑 |
| `verify_al_repeat.sh` | 同一服务/实例内连跑 N 遍，看 AL 是否可复现 | `REPEAT=N` |
| `offline-magetree-gsm8k-repro-20261204.sh` | 复现 MageTree(best_first, C=256) gsm8k 500 题 **AL=8.102**；beam 对照 8.170。口径来源 `notes/树投机后续优化计划.md`、`data-summary/magetree-experiment.md` | `bash ... bg`；`DRY_RUN=1` 只看口径；`METHOD=beam` / `CANDIDATE_SIZE=64` / `ENABLE_PREFIX_CACHING=0` 做对照。**默认 `DETERMINISM=legacy`**（历史基线是仅 `HCCL_DETERMINISTIC=strict`；`strict4` 下同配置是 8.291） |
| `online_repro_35w_rollout_zh.sh` | 复现 run `0004` 的 35w_1205_rollout × agent_telechat_zh × think 开 **AL=4.0536 / pos 0.7739…0.2368**（每遍重启服务，`REPEAT=3`） | `DSH_ENV=env/server1.env D35W_ROLLOUT=... bash ... bg`；`REPEAT=1` 只跑一遍 |
| `safetensors-compare-20261210.py` | 判断两个 safetensors 权重是不是同一份：先比 header（tensor 名/dtype/shape 清单、数据区字节数、`__metadata__`），`--data` 再比数据区 md5 | `python3 scripts/tmp/safetensors-compare-20261210.py [--data] <模型目录或 .safetensors> [...]` |
| `turns2prompt-20261211.py` | 把 `{"turns": [...]}` 数据集统一转成在线用的 `{"prompt": ...}`（单轮直取、多轮默认取首轮 `--mode join` 可拼接；已是 prompt 的原样保留；幂等） | `python3 scripts/tmp/turns2prompt-20261211.py --src <输入目录> --dst <输出目录> [--mode first\|join] [--limit N] [--overwrite]` |
| `vllm-spec-metrics-sum.py` | 从 vllm 日志的 `SpecDecoding metrics` 行按时间窗汇总 AL 与 per-position（区间计数要**求和**，不是做差） | `python3 scripts/tmp/vllm-spec-metrics-sum.py <vllm日志> [--from "12-10 20:27:10"] [--to "12-11 05:30:00"]` |
| `test-stop-20261211.sh` | `start_treedspark.sh stop` 的回归测试：假 npu-smi + 假进程，验证「只杀能归属到自己服务的 PID」「PID 被复用时拒绝」「启动时间一致时正常停 + 收尾子进程」 | `bash scripts/tmp/test-stop-20261211.sh` |
| `verify-llmio2prompt-20261209.py` | 校验 llmio2prompt 的产物：**独立重建**每条 prompt 与数据集逐条比对，并查条数、role 标记数、tools 是否泄漏 | `python3 scripts/tmp/verify-llmio2prompt-20261209.py <原始.txt> <数据集.jsonl> [--limit N] [--show K]`；全一致时 rc=0 |
| `prompt-lang-stats-20261209.py` | 统计 `{"prompt": ...}` 数据集的语言分布：按「最后一条 `[user]` 消息」判中/英，并给整条 prompt 的中文字符占比 p50 | `python3 scripts/tmp/prompt-lang-stats-20261209.py <数据集.jsonl> [...]` |
| `llmio2prompt-20261209.py` | 把 TeleAgent 的 `llm_io` 原始日志（JSONL）**全量**转成评测数据集 `{"prompt": ...}`：只拼 `payload.messages`，每条 `[role] content`、用 `\n\n` 连接，丢掉 `tools` 等其它字段 | `python3 scripts/tmp/llmio2prompt-20261209.py <输入.txt> <输出.jsonl> [--max-chars N] [--limit N]`；不筛选不去重，输出前先看打印的 max 字符数 |
| `run-pool-20261209.sh` | 动态任务池：常驻 daemon 从 `$POOL_DIR/pending/*.task` 按文件名顺序串行执行，**运行中可随时 `add`**；失败进 `failed/`；`cancel` 取消未执行的任务（移到 `cancelled/`，可恢复）；`abort` 中止正在跑的任务；`stop` 后跑完当前任务退出 | `bash scripts/tmp/run-pool-20261209.sh start`（配 `nohup`）；`add "<前台命令>" [名字]`；`status`；`cancel <名字>\|--all`；`abort [名字]`；`stop`。`POOL_DIR`/`POLL`/`QUEUE_WAIT` 可覆盖 |
| `run-queue-20261208.sh` | 串行跑多个实验：一条命令跑完并等 vllm/NPU 释放后再跑下一条（失败不中断，末尾汇总 rc） | `bash scripts/tmp/run-queue-20261208.sh scripts/tmp/queue-1208.txt`（**在仓库根目录执行**）；`DRY_RUN=1` 只看队列；`QUEUE_WAIT=600` 等释放的秒数。**队列里写前台命令，不要加 `bg`**。示例队列：`queue-1208.txt`（离线 batch4 + mlperf300 think 开/关） |
| `run-card-20261208.sh` | 打印可直接贴进本地笔记的 run 卡片：启动命令（按 `env.txt` 重建）、PID、日志路径、`tail -f` 命令、状态 | `bash scripts/tmp/run-card-20261208.sh [exp/0010\|0010]`；不传则列全部 |
| `run-index-20261208.sh` | 扫 `$RUN_ROOT/{exp,tmp,misc}/*/meta.env` + `results/*summary.csv`，生成 `$RUN_ROOT/INDEX.md`（编号/时间/脚本/主机/commit/任务数/状态/AL 概览），替代手抄的「进程池」 | `bash scripts/tmp/run-index-20261208.sh`；`RUN_ROOT=...` 换根目录。只覆盖带 `meta.env` 的新 run |

典型用法（定位「同实例第二遍为什么漂」）：

```bash
# 离线：fresh LLM，同实例连跑 2 遍
MODE=offline ENABLE_PREFIX_CACHING=0 OUT_PREFIX=/tmp/toklog REPEAT=2 NUM=10 WARMUP_N=3 \
  MODEL_PATH=/path/to/target-model-29b DRAFT_PATH=/path/to/drafts/swa \
  python3 scripts/tmp/dump_token_seq.py

MODE=compare2 FILE_A=/tmp/toklog_offline_r1.json FILE_B=/tmp/toklog_offline_r2.json \
  python3 scripts/tmp/dump_token_seq.py
```

## 通用环境变量

`ENABLE_PREFIX_CACHING`（默认 `1`）在 `start_treedspark.sh` / `offline_tree_bench.py` /
`lib/online_core.sh` / `lib/offline_core.sh` / `dump_token_seq.py` 里都已支持：

- `1`：开启（默认，与历史结果一致）
- `0`：关闭 → 实测同实例 r1/r2 **10/10 逐 bit 一致**（离线与在线都验证过）

## 已知坑（勿回退）

**跨模式 token id 不可比。** 离线 `output_ids` 来自 vLLM 的 `outputs[0].token_ids`（含 `<think>`
等单个特殊 token）；在线服务端只回文本，`output_ids` 是把文本**重新 tokenize**得到的，BPE 切分
必然不同。所以 `dump_token_seq.py` 给每条记录打了 `output_ids_source`：

- `vllm_token_ids`（离线）
- `reencode_from_text`（在线）

`_report()` 只在两边来源相同时才比 token id；来源不同直接标 `不可比`，并**始终比对文本**。
之前「离线 vs 在线全部 token@0 不同」那次就是踩了这个坑——**当时文本其实完全一致**。

## 相对路径

本目录脚本引用 `../start_treedspark.sh`（`START_SH` 变量），移动位置时注意同步。
