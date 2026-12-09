#!/usr/bin/env bash
# 实验：29B 主模型（服务器1），草稿 swa / 35w × agent_telechat 两个全量数据集，think 开，单请求串行。
#   数据集：agent_telechat_79dw4_full（2300 条）/ agent_telechat_s9fkf_full（2500 条），单字段 {"prompt": ...}。
#   共 4 个任务；按草稿分组（每个草稿起一次服务）。
#
# 用法：
#   DSH_ENV=env/server1.env AGENT_DIR=/hpfs/yfb/datasets \
#   bash scripts/exp/online_29b_agent_full_2drafts.sh bg
#
#   DRY_RUN=1 先看口径与任务清单；ONLY_DRAFTS=swa|35w 只跑一个草稿；ONLY_DATASETS=... 只跑一个数据集。
#   LIMIT=200 可把每个数据集的条数压下来（默认全量 2300 / 2500）。
#
# ⚠️ 全量串行非常慢：29B 上 agent_telechat 之前 59 条约 15 分钟（≈15 秒/条），
#    4 个任务合计 9600 条 ≈ 40 小时。强烈建议先用 LIMIT 取子集验证链路。
# ⚠️ 长度：29B 的 MAX_MODEL_LEN=262144；这两个数据集最长 prompt 约 40.8 万字符
#    （29B tokenizer ≈18 万 token）+ 2048 输出，仍在范围内。
# ⚠️ 草稿取 $DSWA / $D35W（env/server1.env 已配）；NUM_SPEC 必须等于草稿 config.json 的 block_size（7）。
set -euo pipefail

SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
source "$(dirname "$SELF")/../lib/online_core.sh"
core_bg online_29b_agent_full_2drafts "$@"

AGENT_DIR="${AGENT_DIR:-/hpfs/yfb/datasets}"
DATASET_DIR="$AGENT_DIR"                    # 只用于预热 + 任务行缺省目录

# ---- AL 权威口径：单请求串行 + prefix cache 关（core 默认已关）----
MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-1}"
WARMUP_MODE="${WARMUP_MODE:-eval}"
WARMUP_DATASET="${WARMUP_DATASET:-agent_telechat_79dw4_full}"
WARMUP_N="${WARMUP_N:-16}"

DSWA="${DSWA:-/path/to/drafts/swa}"
D35W="${D35W:-/path/to/drafts/35w}"

LIMIT_79DW4="${LIMIT:-2300}"
LIMIT_S9FKF="${LIMIT:-2500}"

online_run_tasks <<TASKS
# 草稿标签|草稿路径|数据集|条数|think|数据集目录
# ---- swa ----
swa|$DSWA|agent_telechat_79dw4_full|${LIMIT_79DW4}|true|$AGENT_DIR
swa|$DSWA|agent_telechat_s9fkf_full|${LIMIT_S9FKF}|true|$AGENT_DIR
# ---- 35w ----
35w|$D35W|agent_telechat_79dw4_full|${LIMIT_79DW4}|true|$AGENT_DIR
35w|$D35W|agent_telechat_s9fkf_full|${LIMIT_S9FKF}|true|$AGENT_DIR
TASKS
