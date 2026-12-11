#!/usr/bin/env bash
# 实验：29B 主模型（服务器1），草稿 **35w_1207_swa4k_ckpt3** × (agent 全量 2 个 + 29B 开源榜单 12 个)，
#   think 开，单请求串行。共 **11 个任务**。
#
#   开源榜单**只跑与 285B 列表共有的 9 个**（gsm8k/math500/aime25/humaneval/mbpp/livecodebench/
#      mt-bench/alpaca/arena-hard-v2），条数按 285B 表三的上限（不是 29B 文件的全量条数）。
#      29B 独有的 aime24 / lbpp / swe-bench **不测**（和 285B 不可比）。
#      数据集目录：/hpfs/yfb/dspark-eval-scripts/datasets（已从 evaldata 的 turns 格式转成 prompt）。
#
#   顺序（先小后大，方便尽早暴露问题）：
#     阶段 1：小开源集 4 个（aime25 30 / mt-bench 80 / humaneval 164 / mbpp 256）
#     阶段 2：agent 全量 2 个（79dw4_full 2300 / s9fkf_full 2500）
#     阶段 3：5 个 500 条的（math500 / arena-hard-v2 / gsm8k / livecodebench / alpaca）
#   共 11 个任务。
#
# 用法：
#   DSH_ENV=env/server1.env \
#   AGENT_DIR=/hpfs/yfb/datasets \
#   OSS_DIR=/hpfs/yfb/dspark-eval-scripts/datasets \
#   bash scripts/exp/online_29b_ckpt3_agentfull_oss.sh bg
#
#   OSS_LIMIT=200   在上面条数上限之上再统一压一刀（0=不压）
#   LIMIT=200       agent 全量两个数据集各只跑 200 条
#   ONLY_DATASETS=gsm8k,math500   只跑指定数据集（逗号分隔）
#   DRY_RUN=1       先看口径与 14 个任务清单
#
# ⚠️ NUM_SPEC 必须等于草稿 config.json 的 block_size（7）。
# ⚠️ 串行很慢：29B 上 agent_telechat 约 15 秒/条。
set -euo pipefail

SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
source "$(dirname "$SELF")/../lib/online_core.sh"
core_bg online_29b_ckpt3_agentfull_oss "$@"

AGENT_DIR="${AGENT_DIR:-/hpfs/yfb/datasets}"
OSS_DIR="${OSS_DIR:-/hpfs/yfb/dspark-eval-scripts/datasets}"

# 只用于预热；每个任务的数据集目录写在任务行第 6 列
DATASET_DIR="$AGENT_DIR"
WARMUP_MODE="${WARMUP_MODE:-eval}"
WARMUP_DATASET="${WARMUP_DATASET:-agent_telechat_79dw4_full}"
WARMUP_N="${WARMUP_N:-16}"

# ---- AL 权威口径：单请求串行 + prefix cache 关（core 默认已关）----
MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-1}"

DRAFT_TAG="${DRAFT_TAG:-35w_1207_swa4k_ckpt3}"
DRAFT="${DRAFT:-/hpfs/huawei-2607/shangxt/Telecom-29B/open_perfect_35w_no_thinking_full_vocab_1207_24_64k_rollout_swa_4k_80w_32_48/checkpoints/3}"

LIMIT_79DW4="${LIMIT:-2300}"
LIMIT_S9FKF="${LIMIT:-2500}"
OSS_LIMIT="${OSS_LIMIT:-0}"     # 0 = 全量

# 开源集条数上限：OSS_LIMIT>0 且小于实际条数时用 OSS_LIMIT
oss_n() { local n="$1"; if [[ "$OSS_LIMIT" -gt 0 && "$OSS_LIMIT" -lt "$n" ]]; then echo "$OSS_LIMIT"; else echo "$n"; fi; }

echo "草稿     : $DRAFT_TAG  ($DRAFT)"
echo "agent    : $AGENT_DIR  (79dw4=$LIMIT_79DW4  s9fkf=$LIMIT_S9FKF)"
echo "开源集   : $OSS_DIR  (OSS_LIMIT=$OSS_LIMIT，0=全量)"
echo "任务     : 小开源集 4 + agent 全量 2 + 500 条的 5 个 = 11"

online_run_tasks <<TASKS
# 草稿标签|草稿路径|数据集|条数|think|数据集目录
# ================= 阶段 1：小开源集 4 个（条数按 285B 表三上限）=================
${DRAFT_TAG}|$DRAFT|aime25|$(oss_n 30)|true|$OSS_DIR
${DRAFT_TAG}|$DRAFT|mt-bench|$(oss_n 80)|true|$OSS_DIR
${DRAFT_TAG}|$DRAFT|humaneval|$(oss_n 164)|true|$OSS_DIR
${DRAFT_TAG}|$DRAFT|mbpp|$(oss_n 256)|true|$OSS_DIR
# ================= 阶段 2：agent 全量 2 个 =================
${DRAFT_TAG}|$DRAFT|agent_telechat_79dw4_full|${LIMIT_79DW4}|true|$AGENT_DIR
${DRAFT_TAG}|$DRAFT|agent_telechat_s9fkf_full|${LIMIT_S9FKF}|true|$AGENT_DIR
# ================= 阶段 3：5 个 500 条的 =================
${DRAFT_TAG}|$DRAFT|math500|$(oss_n 500)|true|$OSS_DIR
${DRAFT_TAG}|$DRAFT|arena-hard-v2|$(oss_n 500)|true|$OSS_DIR
${DRAFT_TAG}|$DRAFT|gsm8k|$(oss_n 500)|true|$OSS_DIR
${DRAFT_TAG}|$DRAFT|livecodebench|$(oss_n 500)|true|$OSS_DIR
${DRAFT_TAG}|$DRAFT|alpaca|$(oss_n 500)|true|$OSS_DIR
TASKS
