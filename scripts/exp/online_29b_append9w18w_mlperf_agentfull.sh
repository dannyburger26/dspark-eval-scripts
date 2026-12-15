#!/usr/bin/env bash
# 实验：29B 主模型，草稿 **35w_1207_swa4k_append_9w_18w (ckpt0)** ×
#   (mlperf 4 长度桶 + agent_telechat en/zh + agent 全量 2 个)，在线。
#   顺序：先全部 think=true（8 个任务），再全部 think=false（8 个任务），共 16 个任务。
#   口径与其它在线实验一致：单请求串行 + prefix cache 关 + evaluate.py 预热。
#
# 用法：
#   DSH_ENV=env/server1.env \
#   MLPERF_DIR=/hpfs/huawei-2607/shangxt/data/datasets/mlperf_agentic/mlperf_agentic_eval_sample/mlperf_agentic_sample \
#   TELECHAT_DIR=/hpfs/yfb/datasets \
#   AGENT_DIR=/hpfs/yfb/datasets \
#   bash scripts/exp/online_29b_append9w18w_mlperf_agentfull.sh bg
#
#   先看口径与任务清单：加 DRY_RUN=1（不起服务、不写结果；会提示数据集文件/草稿目录是否存在）
#
#   THINK_LIST="true"          只跑 think 开（默认 "true false"）
#   LIMIT_MLPERF=100  LIMIT_EN=59  LIMIT_ZH=101
#   LIMIT_79DW4=2300  LIMIT_S9FKF=2500
#   ONLY_DATASETS=mlperf_0_32k_100,agent_telechat_en   只跑指定数据集（core 支持）
#   ONLY_THINK=true                                    只跑某一档 think（core 支持）
#
# ⚠️ NUM_SPEC 必须等于草稿 config.json 的 block_size（server1.env 默认 7，跑前先确认）。
# ⚠️ 串行很慢：29B 上 agent_telechat 约 15 秒/条
#    → agent 全量两个（2300+2500）单档 think 约 20 小时；两档 think 约 40 小时。
#    想先出结果就压条数：LIMIT_79DW4=200 LIMIT_S9FKF=200。
set -euo pipefail

SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
source "$(dirname "$SELF")/../lib/online_core.sh"
core_bg online_29b_append9w18w_mlperf_agentfull "$@"

MLPERF_DIR="${MLPERF_DIR:-/hpfs/huawei-2607/shangxt/data/datasets/mlperf_agentic/mlperf_agentic_eval_sample/mlperf_agentic_sample}"
TELECHAT_DIR="${TELECHAT_DIR:-/hpfs/yfb/datasets}"
AGENT_DIR="${AGENT_DIR:-/hpfs/yfb/datasets}"
# 预热固定用 mlperf_0_32k_100，所以 DATASET_DIR 必须指向 mlperf 目录
# （任务行都带第 6 列目录，不依赖这里的 DATASET_DIR）。
DATASET_DIR="$MLPERF_DIR"

# AL 权威口径：单请求串行 + prefix cache 关（core 默认已关）。
MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-1}"
WARMUP_MODE="${WARMUP_MODE:-eval}"
WARMUP_DATASET="${WARMUP_DATASET:-mlperf_0_32k_100}"
WARMUP_N="${WARMUP_N:-16}"

DRAFT_TAG="${DRAFT_TAG:-35w_1207_append9w18w}"
DRAFT="${DRAFT:-/hpfs/huawei-2607/shangxt/Telecom-29B/open_perfect_35w_no_thinking_full_vocab_1207_24_64k_rollout_swa_4k_80w_append_9w_18w/checkpoints/0}"

THINK_LIST="${THINK_LIST:-true false}"
LIMIT_MLPERF="${LIMIT_MLPERF:-100}"
LIMIT_EN="${LIMIT_EN:-59}"
LIMIT_ZH="${LIMIT_ZH:-101}"
LIMIT_79DW4="${LIMIT_79DW4:-2300}"
LIMIT_S9FKF="${LIMIT_S9FKF:-2500}"

echo "草稿      : $DRAFT_TAG  ($DRAFT)"
echo "mlperf    : $MLPERF_DIR  (limit=$LIMIT_MLPERF × 4 桶)"
echo "telechat  : $TELECHAT_DIR  (en=$LIMIT_EN  zh=$LIMIT_ZH)"
echo "agent 全量: $AGENT_DIR  (79dw4=$LIMIT_79DW4  s9fkf=$LIMIT_S9FKF)"
echo "think     : $THINK_LIST"
echo "任务      : 8 数据集 × think($THINK_LIST)"

{
  for th in $THINK_LIST; do
    cat <<TASKS
# ================= think=$th =================
${DRAFT_TAG}|$DRAFT|mlperf_0_32k_100|${LIMIT_MLPERF}|${th}|$MLPERF_DIR
${DRAFT_TAG}|$DRAFT|mlperf_32k_64k_100|${LIMIT_MLPERF}|${th}|$MLPERF_DIR
${DRAFT_TAG}|$DRAFT|mlperf_64k_128k_100|${LIMIT_MLPERF}|${th}|$MLPERF_DIR
${DRAFT_TAG}|$DRAFT|mlperf_128k_240k_100|${LIMIT_MLPERF}|${th}|$MLPERF_DIR
${DRAFT_TAG}|$DRAFT|agent_telechat_en|${LIMIT_EN}|${th}|$TELECHAT_DIR
${DRAFT_TAG}|$DRAFT|agent_telechat_zh|${LIMIT_ZH}|${th}|$TELECHAT_DIR
${DRAFT_TAG}|$DRAFT|agent_telechat_79dw4_full|${LIMIT_79DW4}|${th}|$AGENT_DIR
${DRAFT_TAG}|$DRAFT|agent_telechat_s9fkf_full|${LIMIT_S9FKF}|${th}|$AGENT_DIR
TASKS
  done
} | online_run_tasks
