#!/usr/bin/env bash
# 实验：285B mtp5（主模型内置 MTP，method=mtp，num_spec=5）单机在线 mlperf。
#   与 online_285b_mlperf.sh 的差异：SPEC_METHOD=mtp（无独立草稿）、NUM_SPEC=5。
#
# 用法：
#   DSH_ENV=env/server2.env \
#   MODEL_PATH=/hpfs/nlp/yangzhihao/ckpts/Xing4_0-285B/285b_dsa_indexshare_id1_s2_mtpshare5_mtpindex_kv_share_1m_8_261207_5000_hf \
#   MLPERF_DIR=/path/to/datasets/mlperf_agentic_sample \
#   bash scripts/exp/online_285b_mlperf_mtp5.sh bg
#
#   先看口径：加 DRY_RUN=1。
set -euo pipefail

SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
source "$(dirname "$SELF")/../lib/online_core.sh"
core_bg online_285b_mlperf_mtp5 "$@"

# ---- mtp5 口径 ----
SPEC_METHOD="mtp"                         # 主模型内置 MTP，无独立草稿
NUM_SPEC=5                                # mtp5 固定 5 层（不要用 server2.env 里的 7）
INDEX_SHARE_FOR_MTP_ITERATION="${INDEX_SHARE_FOR_MTP_ITERATION:-true}"

MLPERF_DIR="${MLPERF_DIR:-/path/to/datasets/mlperf_agentic_sample}"
DATASET_DIR="$MLPERF_DIR"                 # 本脚本只用 mlperf

MAX_MODEL_LEN="${MAX_MODEL_LEN:-196608}"  # 192k；285B BF16 16 卡 256k 放不下
TREE_SPEC="${TREE_SPEC:-0}"               # mtp 不走 tree_spec_config

# ---- AL 权威口径：单请求串行 + prefix cache 关 ----
MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-1}"
WARMUP_MODE="${WARMUP_MODE:-eval}"
WARMUP_DATASET="${WARMUP_DATASET:-mlperf_0_32k_100}"
WARMUP_N="${WARMUP_N:-16}"

DRAFT_TAG="${DRAFT_TAG:-mtp5}"

online_run_tasks <<TASKS
# 草稿标签|草稿路径(mtp 无草稿，放占位符避免空字符串触发跳过启动)|数据集|条数|think|数据集目录
${DRAFT_TAG}|${DRAFT_TAG}|mlperf_0_32k_100|100|true|$MLPERF_DIR
${DRAFT_TAG}|${DRAFT_TAG}|mlperf_32k_64k_100|100|true|$MLPERF_DIR
${DRAFT_TAG}|${DRAFT_TAG}|mlperf_64k_128k_100|100|true|$MLPERF_DIR
# ${DRAFT_TAG}|${DRAFT_TAG}|mlperf_128k_240k_100|100|true|$MLPERF_DIR   # 超 285B 上限，放不下
${DRAFT_TAG}|${DRAFT_TAG}|mlperf_0_32k_100|100|false|$MLPERF_DIR
${DRAFT_TAG}|${DRAFT_TAG}|mlperf_32k_64k_100|100|false|$MLPERF_DIR
${DRAFT_TAG}|${DRAFT_TAG}|mlperf_64k_128k_100|100|false|$MLPERF_DIR
# ${DRAFT_TAG}|${DRAFT_TAG}|mlperf_128k_240k_100|100|false|$MLPERF_DIR   # 放不下
TASKS
