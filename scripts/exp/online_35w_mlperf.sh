#!/usr/bin/env bash
# 实验：35w 草稿 × mlperf_agentic 4 个长度分桶 × 开/关 think，在线（单请求串行 + prefix cache 关）。
#   顺序：先跑全部 think=true，再跑全部 think=false（共 8 个任务，每个 100 条）。
#
# 用法：
#   DSH_ENV=env/server1.env \
#   DATASET_DIR=/path/to/datasets/mlperf_agentic_sample \
#   bash scripts/exp/online_35w_mlperf.sh bg
#
# 注意：
#   - env/server1.env 里已设 DATASET_DIR（agent_telechat 那套），跑本脚本必须显式传 DATASET_DIR。
#   - 草稿取 $D35W（env/server1.env 里是旧 35w：1127_48k_default_1e_4/checkpoints/5）。
#   - WARMUP_DATASET 必须是 DATASET_DIR 里存在的文件名。
set -euo pipefail

SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
source "$(dirname "$SELF")/../lib/online_core.sh"
core_bg online_35w_mlperf "$@"

DATASET_DIR="${DATASET_DIR:-/path/to/datasets/mlperf_agentic_sample}"

# AL 权威口径：单请求串行 + prefix cache 关（core 默认已关）。
MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-1}"
WARMUP_MODE="${WARMUP_MODE:-eval}"
WARMUP_DATASET="${WARMUP_DATASET:-mlperf_0_32k_100}"
WARMUP_N="${WARMUP_N:-16}"

DRAFT_TAG="${DRAFT_TAG:-35w}"
D35W="${D35W:-/path/to/drafts/35w}"

online_run_tasks <<TASKS
# 草稿标签|草稿路径|数据集|条数|think
# ---- 先 think ----
${DRAFT_TAG}|$D35W|mlperf_0_32k_100|100|true
${DRAFT_TAG}|$D35W|mlperf_32k_64k_100|100|true
${DRAFT_TAG}|$D35W|mlperf_64k_128k_100|100|true
${DRAFT_TAG}|$D35W|mlperf_128k_240k_100|100|true
# ---- 再 no-think ----
${DRAFT_TAG}|$D35W|mlperf_0_32k_100|100|false
${DRAFT_TAG}|$D35W|mlperf_32k_64k_100|100|false
${DRAFT_TAG}|$D35W|mlperf_64k_128k_100|100|false
${DRAFT_TAG}|$D35W|mlperf_128k_240k_100|100|false
TASKS
