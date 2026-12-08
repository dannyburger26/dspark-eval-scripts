#!/usr/bin/env bash
# 实验：35w_1207_swa4k 草稿 × (mlperf 4 长度桶 + agent_telechat en/zh) × 开/关 think，在线。
#   顺序：先全部 think=true（6 个任务），再全部 think=false（6 个任务），共 12 个任务。
#   口径与其它在线实验一致：单请求串行 + prefix cache 关 + evaluate.py 预热。
#
# 用法：
#   DSH_ENV=env/server1.env \
#   MLPERF_DIR=/path/to/mlperf_agentic_sample \
#   TELECHAT_DIR=/path/to/datasets \
#   D35W_1207=/path/to/35w_1207_24_64k_rollout_swa_4k_80w_32_48/checkpoints/0 \
#   bash scripts/exp/online_35w_1207_mlperf_telechat.sh bg
#
#   先看口径与任务清单：加 DRY_RUN=1（不起服务、不写结果）
#
# 注意：
#   - 两套数据集在不同目录，所以任务行用第 6 列指定目录（core 支持，缺省回落 $DATASET_DIR）。
#   - 预热固定用 mlperf_0_32k_100（$MLPERF_DIR），所以 MLPERF_DIR 必须给。
#   - NUM_SPEC 必须等于草稿 config.json 的 block_size（默认 7）。
set -euo pipefail

SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
source "$(dirname "$SELF")/../lib/online_core.sh"
core_bg online_35w_1207_mlperf_telechat "$@"

MLPERF_DIR="${MLPERF_DIR:-/path/to/datasets/mlperf_agentic_sample}"
TELECHAT_DIR="${TELECHAT_DIR:-/path/to/datasets}"
# 只用于预热（任务行都带第 6 列目录）。必须强制指向 mlperf 目录：env 里已设的
# DATASET_DIR 指向 agent_telechat 那套，不覆盖的话预热会去找不存在的
# $DATASET_DIR/mlperf_0_32k_100.jsonl。
DATASET_DIR="$MLPERF_DIR"

# AL 权威口径：单请求串行 + prefix cache 关（core 默认已关）。
MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-1}"
WARMUP_MODE="${WARMUP_MODE:-eval}"
WARMUP_DATASET="${WARMUP_DATASET:-mlperf_0_32k_100}"
WARMUP_N="${WARMUP_N:-16}"

DRAFT_TAG="${DRAFT_TAG:-35w_1207_swa4k}"
D35W_1207="${D35W_1207:-/path/to/drafts/35w_1207_24_64k_rollout_swa_4k_80w_32_48}"

online_run_tasks <<TASKS
# 草稿标签|草稿路径|数据集|条数|think|数据集目录
# ---- 先全部 think ----
${DRAFT_TAG}|$D35W_1207|mlperf_0_32k_100|100|true|$MLPERF_DIR
${DRAFT_TAG}|$D35W_1207|mlperf_32k_64k_100|100|true|$MLPERF_DIR
${DRAFT_TAG}|$D35W_1207|mlperf_64k_128k_100|100|true|$MLPERF_DIR
${DRAFT_TAG}|$D35W_1207|mlperf_128k_240k_100|100|true|$MLPERF_DIR
${DRAFT_TAG}|$D35W_1207|agent_telechat_en|59|true|$TELECHAT_DIR
${DRAFT_TAG}|$D35W_1207|agent_telechat_zh|101|true|$TELECHAT_DIR
# ---- 再全部 no-think ----
${DRAFT_TAG}|$D35W_1207|mlperf_0_32k_100|100|false|$MLPERF_DIR
${DRAFT_TAG}|$D35W_1207|mlperf_32k_64k_100|100|false|$MLPERF_DIR
${DRAFT_TAG}|$D35W_1207|mlperf_64k_128k_100|100|false|$MLPERF_DIR
${DRAFT_TAG}|$D35W_1207|mlperf_128k_240k_100|100|false|$MLPERF_DIR
${DRAFT_TAG}|$D35W_1207|agent_telechat_en|59|false|$TELECHAT_DIR
${DRAFT_TAG}|$D35W_1207|agent_telechat_zh|101|false|$TELECHAT_DIR
TASKS
