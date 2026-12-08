#!/usr/bin/env bash
# 实验：285B 主模型（服务器2），草稿 285b-90W-gqa-swa-think × mlperf_agentic 4 个长度桶，在线。
#   顺序：先全部 think=true，再全部 think=false。
#   口径与 29B mlperf（online_35w_mlperf.sh）一致：单请求串行 + prefix cache 关 + evaluate.py 预热。
#
# 用法：
#   DSH_ENV=env/server2.env \
#   MLPERF_DIR=/path/to/datasets/mlperf_agentic_sample \
#   bash scripts/exp/online_285b_mlperf.sh bg
#
#   先看口径与任务清单：加 DRY_RUN=1（不起服务、不写结果）
#
# 注意：
#   - 草稿取 $D285（env/server2.env 里已配：285b-90W-gqa-swa-think/checkpoints/1）。
#   - 服务器2 的 DATASET_DIR（data_en/zh）在 env/server2.env 里，本脚本只用 mlperf，
#     所以强制把 DATASET_DIR 指向 $MLPERF_DIR（预热也要用 mlperf 目录）。
#   - mlperf_128k_240k_100 放不下：max 输入 240813 + 2048 = 242861 > 285B 的 KV cache 上限
#     （192k MAX_MODEL_LEN，理论极限 ≈217k），故默认注释掉该桶。
#   - NUM_SPEC 必须等于草稿 config.json 的 block_size（默认 7）。
set -euo pipefail

SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
source "$(dirname "$SELF")/../lib/online_core.sh"
core_bg online_285b_mlperf "$@"

# ---- 服务器 2（env/server2.env 会给 MODEL_PATH/TP/NUM_SPEC/MAX_TOKENS/D285 等，这里只补 mlperf 特有项）----
MLPERF_DIR="${MLPERF_DIR:-/path/to/datasets/mlperf_agentic_sample}"
# 只用于预热 + 任务行缺省目录：本脚本强制指向 mlperf 目录。
DATASET_DIR="$MLPERF_DIR"

MAX_MODEL_LEN="${MAX_MODEL_LEN:-196608}"   # 192k；285B BF16 16卡下 256k KV cache 放不下
TREE_SPEC="${TREE_SPEC:-0}"                # 服务器2 vllm 不支持 tree_spec_config

# ---- AL 权威口径：单请求串行 + prefix cache 关（core 默认已关）----
MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-1}"
WARMUP_MODE="${WARMUP_MODE:-eval}"
WARMUP_DATASET="${WARMUP_DATASET:-mlperf_0_32k_100}"
WARMUP_N="${WARMUP_N:-16}"

DRAFT_TAG="${DRAFT_TAG:-285b}"

online_run_tasks <<TASKS
# 草稿标签|草稿路径|数据集|条数|think|数据集目录
# ---- think 开 ----
${DRAFT_TAG}|$D285|mlperf_0_32k_100|100|true|$MLPERF_DIR
${DRAFT_TAG}|$D285|mlperf_32k_64k_100|100|true|$MLPERF_DIR
${DRAFT_TAG}|$D285|mlperf_64k_128k_100|100|true|$MLPERF_DIR
# ${DRAFT_TAG}|$D285|mlperf_128k_240k_100|100|true|$MLPERF_DIR   # 242861 超 285B 上限，放不下
# ---- think 关 ----
${DRAFT_TAG}|$D285|mlperf_0_32k_100|100|false|$MLPERF_DIR
${DRAFT_TAG}|$D285|mlperf_32k_64k_100|100|false|$MLPERF_DIR
${DRAFT_TAG}|$D285|mlperf_64k_128k_100|100|false|$MLPERF_DIR
# ${DRAFT_TAG}|$D285|mlperf_128k_240k_100|100|false|$MLPERF_DIR   # 放不下
TASKS