#!/usr/bin/env bash
# 实验：29B 主模型（服务器1），指定草稿 × gsm8k（默认 500 题），think 开，**在线**（vllm serve + evaluate.py/guidellm）。
#   口径 = AL 权威口径：单请求串行（MAX_NUM_SEQS=1 / MAX_CONCURRENCY=1）+ prefix cache 关 + 预热 evaluate.py 16 条。
#
# 用法：
#   DSH_ENV=env/server1.env \
#   DRAFT='/hpfs/huawei-2607/shangxt/Telecom-29B/<草稿目录>/checkpoints/checkpoint_best' \
#   DRAFT_TAG=<标签> \
#   bash scripts/exp/online_29b_gsm8k.sh bg
#
#   DRY_RUN=1 先看口径与任务清单；LIMIT / DATASET_DIR / NUM_SPEC / THINK 可覆盖。
#
# ⚠️ 数据集必须是 `{"prompt": ...}` 单字段格式（在线 core 用 --data-column-mapper '{"text_column":"prompt"}'）。
#    `/hpfs/huawei-2607/shangxt/evaldata/gsm8k.jsonl` 是 `{"turns": [...]}` 格式，在线读不了；
#    用 `/hpfs/huawei/lzx/dspark-train/datasets/gsm8k.jsonl`（285B 开源集那份）或者先转换。
# ⚠️ NUM_SPEC 必须等于草稿 config.json 的 block_size（本例 7）。
set -euo pipefail

SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
source "$(dirname "$SELF")/../lib/online_core.sh"
core_bg online_29b_gsm8k "$@"

DATASET_DIR="${DATASET_DIR:-/hpfs/huawei/lzx/dspark-train/datasets}"   # 需要 prompt 字段的 gsm8k.jsonl

# ---- AL 权威口径：单请求串行 + prefix cache 关（core 默认已关）----
MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-1}"
WARMUP_MODE="${WARMUP_MODE:-eval}"
WARMUP_DATASET="${WARMUP_DATASET:-gsm8k}"
WARMUP_N="${WARMUP_N:-16}"

DRAFT_TAG="${DRAFT_TAG:-draft}"
DRAFT="${DRAFT:-/path/to/drafts/29b}"
LIMIT="${LIMIT:-500}"
THINK="${THINK:-true}"
DATASET="${DATASET:-gsm8k}"

online_run_tasks <<TASKS
# 草稿标签|草稿路径|数据集|条数|think|数据集目录
${DRAFT_TAG}|${DRAFT}|${DATASET}|${LIMIT}|${THINK}|$DATASET_DIR
TASKS
