#!/usr/bin/env bash
# 实验：285B 主模型（服务器2），开/关 think × en/zh，16 卡，在线。
#   用法：bash scripts/exp/online_285b.sh bg
set -euo pipefail

SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
source "$(dirname "$SELF")/../lib/online_core.sh"
core_bg online_285b "$@"

# ---- 服务器 2 的路径与限制 ----
DATASET_DIR="${DATASET_DIR:-/path/to/datasets-285b}"
# 结果目录由 lib/paths.sh 的 run 目录统一接管（$RUN_RESULTS_DIR）；要固定旧位置再传 RESULTS_ROOT=...
EVAL_PY="${EVAL_PY:-/path/to/speculators/scripts/evaluate/evaluate.py}"
VENV_PY="${VENV_PY:-/usr/local/python3.12.13/bin/python}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-196608}"   # 192k；285B BF16 16卡下 256k KV cache 放不下
TREE_SPEC="${TREE_SPEC:-0}"                # 服务器2 vllm 不支持 tree_spec_config

D285="${D285:-/path/to/drafts/285b-swa-think}"
DRAFT_TAG="${DRAFT_TAG:-285b}"          # 换草稿时一起改，避免结果目录/CSV 里的 draft 列撞名

online_run_tasks <<TASKS
# 草稿标签|草稿路径|数据集|条数|think
${DRAFT_TAG}|$D285|data_en_prompt|59|true
${DRAFT_TAG}|$D285|data_en_prompt|59|false
${DRAFT_TAG}|$D285|data_zh_prompt|101|true
${DRAFT_TAG}|$D285|data_zh_prompt|101|false
TASKS
