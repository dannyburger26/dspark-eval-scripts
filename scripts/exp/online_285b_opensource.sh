#!/usr/bin/env bash
# 实验：285B 主模型（服务器2），think 开 × 13 个开源数据集，单请求串行，在线。
#   用法：bash scripts/exp/online_285b_opensource.sh bg
set -euo pipefail

SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
source "$(dirname "$SELF")/../lib/online_core.sh"
core_bg online_285b_opensource "$@"

# ---- 服务器 2 的路径与配置 ----
export MODEL_PATH="${MODEL_PATH:-/path/to/target-model-285b}"
DATASET_DIR="${DATASET_DIR:-/path/to/datasets-285b-opensource}"
# 结果目录由 lib/paths.sh 的 run 目录统一接管（$RUN_RESULTS_DIR）；要固定旧位置再传 RESULTS_ROOT=...
EVAL_PY="${EVAL_PY:-/path/to/speculators/scripts/evaluate/evaluate.py}"
VENV_PY="${VENV_PY:-/usr/local/python3.12.13/bin/python}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-196608}"   # 192k；285B BF16 16卡下 256k KV cache 放不下
TREE_SPEC="${TREE_SPEC:-0}"                # 服务器2 vllm 不支持 tree_spec_config

# ---- 单请求串行（AL 权威口径）+ 在线 think ----
# 并发>1 会引入 ~1.7% 的调度噪声，AL 不可复现；prefix caching 由 core 默认关掉。
# 要测吞吐/并发行为再显式传：MAX_NUM_SEQS=16 MAX_CONCURRENCY=16
MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-1}"
WARMUP_MODE="${WARMUP_MODE:-eval}"         # evaluate.py 同数据集预热（触发 cudagraph）
WARMUP_DATASET="${WARMUP_DATASET:-gsm8k}"

D285="${D285:-/path/to/drafts/285b-swa-think}"
DRAFT_TAG="${DRAFT_TAG:-285b}"          # 换草稿时一起改，避免结果目录/CSV 里的 draft 列撞名

online_run_tasks <<TASKS
# 草稿标签|草稿路径|数据集|条数|think
${DRAFT_TAG}|$D285|gsm8k|500|true
${DRAFT_TAG}|$D285|math500|500|true
${DRAFT_TAG}|$D285|aime25|30|true
${DRAFT_TAG}|$D285|humaneval|164|true
${DRAFT_TAG}|$D285|mbpp|256|true
${DRAFT_TAG}|$D285|livecodebench|500|true
${DRAFT_TAG}|$D285|mt-bench|80|true
${DRAFT_TAG}|$D285|alpaca|500|true
${DRAFT_TAG}|$D285|arena-hard-v2|500|true
${DRAFT_TAG}|$D285|coding|2000|true
${DRAFT_TAG}|$D285|reasoning|1000|true
${DRAFT_TAG}|$D285|writing|1000|true
${DRAFT_TAG}|$D285|tool_calling|1000|true
TASKS