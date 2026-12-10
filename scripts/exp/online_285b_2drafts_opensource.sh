#!/usr/bin/env bash
# 实验：285B 主模型（服务器2），**只跑 13 个开源集 × 2 个草稿**（26 个任务），think 开，单请求串行。
#   用于把「开源集」这一半从 online_285b_2drafts_all.sh 里拆到另一台机器上跑。
#   顺序：草稿A 的 13 个开源集 → 草稿B 的 13 个开源集（草稿切换时重启服务，共 2 次起服务）。
#
# 用法：
#   DSH_ENV=env/server2.env \
#   OSS_DIR=/hpfs/huawei/lzx/dspark-train/datasets \
#   DRAFT_A='/hpfs/huawei/lzx/weights-285b-71W18W-RL-SWA-8-think/checkpoints/checkpoint_best' \
#   DRAFT_B='/hpfs/huawei/lzx/weights-285b-128k-gqa-swa-think-xuxun-ckpt7-1209/checkpoints/checkpoint_best' \
#   bash scripts/exp/online_285b_2drafts_opensource.sh bg
#
#   DRY_RUN=1 先看口径与 26 个任务清单；ONLY_DRAFTS / ONLY_DATASETS 可再收窄。
#
# ⚠️ NUM_SPEC 必须等于两个草稿 config.json 的 block_size（预期 7）。
# ⚠️ 285B 需要 16 张卡（TP 16；TP 8 会 OOM），新机器卡数不够跑不了。
# ⚠️ 预热固定用 gsm8k（每次起服务后预热 16 条）。
set -euo pipefail

SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
source "$(dirname "$SELF")/../lib/online_core.sh"
core_bg online_285b_2drafts_opensource "$@"

OSS_DIR="${OSS_DIR:-/path/to/datasets-285b-opensource}"      # gsm8k.jsonl 等 13 个
DATASET_DIR="$OSS_DIR"                                       # 只用于预热
WARMUP_MODE="${WARMUP_MODE:-eval}"
WARMUP_DATASET="${WARMUP_DATASET:-gsm8k}"
WARMUP_N="${WARMUP_N:-16}"

MAX_MODEL_LEN="${MAX_MODEL_LEN:-196608}"   # 192k；285B BF16 16卡下 256k KV cache 放不下
TREE_SPEC="${TREE_SPEC:-0}"                # 服务器2 vllm 不支持 tree_spec_config

# ---- AL 权威口径：单请求串行 + prefix cache 关（core 默认已关）----
MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-1}"

DRAFT_A_TAG="${DRAFT_A_TAG:-285b_71w18w_rl_swa8_think}"
DRAFT_A="${DRAFT_A:-/path/to/drafts/285b-71W18W-RL-SWA-8-think}"
DRAFT_B_TAG="${DRAFT_B_TAG:-285b_128k_gqa_swa_think_xuxun_ckpt7_1209}"
DRAFT_B="${DRAFT_B:-/path/to/drafts/285b-128k-xuxun-ckpt7-1209}"

online_run_tasks <<TASKS
# 草稿标签|草稿路径|数据集|条数|think|数据集目录
# ---- 草稿 A ----
${DRAFT_A_TAG}|$DRAFT_A|gsm8k|500|true|$OSS_DIR
${DRAFT_A_TAG}|$DRAFT_A|math500|500|true|$OSS_DIR
${DRAFT_A_TAG}|$DRAFT_A|aime25|30|true|$OSS_DIR
${DRAFT_A_TAG}|$DRAFT_A|humaneval|164|true|$OSS_DIR
${DRAFT_A_TAG}|$DRAFT_A|mbpp|256|true|$OSS_DIR
${DRAFT_A_TAG}|$DRAFT_A|livecodebench|500|true|$OSS_DIR
${DRAFT_A_TAG}|$DRAFT_A|mt-bench|80|true|$OSS_DIR
${DRAFT_A_TAG}|$DRAFT_A|alpaca|500|true|$OSS_DIR
${DRAFT_A_TAG}|$DRAFT_A|arena-hard-v2|500|true|$OSS_DIR
${DRAFT_A_TAG}|$DRAFT_A|coding|2000|true|$OSS_DIR
${DRAFT_A_TAG}|$DRAFT_A|reasoning|1000|true|$OSS_DIR
${DRAFT_A_TAG}|$DRAFT_A|writing|1000|true|$OSS_DIR
${DRAFT_A_TAG}|$DRAFT_A|tool_calling|1000|true|$OSS_DIR
# ---- 草稿 B ----
${DRAFT_B_TAG}|$DRAFT_B|gsm8k|500|true|$OSS_DIR
${DRAFT_B_TAG}|$DRAFT_B|math500|500|true|$OSS_DIR
${DRAFT_B_TAG}|$DRAFT_B|aime25|30|true|$OSS_DIR
${DRAFT_B_TAG}|$DRAFT_B|humaneval|164|true|$OSS_DIR
${DRAFT_B_TAG}|$DRAFT_B|mbpp|256|true|$OSS_DIR
${DRAFT_B_TAG}|$DRAFT_B|livecodebench|500|true|$OSS_DIR
${DRAFT_B_TAG}|$DRAFT_B|mt-bench|80|true|$OSS_DIR
${DRAFT_B_TAG}|$DRAFT_B|alpaca|500|true|$OSS_DIR
${DRAFT_B_TAG}|$DRAFT_B|arena-hard-v2|500|true|$OSS_DIR
${DRAFT_B_TAG}|$DRAFT_B|coding|2000|true|$OSS_DIR
${DRAFT_B_TAG}|$DRAFT_B|reasoning|1000|true|$OSS_DIR
${DRAFT_B_TAG}|$DRAFT_B|writing|1000|true|$OSS_DIR
${DRAFT_B_TAG}|$DRAFT_B|tool_calling|1000|true|$OSS_DIR
TASKS
