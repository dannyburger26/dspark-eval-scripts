#!/usr/bin/env bash
# 实验：285B 主模型（服务器2），**一个 run 跑完**下面 3 段（共 19 个任务），think 开，单请求串行。
#
#   段 1：草稿B（xuxun_ckpt7）阶段 1 —— mlperf 3 桶 + data_en/zh_prompt        （5 个任务）
#   段 2：草稿A（71w18w）补跑 tool_calling                                      （1 个任务）
#   段 3：草稿B（xuxun_ckpt7）13 个开源集                                       （13 个任务）
#
#   草稿切换由 core 自动完成（停服务 → 起服务 → 预热），本脚本共 3 次起服务：B → A → B。
#   之所以先跑草稿B 的阶段 1：它之前因 vllm 问题没起来，阶段 1 数据缺失；先跑它也能在几分钟内暴露起服务的问题。
#
# 用法：
#   DSH_ENV=env/server2.env \
#   MLPERF_DIR=/hpfs/yfb/datasets/mlperf_agentic_sample \
#   ENZH_DIR=/hpfs/huawei/lpb/300b/1node/server/dataset \
#   OSS_DIR=/hpfs/huawei/lzx/dspark-train/datasets \
#   DRAFT_A='/hpfs/huawei/lzx/weights-285b-71W18W-RL-SWA-8-think/checkpoints/checkpoint_best' \
#   DRAFT_B='/hpfs/huawei/lzx/weights-285b-128k-gqa-swa-think-xuxun-ckpt7-1209/checkpoints/checkpoint_best' \
#   bash scripts/exp/online_285b_xuxun_stage1_toolcalling_oss.sh bg
#
#   DRY_RUN=1 先看口径与 19 个任务清单；ONLY_DRAFTS / ONLY_DATASETS（逗号分隔）可再收窄。
#
# ⚠️ NUM_SPEC 必须等于两个草稿 config.json 的 block_size（7）。
# ⚠️ 285B 需要 16 张卡（TP 16；TP 8 会 OOM）。
# ⚠️ 预热固定用 mlperf 目录的 mlperf_0_32k_100（每次起服务后预热 16 条）。
set -euo pipefail

SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
source "$(dirname "$SELF")/../lib/online_core.sh"
core_bg online_285b_xuxun_stage1_toolcalling_oss "$@"

MLPERF_DIR="${MLPERF_DIR:-/path/to/datasets/mlperf_agentic_sample}"
ENZH_DIR="${ENZH_DIR:-/path/to/datasets-285b-enzh}"           # data_en_prompt.jsonl / data_zh_prompt.jsonl
OSS_DIR="${OSS_DIR:-/path/to/datasets-285b-opensource}"        # gsm8k.jsonl 等 13 个

# 只用于预热；每个任务的数据集目录写在任务行第 6 列
DATASET_DIR="$MLPERF_DIR"
WARMUP_MODE="${WARMUP_MODE:-eval}"
WARMUP_DATASET="${WARMUP_DATASET:-mlperf_0_32k_100}"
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
# ================= 段 1：草稿B 阶段 1（mlperf 3 桶 + en/zh）=================
${DRAFT_B_TAG}|$DRAFT_B|mlperf_0_32k_100|100|true|$MLPERF_DIR
${DRAFT_B_TAG}|$DRAFT_B|mlperf_32k_64k_100|100|true|$MLPERF_DIR
${DRAFT_B_TAG}|$DRAFT_B|mlperf_64k_128k_100|100|true|$MLPERF_DIR
${DRAFT_B_TAG}|$DRAFT_B|data_en_prompt|59|true|$ENZH_DIR
${DRAFT_B_TAG}|$DRAFT_B|data_zh_prompt|101|true|$ENZH_DIR
# ================= 段 2：草稿A 补跑 tool_calling =================
${DRAFT_A_TAG}|$DRAFT_A|tool_calling|1000|true|$OSS_DIR
# ================= 段 3：草稿B 的 13 个开源集 =================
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
