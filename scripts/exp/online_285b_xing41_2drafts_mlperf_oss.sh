#!/usr/bin/env bash
# 实验：285B **主模型 Xing4.1-Preview-RL-1114**（服务器2），**一个 run 跑完**
#   2 个草稿 × (mlperf 3 桶 + 13 个开源集)，think 开，单请求串行。共 **32 个任务**。
#
#   ⚠️ 之前 al-summary.md 表二/表三 用的是 285b_id1_stage2_261008_15986_hf（**主模型搞错了**），
#      本脚本用 Xing4.1-Preview-RL-1114 重跑，跑完替换那两列（71w18w / xuxun）。
#
#   顺序（先快后慢）：
#     阶段 1：草稿A mlperf 3 桶  →  草稿B mlperf 3 桶          （6 个任务）
#     阶段 2：草稿A 13 个开源集  →  草稿B 13 个开源集          （26 个任务）
#   草稿每切换一次就重启一次服务（共 4 次起服务，285B 每次 20~30 分钟）。
#
# 用法：
#   DSH_ENV=env/server2.env \
#   MLPERF_DIR=/hpfs/yfb/datasets/mlperf_agentic_sample \
#   OSS_DIR=/hpfs/huawei/lzx/dspark-train/datasets \
#   bash scripts/exp/online_285b_xing41_2drafts_mlperf_oss.sh bg
#
#   主模型已在本脚本里固定为 Xing4.1-Preview-RL-1114（不会被 env/server2.env 覆盖）；
#   要换主模型用 MAIN_MODEL=/path/to/weights 覆盖。
#   DRY_RUN=1 先看口径与 32 个任务清单；ONLY_DRAFTS / ONLY_DATASETS（逗号分隔）可再收窄。
#
# ⚠️ NUM_SPEC 必须等于两个草稿 config.json 的 block_size（预期 7）。
# ⚠️ mlperf_128k_240k_100 在 285B 放不下（242861 > 192k），本脚本不含该桶。
# ⚠️ 预热固定用 mlperf 目录的 mlperf_0_32k_100（每次起服务后预热 16 条）。
set -euo pipefail

SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"

# 主模型：必须放在 source 之前 —— common.sh 加载 env 文件时**只补未设置的变量**，
# 所以这里设的值不会被 env/server2.env 里的旧 MODEL_PATH 覆盖。
# ⚠️ 必须 export：服务是在子进程里起的（online_start → bash start_treedspark.sh start），
#    而 online_start 只给 DRAFT_PATH/TP/... 显式传值，MODEL_PATH 靠继承；不 export 的话
#    子进程拿不到，会回落到 start_treedspark.sh 的占位默认值 /path/to/target-model-29b。
export MODEL_PATH="${MAIN_MODEL:-/hpfs/huawei/lzx/weights/Xing4.1-Preview-RL-1114}"

source "$(dirname "$SELF")/../lib/online_core.sh"
core_bg online_285b_xing41_2drafts_mlperf_oss "$@"

MLPERF_DIR="${MLPERF_DIR:-/hpfs/yfb/datasets/mlperf_agentic_sample}"
OSS_DIR="${OSS_DIR:-/hpfs/huawei/lzx/dspark-train/datasets}"        # gsm8k.jsonl 等 13 个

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
DRAFT_A="${DRAFT_A:-/hpfs/huawei/lzx/weights-285b-71W18W-RL-SWA-8-think/checkpoints/checkpoint_best}"
DRAFT_B_TAG="${DRAFT_B_TAG:-285b_128k_gqa_swa_think_xuxun_ckpt7_1209}"
DRAFT_B="${DRAFT_B:-/hpfs/huawei/lzx/weights-285b-128k-gqa-swa-think-xuxun-ckpt7-1209/checkpoints/checkpoint_best}"

echo "主模型   : $MODEL_PATH"
echo "草稿 A   : $DRAFT_A_TAG  ($DRAFT_A)"
echo "草稿 B   : $DRAFT_B_TAG  ($DRAFT_B)"
echo "任务     : 2 草稿 × (mlperf 3 + 开源集 13) = 32"

online_run_tasks <<TASKS
# 草稿标签|草稿路径|数据集|条数|think|数据集目录
# ================= 阶段 1：mlperf 3 桶（6 个任务）=================
# ---- 草稿 A ----
${DRAFT_A_TAG}|$DRAFT_A|mlperf_0_32k_100|100|true|$MLPERF_DIR
${DRAFT_A_TAG}|$DRAFT_A|mlperf_32k_64k_100|100|true|$MLPERF_DIR
${DRAFT_A_TAG}|$DRAFT_A|mlperf_64k_128k_100|100|true|$MLPERF_DIR
# ---- 草稿 B ----
${DRAFT_B_TAG}|$DRAFT_B|mlperf_0_32k_100|100|true|$MLPERF_DIR
${DRAFT_B_TAG}|$DRAFT_B|mlperf_32k_64k_100|100|true|$MLPERF_DIR
${DRAFT_B_TAG}|$DRAFT_B|mlperf_64k_128k_100|100|true|$MLPERF_DIR
# ================= 阶段 2：13 个开源集（26 个任务）=================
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
