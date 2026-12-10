#!/usr/bin/env bash
# 实验：29B 主模型（服务器1），1207 rollout_swa_4k 系列的 2 个新权重 × mlperf_agentic_eval_sample 4 个长度桶（各 100 条），
#   think 开，单请求串行（并发 1）。
#   草稿：ckpt3（…_32_48/checkpoints/3）、sp_sft_9w_ckpt1（…_32_64_sp_sft_9w/checkpoints/1）
#   共 8 个任务；按草稿分组（每个草稿起一次服务）。
#
# 用法：
#   DSH_ENV=env/server1.env \
#   MLPERF100_DIR=/path/to/mlperf_agentic_eval_sample/mlperf_agentic_sample \
#   D_CKPT3=/path/to/…_32_48/checkpoints/3 \
#   D_SFT9W_CKPT1=/path/to/…_32_64_sp_sft_9w/checkpoints/1 \
#   bash scripts/exp/online_mlperf100_ckpt3_sft9wckpt1_serial.sh bg
#
#   DRY_RUN=1 先看口径与任务清单；ONLY_DRAFTS / ONLY_DATASETS 可再收窄。
#
# ⚠️ 口径：串行（MAX_NUM_SEQS=1 / MAX_CONCURRENCY=1）+ prefix cache 关 —— AL 权威口径，bit 级可复现
#    （跨天、跨服务会话、跨机器均已验证）。并发 16 同配置重跑实测差 7.0%，不能用于草稿排名。
# ⚠️ 跑之前确认两个草稿 config.json 的 block_size == NUM_SPEC（默认 7）。
set -euo pipefail

SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
source "$(dirname "$SELF")/../lib/online_core.sh"
core_bg online_mlperf100_ckpt3_sft9wckpt1_serial "$@"

MLPERF100_DIR="${MLPERF100_DIR:-/path/to/datasets/mlperf_agentic_eval_sample/mlperf_agentic_sample}"
DATASET_DIR="$MLPERF100_DIR"                    # 只用于预热；任务行自带目录

MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-1}"
WARMUP_MODE="${WARMUP_MODE:-eval}"
WARMUP_DATASET="${WARMUP_DATASET:-mlperf_0_32k_100}"
WARMUP_N="${WARMUP_N:-16}"

D_CKPT3="${D_CKPT3:-/path/to/drafts/1207_32_48/checkpoints/3}"
D_SFT9W_CKPT1="${D_SFT9W_CKPT1:-/path/to/drafts/1207_32_64_sp_sft_9w/checkpoints/1}"

online_run_tasks <<TASKS
# 草稿标签|草稿路径|数据集|条数|think|数据集目录
# ---- ckpt3 ----
35w_1207_swa4k_ckpt3|$D_CKPT3|mlperf_0_32k_100|100|true|$MLPERF100_DIR
35w_1207_swa4k_ckpt3|$D_CKPT3|mlperf_32k_64k_100|100|true|$MLPERF100_DIR
35w_1207_swa4k_ckpt3|$D_CKPT3|mlperf_64k_128k_100|100|true|$MLPERF100_DIR
35w_1207_swa4k_ckpt3|$D_CKPT3|mlperf_128k_240k_100|100|true|$MLPERF100_DIR
# ---- sp_sft_9w ckpt1 ----
35w_1207_swa4k_sp_sft_9w_ckpt1|$D_SFT9W_CKPT1|mlperf_0_32k_100|100|true|$MLPERF100_DIR
35w_1207_swa4k_sp_sft_9w_ckpt1|$D_SFT9W_CKPT1|mlperf_32k_64k_100|100|true|$MLPERF100_DIR
35w_1207_swa4k_sp_sft_9w_ckpt1|$D_SFT9W_CKPT1|mlperf_64k_128k_100|100|true|$MLPERF100_DIR
35w_1207_swa4k_sp_sft_9w_ckpt1|$D_SFT9W_CKPT1|mlperf_128k_240k_100|100|true|$MLPERF100_DIR
TASKS
