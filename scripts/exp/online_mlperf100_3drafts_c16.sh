#!/usr/bin/env bash
# 实验：1207 rollout_swa_4k 系列的 3 个权重 × mlperf_agentic_eval_sample 4 个长度桶（各 100 条），think 开，并发 16。
#   草稿：ckpt0（…_32_48/checkpoints/0）、ckpt1（…_32_48/checkpoints/1）、sp_sft_9w（…_32_64_sp_sft_9w/checkpoints/0）
#   共 12 个任务；按草稿分组（每个草稿起一次服务）。
#
# 用法：
#   DSH_ENV=env/server1.env \
#   MLPERF100_DIR=/path/to/mlperf_agentic_eval_sample/mlperf_agentic_sample \
#   D_CKPT0=/path/to/…_32_48/checkpoints/0 \
#   D_CKPT1=/path/to/…_32_48/checkpoints/1 \
#   D_SFT9W=/path/to/…_32_64_sp_sft_9w/checkpoints/0 \
#   bash scripts/exp/online_mlperf100_3drafts_c16.sh bg
#
#   DRY_RUN=1 先看口径与任务清单；ONLY_DRAFTS=标签 只跑其中某个草稿。
#
# ⚠️ 口径：客户端/服务端都 16 并发（MAX_CONCURRENCY=16、MAX_NUM_SEQS=16），prefix cache 关。
#    与「串行（单并发）」的表不可直接比：并发有 ~3-5% 系统性偏移、~1.7% 波动。
# ⚠️ 跑之前必须确认每个草稿 config.json 的 block_size == NUM_SPEC（默认 7）：
#    python3 -c 'import json,sys;print(json.load(open(sys.argv[1]+"/config.json")).get("block_size"))' <草稿路径>
set -euo pipefail

SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
source "$(dirname "$SELF")/../lib/online_core.sh"
core_bg online_mlperf100_3drafts_c16 "$@"

MLPERF100_DIR="${MLPERF100_DIR:-/path/to/datasets/mlperf_agentic_eval_sample/mlperf_agentic_sample}"
DATASET_DIR="$MLPERF100_DIR"                    # 只用于预热；任务行自带目录

MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-16}"
WARMUP_MODE="${WARMUP_MODE:-eval}"
WARMUP_DATASET="${WARMUP_DATASET:-mlperf_0_32k_100}"
WARMUP_N="${WARMUP_N:-16}"

D_CKPT0="${D_CKPT0:-/path/to/drafts/1207_32_48/checkpoints/0}"
D_CKPT1="${D_CKPT1:-/path/to/drafts/1207_32_48/checkpoints/1}"
D_SFT9W="${D_SFT9W:-/path/to/drafts/1207_32_64_sp_sft_9w/checkpoints/0}"

online_run_tasks <<TASKS
# 草稿标签|草稿路径|数据集|条数|think|数据集目录
# ---- ckpt1 ----
35w_1207_swa4k_ckpt1|$D_CKPT1|mlperf_0_32k_100|100|true|$MLPERF100_DIR
35w_1207_swa4k_ckpt1|$D_CKPT1|mlperf_32k_64k_100|100|true|$MLPERF100_DIR
35w_1207_swa4k_ckpt1|$D_CKPT1|mlperf_64k_128k_100|100|true|$MLPERF100_DIR
35w_1207_swa4k_ckpt1|$D_CKPT1|mlperf_128k_240k_100|100|true|$MLPERF100_DIR
# ---- sp_sft_9w ----
35w_1207_swa4k_sp_sft_9w|$D_SFT9W|mlperf_0_32k_100|100|true|$MLPERF100_DIR
35w_1207_swa4k_sp_sft_9w|$D_SFT9W|mlperf_32k_64k_100|100|true|$MLPERF100_DIR
35w_1207_swa4k_sp_sft_9w|$D_SFT9W|mlperf_64k_128k_100|100|true|$MLPERF100_DIR
35w_1207_swa4k_sp_sft_9w|$D_SFT9W|mlperf_128k_240k_100|100|true|$MLPERF100_DIR
# ---- ckpt0（对照 ckpt1 用）----
35w_1207_swa4k|$D_CKPT0|mlperf_0_32k_100|100|true|$MLPERF100_DIR
35w_1207_swa4k|$D_CKPT0|mlperf_32k_64k_100|100|true|$MLPERF100_DIR
35w_1207_swa4k|$D_CKPT0|mlperf_64k_128k_100|100|true|$MLPERF100_DIR
35w_1207_swa4k|$D_CKPT0|mlperf_128k_240k_100|100|true|$MLPERF100_DIR
TASKS
