#!/usr/bin/env bash
# 实验：29B 主模型 + 指定草稿，gsm8k（默认 500 题），离线（单进程 vllm.LLM，无服务端）。
#   口径对齐 29B 离线历史口径：batch=1（MAX_NUM_SEQS=1）、linear、prefix cache 关、DETERMINISM=strict4、think 开。
#
# 用法：
#   DSH_ENV=env/server1.env \
#   DRAFT='/hpfs/huawei-2607/shangxt/Telecom-29B/<草稿目录>/checkpoints/checkpoint_best' \
#   DRAFT_TAG=<标签> \
#   bash scripts/exp/offline_29b_gsm8k.sh bg
#
#   DRY_RUN=1 先看口径与任务清单；LIMIT / THINK / NUM_SPEC / DATASET_DIR 可覆盖。
#
# ⚠️ 下面的覆盖必须写在 source core **之前**：core 用 ${VAR:-默认} 兜底，之后再赋值改不动；
#    同时也早于 env/server1.env 的加载（env 文件「已显式设置的不覆盖」）。
# ⚠️ NUM_SPEC 必须等于草稿 config.json 的 block_size（目录名里 b7 → 预期 7）。
# ⚠️ 离线 bench 用的是当前 shell 的 `python3`（不是 VENV_PY），要能 import vllm / vllm_ascend。
set -euo pipefail

export MODEL_PATH="${MODEL_PATH:-/hpfs/huawei/lzx/weights/xingchen4/29b_12.05T_wodsa_id20_s3_256k_8_260903_1000_final_hf}"
TP="${TP:-16}"
NUM_SPEC="${NUM_SPEC:-7}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
MAX_TOKENS="${MAX_TOKENS:-2048}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"              # batch=1：bit 级可复现，AL 权威口径
SPEC_MODE="${SPEC_MODE:-linear}"
DATASET_DIR="${DATASET_DIR:-/hpfs/huawei-2607/shangxt/evaldata}"   # gsm8k.jsonl 在这里

SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
source "$(dirname "$SELF")/../lib/offline_core.sh"
core_bg offline_29b_gsm8k "$@"

DRAFT_TAG="${DRAFT_TAG:-draft}"
DRAFT="${DRAFT:-/path/to/drafts/29b}"
LIMIT="${LIMIT:-500}"
THINK="${THINK:-true}"
DATASET="${DATASET:-gsm8k}"

offline_run_tasks <<TASKS
# 草稿标签|草稿路径|数据集|条数|think
${DRAFT_TAG}|${DRAFT}|${DATASET}|${LIMIT}|${THINK}
TASKS
