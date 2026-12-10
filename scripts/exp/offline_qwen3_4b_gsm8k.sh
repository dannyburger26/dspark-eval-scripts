#!/usr/bin/env bash
# 实验：Qwen3-4B 主模型 + qwen3 dspark 草稿，gsm8k 500 题，离线（单进程 vllm.LLM，无服务端）。
#   口径对齐 29B 离线：batch=1（MAX_NUM_SEQS=1）、linear、prefix cache 关、DETERMINISM=strict4、think 开。
#
# 用法：
#   DSH_ENV=env/server1.env bash scripts/exp/offline_qwen3_4b_gsm8k.sh bg
#   DRY_RUN=1 DSH_ENV=env/server1.env bash scripts/exp/offline_qwen3_4b_gsm8k.sh   # 只打印口径与任务清单
#
# ⚠️ 下面的覆盖必须写在 source core **之前**：core 用 ${VAR:-默认} 兜底，之后再赋值改不动；
#    同时它们也早于 env/server1.env 的加载（env 文件「已显式设置的不覆盖」），所以不会被 29B 的口径覆盖。
# ⚠️ NUM_SPEC 必须等于草稿 config.json 的 block_size（目录名里是 b7 → 预期 7，跑前确认）。
# ⚠️ MAX_MODEL_LEN 不能超过主模型 config.json 的 max_position_embeddings（Qwen3-4B 原生 32768；
#    29B 那套 262144 在这里会直接起不来）。
# ⚠️ 离线 bench 用的是当前 shell 的 `python3`（不是 VENV_PY），要能 import vllm / vllm_ascend。
set -euo pipefail

export MODEL_PATH="${MODEL_PATH:-/hpfs/huawei/zwj/inference/qwen3_4b}"
TP="${TP:-1}"                                  # 4B 单卡即可；bench 会把 ASCEND_RT_VISIBLE_DEVICES 设成 0..TP-1
NUM_SPEC="${NUM_SPEC:-7}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
MAX_TOKENS="${MAX_TOKENS:-2048}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"              # batch=1：bit 级可复现，AL 权威口径
SPEC_MODE="${SPEC_MODE:-linear}"
DATASET_DIR="${DATASET_DIR:-/hpfs/huawei-2607/shangxt/evaldata}"   # gsm8k.jsonl 在这里

SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
source "$(dirname "$SELF")/../lib/offline_core.sh"
core_bg offline_qwen3_4b_gsm8k "$@"

DRAFT_TAG="${DRAFT_TAG:-qwen3_markov_5w}"
DRAFT="${DRAFT:-/hpfs/huawei-2607/shangxt/Telecom-29B/open_perfect_5w__full_vocab_1110_b7_dspark_markov_new_all_qwen3/checkpoints/checkpoint_best}"
LIMIT="${LIMIT:-500}"
THINK="${THINK:-true}"

offline_run_tasks <<TASKS
# 草稿标签|草稿路径|数据集|条数|think
${DRAFT_TAG}|${DRAFT}|gsm8k|${LIMIT}|${THINK}
TASKS
