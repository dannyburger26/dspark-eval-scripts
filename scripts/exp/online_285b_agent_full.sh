#!/usr/bin/env bash
# 实验：285B 主模型（服务器2），草稿 285b-90W-gqa-swa-think × agent_telechat 两个全量数据集，在线。
#   数据集：agent_telechat_79dw4_full（2300 条）/ agent_telechat_s9fkf_full（2500 条），单字段 {"prompt": ...}。
#   顺序：先全部 think=true，再全部 think=false；单请求串行（并发 1）。
#
# 用法：
#   DSH_ENV=env/server2.env \
#   AGENT_DIR=/hpfs/yfb/datasets \
#   bash scripts/exp/online_285b_agent_full.sh bg
#
#   DRY_RUN=1 先看口径与任务清单；ONLY_THINK=true|false 只跑一种；ONLY_DATASETS=... 只跑一个数据集。
#   LIMIT=200 可把每个数据集的条数压下来（默认全量 2300 / 2500）。
#
# ⚠️ 全量串行非常慢：285B 上长 prompt（p50 ~5 万 token）单条约 25 秒，
#    2300 + 2500 条 × think 开/关 ≈ 数十小时。强烈建议先用 LIMIT 取子集验证链路。
# ⚠️ 长度上限：285B 的 MAX_MODEL_LEN=196608（192k，16 卡 BF16 放不下 256k 的 KV cache）。
#    这两个数据集最长 prompt 约 40.8 万字符（29B tokenizer 下 ≈18 万 token），余量很小；
#    跑之前用 285B 的 tokenizer 复核最长几条，超了就加 --max-chars 重新转换或用 LIMIT 避开。
# ⚠️ 草稿取 $D285（env/server2.env 已配）；NUM_SPEC 必须等于草稿 config.json 的 block_size（7）。
set -euo pipefail

SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
source "$(dirname "$SELF")/../lib/online_core.sh"
core_bg online_285b_agent_full "$@"

# ---- 服务器 2（env/server2.env 给 MODEL_PATH/TP/NUM_SPEC/MAX_TOKENS/D285 等）----
AGENT_DIR="${AGENT_DIR:-/hpfs/yfb/datasets}"
# 只用于预热 + 任务行缺省目录：本脚本强制指向 agent 数据集目录（env/server2.env 里是 300b 的 data_en/zh）
DATASET_DIR="$AGENT_DIR"

MAX_MODEL_LEN="${MAX_MODEL_LEN:-196608}"   # 192k；285B BF16 16卡下 256k KV cache 放不下
TREE_SPEC="${TREE_SPEC:-0}"                # 服务器2 vllm 不支持 tree_spec_config

# ---- AL 权威口径：单请求串行（并发 1）+ prefix cache 关（core 默认已关）----
MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-1}"
WARMUP_MODE="${WARMUP_MODE:-eval}"
WARMUP_DATASET="${WARMUP_DATASET:-agent_telechat_79dw4_full}"
WARMUP_N="${WARMUP_N:-16}"

DRAFT_TAG="${DRAFT_TAG:-285b}"
LIMIT_79DW4="${LIMIT:-2300}"
LIMIT_S9FKF="${LIMIT:-2500}"

online_run_tasks <<TASKS
# 草稿标签|草稿路径|数据集|条数|think|数据集目录
# ---- think 开 ----
${DRAFT_TAG}|$D285|agent_telechat_79dw4_full|${LIMIT_79DW4}|true|$AGENT_DIR
${DRAFT_TAG}|$D285|agent_telechat_s9fkf_full|${LIMIT_S9FKF}|true|$AGENT_DIR
# ---- think 关 ----
${DRAFT_TAG}|$D285|agent_telechat_79dw4_full|${LIMIT_79DW4}|false|$AGENT_DIR
${DRAFT_TAG}|$D285|agent_telechat_s9fkf_full|${LIMIT_S9FKF}|false|$AGENT_DIR
TASKS
