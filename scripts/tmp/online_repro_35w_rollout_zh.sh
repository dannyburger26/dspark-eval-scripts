#!/usr/bin/env bash
# 复现验证：35w_1205_rollout × agent_telechat_zh × think 开，期望（run 0004）：
#   AL=4.0536  pos=[0.7739 0.5886 0.4628 0.3842 0.3285 0.2788 0.2368]
#
# 跑 REPEAT 遍、每遍独立重启服务（PER_TASK_RESTART=1），验证「prefix cache 关 + 单请求」下
# 跨重启 bit 级可复现。配置与 scripts/exp/online_35w_rollout_enzh.sh 完全一致。
#
# 用法：
#   bash scripts/tmp/online_repro_35w_rollout_zh.sh bg          # 3 遍
#   REPEAT=2 bash scripts/tmp/online_repro_35w_rollout_zh.sh bg # 2 遍（更快）
set -euo pipefail

SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
source "$(dirname "$SELF")/../lib/online_core.sh"
core_bg online_repro_35w_rollout_zh "$@"

MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-1}"
WARMUP_MODE="${WARMUP_MODE:-eval}"
WARMUP_DATASET="${WARMUP_DATASET:-agent_telechat_en}"
WARMUP_N="${WARMUP_N:-16}"
REPEAT="${REPEAT:-3}"
PER_TASK_RESTART="${PER_TASK_RESTART:-1}"   # 1=每遍重启服务（更强的复现证明）

DRAFT_TAG="${DRAFT_TAG:-35w_1205_rollout}"
D35W_ROLLOUT="${D35W_ROLLOUT:-/path/to/drafts/35w_1205_24_64k_rollout_new}"

online_run_tasks <<TASKS
# 草稿标签|草稿路径|数据集|条数|think
${DRAFT_TAG}|$D35W_ROLLOUT|agent_telechat_zh|101|true
TASKS
