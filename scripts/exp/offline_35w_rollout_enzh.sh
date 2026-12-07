#!/usr/bin/env bash
# 实验：35w_1205_rollout 草稿 × en/zh × 开/关 think，16 卡，离线（bit 级确定）。
#   顺序：先跑全部 think=true，再跑全部 think=false。
#   用法：bash scripts/exp/offline_35w_rollout_enzh.sh bg
#
# 草稿默认 1205_24_64k_rollout_new/checkpoints/4，可用 D35W_ROLLOUT 覆盖。
# 注意：NUM_SPEC 必须等于草稿 config.json 的 block_size（默认 7）。
set -euo pipefail

SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
source "$(dirname "$SELF")/../lib/offline_core.sh"
core_bg offline_35w_rollout_enzh "$@"

# 结果目录由 core 决定：新版走编号 run 目录（$RUN_ROOT/exp/<id>_offline_35w_rollout_enzh/results），
# 旧版 core 回落 ${WORK_ROOT}/offline_results。要自定义就显式传 RESULTS_ROOT=...

DRAFT_TAG="${DRAFT_TAG:-35w_1205_rollout}"
D35W_ROLLOUT="${D35W_ROLLOUT:-/path/to/drafts/35w_1205_24_64k_rollout_new}"

offline_run_tasks <<TASKS
# 草稿标签|草稿路径|数据集|条数|think
# ---- 先 think ----
${DRAFT_TAG}|$D35W_ROLLOUT|agent_telechat_en|59|true
${DRAFT_TAG}|$D35W_ROLLOUT|agent_telechat_zh|101|true
# ---- 再 no-think ----
${DRAFT_TAG}|$D35W_ROLLOUT|agent_telechat_en|59|false
${DRAFT_TAG}|$D35W_ROLLOUT|agent_telechat_zh|101|false
TASKS
