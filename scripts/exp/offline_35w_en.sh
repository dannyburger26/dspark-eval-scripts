#!/usr/bin/env bash
# 实验：35w 草稿 × agent_telechat_en × 开/关 think（只这 2 个任务），16 卡，离线（bit 级确定）。
#   用法：bash scripts/exp/offline_35w_en.sh bg
#
# 草稿默认 35w_decay_12（1127_16_16_48K_default_decay_12）；
# 要旧 35w（1127_48k_default_1e_4）就覆盖：
#   D35W_DECAY12=/path/to/drafts/35w_48k_default_1e_4 DRAFT_TAG=35w bash scripts/exp/offline_35w_en.sh bg
set -euo pipefail

SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
source "$(dirname "$SELF")/../lib/offline_core.sh"
core_bg offline_35w_en "$@"

# 结果目录由 lib/paths.sh 的 run 目录统一接管（$RUN_RESULTS_DIR）；要固定旧位置再传 RESULTS_ROOT=...

DRAFT_TAG="${DRAFT_TAG:-35w_decay_12}"
D35W_DECAY12="${D35W_DECAY12:-/path/to/drafts/35w_16_16_48K_default_decay_12}"

offline_run_tasks <<TASKS
# 草稿标签|草稿路径|数据集|条数|think
${DRAFT_TAG}|$D35W_DECAY12|agent_telechat_en|59|true
${DRAFT_TAG}|$D35W_DECAY12|agent_telechat_en|59|false
TASKS
