#!/usr/bin/env bash
# 实验：35w vs swa，开/关 think × 4 数据集，16 卡，离线（bit 级确定）。
#   用法：bash scripts/exp/offline_35w_swa.sh bg
set -euo pipefail

SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
source "$(dirname "$SELF")/../lib/offline_core.sh"
core_bg offline_35w_swa "$@"

# 结果目录由 lib/paths.sh 的 run 目录统一接管（$RUN_RESULTS_DIR）；要固定旧位置再传 RESULTS_ROOT=...

D35W="${D35W:-/path/to/drafts/35w}"
DSWA="${DSWA:-/path/to/drafts/swa}"

offline_run_tasks <<TASKS
# 草稿标签|草稿路径|数据集|条数|think
35w|$D35W|agent_telechat_en|59|true
35w|$D35W|agent_telechat_en|59|false
35w|$D35W|agent_telechat_zh|101|true
35w|$D35W|agent_telechat_zh|101|false
35w|$D35W|lengthformMRCR_64k|40|true
35w|$D35W|lengthformMRCR_64k|40|false
35w|$D35W|lengthformMRCR_128k|40|true
35w|$D35W|lengthformMRCR_128k|40|false
swa|$DSWA|agent_telechat_en|59|true
swa|$DSWA|agent_telechat_en|59|false
swa|$DSWA|agent_telechat_zh|101|true
swa|$DSWA|agent_telechat_zh|101|false
swa|$DSWA|lengthformMRCR_64k|40|true
swa|$DSWA|lengthformMRCR_64k|40|false
swa|$DSWA|lengthformMRCR_128k|40|true
swa|$DSWA|lengthformMRCR_128k|40|false
TASKS
