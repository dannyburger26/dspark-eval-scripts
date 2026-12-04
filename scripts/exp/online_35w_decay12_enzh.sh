#!/usr/bin/env bash
# 实验：35w_decay_12 草稿，开/关 think × en/zh，16 卡 16 并发，在线。
#   用法：bash scripts/exp/online_35w_decay12_enzh.sh bg
set -euo pipefail

SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
source "$(dirname "$SELF")/../lib/online_core.sh"
core_bg online_35w_decay12_enzh "$@"

RESULTS_ROOT="${RESULTS_ROOT:-/path/to/work/online_35w_enzh_results}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-16}"
WARMUP_MODE="${WARMUP_MODE:-curl}"

D35W="${D35W:-/path/to/drafts/35w-decay12}"

online_run_tasks <<TASKS
# 草稿标签|草稿路径|数据集|条数|think
35w_decay_12|$D35W|agent_telechat_en|59|true
35w_decay_12|$D35W|agent_telechat_en|59|false
35w_decay_12|$D35W|agent_telechat_zh|101|true
35w_decay_12|$D35W|agent_telechat_zh|101|false
TASKS
