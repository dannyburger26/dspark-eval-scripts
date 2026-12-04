#!/usr/bin/env bash
# 实验：35w_decay_12 草稿，开/关 think × en/zh，16 卡 16 并发，在线。
#   用法：bash scripts/exp/online_35w_decay12_enzh.sh bg
set -euo pipefail

SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
source "$(dirname "$SELF")/../lib/online_core.sh"
core_bg online_35w_decay12_enzh "$@"

# 结果目录由 lib/paths.sh 的 run 目录统一接管（$RUN_RESULTS_DIR）；要固定旧位置再传 RESULTS_ROOT=...
# 并发16：用于复现「并发16」那张表。
# 注意：并发>1 会引入 ~1.7% 调度噪声；要 AL 权威/可复现请显式传 MAX_NUM_SEQS=1 MAX_CONCURRENCY=1
MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-16}"
WARMUP_MODE="${WARMUP_MODE:-curl}"

D35W_DECAY12="${D35W_DECAY12:-/path/to/drafts/35w-decay12}"

online_run_tasks <<TASKS
# 草稿标签|草稿路径|数据集|条数|think
35w_decay_12|$D35W_DECAY12|agent_telechat_en|59|true
35w_decay_12|$D35W_DECAY12|agent_telechat_en|59|false
35w_decay_12|$D35W_DECAY12|agent_telechat_zh|101|true
35w_decay_12|$D35W_DECAY12|agent_telechat_zh|101|false
TASKS
