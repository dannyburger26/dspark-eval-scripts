#!/usr/bin/env bash
# 实验：35w_1205_rollout 草稿 × en/zh × 开/关 think，在线（单请求串行 + prefix cache 关）。
#   顺序：先跑全部 think=true，再跑全部 think=false。
#   用法：bash scripts/exp/online_35w_rollout_enzh.sh bg
#
# 草稿默认 1205_24_64k_rollout_new/checkpoints/4，可用 D35W_ROLLOUT 覆盖。
# 注意：NUM_SPEC 必须等于草稿 config.json 的 block_size（默认 7）。
set -euo pipefail

SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
source "$(dirname "$SELF")/../lib/online_core.sh"
core_bg online_35w_rollout_enzh "$@"

# 结果目录由 core 决定：新版走编号 run 目录（$RUN_ROOT/exp/<id>_online_35w_rollout_enzh/results），
# 旧版 core 回落 ${WORK_ROOT}/online_results。要自定义就显式传 RESULTS_ROOT=...

# AL 权威口径：单请求串行 + prefix cache 关（core 默认已关）。
# 并发>1 会引入 ~1.7% 调度噪声；要测吞吐再显式传 MAX_NUM_SEQS=16 MAX_CONCURRENCY=16。
MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-1}"
WARMUP_MODE="${WARMUP_MODE:-eval}"               # evaluate.py 同数据集预热（触发 cudagraph）
WARMUP_DATASET="${WARMUP_DATASET:-agent_telechat_en}"
WARMUP_N="${WARMUP_N:-16}"                       # 与已验证的 3.9304 那轮一致

DRAFT_TAG="${DRAFT_TAG:-35w_1205_rollout}"
D35W_ROLLOUT="${D35W_ROLLOUT:-/path/to/drafts/35w_1205_24_64k_rollout_new}"

online_run_tasks <<TASKS
# 草稿标签|草稿路径|数据集|条数|think
# ---- 先 think ----
${DRAFT_TAG}|$D35W_ROLLOUT|agent_telechat_en|59|true
${DRAFT_TAG}|$D35W_ROLLOUT|agent_telechat_zh|101|true
# ---- 再 no-think ----
${DRAFT_TAG}|$D35W_ROLLOUT|agent_telechat_en|59|false
${DRAFT_TAG}|$D35W_ROLLOUT|agent_telechat_zh|101|false
TASKS
