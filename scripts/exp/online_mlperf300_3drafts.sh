#!/usr/bin/env bash
# 实验：swa / 35w / 35w_1207_swa4k × mlperf_agentic_inference_sample 4 个长度桶（各 300 条）× 开/关 think，在线。
#   共 24 个任务；按草稿分组（每个草稿起一次服务），草稿内先全部 think 开、再全部 think 关。
#   口径同其它在线实验：单请求串行 + prefix cache 关 + evaluate.py 预热。
#
# 用法：
#   DSH_ENV=env/server1.env \
#   MLPERF300_DIR=/path/to/mlperf_agentic_inference_sample/mlperf_agentic_sample \
#   D35W_1207=/path/to/35w_1207_24_64k_rollout_swa_4k_80w_32_48/checkpoints/0 \
#   bash scripts/exp/online_mlperf300_3drafts.sh bg
#
#   DRY_RUN=1 先看口径与任务清单；ONLY_THINK=true / ONLY_DATASETS=... 可分阶段跑。
#
# 注意：
#   - D35W / DSWA 由 env/server1.env 提供；D35W_1207 必须显式传。
#   - 300 条串行很慢（见 README/笔记的时间估算）；要提速可加 MAX_NUM_SEQS=16 MAX_CONCURRENCY=16，
#     但那是另一个口径（偏移 ~3-5%、波动 ~1.7%），不能和串行的表混比。
set -euo pipefail

SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
source "$(dirname "$SELF")/../lib/online_core.sh"
core_bg online_mlperf300_3drafts "$@"

MLPERF300_DIR="${MLPERF300_DIR:-/path/to/datasets/mlperf_agentic_inference_sample/mlperf_agentic_sample}"
DATASET_DIR="$MLPERF300_DIR"                    # 只用于预热；任务行自带目录

# AL 权威口径：单请求串行 + prefix cache 关（core 默认已关）。
MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-1}"
WARMUP_MODE="${WARMUP_MODE:-eval}"
WARMUP_DATASET="${WARMUP_DATASET:-mlperf_0_32k_300}"
WARMUP_N="${WARMUP_N:-16}"

DSWA="${DSWA:-/path/to/drafts/swa}"
D35W="${D35W:-/path/to/drafts/35w}"
D35W_1207="${D35W_1207:-/path/to/drafts/35w_1207_rollout_swa_4k}"

online_run_tasks <<TASKS
# 草稿标签|草稿路径|数据集|条数|think|数据集目录
# ---- swa：先 think 后 no-think ----
swa|$DSWA|mlperf_0_32k_300|300|true|$MLPERF300_DIR
swa|$DSWA|mlperf_32k_64k_300|300|true|$MLPERF300_DIR
swa|$DSWA|mlperf_64k_128k_300|300|true|$MLPERF300_DIR
swa|$DSWA|mlperf_128k_240k_300|300|true|$MLPERF300_DIR
swa|$DSWA|mlperf_0_32k_300|300|false|$MLPERF300_DIR
swa|$DSWA|mlperf_32k_64k_300|300|false|$MLPERF300_DIR
swa|$DSWA|mlperf_64k_128k_300|300|false|$MLPERF300_DIR
swa|$DSWA|mlperf_128k_240k_300|300|false|$MLPERF300_DIR
# ---- 35w ----
35w|$D35W|mlperf_0_32k_300|300|true|$MLPERF300_DIR
35w|$D35W|mlperf_32k_64k_300|300|true|$MLPERF300_DIR
35w|$D35W|mlperf_64k_128k_300|300|true|$MLPERF300_DIR
35w|$D35W|mlperf_128k_240k_300|300|true|$MLPERF300_DIR
35w|$D35W|mlperf_0_32k_300|300|false|$MLPERF300_DIR
35w|$D35W|mlperf_32k_64k_300|300|false|$MLPERF300_DIR
35w|$D35W|mlperf_64k_128k_300|300|false|$MLPERF300_DIR
35w|$D35W|mlperf_128k_240k_300|300|false|$MLPERF300_DIR
# ---- 35w_1207_swa4k ----
35w_1207_swa4k|$D35W_1207|mlperf_0_32k_300|300|true|$MLPERF300_DIR
35w_1207_swa4k|$D35W_1207|mlperf_32k_64k_300|300|true|$MLPERF300_DIR
35w_1207_swa4k|$D35W_1207|mlperf_64k_128k_300|300|true|$MLPERF300_DIR
35w_1207_swa4k|$D35W_1207|mlperf_128k_240k_300|300|true|$MLPERF300_DIR
35w_1207_swa4k|$D35W_1207|mlperf_0_32k_300|300|false|$MLPERF300_DIR
35w_1207_swa4k|$D35W_1207|mlperf_32k_64k_300|300|false|$MLPERF300_DIR
35w_1207_swa4k|$D35W_1207|mlperf_64k_128k_300|300|false|$MLPERF300_DIR
35w_1207_swa4k|$D35W_1207|mlperf_128k_240k_300|300|false|$MLPERF300_DIR
TASKS
