#!/usr/bin/env bash
# 实验：29B 主模型，草稿 **80w_swa_blocksize_3 (ckpt4)** × 29B 开源榜单 9 个，think 开，单请求串行。
#   共 **9 个任务**（不含 agent 全量）。
#
#   开源榜单**只跑与 285B 列表共有的 9 个**（gsm8k/math500/aime25/humaneval/mbpp/livecodebench/
#      mt-bench/alpaca/arena-hard-v2），条数按 285B 表三的上限（不是 29B 文件的全量条数）。
#      29B 独有的 aime24 / lbpp / swe-bench **不测**（和 285B 不可比）。
#      数据集目录：/hpfs/yfb/dspark-eval-scripts/datasets（已从 evaldata 的 turns 格式转成 prompt）。
#
#   顺序（先小后大，方便尽早暴露问题）：
#     阶段 1：小开源集 4 个（aime25 30 / mt-bench 80 / humaneval 164 / mbpp 256）
#     阶段 2：5 个 500 条的（math500 / arena-hard-v2 / gsm8k / livecodebench / alpaca）
#
# 用法：
#   DSH_ENV=env/server1.env bash scripts/exp/online_29b_swa_bs3_oss.sh bg
#
#   OSS_LIMIT=200             在上面条数上限之上再统一压一刀（0=不压）
#   ONLY_DATASETS=gsm8k,math500   只跑指定数据集（逗号分隔）
#   DRY_RUN=1                 先看口径与任务清单（不起服务、不写结果）
#
# ⚠️ NUM_SPEC 必须等于草稿 config.json 的 block_size（这里是 **3**，脚本已默认 3）。
# ⚠️ 串行很慢：29B 上约 15 秒/条，9 个开源集合计约 3000 条 → 约 12 小时。
set -euo pipefail

# ---- NUM_SPEC 必须在 core_bg 之前定好：core_bg 会加载 env/server1.env（默认 7），
#      但「已显式设置的不覆盖」，所以这里先 export 就能压住 env 里的 7 ----
NUM_SPEC="${NUM_SPEC:-3}"
export NUM_SPEC

SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
source "$(dirname "$SELF")/../lib/online_core.sh"
core_bg online_29b_swa_bs3_oss "$@"

OSS_DIR="${OSS_DIR:-/hpfs/yfb/dspark-eval-scripts/datasets}"

# 只用于预热；每个任务的数据集目录写在任务行第 6 列
DATASET_DIR="$OSS_DIR"
WARMUP_MODE="${WARMUP_MODE:-eval}"
WARMUP_DATASET="${WARMUP_DATASET:-gsm8k}"
WARMUP_N="${WARMUP_N:-16}"

# ---- AL 权威口径：单请求串行 + prefix cache 关（core 默认已关）----
MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-1}"

DRAFT_TAG="${DRAFT_TAG:-swa_bs3_ckpt4}"
DRAFT="${DRAFT:-/hpfs/huawei-2607/shangxt/Telecom-29B/open_perfect_80w_no_thinking_full_vocab_1130_32_96_b7_gqa_swa_blocksize_3/checkpoints/4}"

THINK="${THINK:-true}"
OSS_LIMIT="${OSS_LIMIT:-0}"     # 0 = 全量

# 开源集条数上限：OSS_LIMIT>0 且小于实际条数时用 OSS_LIMIT
oss_n() { local n="$1"; if [[ "$OSS_LIMIT" -gt 0 && "$OSS_LIMIT" -lt "$n" ]]; then echo "$OSS_LIMIT"; else echo "$n"; fi; }

echo "草稿     : $DRAFT_TAG  ($DRAFT)"
echo "NUM_SPEC : $NUM_SPEC  (草稿 block_size 应为 3)"
echo "开源集   : $OSS_DIR  (OSS_LIMIT=$OSS_LIMIT，0=全量)"
echo "think    : $THINK"
echo "任务     : 小开源集 4 + 500 条的 5 个 = 9"

# 草稿 block_size 与 NUM_SPEC 不一致时告警（不中断，方便先看清单）
if [ -f "$DRAFT/config.json" ]; then
  BS="$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('block_size'))" "$DRAFT/config.json" 2>/dev/null || echo '?')"
  if [ "$BS" != "$NUM_SPEC" ]; then
    echo "⚠️ 草稿 block_size=$BS 与 NUM_SPEC=$NUM_SPEC 不一致！请检查 DRAFT / NUM_SPEC"
  else
    echo "✅ 草稿 block_size=$BS == NUM_SPEC"
  fi
else
  echo "⚠️ 找不到 $DRAFT/config.json，无法校验 block_size"
fi

online_run_tasks <<TASKS
# 草稿标签|草稿路径|数据集|条数|think|数据集目录
# ================= 阶段 1：小开源集 4 个（条数按 285B 表三上限）=================
${DRAFT_TAG}|$DRAFT|aime25|$(oss_n 30)|${THINK}|$OSS_DIR
${DRAFT_TAG}|$DRAFT|mt-bench|$(oss_n 80)|${THINK}|$OSS_DIR
${DRAFT_TAG}|$DRAFT|humaneval|$(oss_n 164)|${THINK}|$OSS_DIR
${DRAFT_TAG}|$DRAFT|mbpp|$(oss_n 256)|${THINK}|$OSS_DIR
# ================= 阶段 2：5 个 500 条的 =================
${DRAFT_TAG}|$DRAFT|math500|$(oss_n 500)|${THINK}|$OSS_DIR
${DRAFT_TAG}|$DRAFT|arena-hard-v2|$(oss_n 500)|${THINK}|$OSS_DIR
${DRAFT_TAG}|$DRAFT|gsm8k|$(oss_n 500)|${THINK}|$OSS_DIR
${DRAFT_TAG}|$DRAFT|livecodebench|$(oss_n 500)|${THINK}|$OSS_DIR
${DRAFT_TAG}|$DRAFT|alpaca|$(oss_n 500)|${THINK}|$OSS_DIR
TASKS
