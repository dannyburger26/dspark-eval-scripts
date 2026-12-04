#!/usr/bin/env bash
# 同一服务上连跑 N 次评测，看结果是否可复现。
# 起服务 → 预热 5 条 → 评测 × N → 停服务。
#
# 用法：
#   DRAFT_PATH=... DATASET=agent_telechat_en LIMIT=59 THINK=false TP=16 MAX_NUM_SEQS=16 MAX_TOKENS=2048 REPEAT=3 \
#   bash scripts/tmp/verify_al_repeat.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
START_SH="$SCRIPT_DIR/../start_treedspark.sh"   # 本脚本在 scripts/tmp/ 下

# ---- 后台运行模式：bash xxx.sh bg → nohup 后台 + 日志 ----
if [[ "${1:-}" == "bg" ]]; then
  LOG_ROOT="${WORK_ROOT:-/path/to/work}/logs/treedspark"
  mkdir -p "$LOG_ROOT"
  BG_LOG="$LOG_ROOT/verify_al_repeat-$(date +%Y%m%d_%H%M%S).log"
  nohup bash "$SCRIPT_DIR/$(basename "${BASH_SOURCE[0]}")" > "$BG_LOG" 2>&1 &
  echo "后台运行: PID=$!"
  echo "日志    : $BG_LOG"
  echo "进度    : tail -f $BG_LOG"
  exit 0
fi

MODEL_PATH="${MODEL_PATH:-/path/to/target-model-29b}"
DRAFT_PATH="${DRAFT_PATH:?需要 DRAFT_PATH}"
DATASET_DIR="${DATASET_DIR:-/path/to/work/datasets}"
DATASET="${DATASET:-agent_telechat_en}"
LIMIT="${LIMIT:-59}"
THINK="${THINK:-true}"
TP="${TP:-16}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"
MAX_TOKENS="${MAX_TOKENS:-2048}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-1}"
WARMUP_N="${WARMUP_N:-20}"
REPEAT="${REPEAT:-10}"
LOG_DETAILS="${LOG_DETAILS:-0}"    # 1=记录逐条请求(会改变 AL 口径)；0=与正式跑一致
NUM_SPEC="${NUM_SPEC:-7}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
PORT="${PORT:-8010}"
SERVED_NAME="${SERVED_NAME:-xing4_0}"
TARGET="${TARGET:-http://127.0.0.1:8010/v1}"
EVAL_PY="${EVAL_PY:-/path/to/speculators/scripts/evaluate/evaluate.py}"
VENV_PY="${VENV_PY:-/path/to/venv/bin/python}"

DEVICES="0"
for ((i=1; i<TP; i++)); do DEVICES="${DEVICES},${i}"; done

# ---- 起服务 ----
echo "==== $(date '+%F %T') 起服务 TP=${TP} MAX_NUM_SEQS=${MAX_NUM_SEQS} ===="
MODEL_PATH="$MODEL_PATH" DRAFT_PATH="$DRAFT_PATH" TP="$TP" ASCEND_RT_VISIBLE_DEVICES="$DEVICES" \
  NUM_SPEC="$NUM_SPEC" SPEC_MODE=linear MAX_MODEL_LEN="$MAX_MODEL_LEN" MAX_NUM_SEQS="$MAX_NUM_SEQS" \
  ENABLE_PROFILER=false ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-1}" \
  bash "$START_SH" start

# ---- 预热 ----
# WARMUP_DATASET 留空 = 用评测数据集本身（与离线 offline_tree_bench.py 对齐）
# WARMUP_THINK    留空 = 跟随评测的 THINK（与离线对齐）
# 想复现历史在线口径：WARMUP_DATASET=agent_telechat_en WARMUP_THINK=false WARMUP_N=20
WARMUP_DATASET="${WARMUP_DATASET:-}"
WARMUP_THINK="${WARMUP_THINK:-}"
[[ -z "$WARMUP_DATASET" ]] && WARMUP_DATASET="$DATASET"
[[ -z "$WARMUP_THINK" ]] && WARMUP_THINK="$THINK"

echo "== 预热（${MAX_CONCURRENCY} 并发、${WARMUP_N} 条，${WARMUP_DATASET} / think=${WARMUP_THINK}） =="
warmup_gk="{\"temperature\":0.0,\"max_tokens\":${MAX_TOKENS},\"chat_template_kwargs\":{\"enable_thinking\":${WARMUP_THINK}}}"
PATH="$(dirname "$VENV_PY"):$PATH" GUIDELLM__PREFERRED_ROUTE=chat_completions GUIDELLM__MAX_CONCURRENCY="$MAX_CONCURRENCY" \
  "$VENV_PY" "$EVAL_PY" throughput \
  --target "$TARGET" --dataset "${DATASET_DIR}/${WARMUP_DATASET}.jsonl" --subsets "$WARMUP_DATASET" \
  --output-dir /tmp/verify_al_repeat/.warmup --max-concurrency "$MAX_CONCURRENCY" --max-requests "$WARMUP_N" \
  --gen-kwargs "$warmup_gk" --data-column-mapper '{"text_column":"prompt"}' > /dev/null 2>&1
echo "== 预热完成 =="

# ---- 连跑 N 次 ----
gen_kwargs="{\"temperature\":0.0,\"max_tokens\":${MAX_TOKENS},\"chat_template_kwargs\":{\"enable_thinking\":${THINK}}}"
if [[ "${LOG_DETAILS}" == "1" ]]; then
  detail_args=(--log-request-details --request-details-max-tokens "$MAX_TOKENS")
else
  detail_args=()
fi
for i in $(seq 1 "$REPEAT"); do
  outdir="/tmp/verify_al_repeat/run${i}"
  log="$outdir/eval.log"
  mkdir -p "$outdir"
  echo "== $(date '+%F %T') 第 ${i} 遍评测 =="
  PATH="$(dirname "$VENV_PY"):$PATH" GUIDELLM__PREFERRED_ROUTE=chat_completions GUIDELLM__MAX_CONCURRENCY="$MAX_CONCURRENCY" \
    "$VENV_PY" "$EVAL_PY" throughput \
    --target "$TARGET" --dataset "${DATASET_DIR}/${DATASET}.jsonl" --subsets "$DATASET" \
    --output-dir "$outdir" --max-concurrency "$MAX_CONCURRENCY" --max-requests "$LIMIT" \
    "${detail_args[@]}" \
    --gen-kwargs "$gen_kwargs" --data-column-mapper '{"text_column":"prompt"}' > "$log" 2>&1

  al=$(grep -E 'Acceptance length' "$log" | grep -oE '[0-9]+\.[0-9]+' | tail -1 || true)
  pos=$(grep -E 'Position [0-9]+' "$log" | awk '{print $NF}' | paste -sd' ' - || true)
  echo ">>> 第 ${i} 遍  AL=${al:--}  pos=[${pos:--}]"
  if [[ "${LOG_DETAILS}" == "1" ]]; then
    echo "    --- 逐条(prompt_tokens / completion_tokens / per_request_AL) ---"
    grep -E '\[[0-9]+/[0-9]+\] prompt_tokens=' "$log" | sed -E 's/.*\[([0-9]+)\/[0-9]+\] prompt_tokens=([0-9]+) completion_tokens=([0-9]+) accepted_tokens_per_draft=([0-9.]+) dspark_acceptance_length=([0-9.]+).*/    req\1  prompt=\2  completion=\3  AL=\5/'
  fi
done

# ---- 停服务 ----
echo "==== $(date '+%F %T') 停止服务 ===="
bash "$START_SH" stop || true
sleep 5
echo "==== 完成 ===="
