#!/usr/bin/env bash
# 离线评测通用核心（单进程 vllm.LLM，bit 级确定，无服务端）。
#
# 实验脚本用法：
#   SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
#   source "$(dirname "$SELF")/../lib/offline_core.sh"
#   core_bg offline_xxx "$@"
#
#   offline_run_tasks <<'TASKS'
#   <草稿标签>|<草稿路径>|<数据集>|<条数>|<think true|false>
#   TASKS
#
# 环境变量（均可覆盖）：
#   RESULTS_ROOT DATASET_DIR NUM_SPEC MAX_TOKENS MAX_MODEL_LEN TP
#   SPEC_MODE MODE REPEAT FORCE BENCH_PY MODEL_PATH NUM_WARMUP ENABLE_PREFIX_CACHING
#   DETERMINISM MAX_NUM_SEQS MAX_NUM_BATCHED_TOKENS BATCH_SUBMIT CUDAGRAPH_SIZES_OVERRIDE

OFFLINE_LIB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$OFFLINE_LIB_DIR/common.sh"

# ---------------- 默认配置 ----------------
WORK_ROOT="${WORK_ROOT:-/path/to/work}"
DATASET_DIR="${DATASET_DIR:-/path/to/work/datasets}"
RESULTS_ROOT="${RESULTS_ROOT:-}"          # 留空：exp 脚本设自己的默认；都没设则 run_tasks 兜底
NUM_SPEC="${NUM_SPEC:-7}"
MAX_TOKENS="${MAX_TOKENS:-2048}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
TP="${TP:-16}"
SPEC_MODE="${SPEC_MODE:-linear}"           # linear=纯链式 dspark（无树）
MODE="${MODE:-bench}"
REPEAT="${REPEAT:-1}"
FORCE="${FORCE:-0}"
ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-0}"   # 0=关(默认，保证可复现)；1=开
DETERMINISM="${DETERMINISM:-strict4}"                # strict4=默认(4 变量)；legacy=仅 HCCL strict（对齐历史基线）
# batch 口径：1=单请求（bit 级可复现，AL 权威）；>1=饱和连续批处理（新口径，AL 会低、不可 bit 级复现）
MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
BATCH_SUBMIT="${BATCH_SUBMIT:-0}"                     # 1=每批 MAX_NUM_SEQS 条提交（延迟不含排队）
CUDAGRAPH_SIZES_OVERRIDE="${CUDAGRAPH_SIZES_OVERRIDE:-}"
BENCH_PY="${BENCH_PY:-$OFFLINE_LIB_DIR/../offline_tree_bench.py}"

ROWS=""
FIXED_COLS="draft,think,dataset,tp,n,repeat,status,AL,throughput_tok_s"
POS_IDX=9   # TSV 第 10 列（0-based 9）是 per-position

# ---------------- 单次评测 ----------------
offline_run() {
  local draft_tag="$1" draft="$2" ds="$3" limit="$4" think="$5" rpt="$6"
  local tag="${draft_tag}__think_${think}__${ds}__tp${TP}"
  [[ "$REPEAT" -gt 1 ]] && tag="${tag}__r${rpt}"
  local outdir="$RESULTS_ROOT/$tag"
  local log="$outdir/bench.log"
  mkdir -p "$outdir"

  local rc=0
  if [[ "$FORCE" != "1" && -f "$log" ]] && grep -q '^AL: ' "$log" 2>/dev/null; then
    echo "  == $(date '+%F %T') SKIP ${tag}（已完成，复用旧结果）=="
  else
    echo "  == $(date '+%F %T') bench ${tag} (limit=${limit} think=${think} r${rpt}) =="
    set +e
    TENSOR_PARALLEL_SIZE="$TP" MODE="$MODE" SPEC_MODE="$SPEC_MODE" DRAFT_PATH="$draft" NUM_SPEC="$NUM_SPEC" \
      ENABLE_THINKING="$think" MAX_TOKENS="$MAX_TOKENS" MAX_MODEL_LEN="$MAX_MODEL_LEN" \
      ENABLE_PREFIX_CACHING="$ENABLE_PREFIX_CACHING" DETERMINISM="$DETERMINISM" \
      MAX_NUM_SEQS="$MAX_NUM_SEQS" MAX_NUM_BATCHED_TOKENS="$MAX_NUM_BATCHED_TOKENS" \
      BATCH_SUBMIT="$BATCH_SUBMIT" CUDAGRAPH_SIZES_OVERRIDE="$CUDAGRAPH_SIZES_OVERRIDE" \
      DATASET_DIR="$DATASET_DIR" DATASET_NAME="$ds" NUM_PROMPTS="$limit" RESULTS_DIR="$outdir" \
      python3 "$BENCH_PY" > "$log" 2>&1
    rc=$?
    set -e
  fi

  local al pos tp_rate st
  al=$(grep -E '^AL: ' "$log" | tail -1 | grep -oE '[0-9]+\.[0-9]+' | tail -1 || true)
  pos=$(grep -E '^per-position: ' "$log" | tail -1 | sed -E 's/^per-position: //; s/p[0-9]+=//g' || true)
  tp_rate=$(grep -E '^输出吞吐: ' "$log" | tail -1 | grep -oE '[0-9]+\.[0-9]+' | head -1 || true)
  st="OK"; [[ $rc -eq 0 ]] || st="FAIL"

  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$draft_tag" "$think" "$ds" "$TP" "$limit" "$rpt" "$st" "${al:--}" "${tp_rate:--}" "${pos:--}" >> "$ROWS"
  echo ">>> ${tag}  status=${st}  AL=${al:--}  pos=[${pos:--}]  throughput_tok_s=${tp_rate:--}"
}

offline_summarize() {
  echo "==== $(date '+%F %T') 生成汇总 CSV ===="
  ROWS="$RESULTS_ROOT/.rows.tsv" OUT="$RESULTS_ROOT/offline_summary.csv" tsv_to_csv
  echo "汇总: $RESULTS_ROOT/offline_summary.csv"
}

# ---------------- 主流程 ----------------
offline_run_tasks() {
  RESULTS_ROOT="${RESULTS_ROOT:-${RUN_RESULTS_DIR:-${WORK_ROOT}/offline_results}}"

  local -a lines=()
  mapfile -t lines

  if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "==== DRY RUN：只打印口径与任务清单（不跑评测、不写结果、不建目录）===="
    printf '  %-18s %s\n' \
      "RESULTS_ROOT" "$RESULTS_ROOT" \
      "DATASET_DIR" "$DATASET_DIR" \
      "NUM_SPEC" "$NUM_SPEC" \
      "MAX_TOKENS" "$MAX_TOKENS" \
      "MAX_MODEL_LEN" "$MAX_MODEL_LEN" \
      "TP" "$TP" \
      "SPEC_MODE" "$SPEC_MODE" \
      "MODE" "$MODE" \
      "PREFIX_CACHING" "$ENABLE_PREFIX_CACHING" \
      "REPEAT" "$REPEAT" \
      "FORCE" "$FORCE" \
      "BENCH_PY" "$BENCH_PY"
    local l t d s n th
    for l in "${lines[@]}"; do
      l="${l%%$'\r'}"
      [[ -z "$l" || "${l:0:1}" == "#" ]] && continue
      IFS='|' read -r t d s n th <<< "$l"
      printf '  task: tag=%-18s think=%-5s limit=%-5s ds=%s\n        draft=%s\n' "$t" "$th" "$n" "$s" "$d"
      [[ -f "${DATASET_DIR}/${s}.jsonl" ]] || echo "        [warn] 数据集文件不存在: ${DATASET_DIR}/${s}.jsonl"
      [[ -d "$d" ]] || echo "        [warn] 草稿目录不存在: $d"
    done
    return 0
  fi

  mkdir -p "$RESULTS_ROOT"
  run_write_meta
  ROWS="$RESULTS_ROOT/.rows.tsv"
  : > "$ROWS"

  local line draft_tag draft ds limit think rpt
  for line in "${lines[@]}"; do
    line="${line%%$'\r'}"
    [[ -z "$line" || "${line:0:1}" == "#" ]] && continue
    IFS='|' read -r draft_tag draft ds limit think <<< "$line"
    for rpt in $(seq 1 "$REPEAT"); do
      offline_run "$draft_tag" "$draft" "$ds" "$limit" "$think" "$rpt"
    done
  done

  offline_summarize
  echo "==== ALL DONE ===="
}
