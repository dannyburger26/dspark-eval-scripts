#!/usr/bin/env bash
# 在线评测通用核心（vllm serve + evaluate.py/guidellm）。
#
# 实验脚本用法：
#   SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
#   source "$(dirname "$SELF")/../lib/online_core.sh"
#   core_bg online_xxx "$@"
#
#   online_run_tasks <<'TASKS'
#   <草稿标签>|<草稿路径>|<数据集>|<条数>|<think true|false>
#   TASKS
#
# 环境变量（均可覆盖）：
#   RESULTS_ROOT DATASET_DIR NUM_SPEC MAX_TOKENS MAX_MODEL_LEN TP DEVICES
#   MAX_NUM_SEQS MAX_CONCURRENCY
#   WARMUP_MODE(curl|eval) WARMUP_N WARMUP_DATASET
#   REPEAT PER_TASK_RESTART FORCE
#   EVAL_PY VENV_PY TARGET PORT SERVED_NAME TREE_SPEC ENABLE_PROFILER ENABLE_PREFIX_CACHING
#   ONLY_DATASETS(ds1,ds2) ONLY_THINK(true|false) ONLY_DRAFTS(草稿标签1,标签2)  # 任务过滤

ONLINE_LIB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$ONLINE_LIB_DIR/common.sh"
START_SH="$ONLINE_LIB_DIR/../start_treedspark.sh"

# ---------------- 默认配置 ----------------
# 注意：exp 脚本会用 `VAR="${VAR:-自己的默认}"` 覆盖下面这些，所以 core 这里一律留空，
# 真正的兜底放在 online_resolve_defaults()（run_tasks 开头调用）——否则 core 的默认会
# 先占位，exp 脚本的默认值永远不生效。
WORK_ROOT="${WORK_ROOT:-/path/to/work}"
DATASET_DIR="${DATASET_DIR:-}"
RESULTS_ROOT="${RESULTS_ROOT:-}"
NUM_SPEC="${NUM_SPEC:-7}"
MAX_TOKENS="${MAX_TOKENS:-2048}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-}"
TP="${TP:-16}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-}"
WARMUP_MODE="${WARMUP_MODE:-}"                # curl=5条固定prompt(128tok)；eval=evaluate.py 同数据集(20条)
WARMUP_N="${WARMUP_N:-}"                      # 留空则按 mode 取默认：curl=5 / eval=20
WARMUP_DATASET="${WARMUP_DATASET:-}"
REPEAT="${REPEAT:-}"                          # 每个任务重复遍数（留空，exp/tmp 脚本可覆盖）
PER_TASK_RESTART="${PER_TASK_RESTART:-}"      # 1=每任务独立重启服务；0=同草稿共用一次服务
FORCE="${FORCE:-0}"                            # 1=忽略已完成结果强制重跑
PORT="${PORT:-8010}"
SERVED_NAME="${SERVED_NAME:-xing4_0}"
TARGET="${TARGET:-http://127.0.0.1:${PORT}/v1}"
TREE_SPEC="${TREE_SPEC:-}"                     # 服务器2 无树投机
ENABLE_PROFILER="${ENABLE_PROFILER:-false}"
ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-0}"   # 0=关(默认，保证可复现)；1=开
DETERMINISM="${DETERMINISM:-strict4}"                # strict4=默认(4 变量)；legacy=仅 HCCL strict（对齐历史基线）
EVAL_PY="${EVAL_PY:-}"
VENV_PY="${VENV_PY:-}"

# 兜底默认值：exp 脚本和 env 都没给时用这些。
online_resolve_defaults() {
  DATASET_DIR="${DATASET_DIR:-${WORK_ROOT}/datasets}"
  RESULTS_ROOT="${RESULTS_ROOT:-${RUN_RESULTS_DIR:-${WORK_ROOT}/online_results}}"
  MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
  MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"
  MAX_CONCURRENCY="${MAX_CONCURRENCY:-1}"
  WARMUP_MODE="${WARMUP_MODE:-curl}"
  WARMUP_DATASET="${WARMUP_DATASET:-agent_telechat_en}"
  REPEAT="${REPEAT:-1}"
  PER_TASK_RESTART="${PER_TASK_RESTART:-0}"
  TREE_SPEC="${TREE_SPEC:-0}"
  EVAL_PY="${EVAL_PY:-/path/to/speculators/scripts/evaluate/evaluate.py}"
  VENV_PY="${VENV_PY:-/path/to/venv/bin/python}"

  # 本地回环绝不能走代理：evaluate.py 第一步就抓 http://127.0.0.1:${PORT}/metrics，
  # 机器上若设了 http_proxy，请求会被代理拦成 503，所有任务直接 FAIL。
  export NO_PROXY="${NO_PROXY:+$NO_PROXY,}127.0.0.1,localhost"
  export no_proxy="${no_proxy:+$no_proxy,}127.0.0.1,localhost"
}

ROWS=""
FIXED_COLS="draft,think,dataset,tp,n,repeat,status,AL,throughput_tok_s"
POS_IDX=9   # TSV 第 10 列（0-based 9）是 per-position

# DEVICES 未指定时按 TP 推导（在 online_start 时惰性计算，允许实验脚本覆盖 TP）
devices_for_tp() {
  local d="0" i
  for ((i = 1; i < TP; i++)); do d="${d},${i}"; done
  echo "$d"
}

# ---------------- 起/停服务 ----------------
online_start() {
  local draft="$1"
  local devs="${DEVICES:-$(devices_for_tp)}"
  echo "==== $(date '+%F %T') 启动服务 TP=${TP} max_num_seqs=${MAX_NUM_SEQS} prefix_caching=${ENABLE_PREFIX_CACHING} draft=${draft} ===="
  DRAFT_PATH="$draft" TP="$TP" ASCEND_RT_VISIBLE_DEVICES="$devs" \
    NUM_SPEC="$NUM_SPEC" SPEC_MODE=linear SPEC_METHOD="${SPEC_METHOD:-dspark}" INDEX_SHARE_FOR_MTP_ITERATION="${INDEX_SHARE_FOR_MTP_ITERATION:-true}" \
    MAX_MODEL_LEN="$MAX_MODEL_LEN" MAX_NUM_SEQS="$MAX_NUM_SEQS" \
    TREE_SPEC="$TREE_SPEC" ENABLE_PROFILER="$ENABLE_PROFILER" ENABLE_PREFIX_CACHING="$ENABLE_PREFIX_CACHING" \
    DETERMINISM="$DETERMINISM" \
    PID_FILE="${RUN_DIR}/.vllm-${PORT:-8010}.pid" LOG_PTR="${RUN_DIR}/.vllm-${PORT:-8010}.logpath" \
    bash "$START_SH" start
}

online_stop() {
  local draft="${1:-}"
  echo "==== $(date '+%F %T') 停止服务 ===="
  # 带上主模型/草稿路径：stop 里的 npu-smi 兜底要靠它们判断「哪个进程是我们的」
  MODEL_PATH="$MODEL_PATH" DRAFT_PATH="$draft" \
    PID_FILE="${RUN_DIR}/.vllm-${PORT:-8010}.pid" LOG_PTR="${RUN_DIR}/.vllm-${PORT:-8010}.logpath" \
    bash "$START_SH" stop || true
  sleep "${STOP_WAIT:-15}"
  # 只检查、不强杀：这台机器上可能有别的容器/任务也在跑 vllm，按名字 pkill 会误杀别人的服务。
  local left
  # 注意：没有残留时 pgrep 返回 1，run 脚本是 set -euo pipefail，管道会整体失败并让 run 静默退出，
  # 所以这里必须把 pgrep 的「无匹配」吞掉（|| true）。
  left="$( { pgrep -f "vllm serve" 2>/dev/null || true; } | wc -l | tr -d ' ')"
  if [[ "$left" != "0" ]]; then
    echo "  [warn] 停止后机器上仍有 ${left} 个 vllm serve 进程（可能属于别的容器/任务，本脚本不会动它们）："
    pgrep -af "vllm serve" 2>/dev/null | cut -c1-150 | sed 's/^/         /'
    echo "         确认都是自己的残留后：SWEEP_LEFTOVER=kill bash scripts/start_treedspark.sh stop"
  fi
}

# ---------------- 预热 ----------------
online_warmup() {
  local n="${WARMUP_N:-}"
  [[ -z "$n" ]] && { [[ "$WARMUP_MODE" == "eval" ]] && n=20 || n=5; }

  if [[ "$WARMUP_MODE" == "eval" ]]; then
    echo "  == 预热（evaluate.py、${MAX_CONCURRENCY} 并发、${n} 条、${WARMUP_DATASET}）=="
    local wk="{\"temperature\":0.0,\"max_tokens\":${MAX_TOKENS},\"chat_template_kwargs\":{\"enable_thinking\":false}}"
    set +e
    PATH="$(dirname "$VENV_PY"):$PATH" GUIDELLM__PREFERRED_ROUTE=chat_completions GUIDELLM__MAX_CONCURRENCY="$MAX_CONCURRENCY" \
      "$VENV_PY" "$EVAL_PY" throughput \
      --target "$TARGET" --dataset "${DATASET_DIR}/${WARMUP_DATASET}.jsonl" --subsets "$WARMUP_DATASET" \
      --output-dir "$RESULTS_ROOT/.warmup" --max-concurrency "$MAX_CONCURRENCY" --max-requests "$n" \
      --gen-kwargs "$wk" --data-column-mapper '{"text_column":"prompt"}' > /dev/null 2>&1
    set -e
  else
    echo "  == 预热 ${n} 条（curl）=="
    for _ in $(seq 1 "$n"); do
      curl -s "http://127.0.0.1:${PORT}/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d "{\"model\":\"${SERVED_NAME}\",\"messages\":[{\"role\":\"user\",\"content\":\"Please write a detailed paragraph about the history of artificial intelligence.\"}],\"max_tokens\":128,\"temperature\":0,\"chat_template_kwargs\":{\"enable_thinking\":false}}" \
        > /dev/null
      sleep 1
    done
  fi
  echo "  == 预热完成 =="
}

# ---------------- 单次评测 ----------------
online_eval() {
  local draft_tag="$1" ds="$2" limit="$3" think="$4" rpt="$5" ds_dir="${6:-$DATASET_DIR}"
  local tag="${draft_tag}__think_${think}__${ds}__tp${TP}"
  [[ "$REPEAT" -gt 1 ]] && tag="${tag}__r${rpt}"
  local outdir="$RESULTS_ROOT/$tag"
  local log="$outdir/eval.log"
  mkdir -p "$outdir"

  local rc=0
  if [[ "$FORCE" != "1" && -f "$log" ]] && grep -q 'Acceptance length' "$log" 2>/dev/null; then
    echo "  == $(date '+%F %T') SKIP ${tag}（已完成，复用旧结果）=="
  else
    echo "  == $(date '+%F %T') eval ${tag} (limit=${limit} think=${think} r${rpt}) =="
    local gk="{\"temperature\":0.0,\"max_tokens\":${MAX_TOKENS},\"chat_template_kwargs\":{\"enable_thinking\":${think}}}"
    set +e
    PATH="$(dirname "$VENV_PY"):$PATH" GUIDELLM__PREFERRED_ROUTE=chat_completions GUIDELLM__MAX_CONCURRENCY="$MAX_CONCURRENCY" \
      "$VENV_PY" "$EVAL_PY" throughput \
      --target "$TARGET" --dataset "${ds_dir}/${ds}.jsonl" --subsets "$ds" \
      --output-dir "$outdir" --max-concurrency "$MAX_CONCURRENCY" --max-requests "$limit" \
      --gen-kwargs "$gk" --data-column-mapper '{"text_column":"prompt"}' > "$log" 2>&1
    rc=$?
    set -e
  fi

  local al pos tp_rate st
  al=$(grep -E 'Acceptance length' "$log" | grep -oE '[0-9]+\.[0-9]+' | tail -1 || true)
  pos=$(grep -E 'Position [0-9]+' "$log" | awk '{print $NF}' | paste -sd' ' - || true)
  tp_rate=$(grep -E '^\| *throughput' "$log" | tail -1 | grep -oE '[0-9]+\.[0-9]+' | tail -1 || true)
  st="OK"; [[ $rc -eq 0 ]] || st="FAIL"

  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$draft_tag" "$think" "$ds" "$TP" "$limit" "$rpt" "$st" "${al:--}" "${tp_rate:--}" "${pos:--}" >> "$ROWS"
  echo ">>> ${tag}  status=${st}  AL=${al:--}  pos=[${pos:--}]  throughput_tok_s=${tp_rate:--}"
}

online_summarize() {
  echo "==== $(date '+%F %T') 生成汇总 CSV ===="
  ROWS="$RESULTS_ROOT/.rows.tsv" OUT="$RESULTS_ROOT/online_summary.csv" tsv_to_csv
  echo "汇总: $RESULTS_ROOT/online_summary.csv"
}

# 任务过滤：ONLY_DATASETS=ds1,ds2 只跑这些数据集；ONLY_THINK=true|false 只跑一种 think 状态；
# ONLY_DRAFTS=tag1,tag2 只跑这些草稿（按任务行第 1 列的草稿标签匹配）。
# 用来做单格对照（如串行 vs 并发16）或只补某一个草稿，不必改脚本或等全部任务跑完。
online_draft_selected() {
  local tag="$1" want found
  [[ -n "${ONLY_DRAFTS:-}" ]] || return 0
  found=0
  local IFS=,
  for want in $ONLY_DRAFTS; do
    [[ "$want" == "$tag" ]] && { found=1; break; }
  done
  [[ $found -eq 1 ]]
}

online_task_selected() {
  local ds="$1" think="$2" want found
  if [[ -n "${ONLY_DATASETS:-}" ]]; then
    found=0
    local IFS=,
    for want in $ONLY_DATASETS; do
      [[ "$want" == "$ds" ]] && { found=1; break; }
    done
    [[ $found -eq 1 ]] || return 1
  fi
  if [[ -n "${ONLY_THINK:-}" && "$ONLY_THINK" != "$think" ]]; then
    return 1
  fi
  return 0
}

# ---------------- 主流程 ----------------
# 从 stdin 读任务清单（草稿标签|草稿路径|数据集|条数|think[|数据集目录]），逐个跑。
# 第 6 列可选：数据集所在目录，缺省用 $DATASET_DIR（用于一次跑跨目录的多套数据集）。
online_run_tasks() {
  online_resolve_defaults

  local -a lines=()
  mapfile -t lines

  if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "==== DRY RUN：只打印口径与任务清单（不起服务、不写结果、不建目录）===="
    printf '  %-18s %s\n' \
      "RESULTS_ROOT" "$RESULTS_ROOT" \
      "DATASET_DIR" "$DATASET_DIR" \
      "NUM_SPEC" "$NUM_SPEC" \
      "MAX_TOKENS" "$MAX_TOKENS" \
      "MAX_MODEL_LEN" "$MAX_MODEL_LEN" \
      "TP" "$TP" \
      "MAX_NUM_SEQS" "$MAX_NUM_SEQS" \
      "MAX_CONCURRENCY" "$MAX_CONCURRENCY" \
      "WARMUP" "$WARMUP_MODE/$WARMUP_DATASET/${WARMUP_N:-默认}" \
      "TREE_SPEC" "$TREE_SPEC" \
      "PREFIX_CACHING" "$ENABLE_PREFIX_CACHING" \
      "REPEAT" "$REPEAT" \
      "PER_TASK_RESTART" "$PER_TASK_RESTART" \
      "FORCE" "$FORCE" \
      "EVAL_PY" "$EVAL_PY" \
      "VENV_PY" "$VENV_PY" \
      "ONLY_DATASETS" "${ONLY_DATASETS:-（不过滤）}" \
      "ONLY_THINK" "${ONLY_THINK:-（不过滤）}" \
      "ONLY_DRAFTS" "${ONLY_DRAFTS:-（不过滤）}"
    local l t d s n th dd kept=0
    for l in "${lines[@]}"; do
      l="${l%%$'\r'}"
      [[ -z "$l" || "${l:0:1}" == "#" ]] && continue
      IFS='|' read -r t d s n th dd <<< "$l"
      online_draft_selected "$t" || continue
      online_task_selected "$s" "$th" || continue
      kept=$((kept + 1))
      dd="${dd:-$DATASET_DIR}"
      printf '  task: tag=%-18s think=%-5s limit=%-5s ds=%s\n        draft=%s\n        ds_dir=%s\n' "$t" "$th" "$n" "$s" "$d" "$dd"
      [[ -f "${dd}/${s}.jsonl" ]] || echo "        [warn] 数据集文件不存在: ${dd}/${s}.jsonl"
      if [[ "${SPEC_METHOD:-dspark}" != "mtp" ]]; then
        [[ -d "$d" ]] || echo "        [warn] 草稿目录不存在: $d"
      fi
    done
    [[ $kept -gt 0 ]] || { echo "[ERR] 过滤条件没匹配到任何任务（ONLY_DATASETS=${ONLY_DATASETS:-} ONLY_THINK=${ONLY_THINK:-} ONLY_DRAFTS=${ONLY_DRAFTS:-}）" >&2; exit 1; }
    return 0
  fi

  mkdir -p "$RESULTS_ROOT"
  run_write_meta
  ROWS="$RESULTS_ROOT/.rows.tsv"
  : > "$ROWS"

  local line draft_tag draft ds limit think rpt cur_draft="" ds_dir kept=0
  for line in "${lines[@]}"; do
    line="${line%%$'\r'}"
    [[ -z "$line" || "${line:0:1}" == "#" ]] && continue
    IFS='|' read -r draft_tag draft ds limit think ds_dir <<< "$line"
    online_draft_selected "$draft_tag" || continue
    online_task_selected "$ds" "$think" || continue
    kept=$((kept + 1))
    ds_dir="${ds_dir:-$DATASET_DIR}"
    for rpt in $(seq 1 "$REPEAT"); do
      if [[ "$PER_TASK_RESTART" == "1" ]]; then
        online_start "$draft"; online_warmup
        online_eval "$draft_tag" "$ds" "$limit" "$think" "$rpt" "$ds_dir"
        online_stop "$draft"
      else
        if [[ "$draft" != "$cur_draft" ]]; then
          [[ -n "$cur_draft" ]] && online_stop "$cur_draft"
          online_start "$draft"; online_warmup
          cur_draft="$draft"
        fi
        online_eval "$draft_tag" "$ds" "$limit" "$think" "$rpt" "$ds_dir"
      fi
    done
  done

  [[ $kept -gt 0 ]] || { echo "[ERR] 过滤条件没匹配到任何任务（ONLY_DATASETS=${ONLY_DATASETS:-} ONLY_THINK=${ONLY_THINK:-} ONLY_DRAFTS=${ONLY_DRAFTS:-}）" >&2; exit 1; }
  [[ "$PER_TASK_RESTART" != "1" && -n "$cur_draft" ]] && online_stop "$cur_draft"
  online_summarize
  echo "==== ALL DONE ===="
}
