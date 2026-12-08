#!/usr/bin/env bash
# 统一输出目录结构（所有日志/结果只进一个根目录）：
#
#   $RUN_ROOT/                          # 默认 ${WORK_ROOT}/runs
#   ├── exp/                            # 任务：scripts/exp/*（正式评测）
#   │   └── 0001_online-35w-swa/
#   │       ├── meta.env                # 本次 run 的元信息（脚本/命令/git commit/主机/时间）
#   │       ├── env.txt                 # 完整环境变量快照（口径留档）
#   │       ├── log/
#   │       │   ├── <prefix>-<ts>.log   # 后台总日志（core_bg）
#   │       │   └── vllm/               # vllm serve 日志（start_treedspark.sh）
#   │       └── results/                # 各子任务结果 + 汇总 CSV
#   └── tmp/                            # 实验：scripts/tmp/*（一次性验证/复现）
#       └── 0001_offline-magetree-gsm8k-repro-20261204/
#           └── ...（同上）
#
# 编号从 0001 自增、永不复用；RUN_ID=0003 可指定复用某个编号目录（追加新日志）。
# 环境变量：RUN_ROOT（根）、RUN_ID（指定编号）、RUN_TS（指定时间戳）

PATHS_LIB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "$PATHS_LIB_DIR/../.." && pwd)}"
RUN_ROOT="${RUN_ROOT:-${WORK_ROOT:-/hpfs/yfb}/runs}"

# run_init <kind: exp|tmp|misc> <名称>
# 幂等：RUN_DIR 已存在（bg 模式下的子进程）就直接复用。
run_init() {
  local kind="${1:-misc}" name="${2:-run}"

  if [[ -n "${RUN_DIR:-}" && -d "${RUN_DIR}" ]]; then
    export RUN_LOG_DIR="${RUN_DIR}/log" RUN_RESULTS_DIR="${RUN_DIR}/results"
    echo "[run] 复用已有 run 目录: ${RUN_DIR}"
    return 0
  fi

  local base="${RUN_ROOT}/${kind}"
  if [[ "${DRY_RUN:-0}" != "1" ]]; then
    mkdir -p "$base"
  fi

  local id="${RUN_ID:-}" max=0 d n
  if [[ -z "$id" ]]; then
    for d in "$base"/*/; do
      [[ -d "$d" ]] || continue
      n="$(basename "$d")"; n="${n%%_*}"
      [[ "$n" =~ ^[0-9]+$ ]] || continue
      if (( 10#$n > max )); then max=$((10#$n)); fi
    done
    id="$(printf '%04d' $((max + 1)))"
  fi

  export RUN_KIND="$kind" RUN_ID="$id" RUN_NAME="$name"
  export RUN_TS="${RUN_TS:-$(date +%Y%m%d_%H%M%S)}"
  export RUN_DIR="${base}/${id}_${name}"
  export RUN_LOG_DIR="${RUN_DIR}/log"
  export RUN_RESULTS_DIR="${RUN_DIR}/results"

  echo "[run] ${RUN_KIND}/${RUN_ID}_${RUN_NAME}"
  echo "[run] 目录: ${RUN_DIR}"
  if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "[run] DRY_RUN=1：跳过目录创建与 meta 写入"
    return 0
  fi

  mkdir -p "$RUN_LOG_DIR" "$RUN_RESULTS_DIR"
  # vllm serve 的日志也收进本次 run（start_treedspark.sh 读 LOG_DIR）
  export LOG_DIR="${LOG_DIR:-${RUN_LOG_DIR}/vllm}"
  run_write_meta
}

# 写/刷新 meta.env 与 env.txt（run_tasks 开头会再刷一次，把 exp 脚本里定的口径也记上）
run_write_meta() {
  [[ -n "${RUN_DIR:-}" && -d "${RUN_DIR}" ]] || return 0
  # core_bg 在父进程里追加的 BG_PID 要保住（这里会整文件重写）
  local bg_pid=""
  [[ -f "${RUN_DIR}/meta.env" ]] && bg_pid="$(grep -m1 '^BG_PID=' "${RUN_DIR}/meta.env" 2>/dev/null | cut -d= -f2- || true)"
  {
    echo "# run meta（run_tasks 开始时会刷新）"
    echo "RUN_KIND=${RUN_KIND:-}"
    echo "RUN_ID=${RUN_ID:-}"
    echo "RUN_NAME=${RUN_NAME:-}"
    echo "RUN_TS=${RUN_TS:-}"
    echo "RUN_DIR=${RUN_DIR:-}"
    echo "WRITTEN_AT=$(date '+%F %T')"
    echo "HOST=$(hostname 2>/dev/null || echo n/a)"
    echo "SCRIPT=${SELF:-n/a}"
    echo "CMD=$0 ${*:-}"
    echo "GIT_COMMIT=$(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo n/a)"
    echo "GIT_DIRTY_FILES=$(git -C "$REPO_ROOT" status --porcelain 2>/dev/null | wc -l | tr -d ' ')"
    [[ -n "$bg_pid" ]] && echo "BG_PID=$bg_pid"
  } > "${RUN_DIR}/meta.env"
  env | sort > "${RUN_DIR}/env.txt" 2>/dev/null || true
}
