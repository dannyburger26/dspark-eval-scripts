#!/usr/bin/env bash
# 动态任务池：常驻 daemon，从 $POOL_DIR/pending/*.task 按文件名顺序取任务串行执行；
# 运行中可随时 add 新任务；出现 STOP 文件且没有待办任务时退出。
#
# 用法：
#   bash scripts/tmp/run-pool-20261209.sh start            # 前台跑（通常配 nohup 后台）
#   bash scripts/tmp/run-pool-20261209.sh add "<命令>" [名字]
#   bash scripts/tmp/run-pool-20261209.sh status
#   bash scripts/tmp/run-pool-20261209.sh stop             # 跑完当前任务后退出
#   bash scripts/tmp/run-pool-20261209.sh cancel <名字>     # 移除未执行的待办任务（移到 cancelled/，可恢复）
#   bash scripts/tmp/run-pool-20261209.sh cancel --all      # 取消全部待办
#   bash scripts/tmp/run-pool-20261209.sh abort [名字]      # 中止正在跑的任务（记为 failed，daemon 继续）
#
# 目录结构（$POOL_DIR，默认 $WORK_ROOT/pool）：
#   pending/<名字>.task   待办（daemon 按文件名排序取，名字建议带时间戳）
#   running/<名字>.task   正在跑（.log 是它的输出）
#   done/<名字>.{task,log,rc} / failed/<名字>.{task,log,rc} / cancelled/<名字>.task
#   pool.log  pool.pid  STOP
#
# 环境变量：POOL_DIR、POLL（空闲轮询秒数，默认 10）、QUEUE_WAIT（等 NPU 释放上限，默认 600）
#
# 任务文件里写**前台**命令（不要加 bg —— daemon 自己负责串行）。
# add 用「先写临时文件再 mv」保证 daemon 不会取到写了一半的任务。
set -uo pipefail

SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SELF_DIR/../.." && pwd)"
POOL_DIR="${POOL_DIR:-${WORK_ROOT:-/hpfs/yfb}/pool}"
QUEUE_WAIT="${QUEUE_WAIT:-600}"
POLL="${POLL:-10}"

ensure_dirs() { mkdir -p "$POOL_DIR"/{pending,running,done,failed}; }

npu_busy() {
  pgrep -f "vllm serve" >/dev/null 2>&1 && return 0
  command -v npu-smi >/dev/null 2>&1 && npu-smi info 2>/dev/null | grep -q "VLLMWorker" && return 0
  return 1
}

force_release() {
  echo "[pool] 强制释放：stop + 强杀 vllm / VLLMWorker"
  bash "$REPO_ROOT/scripts/start_treedspark.sh" stop 2>/dev/null || true
  pkill -9 -f vllm 2>/dev/null || true
  pkill -9 -f VLLMWorker 2>/dev/null || true
  if command -v npu-smi >/dev/null 2>&1; then
    npu-smi info 2>/dev/null | awk -F'|' '/VLLMWorker/{gsub(/ /,"",$3); print $3}' | sort -un | xargs -r kill -9 2>/dev/null || true
  fi
}

wait_free() {
  local waited=0
  while npu_busy; do
    if (( waited >= QUEUE_WAIT )); then
      force_release
      sleep 20
      npu_busy && return 1
      return 0
    fi
    sleep 10
    waited=$((waited + 10))
    (( waited % 60 == 0 )) && echo "[pool] 等待上一个任务释放 NPU… ${waited}s"
  done
  return 0
}

add_task() {
  local body="${1:?用法: add \"<命令>\" [名字]}" name="${2:-}"
  ensure_dirs
  [[ -n "$name" ]] || name="$(date +%Y%m%d-%H%M%S)-task"
  name="${name%.task}"
  [[ -e "$POOL_DIR/pending/$name.task" ]] && name="$name-$(date +%H%M%S)"
  local tmp="$POOL_DIR/pending/.tmp.$name.$$"
  printf '%s\n' "$body" > "$tmp"
  mv "$tmp" "$POOL_DIR/pending/$name.task"
  echo "[pool] 已加入 pending/$name.task"
}

cancel_task() {
  ensure_dirs
  mkdir -p "$POOL_DIR/cancelled"
  if [[ "${1:-}" == "--all" ]]; then
    local f n=0
    for f in "$POOL_DIR"/pending/*.task; do
      [[ -e "$f" ]] || continue
      mv "$f" "$POOL_DIR/cancelled/$(basename "$f")"
      n=$((n + 1))
    done
    echo "[pool] 已取消 $n 个待办任务（移到 cancelled/，需要时 mv 回 pending/ 即可恢复）"
    return 0
  fi
  local name="${1:?用法: cancel <名字> | cancel --all}"
  name="${name%.task}"
  local f="$POOL_DIR/pending/$name.task"
  [[ -e "$f" ]] || { echo "[pool] pending 里没有 ${name}（可能已在跑、已完成或名字不对）" >&2; return 1; }
  mv "$f" "$POOL_DIR/cancelled/$name.task"
  echo "[pool] 已取消 ${name}（移到 cancelled/，需要时 mv 回 pending/ 即可恢复）"
}

abort_task() {
  ensure_dirs
  local name="${1:-}" f base pid
  if [[ -n "$name" ]]; then
    f="$POOL_DIR/running/$name.task"
  else
    f="$(ls -1 "$POOL_DIR"/running/*.task 2>/dev/null | head -1 || true)"
  fi
  [[ -n "$f" && -e "$f" ]] || { echo "[pool] 没有正在跑的任务" >&2; return 1; }
  base="$(basename "$f" .task)"
  pid="$(cat "$POOL_DIR/running/$base.pid" 2>/dev/null || true)"
  echo "[pool] 中止 $base (pid=${pid:-未知})"
  [[ -n "$pid" ]] && kill -TERM "$pid" 2>/dev/null
  sleep 3
  # 实验脚本会带起 evaluate.py / vllm，一并清掉；daemon 随后会等 NPU 释放再取下一个
  pkill -f "scripts/evaluate/evaluate.py" 2>/dev/null || true
  bash "$REPO_ROOT/scripts/start_treedspark.sh" stop 2>/dev/null || true
  pkill -9 -f vllm 2>/dev/null || true
  pkill -9 -f VLLMWorker 2>/dev/null || true
  if command -v npu-smi >/dev/null 2>&1; then
    npu-smi info 2>/dev/null | awk -F'|' '/VLLMWorker/{gsub(/ /,"",$3); print $3}' | sort -un | xargs -r kill -9 2>/dev/null || true
  fi
  echo "[pool] 已中止 ${base}（会被记为 failed，daemon 继续跑下一个）"
}

show_status() {
  ensure_dirs
  local pid
  pid="$(cat "$POOL_DIR/pool.pid" 2>/dev/null || true)"
  if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
    echo "daemon: 运行中 (pid=$pid)"
  else
    echo "daemon: 未运行"
  fi
  [[ -f "$POOL_DIR/STOP" ]] && echo "STOP: 已请求停止（跑完当前任务后退出）"
  local d n
  for d in running pending failed done cancelled; do
    n=$(ls -1 "$POOL_DIR/$d"/*.task 2>/dev/null | wc -l | tr -d ' ')
    echo "$d: $n"
    ls -1t "$POOL_DIR/$d" 2>/dev/null | head -5 | sed 's/^/    /'
  done
}

daemon() {
  ensure_dirs
  # 注意：pidfile 不能是 local —— EXIT trap 在函数作用域外执行，local 变量那时已经没了
  POOL_PIDFILE="$POOL_DIR/pool.pid"
  if [[ -f "$POOL_PIDFILE" ]] && kill -0 "$(cat "$POOL_PIDFILE")" 2>/dev/null; then
    echo "[pool] 已有 daemon 在跑 (pid=$(cat "$POOL_PIDFILE"))" >&2
    exit 1
  fi
  echo $$ > "$POOL_PIDFILE"
  trap 'rm -f "$POOL_PIDFILE"' EXIT
  # 变量后紧跟全角字符会被 bash 当成变量名的一部分，必须写 ${VAR}
  echo "[pool] $(date '+%F %T') 启动，池目录 ${POOL_DIR}，轮询 ${POLL}s"

  local next base rc dest child
  while true; do
    next="$(ls -1 "$POOL_DIR/pending"/*.task 2>/dev/null | sort | head -1 || true)"
    if [[ -z "$next" ]]; then
      if [[ -f "$POOL_DIR/STOP" ]]; then
        echo "[pool] $(date '+%F %T') 没有待办任务且已 STOP，退出"
        rm -f "$POOL_DIR/STOP"
        break
      fi
      sleep "$POLL"
      continue
    fi

    base="$(basename "$next" .task)"
    mv "$next" "$POOL_DIR/running/$base.task"
    echo "[pool] $(date '+%F %T') 开始 $base"
    # 后台起 + wait，这样 abort 能拿到 pid；日志仍写 running/<名字>.log
    bash -c "$(cat "$POOL_DIR/running/$base.task")" > "$POOL_DIR/running/$base.log" 2>&1 &
    child=$!
    printf '%s\n' "$child" > "$POOL_DIR/running/$base.pid"
    wait "$child"
    rc=$?
    rm -f "$POOL_DIR/running/$base.pid"
    echo "[pool] $(date '+%F %T') 结束 $base rc=$rc"
    dest=done
    [[ $rc -eq 0 ]] || dest=failed
    mv "$POOL_DIR/running/$base.task" "$POOL_DIR/$dest/$base.task"
    mv "$POOL_DIR/running/$base.log" "$POOL_DIR/$dest/$base.log"
    printf '%s\n' "$rc" > "$POOL_DIR/$dest/$base.rc"

    # 下一个任务起服务前必须等 NPU 真的空出来；一直占着就等（不丢 pending 任务）
    if ! wait_free; then
      echo "[pool] NPU 仍被占用，暂停取新任务，等它释放"
      while npu_busy; do sleep "$POLL"; done
    fi
  done
}

case "${1:-help}" in
  start)  daemon ;;
  add)    shift; add_task "$@" ;;
  status|list) show_status ;;
  stop)   ensure_dirs; touch "$POOL_DIR/STOP"; echo "[pool] 已写 STOP：跑完当前任务且没有待办时退出" ;;
  cancel) shift; cancel_task "$@" ;;
  abort)  shift; abort_task "$@" ;;
  *)      sed -n '2,25p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' ;;
esac
