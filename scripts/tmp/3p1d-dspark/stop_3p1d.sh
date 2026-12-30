#!/usr/bin/env bash
# A3 4-node 3P1D DSpark 停止（宿主机执行，root）
# 只杀 cwd 在 $DEPLOY 下、cmdline 为 vllm 的进程（/vllm serve / VLLM:: / resource_tracker），
# 排除 PID 1、探测 shell 自身和父进程；SIGTERM 等 300s，再 SIGKILL 残留。
set -uo pipefail
if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then echo "[ERR] run as root: sudo bash $0" >&2; exit 1; fi
NS="${NS:-lql}"
DEPLOY="${DEPLOY:-/hpfs/huawei/yfb/3p1d-dspark}"
P0="${P0:-tele-4nodes-1m-pnode-yfb-mtp-nocache-master-0}"
P1="${P1:-tele-4nodes-1m-pnode-yfb-mtp-nocache-worker-0}"
P2="${P2:-tele-4nodes-1m-dnode-yfb-mtp-nocache-master-0}"
D0="${D0:-tele-4nodes-1m-dnode-yfb-mtp-nocache-worker-0}"
log() { echo "[$(date '+%F %T')] $*"; }

for pod in "$P0" "$P1" "$P2" "$D0"; do
  log "stop engines in pod=$pod (cwd under $DEPLOY, vllm cmdline only)"
  sudo kubectl exec -n "$NS" "$pod" -- env DEPLOY="$DEPLOY" bash -lc '
    set -u
    match_pid() {
      local pid="$1" cwd args
      [ "$pid" = "1" ] && return 1
      [ "$pid" = "$$" ] && return 1
      [ "$pid" = "$PPID" ] && return 1
      cwd="$(readlink "/proc/$pid/cwd" 2>/dev/null || true)"
      case "$cwd" in
        "$DEPLOY"|"$DEPLOY/"*) ;;
        *) return 1 ;;
      esac
      args="$(tr "\0" " " < "/proc/$pid/cmdline" 2>/dev/null || true)"
      case "$args" in
        *"/vllm serve "*|*"VLLM::"*|*"multiprocessing.resource_tracker"*) return 0 ;;
        *) return 1 ;;
      esac
    }
    found=""
    for p in /proc/[0-9]*; do
      pid="${p#/proc/}"
      if match_pid "$pid"; then
        echo "stop candidate pid=$pid cmd=$(tr "\0" " " < "$p/cmdline" 2>/dev/null | cut -c1-130)"
        kill -TERM "$pid" 2>/dev/null || true
        found="$found $pid"
      fi
    done
    if [ -n "$found" ]; then
      for i in $(seq 1 60); do
        alive=""
        for p in /proc/[0-9]*; do
          pid="${p#/proc/}"
          if match_pid "$pid"; then alive="$alive $pid"; fi
        done
        [ -z "$alive" ] && break
        sleep 5
      done
      if [ -n "$alive" ]; then
        echo "force stopping remaining PIDs:$alive"
        for pid in $alive; do kill -KILL "$pid" 2>/dev/null || true; done
      fi
    else
      echo "no matching vllm processes"
    fi
    exit 0
  ' || log "[warn] stop nonzero pod=$pod"
done
log "===== stop done ====="
