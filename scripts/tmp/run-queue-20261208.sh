#!/usr/bin/env bash
# 串行跑多个实验：一条命令跑完（含服务释放）再跑下一条。
#
# 队列文件：每行一条**前台**命令（不要加 bg —— 本脚本自己负责 nohup），# 开头是注释。
#
# 用法：
#   bash scripts/tmp/run-queue-20261208.sh queue.txt            # 前台（看得到输出）
#   nohup bash scripts/tmp/run-queue-20261208.sh queue.txt > /hpfs/yfb/logs/queue-$(date +%F_%H%M).log 2>&1 &
#   DRY_RUN=1 bash scripts/tmp/run-queue-20261208.sh queue.txt  # 只打印队列
#
# 为什么不能 `bash A.sh bg && bash B.sh bg`：bg 立刻返回，两条会并行抢端口和卡。
#
# 环境变量：
#   QUEUE_WAIT=600   等待上一个实验的 vllm/NPU 释放的最长秒数（默认 600）
set -uo pipefail

SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SELF_DIR/../.." && pwd)"
QUEUE_FILE="${1:?用法: run-queue-20261208.sh <队列文件>}"
[[ -f "$QUEUE_FILE" ]] || { echo "[err] 队列文件不存在: $QUEUE_FILE" >&2; exit 1; }
QUEUE_WAIT="${QUEUE_WAIT:-600}"

npu_busy() {
  pgrep -f "vllm serve" >/dev/null 2>&1 && return 0
  command -v npu-smi >/dev/null 2>&1 && npu-smi info 2>/dev/null | grep -q "VLLMWorker" && return 0
  return 1
}

force_release() {
  echo "[queue] 尝试强制释放：stop + 强杀 vllm / VLLMWorker"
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
    (( waited % 60 == 0 )) && echo "[queue] 等待上一个实验释放 NPU… ${waited}s"
  done
  return 0
}

mapfile -t CMDS < <(grep -vE '^\s*(#|$)' "$QUEUE_FILE")
(( ${#CMDS[@]} > 0 )) || { echo "[err] 队列是空的" >&2; exit 1; }

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  echo "==== DRY RUN：共 ${#CMDS[@]} 条，按顺序串行 ===="
  i=0
  for c in "${CMDS[@]}"; do
    i=$((i + 1))
    printf '%2d) %s\n' "$i" "$c"
  done
  exit 0
fi

fail=0
i=0
for c in "${CMDS[@]}"; do
  i=$((i + 1))
  echo "=================================================================="
  echo "[queue] $(date '+%F %T') 开始 $i/${#CMDS[@]}: $c"
  echo "=================================================================="
  bash -c "$c"
  rc=$?
  echo "[queue] $(date '+%F %T') 结束 $i/${#CMDS[@]} rc=$rc"
  (( rc != 0 )) && fail=$((fail + 1))
  if ! wait_free; then
    echo "[queue] NPU 仍被占用，放弃剩余 $(( ${#CMDS[@]} - i )) 条" >&2
    exit 2
  fi
done

echo "=================================================================="
echo "[queue] $(date '+%F %T') 全部结束：${#CMDS[@]} 条，失败 $fail 条"
exit $(( fail > 0 ? 1 : 0 ))
