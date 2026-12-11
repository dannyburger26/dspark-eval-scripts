#!/usr/bin/env bash
# 在 **pod 内**运行：清理 vllm 引擎相关进程（叶子优先 TERM → 5s → KILL），并报告残留。
#
# ⚠️ 为什么要做成脚本文件：直接 `kubectl exec ... bash -c "pkill -f 'VLLM::' ..."` 时，
#    这些模式串也出现在那条 bash -c 的命令行里，pkill 会把执行它的 shell 自己也杀掉（exit 137），
#    结果什么都没清干净、残留越积越多。脚本文件的命令行里没有这些关键字，不会误杀自己。
set -uo pipefail

PATS=('VLLM::' 'EngineCore' 'DPCoordinator' 'multiproc' 'vllm serve')
self=$$
parent=${PPID:-0}

kill_pats() {  # kill_pats <signal>
  local sig="$1" pat pid
  for pat in "${PATS[@]}"; do
    for pid in $(pgrep -f "$pat" 2>/dev/null || true); do
      [[ "$pid" == "$self" || "$pid" == "$parent" ]] && continue
      kill "-$sig" "$pid" 2>/dev/null || true
    done
  done
}

kill_pats 15
sleep 5
kill_pats 9
sleep 2

res=$(ps -ef | grep -E 'vllm|EngineCore|DPCoordinator|VLLM::|multiproc' | grep -v grep | grep -v defunct | wc -l)
npu=$(npu-smi info 2>/dev/null | grep -cE 'python|VLLM' || true)
echo "残留进程: ${res:-0}"
echo "占卡进程: ${npu:-0}"
