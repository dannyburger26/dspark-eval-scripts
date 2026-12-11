#!/usr/bin/env bash
# 停 proxy + 4 个 pod 上的 vllm 引擎（pod 保留，可重新 up.sh）。
#   bash scripts/indexshare/down.sh
#
# 自实现清理（不依赖工程里的 tool/kill_vllm_engine.sh —— 它按 lib.sh 的 acjob 名找 pod，
# 方案 A 的 grep 模式会让它匹配不到）。叶子优先：VLLM:: → EngineCore → DPCoordinator → multiproc → vllm。
# ⚠️ 不动 MMC（MetaService/mmc_local）；要连 MMC 一起清，用工程自带脚本（见 README）。
set -uo pipefail

SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SELF_DIR/env.sh"
source "$SELF_DIR/common.sh"

# 只停这次真正用到的 pod：ONLY=pnode|dnode|both|dspark（默认 both），SLAVES=0 → 单节点只停 master。
# 例：ONLY=pnode SLAVES=0 bash scripts/indexshare/down.sh   → 只停 P master
SLAVES="${SLAVES:-1}"
_only="${ONLY:-both}"
PODS=()
case "$_only" in
  pnode|both) PODS+=("$P_MASTER"); [[ "$SLAVES" == "1" ]] && PODS+=("$P_SLAVE") ;;
esac
case "$_only" in
  dnode|both) PODS+=("$D_MASTER"); [[ "$SLAVES" == "1" ]] && PODS+=("$D_SLAVE") ;;
esac
if [[ "$_only" == "dspark" ]]; then
  PODS+=("$DSPARK_MASTER"); [[ "$SLAVES" == "1" ]] && PODS+=("$DSPARK_SLAVE")
fi
[[ ${#PODS[@]} -gt 0 ]] || { echo "[ERR] ONLY 只能是 pnode / dnode / both / dspark"; exit 1; }
echo "==== 只停这些 pod（ONLY=$_only SLAVES=$SLAVES）：${PODS[*]} ===="
# 叶子优先顺序在 vendor/kill_engine.sh 里
RESIDUAL_PAT='vllm|EngineCore|DPCoordinator|VLLM::|multiproc'

if [[ " ${PODS[*]} " == *" $P_MASTER "* ]]; then
  echo "==== 停 proxy（P master pod）===="
  kexec "$P_MASTER" "bash '$PROXY_STOP'" 2>/dev/null || echo "[warn] proxy/stop.sh 执行失败或 proxy 未启动"
fi

echo "==== 停引擎（叶子优先：TERM → 5s → KILL）===="
# 用独立脚本文件执行：直接 pkill -f 会把执行它的 bash -c 也匹配上并杀掉（exit 137），清不干净
KILL_ENGINE_SH="${KILL_ENGINE_SH:-$SELF_DIR/vendor/kill_engine.sh}"
for p in "${PODS[@]}"; do
  echo "[stop] $p"
  kexec "$p" "bash '$KILL_ENGINE_SH'" 2>/dev/null || echo "[warn] $p 清理脚本执行失败"
done

echo "==== 复查 ===="
FAIL=0
for p in "${PODS[@]}"; do
  res="$(kexec "$p" "ps -eo args | grep -E '$RESIDUAL_PAT' | grep -v grep | grep -v defunct | wc -l" 2>/dev/null || echo NA)"
  ports="$(kexec "$p" "awk 'FNR>1 { split(\$2,a,\":\"); if (a[2]==\"1BBC\" || a[2]==\"3021\") c++ } END { print c+0 }' /proc/net/tcp /proc/net/tcp6 2>/dev/null" 2>/dev/null || echo NA)"
  printf '  %-48s 残留进程=%s  监听端口(7100/12321)=%s\n' "$p" "${res:-NA}" "${ports:-NA}"
  [[ "${res:-NA}" == "0" ]] || FAIL=1
done

# rank 锁（落在 vendor 的共享目录里）
[[ "$_only" == "pnode" || "$_only" == "both" ]] && rm -f "$P_SHARED_DIR"/pnode_rank.lock_r* "$P_SHARED_DIR"/master*.ip 2>/dev/null || true
[[ "$_only" == "dnode" || "$_only" == "both" ]] && rm -f "$D_SHARED_DIR"/dnode_rank.lock_r* "$D_SHARED_DIR"/master*.ip 2>/dev/null || true
[[ "$_only" == "dspark" ]] && rm -f "$DSPARK_SHARED_DIR"/*rank.lock_r* "$DSPARK_SHARED_DIR"/master*.ip 2>/dev/null || true

echo "==== 完成（pod 保留）===="
if [[ "$FAIL" != "0" ]]; then
  echo "[warn] 仍有残留进程/端口占用，等 30~60s 后用 status.sh 复查；必要时重建 pod"
else
  echo "[ok] 进程与端口已释放"
fi
echo "提示：MMC（MetaService/mmc_local）未动；要连它一起清，用工程自带 tool/kill_vllm_engine.sh（KILL_MMC=1）"
