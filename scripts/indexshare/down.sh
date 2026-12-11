#!/usr/bin/env bash
# 停 proxy + 4 个 pod 上的 vllm 引擎（pod 保留，可重新 up.sh）。
#   bash scripts/indexshare/down.sh
set -uo pipefail

SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SELF_DIR/env.sh"
source "$SELF_DIR/common.sh"

echo "==== 停 proxy ===="
kexec "$P_MASTER" "bash '$INDEXSHARE_DIR/proxy/stop.sh'" 2>/dev/null || echo "[warn] proxy/stop.sh 执行失败或 proxy 未启动"

echo "==== 停引擎 ===="
for p in "$P_MASTER" "$P_SLAVE" "$D_MASTER" "$D_SLAVE"; do
  echo "[stop] $p"
  kexec "$p" "bash '$INDEXSHARE_DIR/tool/kill_vllm_engine.sh'" 2>/dev/null || echo "[warn] $p 上没有可停的引擎"
done

echo "==== 完成（pod 保留）===="
