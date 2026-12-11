#!/usr/bin/env bash
# 看 pod / 引擎端口 / 对外入口状态。
#   bash scripts/indexshare/status.sh
set -uo pipefail

SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SELF_DIR/env.sh"
source "$SELF_DIR/common.sh"

echo "---- pods ----"
kubectl get pod -n "$ACJOB_NS" -o wide 2>/dev/null | grep -E "^NAME|${POD_PREFIX}" || true

echo "---- 引擎端口 ----"
for p in "$P_MASTER" "$P_SLAVE" "$D_MASTER" "$D_SLAVE"; do
  ports="$(engine_ports "$p" 2>/dev/null | tr '\n' ' ')"
  printf '  %-45s %s\n' "$p" "${ports:-（无）}"
done

echo "---- 对外入口 ----"
ip="$(pod_ip "$P_MASTER")"
echo "  http://${ip}:${PROXY_PORT}/v1/chat/completions"
curl -s --noproxy '*' --max-time 5 "http://${ip}:${PROXY_PORT}/v1/models" | head -c 300 || echo "  （未连通）"
echo
