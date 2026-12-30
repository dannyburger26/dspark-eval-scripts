#!/usr/bin/env bash
# A3 4-node 3P1D DSpark 状态查看（宿主机）
set -uo pipefail
NS="${NS:-lql}"
DEPLOY="${DEPLOY:-/hpfs/huawei/yfb/3p1d-dspark}"
P0="${P0:-tele-4nodes-1m-pnode-yfb-mtp-nocache-master-0}"
P1="${P1:-tele-4nodes-1m-pnode-yfb-mtp-nocache-worker-0}"
P2="${P2:-tele-4nodes-1m-dnode-yfb-mtp-nocache-master-0}"
D0="${D0:-tele-4nodes-1m-dnode-yfb-mtp-nocache-worker-0}"
pod_ip() { sudo kubectl get pod -n "$NS" "$1" -o jsonpath='{.status.podIP}' 2>/dev/null; }
http_code() { curl -s --noproxy '*' -m 3 -o /dev/null -w '%{http_code}' "$1" 2>/dev/null; }
echo "== pods"
sudo kubectl get pods -n "$NS" -o wide | grep mtp-nocache
echo "== endpoints"
for pod in "$P0" "$P1" "$P2" "$D0"; do
  ip="$(pod_ip "$pod")"
  echo "$pod ip=$ip 7100=$(http_code "http://$ip:7100/v1/models") 7600=$(http_code "http://$ip:7600/v1/models")"
  sudo kubectl exec -n "$NS" "$pod" -- bash -lc 'ps -eo pid,ppid,stat,args | grep -E "[v]llm serve|[V]LLM::|[E]ngineCore|[D]PCoordinator" | grep -v defunct | head -3' 2>/dev/null | sed 's/^/  /'
done
echo "== latest logs"
ls -lt "$DEPLOY"/logs/*.log 2>/dev/null | head -8
