#!/usr/bin/env bash
# A3 4-node 3P1D DSpark 状态查看（宿主机）
set -uo pipefail
NS="${NS:-lql}"
DEPLOY="${DEPLOY:-/hpfs/huawei/yfb/3p1d-dspark}"
P0="${P0:-tele-4nodes-1m-pnode-yfb-mtp-nocache-master-0}"
P1="${P1:-tele-4nodes-1m-pnode-yfb-mtp-nocache-worker-0}"
P2="${P2:-tele-4nodes-1m-dnode-yfb-mtp-nocache-master-0}"
D0="${D0:-tele-4nodes-1m-dnode-yfb-mtp-nocache-worker-0}"
D_DP="${D_DP:-16}"
D_PORT_BASE="${D_PORT_BASE:-7600}"
pod_ip() { sudo kubectl get pod -n "$NS" "$1" -o jsonpath='{.status.podIP}' 2>/dev/null; }
http_code() { curl -s --noproxy '*' -m 3 -o /dev/null -w '%{http_code}' "$1" 2>/dev/null; }
echo "== pods"
sudo kubectl get pods -n "$NS" -o wide | grep mtp-nocache
echo "== P endpoints"
for pod in "$P0" "$P1" "$P2"; do
  ip="$(pod_ip "$pod")"
  echo "$pod ip=$ip 7100=$(http_code "http://$ip:7100/v1/models")"
done
echo "== D endpoints"
ip="$(pod_ip "$D0")"
ok=0; for r in $(seq 0 $((D_DP - 1))); do p=$((D_PORT_BASE + r)); c="$(http_code "http://$ip:$p/v1/models")"; [[ "$c" == "200" ]] && ok=$((ok+1)); done
echo "$D0 ip=$ip D ${D_PORT_BASE}-$((D_PORT_BASE + D_DP - 1)) ready=$ok/$D_DP"
echo "== vllm process counts"
for pod in "$P0" "$P1" "$P2" "$D0"; do
  n="$(sudo kubectl exec -n "$NS" "$pod" -- bash -lc 'ps -eo pid,args | grep -E "[v]llm serve|[V]LLM::|[E]ngineCore|[D]PCoordinator" | grep -v defunct | wc -l' 2>/dev/null)"
  echo "$pod vllm_items=$n"
done
echo "== latest logs"
ls -lt "$DEPLOY"/logs/*.log 2>/dev/null | head -8
