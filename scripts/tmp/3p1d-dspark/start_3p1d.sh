#!/usr/bin/env bash
# A3 4-node 3P1D DSpark 启动（宿主机执行，root）
#   P: P0/P1/P2 三个 pod 各起 1 个 vllm serve（DP3 x TP16，P0 为 DP address）
#   D: D0 一个 pod 起 1 个 vllm serve（TP16, DP1，无 --data-parallel-* 参数）
# 用法：sudo bash /hpfs/huawei/yfb/3p1d-dspark/start_3p1d.sh
set -uo pipefail
if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then echo "[ERR] run as root: sudo bash $0" >&2; exit 1; fi

NS="${NS:-lql}"
DEPLOY="${DEPLOY:-/hpfs/huawei/yfb/3p1d-dspark}"
P0="${P0:-tele-4nodes-1m-pnode-yfb-mtp-nocache-master-0}"
P1="${P1:-tele-4nodes-1m-pnode-yfb-mtp-nocache-worker-0}"
P2="${P2:-tele-4nodes-1m-dnode-yfb-mtp-nocache-master-0}"
D0="${D0:-tele-4nodes-1m-dnode-yfb-mtp-nocache-worker-0}"
TAIL_LINES="${TAIL_LINES:-40}"

log() { echo "[$(date '+%F %T')] $*"; }
pod_ip() { sudo kubectl get pod -n "$NS" "$1" -o jsonpath='{.status.podIP}' 2>/dev/null; }
http_code() { curl -s --noproxy '*' -m 3 -o /dev/null -w '%{http_code}' "$1" 2>/dev/null; }

for f in run_prefill.sh run_decode.sh; do
  [[ -f "$DEPLOY/$f" ]] || { log "[ERR] missing $DEPLOY/$f"; exit 1; }
done
mkdir -p "$DEPLOY/logs"
LOG="$DEPLOY/logs/start_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

declare -A IP
for pod in "$P0" "$P1" "$P2" "$D0"; do
  IP["$pod"]="$(pod_ip "$pod")"
  [[ -n "${IP[$pod]}" ]] || { log "[ERR] cannot get IP for pod=$pod"; exit 1; }
  log "pod=$pod ip=${IP[$pod]}"
done
P0_IP="${IP[$P0]}"

log "===== preflight: ensure no vllm serving on 7100/7600 in these 4 pods ====="
for pod in "$P0" "$P1" "$P2" "$D0"; do
  out="$(sudo kubectl exec -n "$NS" "$pod" -- bash -lc 'ss -ltn 2>/dev/null | grep -E ":7100 |:7600 " || true' 2>/dev/null || true)"
  if [[ -n "$out" ]]; then
    log "[ERR] pod=$pod already has listener on 7100/7600:"; echo "$out" | sed 's/^/  /'
    log "[ERR] stop existing engines first (e.g. sudo bash $DEPLOY/stop_3p1d.sh, or the old W stop)"; exit 1
  fi
done

run_in_pod() {
  local pod="$1"; shift
  local ip="${IP[$pod]}"
  sudo kubectl exec -n "$NS" "$pod" -- env DEPLOY="$DEPLOY" POD_IP="$ip" bash -lc "$*"
}

log "===== start P0 rank 0 on $P0 (${IP[$P0]}) ====="
run_in_pod "$P0" "bash '$DEPLOY/run_prefill.sh' 0 '$P0_IP'" || { log "[ERR] start P0 failed"; exit 1; }
sleep 2
log "===== start P1 rank 1 on $P1 (${IP[$P1]}) ====="
run_in_pod "$P1" "bash '$DEPLOY/run_prefill.sh' 1 '$P0_IP'" || { log "[ERR] start P1 failed"; exit 1; }
log "===== start P2 rank 2 on $P2 (${IP[$P2]}) ====="
run_in_pod "$P2" "bash '$DEPLOY/run_prefill.sh' 2 '$P0_IP'" || { log "[ERR] start P2 failed"; exit 1; }
log "===== start D0 on $D0 (${IP[$D0]}) ====="
run_in_pod "$D0" "bash '$DEPLOY/run_decode.sh'" || { log "[ERR] start D0 failed"; exit 1; }

log "===== wait readiness: P 7100 x3, D 7600 ====="
ok=0
for i in $(seq 1 90); do
  ok=0
  [[ "$(http_code "http://${IP[$P0]}:7100/v1/models")" == "200" ]] && ok=$((ok+1))
  [[ "$(http_code "http://${IP[$P1]}:7100/v1/models")" == "200" ]] && ok=$((ok+1))
  [[ "$(http_code "http://${IP[$P2]}:7100/v1/models")" == "200" ]] && ok=$((ok+1))
  [[ "$(http_code "http://${IP[$D0]}:7600/v1/models")" == "200" ]] && ok=$((ok+1))
  [[ "$ok" -eq 4 ]] && { log "[ok] ready: P0:7100 P1:7100 P2:7100 D0:7600"; break; }
  [[ $((i % 6)) -eq 0 ]] && log "ready $ok/4 ..."
  sleep 30
done
if [[ "${ok:-0}" -ne 4 ]]; then
  log "[WARN] not all ready ($ok/4); recent logs:"
  sudo tail -n "$TAIL_LINES" "$DEPLOY"/logs/prefill_*.log "$DEPLOY"/logs/decode_*.log 2>/dev/null | tail -80
  exit 1
fi

log "===== checks ====="
for pod in "$P0" "$P1" "$P2" "$D0"; do
  ip="${IP[$pod]}"
  log "pod=$pod ip=$ip 7100=$(http_code "http://$ip:7100/v1/models") 7600=$(http_code "http://$ip:7600/v1/models")"
  sudo kubectl exec -n "$NS" "$pod" -- bash -lc 'ps -eo pid,ppid,stat,args | grep -E "[v]llm serve|[V]LLM::|[E]ngineCore|[D]PCoordinator" | grep -v defunct | head -4' 2>/dev/null | sed 's/^/  /'
done
log "===== grep key logs ====="
grep -aE 'Per-group KV pools enabled|MooncakeConnector|Initializing Mooncake|Traceback|ERROR' "$DEPLOY"/logs/prefill_*.log "$DEPLOY"/logs/decode_*.log 2>/dev/null | tail -30
log "===== done; logs: $DEPLOY/logs/ ; this log: $LOG ====="
