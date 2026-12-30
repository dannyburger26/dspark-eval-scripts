#!/usr/bin/env bash
# A3 4-node 3P1D DSpark 启动（BF16 权重，950 结构）
#   P: 3 个 pod 各起 1 个 vllm serve（dp=1, tp=1, pcp=16，16 卡全用于 PCP）
#   D: 1 个 pod 起 16 个 vllm serve（dp=16, tp=1, pcp=1，端口 7600-7615）
# 用法：sudo bash /hpfs/huawei/yfb/3p1d-dspark/start_3p1d.sh
set -uo pipefail
if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then echo "[ERR] run as root: sudo bash $0" >&2; exit 1; fi

NS="${NS:-lql}"
DEPLOY="${DEPLOY:-/hpfs/huawei/yfb/3p1d-dspark}"
P0="${P0:-tele-4nodes-1m-pnode-yfb-mtp-nocache-master-0}"
P1="${P1:-tele-4nodes-1m-pnode-yfb-mtp-nocache-worker-0}"
P2="${P2:-tele-4nodes-1m-dnode-yfb-mtp-nocache-master-0}"
D0="${D0:-tele-4nodes-1m-dnode-yfb-mtp-nocache-worker-0}"
D_DP="${D_DP:-16}"
D_PORT_BASE="${D_PORT_BASE:-7600}"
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

log "===== preflight: ensure no listener on 7100 (P pods) / 7600-7615 (D pod) ====="
for pod in "$P0" "$P1" "$P2"; do
  out="$(sudo kubectl exec -n "$NS" "$pod" -- bash -lc 'ss -ltn 2>/dev/null | grep -E ":7100 " || true' 2>/dev/null || true)"
  [[ -z "$out" ]] || { log "[ERR] pod=$pod already has listener on 7100:"; echo "$out"; exit 1; }
done
out="$(sudo kubectl exec -n "$NS" "$D0" -- bash -lc 'ss -ltn 2>/dev/null | grep -E ":76(0[0-9]|1[0-5]) " || true' 2>/dev/null || true)"
[[ -z "$out" ]] || { log "[ERR] pod=$D0 already has listener on 7600-7615:"; echo "$out"; exit 1; }

run_in_pod() {
  local pod="$1"; shift
  local ip="${IP[$pod]}"
  sudo kubectl exec -n "$NS" "$pod" -- env DEPLOY="$DEPLOY" POD_IP="$ip" bash -lc "$*"
}

log "===== start P on $P0 / $P1 / $P2 (dp=1, tp=1, pcp=16) ====="
for pod in "$P0" "$P1" "$P2"; do
  run_in_pod "$pod" "WEIGHTS='${WEIGHTS:-}' DRAFT_MODEL='${DRAFT_MODEL:-}' QUANTIZATION='${QUANTIZATION:-}' VLLM_KV_CACHE_LAYOUT='${VLLM_KV_CACHE_LAYOUT:-}' MAX_MODEL_LEN='${P_MAX_MODEL_LEN:-${MAX_MODEL_LEN:-}}' GPU_MEM_UTIL='${P_GPU_MEM_UTIL:-${GPU_MEM_UTIL:-}}' MAX_NUM_BATCHED_TOKENS='${P_MAX_NUM_BATCHED_TOKENS:-${MAX_NUM_BATCHED_TOKENS:-}}' MAX_NUM_SEQS='${P_MAX_NUM_SEQS:-${MAX_NUM_SEQS:-}}' HCCL_BUFFSIZE='${P_HCCL_BUFFSIZE:-${HCCL_BUFFSIZE:-}}' bash '$DEPLOY/run_prefill.sh'" || { log "[ERR] start P failed on $pod"; exit 1; }
done
log "===== start D on $D0 (dp=$D_DP, tp=1, ports ${D_PORT_BASE}-$((D_PORT_BASE + D_DP - 1))) ====="
run_in_pod "$D0" "WEIGHTS='${WEIGHTS:-}' DRAFT_MODEL='${DRAFT_MODEL:-}' QUANTIZATION='${QUANTIZATION:-}' VLLM_KV_CACHE_LAYOUT='${VLLM_KV_CACHE_LAYOUT:-}' MAX_MODEL_LEN='${D_MAX_MODEL_LEN:-${MAX_MODEL_LEN:-}}' GPU_MEM_UTIL='${D_GPU_MEM_UTIL:-${GPU_MEM_UTIL:-}}' MAX_NUM_BATCHED_TOKENS='${D_MAX_NUM_BATCHED_TOKENS:-${MAX_NUM_BATCHED_TOKENS:-}}' MAX_NUM_SEQS='${D_MAX_NUM_SEQS:-${MAX_NUM_SEQS:-}}' HCCL_BUFFSIZE='${D_HCCL_BUFFSIZE:-${HCCL_BUFFSIZE:-}}' bash '$DEPLOY/run_decode.sh'" || { log "[ERR] start D failed"; exit 1; }

log "===== wait readiness ====="
ok=0
for i in $(seq 1 120); do
  ok=0
  for pod in "$P0" "$P1" "$P2"; do
    [[ "$(http_code "http://${IP[$pod]}:7100/v1/models")" == "200" ]] && ok=$((ok+1))
  done
  dok=0
  for r in $(seq 0 $((D_DP - 1))); do
    p=$((D_PORT_BASE + r))
    [[ "$(http_code "http://${IP[$D0]}:${p}/v1/models")" == "200" ]] && dok=$((dok+1))
  done
  total=$((ok + dok))
  want=$((3 + D_DP))
  [[ "$total" -eq "$want" ]] && { log "[ok] ready: P 7100 3/3, D ${D_PORT_BASE}-$((D_PORT_BASE + D_DP - 1)) ${dok}/${D_DP}"; break; }
  [[ $((i % 6)) -eq 0 ]] && log "ready P=$ok/3 D=$dok/$D_DP ..."
  sleep 30
done
if [[ "${total:-0}" -ne "$want" ]]; then
  log "[WARN] not all ready (P=$ok/3 D=$dok/$D_DP); recent logs:"
  sudo tail -n "$TAIL_LINES" "$DEPLOY"/logs/prefill_*.log "$DEPLOY"/logs/decode_*.log 2>/dev/null | tail -120
  exit 1
fi

log "===== checks ====="
for pod in "$P0" "$P1" "$P2" "$D0"; do
  ip="${IP[$pod]}"
  log "pod=$pod ip=$ip 7100=$(http_code "http://$ip:7100/v1/models")"
  sudo kubectl exec -n "$NS" "$pod" -- bash -lc 'ps -eo pid,ppid,stat,args | grep -E "[v]llm serve|[V]LLM::|[E]ngineCore|[D]PCoordinator" | grep -v defunct | wc -l' 2>/dev/null | sed 's/^/  vllm_procs=/'
done
log "===== grep key logs ====="
grep -aE 'Per-group KV pools enabled|Initializing Mooncake|Traceback|ERROR' "$DEPLOY"/logs/prefill_*.log "$DEPLOY"/logs/decode_*.log 2>/dev/null | tail -40
log "===== done; logs: $DEPLOY/logs/ ; this log: $LOG ====="
