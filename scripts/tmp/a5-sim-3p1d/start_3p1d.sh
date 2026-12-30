#!/usr/bin/env bash
# A5(950) 仿真 3P1D 启动（宿主机执行，root）
#   P: 3 个 pod，各 1 个 vllm serve，16 卡全用，tp=4, pcp=4, dp=1, EP=16，端口 7100
#   D: 1 个 pod，起 DP=4 个 vllm serve，每个 tp=4（4 卡），EP=16，端口 7600-7603，DP RPC 12362
#   ARM=mtp|dspark；proxy 起在 P0 pod:8000
set -uo pipefail
if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then echo "[ERR] run as root: sudo env ARM=mtp|dspark bash $0" >&2; exit 1; fi
NS="${NS:-lql}"
DEPLOY="${DEPLOY:-/hpfs/huawei/yfb/a5-sim-3p1d}"
P0="${P0:-tele-4nodes-1m-pnode-yfb-mtp-nocache-master-0}"
P1="${P1:-tele-4nodes-1m-pnode-yfb-mtp-nocache-worker-0}"
P2="${P2:-tele-4nodes-1m-dnode-yfb-mtp-nocache-master-0}"
D0="${D0:-tele-4nodes-1m-dnode-yfb-mtp-nocache-worker-0}"
ARM="${ARM:-dspark}"
D_DP="${D_DP:-1}"
D_PORT_BASE="${D_PORT_BASE:-7600}"
PROXY_PORT="${PROXY_PORT:-8000}"
TAIL_LINES="${TAIL_LINES:-60}"
log() { echo "[$(date '+%F %T')] $*"; }
pod_ip() { sudo kubectl get pod -n "$NS" "$1" -o jsonpath='{.status.podIP}' 2>/dev/null; }
http_code() { curl -s --noproxy '*' -m 3 -o /dev/null -w '%{http_code}' "$1" 2>/dev/null; }
run_in_pod() {
  local pod="$1"; shift
  local ip="${IP[$pod]}"
  sudo kubectl exec -n "$NS" "$pod" -- env DEPLOY="$DEPLOY" POD_IP="$ip" bash -lc "$*"
}

[[ "$ARM" == "mtp" || "$ARM" == "dspark" ]] || { echo "[ERR] ARM 只能是 mtp 或 dspark"; exit 1; }
for f in run_prefill.sh run_decode.sh pd_proxy.py; do
  [[ -f "$DEPLOY/$f" ]] || { log "[ERR] missing $DEPLOY/$f"; exit 1; }
done
mkdir -p "$DEPLOY/logs" "$DEPLOY/results"
LOG="$DEPLOY/logs/start_${ARM}_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

declare -A IP
for pod in "$P0" "$P1" "$P2" "$D0"; do
  IP["$pod"]="$(pod_ip "$pod")"
  [[ -n "${IP[$pod]}" ]] || { log "[ERR] cannot get IP for pod=$pod"; exit 1; }
  log "pod=$pod ip=${IP[$pod]}"
done

log "===== preflight: ensure no listener on P:7100 / D:7600-$((D_PORT_BASE + D_DP - 1)) ====="
for pod in "$P0" "$P1" "$P2"; do
  out="$(sudo kubectl exec -n "$NS" "$pod" -- bash -lc 'ss -ltn 2>/dev/null | grep -E ":7100 " || true' 2>/dev/null || true)"
  [[ -z "$out" ]] || { log "[ERR] pod=$pod already has listener on 7100; stop old engines first"; echo "$out"; exit 1; }
done
out="$(sudo kubectl exec -n "$NS" "$D0" -- bash -lc "ss -ltn 2>/dev/null | grep -E ':76(0[0-9]|1[0-5]) ' || true" 2>/dev/null || true)"
[[ -z "$out" ]] || { log "[ERR] pod=$D0 already has listener on 7600-7615; stop old engines first"; echo "$out"; exit 1; }

# 公共透传变量；空值在 run_prefill/run_decode 里按 ARM 取默认
COMMON="ARM='${ARM}' WEIGHTS='${WEIGHTS:-}' DRAFT_MODEL='${DRAFT_MODEL:-}' SERVED_MODEL='${SERVED_MODEL:-}' QUANTIZATION='${QUANTIZATION:-}' MAX_MODEL_LEN='${MAX_MODEL_LEN:-}' MAX_NUM_SEQS='${MAX_NUM_SEQS:-}' VLLM_KV_CACHE_LAYOUT='${VLLM_KV_CACHE_LAYOUT:-}' USE_ASCEND_STORE='${USE_ASCEND_STORE:-0}' MMC_CONFIG_PATH='${MMC_CONFIG_PATH:-}' MMC_LOCAL_CONFIG_PATH='${MMC_LOCAL_CONFIG_PATH:-}'"

log "===== start P on $P0 / $P1 / $P2 (arm=$ARM, 16 cards/pod, tp=4, pcp=4, dp=1, EP=16) ====="
pbase="${P_HCCL_IF_BASE_PORT_BASE:-50000}"
for pod in "$P0" "$P1" "$P2"; do
  run_in_pod "$pod" "$COMMON HCCL_IF_BASE_PORT='${pbase}' GPU_MEM_UTIL='${P_GPU_MEM_UTIL:-${GPU_MEM_UTIL:-}}' MAX_NUM_BATCHED_TOKENS='${P_MAX_NUM_BATCHED_TOKENS:-${MAX_NUM_BATCHED_TOKENS:-}}' HCCL_BUFFSIZE='${P_HCCL_BUFFSIZE:-${HCCL_BUFFSIZE:-}}' BLOCK_SIZE='${P_BLOCK_SIZE:-${BLOCK_SIZE:-}}' KV_DTYPE='${P_KV_DTYPE:-${KV_DTYPE:-}}' INDEXER_KV_DTYPE='${P_INDEXER_KV_DTYPE:-${INDEXER_KV_DTYPE:-}}' bash '$DEPLOY/run_prefill.sh'" || { log "[ERR] start P failed on $pod"; exit 1; }
done

log "===== start D on $D0 (arm=$ARM, DP=$D_DP, TP=${TP:-16}, DCP=16, ports ${D_PORT_BASE}-$((D_PORT_BASE + D_DP - 1))) ====="
run_in_pod "$D0" "$COMMON HCCL_IF_BASE_PORT_BASE='${D_HCCL_IF_BASE_PORT_BASE:-50000}' GPU_MEM_UTIL='${D_GPU_MEM_UTIL:-${GPU_MEM_UTIL:-}}' MAX_NUM_BATCHED_TOKENS='${D_MAX_NUM_BATCHED_TOKENS:-${MAX_NUM_BATCHED_TOKENS:-}}' HCCL_BUFFSIZE='${D_HCCL_BUFFSIZE:-${HCCL_BUFFSIZE:-}}' BLOCK_SIZE='${D_BLOCK_SIZE:-${BLOCK_SIZE:-}}' KV_DTYPE='${D_KV_DTYPE:-${KV_DTYPE:-}}' INDEXER_KV_DTYPE='${D_INDEXER_KV_DTYPE:-${INDEXER_KV_DTYPE:-}}' DP='${D_DP}' TP='${TP:-16}' USE_ASCEND_STORE_D='${USE_ASCEND_STORE_D:-0}' bash '$DEPLOY/run_decode.sh'" || { log "[ERR] start D failed"; exit 1; }

log "===== wait readiness ====="
ok=0; dok=0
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
  total=$((ok + dok)); want=$((3 + D_DP))
  [[ "$total" -eq "$want" ]] && { log "[ok] ready: P 7100 3/3, D ${D_PORT_BASE}-$((D_PORT_BASE + D_DP - 1)) ${dok}/${D_DP}"; break; }
  [[ $((i % 6)) -eq 0 ]] && log "ready P=$ok/3 D=$dok/$D_DP ..."
  sleep 30
done
if [[ "${total:-0}" -ne "$want" ]]; then
  log "[WARN] not all ready (P=$ok/3 D=$dok/$D_DP); recent logs:"
  sudo tail -n "$TAIL_LINES" "$DEPLOY"/logs/prefill_*.log "$DEPLOY"/logs/decode_*.log 2>/dev/null | tail -160
  exit 1
fi

log "===== start proxy in $P0 on ${PROXY_PORT} (3 P:7100 -> D:${D_PORT_BASE}-$((D_PORT_BASE + D_DP - 1))) ====="
run_in_pod "$P0" "cd '$DEPLOY' && nohup python3 '$DEPLOY/pd_proxy.py' --host 0.0.0.0 --port '$PROXY_PORT' --prefiller-hosts ${IP[$P0]} ${IP[$P1]} ${IP[$P2]} --prefiller-ports 7100 7100 7100 --decoder-hosts $(printf '%s ' $(seq 1 $D_DP | sed "s/.*/${IP[$D0]}/")) --decoder-ports $(seq -s ' ' 7600 $((7600 + D_DP - 1))) > '$DEPLOY/logs/proxy_${IP[$P0]}.log' 2>&1 < /dev/null & echo \$! > '$DEPLOY/logs/proxy.pid'; sleep 2; cat '$DEPLOY/logs/proxy.pid'" || { log "[ERR] proxy start failed"; exit 1; }
for i in $(seq 1 20); do
  code="$(http_code "http://${IP[$P0]}:${PROXY_PORT}/healthcheck")"
  [[ "$code" == "200" ]] && break
  sleep 2
done
log "proxy healthcheck=${code:-000} url=http://${IP[$P0]}:${PROXY_PORT}"

log "===== grep key logs ====="
grep -aE 'Per-group KV pools enabled|Per-group KV pools active|Initializing Mooncake|FULL_DECODE_ONLY|Traceback|ERROR' "$DEPLOY"/logs/prefill_*.log "$DEPLOY"/logs/decode_*.log 2>/dev/null | tail -40
log "===== done (arm=$ARM); logs: $DEPLOY/logs/ ; start log: $LOG ====="
log "service url: http://${IP[$P0]}:${PROXY_PORT}  P0 ip=${IP[$P0]} D ip=${IP[$D0]}"
