#!/usr/bin/env bash
# Start one MetaService (on META_POD) and one standalone LocalService provider
# per A3 pod. Run as root AFTER stopping all vLLM engines, BEFORE starting vLLM.
# Usage:
#   sudo env DRAM_GB=64 bash /hpfs/huawei/yfb/a5-sim-3p1d/memcache/start_memcache.sh
set -uo pipefail
if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then echo "[ERR] run as root: sudo env ... bash $0" >&2; exit 1; fi
NS="${NS:-lql}"
DEPLOY="${DEPLOY:-/hpfs/huawei/yfb/a5-sim-3p1d}"
RUN_DIR="${RUN_DIR:-$DEPLOY/memcache/run}"
META_POD="${META_POD:-tele-4nodes-1m-pnode-yfb-mtp-nocache2-master-0}"
PODS="${PODS:-tele-4nodes-1m-pnode-yfb-mtp-nocache2-master-0 tele-4nodes-1m-pnode-yfb-mtp-nocache2-worker-0 tele-4nodes-1m-dnode-yfb-mtp-nocache2-master-0 tele-4nodes-1m-dnode-yfb-mtp-nocache2-worker-0 tele-4nodes-1m-pnode-yfb-a5sim3-master-0 tele-4nodes-1m-pnode-yfb-a5sim3-worker-0 tele-4nodes-1m-dnode-yfb-a5sim3-master-0 tele-4nodes-1m-dnode-yfb-a5sim3-worker-0}"
META_PORT="${META_PORT:-55037}"
CONFIG_PORT="${CONFIG_PORT:-56037}"
METRICS_PORT="${METRICS_PORT:-58037}"
DRAM_GB="${DRAM_GB:-64}"
WORLD_SIZE="${WORLD_SIZE:-256}"
PROTOCOL="${PROTOCOL:-device_sdma}"
SRC_DIR="$(cd "$(dirname "$0")" && pwd)"
log() { echo "[$(date '+%F %T')] $*"; }
pod_ip() { sudo kubectl get pod -n "$NS" "$1" -o jsonpath='{.status.podIP}' 2>/dev/null; }

[[ "$DRAM_GB" =~ ^[0-9]+$ ]] || { echo "[ERR] DRAM_GB must be integer, got $DRAM_GB"; exit 1; }
[ "$DRAM_GB" -ge 1 ] && [ "$DRAM_GB" -le 1024 ] || { echo "[ERR] DRAM_GB must be in [1,1024]"; exit 1; }
mkdir -p "$RUN_DIR"
chmod 777 "$RUN_DIR"
exec > >(tee -a "$RUN_DIR/start_memcache.log") 2>&1

for pod in $PODS; do
  out="$(sudo kubectl exec -n "$NS" "$pod" -- bash -lc "ss -ltn 2>/dev/null | grep -E ':7100 |:7600 ' || true" 2>/dev/null || true)"
  [[ -z "$out" ]] || { log "[ERR] $pod still has vLLM listener on 7100/7600; stop vLLM first"; exit 1; }
done

META_IP="$(pod_ip "$META_POD")"
[[ -n "$META_IP" ]] || { log "[ERR] cannot get IP for META_POD=$META_POD"; exit 1; }
log "META_POD=$META_POD META_IP=$META_IP ports=$META_PORT/$CONFIG_PORT/$METRICS_PORT DRAM_GB=$DRAM_GB protocol=$PROTOCOL"

cp -f "$SRC_DIR/memcache-env.sh" "$RUN_DIR/memcache-env.sh"
cp -f "$SRC_DIR/memcache_standalone.py" "$RUN_DIR/memcache_standalone.py"
chmod +x "$RUN_DIR/memcache-env.sh" "$RUN_DIR/memcache_standalone.py"

cat > "$RUN_DIR/mmc-meta.conf" <<CONF
ock.mmc.meta_service_url = tcp://${META_IP}:${META_PORT}
ock.mmc.meta_service.config_store_url = tcp://${META_IP}:${CONFIG_PORT}
ock.mmc.meta_service.metrics_url = http://${META_IP}:${METRICS_PORT}
ock.mmc.log_level = info
CONF

cat > "$RUN_DIR/mmc-local.conf" <<CONF
ock.mmc.meta_service_url = tcp://${META_IP}:${META_PORT}
ock.mmc.local_service.config_store_url = tcp://${META_IP}:${CONFIG_PORT}
ock.mmc.log_level = info
ock.mmc.local_service.world_size = ${WORLD_SIZE}
ock.mmc.local_service.protocol = ${PROTOCOL}
ock.mmc.local_service.dram.size = 0GB
ock.mmc.local_service.max.dram.size = 1024GB
ock.mmc.local_service.hbm.size = 0GB
ock.mmc.local_service.storage.enabled = false
CONF

cat > "$RUN_DIR/mmc-local-standalone.conf" <<CONF
ock.mmc.meta_service_url = tcp://${META_IP}:${META_PORT}
ock.mmc.local_service.config_store_url = tcp://${META_IP}:${CONFIG_PORT}
ock.mmc.log_level = info
ock.mmc.local_service.world_size = ${WORLD_SIZE}
ock.mmc.local_service.protocol = ${PROTOCOL}
ock.mmc.local_service.dram.size = ${DRAM_GB}GB
ock.mmc.local_service.max.dram.size = 1024GB
ock.mmc.local_service.hbm.size = 0GB
ock.mmc.local_service.storage.enabled = false
CONF

log "start MetaService in $META_POD"
sudo kubectl exec -n "$NS" "$META_POD" -- env RUN_DIR="$RUN_DIR" bash -lc '
  set -e
  source "$RUN_DIR/memcache-env.sh"
  PIDF="$RUN_DIR/meta.pid"; LOGF="$RUN_DIR/meta.log"
  if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then echo "meta already running pid=$(cat "$PIDF")"; exit 0; fi
  cd "$RUN_DIR"
  export MMC_META_CONFIG_PATH="$RUN_DIR/mmc-meta.conf"
  nohup python3 -c "from memcache_hybrid import MetaService; MetaService.main()" > "$LOGF" 2>&1 < /dev/null &
  echo $! > "$PIDF"
  echo "meta started pid=$(cat "$PIDF") log=$LOGF"
' || { log "[ERR] MetaService start failed"; exit 1; }

log "wait MetaService TCP ports ${META_IP}:${META_PORT}/${CONFIG_PORT} ..."
meta_ok=0
for i in $(seq 1 60); do
  if sudo kubectl exec -n "$NS" "$META_POD" -- env META_IP="$META_IP" META_PORT="$META_PORT" CONFIG_PORT="$CONFIG_PORT" python3 -c '
import os, socket
for p in (int(os.environ["META_PORT"]), int(os.environ["CONFIG_PORT"])):
    s = socket.create_connection((os.environ["META_IP"], p), 2)
    s.close()
' 2>/dev/null; then
    meta_ok=1; break
  fi
  sleep 1
done
if [ "$meta_ok" != 1 ]; then
  log "[ERR] MetaService TCP ports ${META_IP}:${META_PORT}/${CONFIG_PORT} not reachable in $META_POD"
  log "---- $RUN_DIR/meta.log ----"; tail -40 "$RUN_DIR/meta.log" 2>/dev/null || true
  log "---- /var/log/memcache_hybrid/logs/mmc-meta.log ----"
  sudo kubectl exec -n "$NS" "$META_POD" -- bash -lc "tail -60 /var/log/memcache_hybrid/logs/mmc-meta.log 2>/dev/null || true" 2>/dev/null || true
  log "---- /proc/net/tcp listeners ----"
  sudo kubectl exec -n "$NS" "$META_POD" -- bash -lc "cat /proc/net/tcp 2>/dev/null | head -30 || true" 2>/dev/null || true
  exit 1
fi
log "MetaService TCP ports ${META_IP}:${META_PORT}/${CONFIG_PORT} are reachable"

for pod in $PODS; do
  log "start provider in $pod"
  sudo kubectl exec -n "$NS" "$pod" -- env RUN_DIR="$RUN_DIR" PODNAME="$pod" bash -lc '
    set -e
    source "$RUN_DIR/memcache-env.sh"
    PIDF="$RUN_DIR/provider_${PODNAME}.pid"; LOGF="$RUN_DIR/provider_${PODNAME}.log"
    if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then echo "provider already running pid=$(cat "$PIDF")"; exit 0; fi
    cd "$RUN_DIR"
    export MMC_LOCAL_CONFIG_PATH="$RUN_DIR/mmc-local-standalone.conf"
    nohup python3 "$RUN_DIR/memcache_standalone.py" > "$LOGF" 2>&1 < /dev/null &
    echo $! > "$PIDF"
    echo "provider started pid=$(cat "$PIDF") log=$LOGF"
  ' || { log "[ERR] provider start failed on $pod"; exit 1; }
done

log "wait providers ready (Successfully initialized Memcache) ..."
ok=0
for i in $(seq 1 120); do
  ok=1
  for pod in $PODS; do
    if ! grep -q 'Successfully initialized Memcache' "$RUN_DIR/provider_${pod}.log" 2>/dev/null; then ok=0; break; fi
  done
  [ "$ok" = 1 ] && break
  sleep 2
done
if [ "$ok" != 1 ]; then
  log "[WARN] providers not all ready; recent provider logs:"
  for pod in $PODS; do echo "===== $pod ====="; tail -20 "$RUN_DIR/provider_${pod}.log" 2>/dev/null || true; done
  exit 1
fi
log "[ok] MetaService + ${PODS// /,} providers ready; worker config: $RUN_DIR/mmc-local.conf"
log "Next: start vLLM with USE_ASCEND_STORE=1 MMC_CONFIG_PATH=$RUN_DIR"
