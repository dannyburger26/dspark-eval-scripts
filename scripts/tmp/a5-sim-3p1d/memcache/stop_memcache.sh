#!/usr/bin/env bash
# Stop standalone MemCache providers and MetaService started by start_memcache.sh.
set -uo pipefail
if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then echo "[ERR] run as root: sudo bash $0" >&2; exit 1; fi
NS="${NS:-lql}"
DEPLOY="${DEPLOY:-/hpfs/huawei/yfb/a5-sim-3p1d}"
RUN_DIR="${RUN_DIR:-$DEPLOY/memcache/run}"
META_POD="${META_POD:-tele-4nodes-1m-pnode-yfb-mtp-nocache2-master-0}"
PODS="${PODS:-tele-4nodes-1m-pnode-yfb-mtp-nocache2-master-0 tele-4nodes-1m-pnode-yfb-mtp-nocache2-worker-0 tele-4nodes-1m-dnode-yfb-mtp-nocache2-master-0 tele-4nodes-1m-dnode-yfb-mtp-nocache2-worker-0 tele-4nodes-1m-pnode-yfb-a5sim3-master-0 tele-4nodes-1m-pnode-yfb-a5sim3-worker-0 tele-4nodes-1m-dnode-yfb-a5sim3-master-0 tele-4nodes-1m-dnode-yfb-a5sim3-worker-0}"
log() { echo "[$(date '+%F %T')] $*"; }

for pod in $PODS; do
  log "stop provider in $pod"
  sudo kubectl exec -n "$NS" "$pod" -- env RUN_DIR="$RUN_DIR" PODNAME="$pod" bash -lc '
    PIDF="$RUN_DIR/provider_${PODNAME}.pid"
    if [ -f "$PIDF" ]; then
      p="$(cat "$PIDF")"
      if [ -r "/proc/$p/cmdline" ] && tr "\0" " " < "/proc/$p/cmdline" | grep -q memcache_standalone.py; then
        kill -TERM "$p" 2>/dev/null || true; sleep 1; kill -KILL "$p" 2>/dev/null || true
      fi
      rm -f "$PIDF"
    fi
    echo "provider stopped"
  ' || log "[warn] stop provider failed on $pod"
done

log "stop MetaService in $META_POD"
sudo kubectl exec -n "$NS" "$META_POD" -- env RUN_DIR="$RUN_DIR" bash -lc '
  PIDF="$RUN_DIR/meta.pid"
  if [ -f "$PIDF" ]; then
    p="$(cat "$PIDF")"
    if [ -r "/proc/$p/cmdline" ] && tr "\0" " " < "/proc/$p/cmdline" | grep -q "MetaService"; then
      kill -TERM "$p" 2>/dev/null || true; sleep 1; kill -KILL "$p" 2>/dev/null || true
    fi
    rm -f "$PIDF"
  fi
  echo "meta stopped"
' || log "[warn] stop meta failed"
log "===== stop memcache done ====="
