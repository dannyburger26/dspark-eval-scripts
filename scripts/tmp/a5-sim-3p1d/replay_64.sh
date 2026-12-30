#!/usr/bin/env bash
# A5 仿真 3P1D：并发 64 回放（服务需已由 start_3p1d.sh 起好）
# 用法：sudo env ARM=mtp|dspark [LIMIT=300] [CONCURRENT=64] bash /hpfs/huawei/yfb/a5-sim-3p1d/replay_64.sh
set -uo pipefail
NS="${NS:-lql}"
DEPLOY="${DEPLOY:-/hpfs/huawei/yfb/a5-sim-3p1d}"
P0="${P0:-tele-4nodes-1m-pnode-yfb-mtp-nocache-master-0}"
P1="${P1:-tele-4nodes-1m-pnode-yfb-mtp-nocache-worker-0}"
P2="${P2:-tele-4nodes-1m-pnode-yfb-mtp-nocache-master-0}"
D0="${D0:-tele-4nodes-1m-dnode-yfb-mtp-nocache-worker-0}"
D_DP="${D_DP:-1}"
ARM="${ARM:-dspark}"
CONCURRENT="${CONCURRENT:-64}"
TEMPERATURE="${TEMPERATURE:-0.8}"
TIMEOUT="${TIMEOUT:-3600}"
PAYLOAD_MAX_TOKENS="${PAYLOAD_MAX_TOKENS:-65536}"
LIMIT="${LIMIT:-300}"
MODEL="${MODEL:-xing4_285b}"
DATASET="${DATASET:-79dw4_full}"
REPLAY_SH="${REPLAY_SH:-/hpfs/huawei/yfb/dspark-eval-scripts/scripts/exp/tatest_pod_replay.sh}"
pod_ip() { sudo kubectl get pod -n "$NS" "$1" -o jsonpath='{.status.podIP}' 2>/dev/null; }
p0="$(pod_ip "$P0")"; p1="$(pod_ip "$P1")"; p2="$(pod_ip "$P2")"; d0="$(pod_ip "$D0")"
[[ -f "$REPLAY_SH" ]] || { echo "[ERR] missing replay script $REPLAY_SH" >&2; exit 1; }
RUN_TAG="${RUN_TAG:-a5sim_${ARM}_c${CONCURRENT}}"
TATEST_DIR="${TATEST_DIR:-$DEPLOY/results/$RUN_TAG}"
D_METRICS="$(for r in $(seq 0 $((D_DP - 1))); do printf "http://%s:%d," "$d0" $((7600 + r)); done | sed "s/,$//")"
METRICS_URLS="http://$p0:7100,http://$p1:7100,http://$p2:7100,$D_METRICS"
echo "[replay] ARM=$ARM proxy=http://$p0:8000 prefiller=http://$p0:7100 concurrent=$CONCURRENT temp=$TEMPERATURE limit=$LIMIT dataset=$DATASET"
exec sudo env RUN_TAG="$RUN_TAG" DATASET="$DATASET" TATEST_DIR="$TATEST_DIR" \
  SERVICE_URL="http://$p0:8000" PREFLIGHT_URL="http://$p0:7100" \
  METRICS_URLS="$METRICS_URLS" MODEL="$MODEL" CONCURRENT="$CONCURRENT" \
  TEMPERATURE="$TEMPERATURE" TIMEOUT="$TIMEOUT" PAYLOAD_MAX_TOKENS="$PAYLOAD_MAX_TOKENS" \
  LIMIT="$LIMIT" bash "$REPLAY_SH"
