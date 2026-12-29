#!/usr/bin/env bash
# 285B MTP1+DSpark6 4-pod, 160-entry (data_en_prompt 59 + data_zh_prompt 101) runbook.
#
# Layout (one single-node 16-card engine per pod):
#   pnode master -> base   client CONCURRENT=1
#   pnode worker -> hybrid client CONCURRENT=1
#   dnode master -> base   client CONCURRENT=100
#   dnode worker -> hybrid client CONCURRENT=100
#
# vLLM engine max_num_seqs stays at the harness default 32 for every arm.
# Thus the "c100" arm is client concurrency 100 with an engine cap of 32
# (extra requests queue; TTFT includes queueing).
#
# Usage (as root on the host):
#   sudo bash scripts/tmp/mtp1_dspark6_285b_4pod_160.sh all
#   sudo bash scripts/tmp/mtp1_dspark6_285b_4pod_160.sh stop
#   sudo bash scripts/tmp/mtp1_dspark6_285b_4pod_160.sh status
set -uo pipefail

if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then
  echo "[ERR] run as root: sudo bash $0 ${1:-all}" >&2
  exit 1
fi

NS="${NS:-lql}"
REPO="${REPO:-/hpfs/huawei/yfb/dspark-eval-scripts}"
HARNESS="${HARNESS:-$REPO/scripts/tmp/mtp1_dspark6_285b_test.sh}"
REPLAY="${REPLAY:-$REPO/scripts/exp/tatest_pod_replay.sh}"
BASE_DIR="${BASE_DIR:-/hpfs/huawei/yfb/mtp1-dspark6-285b}"
MERGED="${MERGED:-/hpfs/huawei/yfb/datasets/data_en_zh_prompt_160.jsonl}"
EN_SRC="${EN_SRC:-/hpfs/huawei/yfb/datasets/data_en_prompt.jsonl}"
ZH_SRC="${ZH_SRC:-/hpfs/huawei/yfb/datasets/data_zh_prompt.jsonl}"
SRC_TEST="${SRC_TEST:-/hpfs/huawei/lzx/dspark-train/infer/eval-for-test/285b/dspark/ta-test/test.py}"
FIXED_TEST="${FIXED_TEST:-$REPO/scripts/tmp/test_fixed_ts.py}"
WEIGHTS="${WEIGHTS:-/hpfs/nlp/yangzhihao/ckpts/Xing4_0-285B/285b_dsa_indexshare_id1_s2_mtpshare5_mtpindex_kv_share_1m_8_261207_5000_hf}"
DRAFT="${DRAFT:-/hpfs/huawei/lzx/weights-285b-128k-gqa-swa-think-xuxun-ckpt7-1217/checkpoints/checkpoint_best}"

PNODE_MASTER="${PNODE_MASTER:-tele-4nodes-1m-pnode-yfb-mtp-nocache-master-0}"
PNODE_WORKER="${PNODE_WORKER:-tele-4nodes-1m-pnode-yfb-mtp-nocache-worker-0}"
DNODE_MASTER="${DNODE_MASTER:-tele-4nodes-1m-dnode-yfb-mtp-nocache-master-0}"
DNODE_WORKER="${DNODE_WORKER:-tele-4nodes-1m-dnode-yfb-mtp-nocache-worker-0}"

DIR_PM="${DIR_PM:-$BASE_DIR/pnode-master}"
DIR_PW="${DIR_PW:-$BASE_DIR/pnode-worker}"
DIR_DM="${DIR_DM:-$BASE_DIR/dnode-master}"
DIR_DW="${DIR_DW:-$BASE_DIR/dnode-worker}"
OLD_DIR_PM="${OLD_DIR_PM:-$BASE_DIR}"
TAG_PREFIX="${TAG_PREFIX:-}"
TAG_BASE_C1="${TAG_PREFIX}base_c1_160"
TAG_HYBRID_C1="${TAG_PREFIX}hybrid_c1_160"
TAG_BASE_C100="${TAG_PREFIX}base_c100_160"
TAG_HYBRID_C100="${TAG_PREFIX}hybrid_c100_160"

mkdir -p "$BASE_DIR/logs" "$DIR_PM" "$DIR_PW" "$DIR_DM" "$DIR_DW"
LOG="$BASE_DIR/logs/run_4pod_160_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

log() { echo "[$(date '+%F %T')] $*"; }

ensure_dataset() {
  if [[ -s "$MERGED" ]] && [[ "$(wc -l < "$MERGED" 2>/dev/null || echo 0)" -eq 160 ]]; then
    log "dataset exists: $MERGED ($(wc -l < "$MERGED") lines)"
    return 0
  fi
  log "creating merged 160-row dataset from $EN_SRC + $ZH_SRC"
  python3 - "$EN_SRC" "$ZH_SRC" "$MERGED" <<'PY'
import json
import sys

en, zh, out = sys.argv[1:4]
rows = []
for path in (en, zh):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
with open(out, "w", encoding="utf-8") as f:
    for row in rows:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
print(f"wrote {len(rows)} rows -> {out}; first keys={sorted(rows[0])}")
if len(rows) != 160:
    raise SystemExit(f"expected 160 rows, got {len(rows)}")
PY
}

ensure_fixed_test() {
  if [[ ! -f "$SRC_TEST" ]]; then
    local fallback
    fallback="$(ls -1t "$BASE_DIR"/runs/*/test.py 2>/dev/null | head -1 || true)"
    [[ -n "$fallback" ]] || { log "[ERR] no test.py source found"; return 1; }
    log "SRC_TEST missing, using $fallback"
    SRC_TEST="$fallback"
  fi
  mkdir -p "$(dirname "$FIXED_TEST")"
  cp "$SRC_TEST" "$FIXED_TEST"
  sed -i 's/^_timestamp_prefix = .*/_timestamp_prefix = "[2026-12-29 00:00:00] "/' "$FIXED_TEST"
  log "fixed test.py: $(grep -n '^_timestamp_prefix' "$FIXED_TEST" | head -1 || echo 'no _timestamp_prefix line')"
}

stop_one() {
  local pod="$1" dir="$2"
  log "stop pod=$pod dir=$dir"
  sudo env POD="$pod" DIR="$dir" bash "$HARNESS" stop || log "[warn] stop returned nonzero pod=$pod dir=$dir"
}

stop_all() {
  # pnode master may still have the earlier engine in the legacy default DIR.
  stop_one "$PNODE_MASTER" "$OLD_DIR_PM"
  stop_one "$PNODE_MASTER" "$DIR_PM"
  stop_one "$PNODE_WORKER" "$DIR_PW"
  stop_one "$DNODE_MASTER" "$DIR_DM"
  stop_one "$DNODE_WORKER" "$DIR_DW"
}

deploy_all() {
  local pod dir
  for pair in "$PNODE_MASTER:$DIR_PM" "$PNODE_WORKER:$DIR_PW" "$DNODE_MASTER:$DIR_DM" "$DNODE_WORKER:$DIR_DW"; do
    pod="${pair%%:*}"; dir="${pair#*:}"
    log "deploy pod=$pod dir=$dir"
    sudo env POD="$pod" DIR="$dir" bash "$HARNESS" deploy || { log "[ERR] deploy failed pod=$pod"; return 1; }
  done
}

start_all() {
  log "start base perf (c1) on $PNODE_MASTER dir=$DIR_PM"
  sudo env POD="$PNODE_MASTER" DIR="$DIR_PM" MAX_NUM_SEQS=32 WEIGHTS="$WEIGHTS" DRAFT="$DRAFT" bash "$HARNESS" start base perf || return 1
  log "start hybrid perf (c1) on $PNODE_WORKER dir=$DIR_PW"
  sudo env POD="$PNODE_WORKER" DIR="$DIR_PW" MAX_NUM_SEQS=32 WEIGHTS="$WEIGHTS" DRAFT="$DRAFT" bash "$HARNESS" start hybrid perf || return 1
  log "start base perf (c100) on $DNODE_MASTER dir=$DIR_DM"
  sudo env POD="$DNODE_MASTER" DIR="$DIR_DM" MAX_NUM_SEQS=32 WEIGHTS="$WEIGHTS" DRAFT="$DRAFT" bash "$HARNESS" start base perf || return 1
  log "start hybrid perf (c100) on $DNODE_WORKER dir=$DIR_DW"
  sudo env POD="$DNODE_WORKER" DIR="$DIR_DW" MAX_NUM_SEQS=32 WEIGHTS="$WEIGHTS" DRAFT="$DRAFT" bash "$HARNESS" start hybrid perf || return 1
}

ready_all() {
  local pod dir engine_log
  for pair in "$PNODE_MASTER:$DIR_PM" "$PNODE_WORKER:$DIR_PW" "$DNODE_MASTER:$DIR_DM" "$DNODE_WORKER:$DIR_DW"; do
    pod="${pair%%:*}"; dir="${pair#*:}"
    log "wait ready pod=$pod dir=$dir"
    if ! sudo env POD="$pod" DIR="$dir" bash "$HARNESS" ready; then
      engine_log="$(ls -1t "$dir"/logs/engine_*_perf.log 2>/dev/null | head -1 || true)"
      log "[ERR] ready failed pod=$pod; tail $engine_log"
      [[ -n "$engine_log" ]] && sudo tail -n 80 "$engine_log"
      return 1
    fi
  done
}

run_replay() {
  local pod="$1" dir="$2" tag="$3" conc="$4" ip tdir logf
  ip="$(sudo kubectl get pod -n "$NS" "$pod" -o jsonpath='{.status.podIP}' 2>/dev/null)"
  [[ -n "$ip" ]] || { log "[ERR] no pod IP pod=$pod"; return 1; }
  tdir="$dir/runs/$tag"
  logf="$dir/logs/replay_${tag}.log"
  mkdir -p "$tdir"
  rm -f "$tdir/replay_ta.jsonl" "$tdir/config_ta.json" "$tdir"/metrics_ta_*.log
  # Pre-seed the fixed-timestamp test.py so reruns never fall back to an old copy.
  cp "$FIXED_TEST" "$tdir/test.py"
  log "replay pod=$pod ip=$ip dir=$dir tag=$tag conc=$conc"
  sudo env \
    SERVICE_URL="http://$ip:8010" \
    PREFLIGHT_URL="http://$ip:8010" \
    METRICS_URLS="http://$ip:8010" \
    MODEL=TeleChat3-285B \
    DATASET= \
    ONLY=ta \
    TA_SRC="$MERGED" \
    CONCURRENT="$conc" \
    TEMPERATURE=0.8 \
    TIMEOUT=1800 \
    PAYLOAD_MAX_TOKENS=2048 \
    LIMIT=160 \
    RUN_TAG="$tag" \
    TATEST_DIR="$tdir" \
    TEST_PY_SRC="$FIXED_TEST" \
    bash "$REPLAY" > "$logf" 2>&1
}

replay_all() {
  local p1 p2 p3 p4 r1 r2 r3 r4
  run_replay "$PNODE_MASTER" "$DIR_PM" "$TAG_BASE_C1" 1 & p1=$!
  run_replay "$PNODE_WORKER" "$DIR_PW" "$TAG_HYBRID_C1" 1 & p2=$!
  run_replay "$DNODE_MASTER" "$DIR_DM" "$TAG_BASE_C100" 100 & p3=$!
  run_replay "$DNODE_WORKER" "$DIR_DW" "$TAG_HYBRID_C100" 100 & p4=$!
  wait "$p1"; r1=$?
  wait "$p2"; r2=$?
  wait "$p3"; r3=$?
  wait "$p4"; r4=$?
  log "replay exit codes: base_c1=$r1 hybrid_c1=$r2 base_c100=$r3 hybrid_c100=$r4"
  [[ $r1 -eq 0 && $r2 -eq 0 && $r3 -eq 0 && $r4 -eq 0 ]] || return 1
}

summarize() {
  local f
  for f in \
    "$DIR_PM/logs/replay_${TAG_BASE_C1}.log" \
    "$DIR_PW/logs/replay_${TAG_HYBRID_C1}.log" \
    "$DIR_DM/logs/replay_${TAG_BASE_C100}.log" \
    "$DIR_DW/logs/replay_${TAG_HYBRID_C100}.log"; do
    echo "==== $f ===="
    grep -hE 'Δaccepted|per-position' "$f" 2>/dev/null || tail -n 20 "$f" 2>/dev/null || true
  done
  echo "==== reports ===="
  for f in \
    "$DIR_PM"/runs/"$TAG_BASE_C1"/teleagi_benchmark_report_*.md \
    "$DIR_PW"/runs/"$TAG_HYBRID_C1"/teleagi_benchmark_report_*.md \
    "$DIR_DM"/runs/"$TAG_BASE_C100"/teleagi_benchmark_report_*.md \
    "$DIR_DW"/runs/"$TAG_HYBRID_C100"/teleagi_benchmark_report_*.md; do
    [[ -f "$f" ]] || continue
    echo "== $f"
    grep -hE '成功请求数|失败请求数|总耗时|总输出 Tokens 数|打字率 \(Typing Speed\)|OTPS|TTFT' "$f" | head -12
  done
}

status_all() {
  local pod ip
  for pod in "$PNODE_MASTER" "$PNODE_WORKER" "$DNODE_MASTER" "$DNODE_WORKER"; do
    ip="$(sudo kubectl get pod -n "$NS" "$pod" -o jsonpath='{.status.podIP}' 2>/dev/null)"
    echo "== $pod ip=$ip"
    [[ -n "$ip" ]] && curl -s --noproxy '*' -m 3 -o /dev/null -w 'http=%{http_code}\n' "http://$ip:8010/v1/models" || echo "http=no-ip"
  done
}

cmd="${1:-all}"
case "$cmd" in
  all)
    log "===== 4-pod 160 run start (log=$LOG) ====="
    log "WEIGHTS=$WEIGHTS"
    log "DRAFT=$DRAFT"
    ensure_dataset || exit 1
    ensure_fixed_test || exit 1
    log "===== preflight (target/draft config + patches) ====="
    sudo env WEIGHTS="$WEIGHTS" DRAFT="$DRAFT" bash "$HARNESS" preflight || { log "[ERR] preflight failed"; exit 1; }
    log "===== stop old engines ====="
    stop_all
    log "===== deploy patches to 4 pods ====="
    deploy_all || exit 1
    log "===== start 4 engines (engine max_num_seqs default 32) ====="
    start_all || exit 1
    log "===== wait ready ====="
    ready_all || exit 1
    log "===== replay 160 (c1/c100, base/hybrid) in parallel ====="
    replay_all || { summarize; exit 1; }
    summarize
    log "DONE. Stop with: sudo bash $0 stop"
    ;;
  stop)
    stop_all
    ;;
  status)
    status_all
    ;;
  *)
    echo "Usage: sudo bash $0 {all|stop|status}" >&2
    exit 2
    ;;
esac
