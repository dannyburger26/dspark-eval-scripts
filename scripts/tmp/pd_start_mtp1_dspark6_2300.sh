#!/usr/bin/env bash
# 285B MTP1+DSpark6 2P1D PD 部署 + 2300 全量回放。
#
# 关键约束：
#   - 原工程 W_SRC 只读，所有修改只发生在副本 W。
#   - 当前 4 pod 的 workingDir 钉在原工程，必须按副本 W 路径重建 pod。
#   - P/D 两侧都注入 additional_config.mtp1_dspark6={}，草稿统一为 DRAFT。
#   - D 侧 cudagraph_mode=NONE、去 --async-scheduling；关闭 per-group KV pools。
#   - 4 pod 代码 = 容器基线 006059699/0d296ae037 + mtp1_dspark6 patch。
#
# 用法（root）：
#   bash scripts/tmp/pd_start_mtp1_dspark6_2300.sh prepare     # 只复制/修补 W 副本并打印检查
#   bash scripts/tmp/pd_start_mtp1_dspark6_2300.sh all         # prepare+重建 pod+deploy+start+smoke+2300
#   bash scripts/tmp/pd_start_mtp1_dspark6_2300.sh stop        # 只停 PD（副本 vllm.sh/proxy.sh）
set -uo pipefail

if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then
  echo "[ERR] run as root: sudo bash $0 ${1:-prepare}" >&2
  exit 1
fi

NS="${NS:-lql}"
REPO="${REPO:-/hpfs/huawei/yfb/dspark-eval-scripts}"
HARNESS="${HARNESS:-$REPO/scripts/tmp/mtp1_dspark6_285b_test.sh}"
REPLAY="${REPLAY:-$REPO/scripts/exp/tatest_pod_replay.sh}"
ACJOB_DIR="${ACJOB_DIR:-/hpfs/huawei/yfb/ascend-acjob}"
IMG="${IMG:-taphub.ai.com/library/vllm-ascend:vllm_v0.35.0_ascend_main_v2}"
POD_TAG="${POD_TAG:-mtp-nocache}"

W_SRC="${W_SRC:-/hpfs/huawei/yfb/indexshare_TeleChat4-285B-4node-2P1D-1M-cmp-dspark}"
W="${W:-/hpfs/huawei/yfb/indexshare_TeleChat4-285B-4node-2P1D-1M-cmp-dmtp}"
OUT_ROOT="${OUT_ROOT:-/hpfs/huawei/yfb/mtp1-dspark6-285b/pd}"
DRAFT="${DRAFT:-/hpfs/huawei/xxd/train/weights/weights-285b-128k-gqa-swa-think-xuxun-1221/checkpoints/checkpoint_best}"
WEIGHTS="${WEIGHTS:-/hpfs/nlp/yangzhihao/ckpts/Xing4_0-285B/285b_dsa_indexshare_id1_s2_mtpshare5_mtpindex_kv_share_1m_8_261207_5000_hf}"
SRC_TEST="${SRC_TEST:-/hpfs/huawei/lzx/dspark-train/infer/eval-for-test/285b/dspark/ta-test/test.py}"
FIXED_TEST="${FIXED_TEST:-$REPO/scripts/tmp/test_fixed_ts.py}"

PNODE_MASTER="${PNODE_MASTER:-tele-4nodes-1m-pnode-yfb-${POD_TAG}-master-0}"
PNODE_WORKER="${PNODE_WORKER:-tele-4nodes-1m-pnode-yfb-${POD_TAG}-worker-0}"
DNODE_MASTER="${DNODE_MASTER:-tele-4nodes-1m-dnode-yfb-${POD_TAG}-master-0}"
DNODE_WORKER="${DNODE_WORKER:-tele-4nodes-1m-dnode-yfb-${POD_TAG}-worker-0}"
ALL_PODS=("$PNODE_MASTER" "$PNODE_WORKER" "$DNODE_MASTER" "$DNODE_WORKER")

mkdir -p "$OUT_ROOT/logs" "$OUT_ROOT/runs"
LOG="$OUT_ROOT/logs/pd_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
log() { echo "[$(date '+%F %T')] $*"; }

pod_ip() { sudo kubectl get pod -n "$NS" "$1" -o jsonpath='{.status.podIP}' 2>/dev/null; }

check_args() {
  [[ "$W" != "$W_SRC" ]] || { log "[ERR] W must differ from W_SRC (never modify the original template)"; return 1; }
  [[ -d "$W_SRC" && -f "$W_SRC/vllm.sh" ]] || { log "[ERR] W_SRC invalid: $W_SRC"; return 1; }
  [[ -d "$DRAFT" && -f "$DRAFT/config.json" ]] || { log "[ERR] DRAFT invalid: $DRAFT"; return 1; }
  [[ -d "$WEIGHTS" ]] || { log "[ERR] WEIGHTS invalid: $WEIGHTS"; return 1; }
}

prepare_w() {
  check_args || return 1
  log "copy W_SRC -> W: $W_SRC -> $W"
  if command -v rsync >/dev/null 2>&1; then
    rsync -a --delete --exclude 'vllm_profile' "$W_SRC/" "$W/"
  else
    rm -rf "$W"
    cp -a "$W_SRC" "$W"
    rm -rf "$W/pnode/vllm_profile" "$W/dnode/vllm_profile"
  fi
  # 副本内原工程绝对路径改写为副本路径
  grep -rl "$W_SRC" "$W" --include='*.sh' 2>/dev/null | while IFS= read -r f; do
    [[ -n "$f" ]] && sed -i "s#$W_SRC#$W#g" "$f"
  done || true
  # 清理从原工程带过来的旧 master ip / rank 锁，避免新引擎 slave 读到旧 IP
  rm -f "$W"/pnode/master*.ip "$W"/pnode/*rank.lock* "$W"/dnode/master*.ip "$W"/dnode/*rank.lock* 2>/dev/null || true

  python3 - "$W" "$DRAFT" <<'PY'
import json
import re
import sys

w, draft = sys.argv[1:3]


def patch_json_arg(text, flag, fn, required=True):
    m = re.search(re.escape(flag) + r"\s+'([^']*)'", text)
    if not m:
        if required:
            raise SystemExit(f"[ERR] {flag} quoted JSON not found")
        return text
    try:
        cfg = json.loads(m.group(1))
    except Exception as exc:
        raise SystemExit(f"[ERR] {flag} JSON parse failed: {exc}")
    fn(cfg)
    return text[: m.start(1)] + json.dumps(cfg, ensure_ascii=False, separators=(", ", ": ")) + text[m.end(1):]


def patch_template(path, is_dnode):
    text = open(path, encoding="utf-8").read()
    if "MooncakeConnectorV1" not in text:
        raise SystemExit(f"[ERR] {path}: MooncakeConnectorV1 not found (SFA RD2H DSpark PD is unsupported)")
    if "SfaRemoteD2HConnector" in text:
        raise SystemExit(f"[ERR] {path}: SfaRemoteD2HConnector found (unsupported by hybrid port)")

    def spec(cfg):
        cfg["method"] = "dspark"
        cfg["num_speculative_tokens"] = 7
        cfg["draft_decode_context_parallel_size"] = 1
        cfg["model"] = draft
        cfg["draft_sample_method"] = "greedy"
        cfg["rejection_sample_method"] = "standard"
        cfg["draft_enable_eplb"] = False
        cfg.pop("index_share_for_mtp_iteration", None)
        cfg.pop("dspark_draft_topk", None)
        cfg.pop("enable_adaptive_verification", None)

    def add(cfg):
        cfg["mtp1_dspark6"] = {}

    text = patch_json_arg(text, "--speculative-config", spec)
    text = patch_json_arg(text, "--additional-config", add)

    if is_dnode:
        # hybrid 强制 cudagraph_mode=NONE，且先关闭 async-scheduling
        text = patch_json_arg(
            text,
            "--compilation-config",
            lambda c: (c.__setitem__("cudagraph_mode", "NONE"), c.pop("cudagraph_capture_sizes", None)),
            required=False,
        )
        if "--compilation-config" not in text:
            text = re.sub(
                r"(?m)^(\s*)(--speculative-config\s+)",
                r"\1--compilation-config '{\"cudagraph_mode\": \"NONE\"}' \\\n\1\2",
                text,
                count=1,
            )
        text = re.sub(r"(?m)^\s*--async-scheduling\s*\\\s*\n", "", text)
        text = text.replace(" --async-scheduling", "")
    else:
        if "--enforce-eager" not in text:
            text = re.sub(
                r"(?m)^(\s*)(--speculative-config\s+)",
                r"\1--enforce-eager \\\n\1\2",
                text,
                count=1,
            )
    open(path, "w", encoding="utf-8").write(text)


for rel, is_d in (("pnode/run_dp_template.sh", False), ("dnode/run_dp_template.sh", True)):
    patch_template(f"{w}/{rel}", is_d)

# vllm.sh：去掉 per-group KV pools 相关 env，保留 FUSE_SFA_DCP=1
vllm_sh = f"{w}/vllm.sh"
text = open(vllm_sh, encoding="utf-8").read()
text = re.sub(r"\s*VLLM_PER_GROUP_KV_POOLS[A-Z_]*=\S+", "", text)
open(vllm_sh, "w", encoding="utf-8").write(text)
print("[ok] patched pnode/dnode templates and vllm.sh")
PY
  log "===== patched key lines ====="
  grep -nE 'speculative-config|additional-config|compilation-config|async-scheduling|enforce-eager' "$W/pnode/run_dp_template.sh" "$W/dnode/run_dp_template.sh" | sed 's/^/  /'
  log "===== vllm.sh env lines ====="
  grep -nE 'VLLM_ASCEND_FUSE_SFA_DCP_METADATA|VLLM_PER_GROUP_KV_POOLS|kubectl exec' "$W/vllm.sh" | sed 's/^/  /'
}

ensure_fixed_test() {
  if [[ ! -f "$FIXED_TEST" ]]; then
    mkdir -p "$(dirname "$FIXED_TEST")"
    cp "$SRC_TEST" "$FIXED_TEST"
    sed -i 's/^_timestamp_prefix = .*/_timestamp_prefix = "[2026-12-29 00:00:00] "/' "$FIXED_TEST"
  fi
  grep -q '^_timestamp_prefix = "\[2026-12-29 00:00:00\] "' "$FIXED_TEST" || {
    cp "$SRC_TEST" "$FIXED_TEST"
    sed -i 's/^_timestamp_prefix = .*/_timestamp_prefix = "[2026-12-29 00:00:00] "/' "$FIXED_TEST"
  }
}

stop_single_node_engines() {
  local pair pod dir
  for pair in \
    "$PNODE_MASTER:/hpfs/huawei/yfb/mtp1-dspark6-285b" \
    "$PNODE_MASTER:/hpfs/huawei/yfb/mtp1-dspark6-285b/pnode-master" \
    "$PNODE_WORKER:/hpfs/huawei/yfb/mtp1-dspark6-285b/pnode-worker" \
    "$DNODE_MASTER:/hpfs/huawei/yfb/mtp1-dspark6-285b/dnode-master" \
    "$DNODE_WORKER:/hpfs/huawei/yfb/mtp1-dspark6-285b/dnode-worker"; do
    pod="${pair%%:*}"; dir="${pair#*:}"
    log "stop single-node pod=$pod dir=$dir"
    sudo env POD="$pod" DIR="$dir" bash "$HARNESS" stop || log "[warn] stop nonzero pod=$pod dir=$dir"
  done
}

recreate_pods() {
  log "delete acjobs pnode/dnode"
  (cd "$ACJOB_DIR" && ./acjob.sh delete -n "tele-4nodes-1m-pnode-yfb-${POD_TAG}" -k "sudo kubectl") || true
  (cd "$ACJOB_DIR" && ./acjob.sh delete -n "tele-4nodes-1m-dnode-yfb-${POD_TAG}" -k "sudo kubectl") || true
  for i in $(seq 1 60); do
    n=$(sudo kubectl get pods -n "$NS" -o name 2>/dev/null | grep -- "-yfb-${POD_TAG}-" | wc -l)
    [[ "$n" -eq 0 ]] && break
    sleep 5
  done
  log "create acjobs with workingDir under $W"
  (cd "$ACJOB_DIR" && ACJOB_WORKING_DIR_MASTER="$W/pnode" ACJOB_WORKING_DIR_WORKER="$W/pnode" ./acjob.sh create -w 1 -b 32 -a 2 -n "tele-4nodes-1m-pnode-yfb-${POD_TAG}" -i "$IMG" -k "sudo kubectl") || return 1
  (cd "$ACJOB_DIR" && ACJOB_WORKING_DIR_MASTER="$W/dnode" ACJOB_WORKING_DIR_WORKER="$W/dnode" ./acjob.sh create -w 1 -b 32 -a 2 -n "tele-4nodes-1m-dnode-yfb-${POD_TAG}" -i "$IMG" -k "sudo kubectl") || return 1
  for i in $(seq 1 120); do
    ok=0
    for p in "${ALL_PODS[@]}"; do
      [[ "$(sudo kubectl get pod -n "$NS" "$p" -o jsonpath='{.status.phase}' 2>/dev/null)" == "Running" ]] && ok=$((ok+1))
    done
    [[ "$ok" -eq 4 ]] && { log "[ok] 4 pods Running"; break; }
    [[ $((i % 6)) -eq 0 ]] && log "waiting pods Running: $ok/4"
    sleep 10
  done
  [[ "$ok" -eq 4 ]] || { log "[ERR] pods not Running"; return 1; }
  for p in "${ALL_PODS[@]}"; do log "pod $p ip=$(pod_ip "$p") workingDir=$(sudo kubectl get pod -n "$NS" "$p" -o jsonpath='{.spec.containers[0].workingDir}')"; done
}

deploy_patches() {
  local pod
  for pod in "${ALL_PODS[@]}"; do
    log "deploy hybrid patch pod=$pod"
    sudo env POD="$pod" DIR="$OUT_ROOT/deploy/$pod" bash "$HARNESS" deploy || return 1
    sudo kubectl exec -n "$NS" "$pod" -- test -f /vllm-workspace/vllm-ascend/vllm_ascend/worker/v2/spec_decode/mtp1_dspark6.py \
      || { log "[ERR] mtp1_dspark6.py missing in $pod"; return 1; }
  done
}

start_pd() {
  log "start PD via $W/vllm.sh"
  touch "$OUT_ROOT/pd_start.marker"
  (cd "$W" && yes y | bash vllm.sh start) >> "$OUT_ROOT/logs/vllm_start.log" 2>&1 || { log "[ERR] vllm.sh start failed"; return 1; }
  local ready=0 i ok ip
  for i in $(seq 1 90); do
    ok=0
    for p in "${ALL_PODS[@]}"; do
      ip="$(pod_ip "$p")"
      [[ -n "$ip" && "$(curl -s --noproxy '*' -m 3 -o /dev/null -w '%{http_code}' "http://$ip:7100/v1/models" 2>/dev/null)" == "200" ]] && ok=$((ok+1))
    done
    [[ "$ok" -eq 4 ]] && { log "[ok] 7100 ready 4/4"; ready=1; break; }
    [[ $((i % 6)) -eq 0 ]] && log "7100 ready $ok/4 ..."
    sleep 30
  done
  [[ "$ready" -eq 1 ]] || { log "[ERR] 7100 not ready"; tail -n 80 "$W"/pnode/*.log 2>/dev/null | tail -80; return 1; }
  local f n_p n_d
  mapfile -t p_logs < <(find "$W/pnode" -maxdepth 1 -name '*.log' -newer "$OUT_ROOT/pd_start.marker" 2>/dev/null)
  mapfile -t d_logs < <(find "$W/dnode" -maxdepth 1 -name '*.log' -newer "$OUT_ROOT/pd_start.marker" 2>/dev/null)
  n_p=0; n_d=0
  for f in "${p_logs[@]}"; do
    grep -aq 'MTP1+DSpark6 configured' "$f" && grep -aq 'Hybrid KV groups' "$f" && n_p=$((n_p+1))
    grep -aq 'Per-group KV pools enabled' "$f" && { log "[ERR] per-group still enabled in $f"; return 1; }
  done
  for f in "${d_logs[@]}"; do
    grep -aq 'MTP1+DSpark6 configured' "$f" && grep -aq 'Hybrid KV groups' "$f" && n_d=$((n_d+1))
    grep -aq 'Per-group KV pools enabled' "$f" && { log "[ERR] per-group still enabled in $f"; return 1; }
  done
  log "P logs configured+Hybrid=$n_p/${#p_logs[@]}; D logs configured+Hybrid=$n_d/${#d_logs[@]}"
  [[ "$n_p" -ge 2 && "$n_d" -ge 2 ]] || { log "[ERR] hybrid not configured on all P/D pods"; for f in "${p_logs[@]}" "${d_logs[@]}"; do echo "== $f"; tail -n 30 "$f"; done; return 1; }
  log "[ok] P/D logs show MTP1+DSpark6 configured + Hybrid KV groups, no per-group"
  (cd "$W" && yes y | bash proxy.sh start) >> "$OUT_ROOT/logs/proxy_start.log" 2>&1 || { log "[ERR] proxy.sh start failed"; return 1; }
  sleep 5
  local pip
  pip="$(pod_ip "$PNODE_MASTER")"
  log "proxy on http://$pip:8000 -> $(curl -s --noproxy '*' -m 5 -o /dev/null -w '%{http_code}' "http://$pip:8000/healthcheck" 2>/dev/null)"
}

run_replay() {
  local tag="$1" limit="$2" conc="$3" temp="$4" max_tokens="$5" timeout="$6" dataset="${7:-79dw4_full}"
  local pip dmip dwip tdir logf
  pip="$(pod_ip "$PNODE_MASTER")"
  dmip="$(pod_ip "$DNODE_MASTER")"
  dwip="$(pod_ip "$DNODE_WORKER")"
  tdir="$OUT_ROOT/runs/$tag"
  logf="$OUT_ROOT/logs/replay_${tag}.log"
  mkdir -p "$tdir"
  cp "$FIXED_TEST" "$tdir/test.py"
  log "replay tag=$tag dataset=$dataset limit=$limit conc=$conc temp=$temp max_tokens=$max_tokens timeout=$timeout P=$pip D=$dmip,$dwip"
  env SERVICE_URL="http://$pip:8000" PREFLIGHT_URL="http://$pip:7100" METRICS_URLS="http://$dmip:7100,http://$dwip:7100" \
    MODEL=TeleChat3-285B DATASET="$dataset" LIMIT="$limit" CONCURRENT="$conc" TEMPERATURE="$temp" TIMEOUT="$timeout" \
    PAYLOAD_MAX_TOKENS="$max_tokens" RUN_TAG="$tag" TATEST_DIR="$tdir" TEST_PY_SRC="$FIXED_TEST" \
    bash "$REPLAY" 2>&1 | tee "$logf"
}

cmd="${1:-prepare}"
case "$cmd" in
  prepare)
    prepare_w
    ;;
  all)
    log "===== PD hybrid 2300 start (log=$LOG) ====="
    log "DRAFT=$DRAFT"
    log "W=$W"
    prepare_w || exit 1
    ensure_fixed_test || exit 1
    log "===== stop single-node engines ====="
    stop_single_node_engines
    log "===== recreate pods with W workingDir ====="
    recreate_pods || exit 1
    log "===== deploy hybrid patches ====="
    deploy_patches || exit 1
    log "===== start PD ====="
    start_pd || exit 1
    log "===== smoke (2 prompts, conc1, temp0, max_tokens64) ====="
    run_replay pd_smoke 2 1 0 64 600 en || exit 1
    grep -Raq 'MTP1+DSpark6 active' "$W"/dnode/*.log || { log "[ERR] no MTP1+DSpark6 active in D logs after smoke"; exit 1; }
    log "===== full 2300 replay (conc100, temp0.8) ====="
    run_replay hybrid_pd_2300_1221 2300 100 0.8 65536 1800 || exit 1
    log "DONE. PD remains running."
    ;;
  stop)
    (cd "$W" && yes y | bash proxy.sh stop) || true
    (cd "$W" && yes y | bash vllm.sh stop) || true
    ;;
  *)
    echo "Usage: sudo bash $0 {prepare|all|stop}" >&2
    exit 2
    ;;
esac
