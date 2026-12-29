#!/usr/bin/env bash
# 285B MTP1+DSpark6 2P1D PD 双臂部署 + 100/2300 回放。
#
# 约束：
#   - 不删除、不重建 pod，继续用现有 4 台 mtp-nocache pod。
#   - 原工程 W_SRC 只读；base/hybrid 各用一份副本 W，所有日志/产物落在副本。
#   - 双臂草稿统一为 1221 checkpoint_best；P/D 都保留原 per-group + FUSE 开关。
#   - baseline: vllm-ascend 5af2620a + vllm 678841e064，纯 DSpark。
#   - hybrid:   vllm-ascend 2e0ae7b1d + vllm 6952cbc84e，MTP1+DSpark6，
#               P/D additional_config 都加 mtp1_dspark6={}，D 侧 FULL_DECODE_ONLY 图优化。
#
# 用法（root）：
#   bash scripts/tmp/pd_start_mtp1_dspark6_2300.sh prepare
#   bash scripts/tmp/pd_start_mtp1_dspark6_2300.sh deploy base|hybrid
#   bash scripts/tmp/pd_start_mtp1_dspark6_2300.sh start  base|hybrid
#   bash scripts/tmp/pd_start_mtp1_dspark6_2300.sh test100 base|hybrid
#   bash scripts/tmp/pd_start_mtp1_dspark6_2300.sh test2300 base|hybrid
#   bash scripts/tmp/pd_start_mtp1_dspark6_2300.sh all100 base|hybrid
#   bash scripts/tmp/pd_start_mtp1_dspark6_2300.sh all2300 base|hybrid
#   bash scripts/tmp/pd_start_mtp1_dspark6_2300.sh stop
#   bash scripts/tmp/pd_start_mtp1_dspark6_2300.sh status
set -uo pipefail

if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then
  echo "[ERR] run as root: sudo bash $0 ${1:-prepare}" >&2
  exit 1
fi

NS="${NS:-lql}"
REPO="${REPO:-/hpfs/huawei/yfb/dspark-eval-scripts}"
HARNESS="${HARNESS:-$REPO/scripts/tmp/mtp1_dspark6_285b_test.sh}"
REPLAY="${REPLAY:-$REPO/scripts/exp/tatest_pod_replay.sh}"
PROXY_URL="${PROXY_URL:-http://10.127.45.129:3128}"

W_SRC="${W_SRC:-/hpfs/huawei/yfb/indexshare_TeleChat4-285B-4node-2P1D-1M-cmp-dspark}"
W_BASE="${W_BASE:-/hpfs/huawei/yfb/indexshare_TeleChat4-285B-4node-2P1D-1M-cmp-5af-base}"
W_HYBRID="${W_HYBRID:-/hpfs/huawei/yfb/indexshare_TeleChat4-285B-4node-2P1D-1M-cmp-5af-hybrid}"
OUT_ROOT="${OUT_ROOT:-/hpfs/huawei/yfb/mtp1-dspark6-285b/pd}"
DRAFT="${DRAFT:-/hpfs/huawei/xxd/train/weights/weights-285b-128k-gqa-swa-think-xuxun-1221/checkpoints/checkpoint_best}"
WEIGHTS="${WEIGHTS:-/hpfs/nlp/yangzhihao/ckpts/Xing4_0-285B/285b_dsa_indexshare_id1_s2_mtpshare5_mtpindex_kv_share_1m_8_261207_5000_hf}"
FIXED_TEST="${FIXED_TEST:-$REPO/scripts/tmp/test_fixed_ts.py}"
SRC_TEST="${SRC_TEST:-/hpfs/huawei/lzx/dspark-train/infer/eval-for-test/285b/dspark/ta-test/test.py}"

VA_BASE="5af2620a257746abccda1870b80802ed6eb4e92a"
VA_HYBRID="13dfcd07d0a9a0fa55af7e43fc69a4557f5e3849"
VL_BASE="678841e0647a8d64a1402bbb3e5b6c2588ddb8da"
VL_HYBRID="6952cbc84e6e9209a0b4f7c45d78b398a7da18ca"
VA_BASE_BRANCH="feat/per-group-kv-pools-generic"
VL_BASE_BRANCH="feat/per-group-kv-pools-generic"
HYBRID_BRANCH="feat/mtp1-dspark6-285b-5af"

POD_TAG="${POD_TAG:-mtp-nocache}"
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
w_for_arm() { [[ "$1" == base ]] && echo "$W_BASE" || echo "$W_HYBRID"; }
start_marker() { echo "$OUT_ROOT/start_$1.marker"; }

check_args() {
  [[ "$W_BASE" != "$W_SRC" && "$W_HYBRID" != "$W_SRC" ]] || { log "[ERR] W copies must differ from W_SRC"; return 1; }
  [[ -d "$W_SRC" && -f "$W_SRC/vllm.sh" ]] || { log "[ERR] W_SRC invalid: $W_SRC"; return 1; }
  [[ -d "$DRAFT" && -f "$DRAFT/config.json" ]] || { log "[ERR] DRAFT invalid: $DRAFT"; return 1; }
  [[ -d "$WEIGHTS" ]] || { log "[ERR] WEIGHTS invalid: $WEIGHTS"; return 1; }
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

prepare_w_arm() {
  local arm="$1" W
  W="$(w_for_arm "$arm")"
  check_args || return 1
  log "===== prepare $arm: $W_SRC -> $W ====="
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
  rm -f "$W"/pnode/master*.ip "$W"/pnode/*rank.lock* "$W"/dnode/master*.ip "$W"/dnode/*rank.lock* 2>/dev/null || true

  python3 - "$W" "$DRAFT" "$arm" <<'PY'
import json
import os
import re
import sys

w, draft, arm = sys.argv[1:4]
is_hybrid = arm == "hybrid"
DEFAULT_CAPTURE_SIZES = [7, 8, 14, 16, 21, 24, 28, 32, 35, 42, 48, 56, 64, 70, 96, 98, 128, 133, 192, 196, 256, 259, 385, 448, 512]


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
        if not is_hybrid and os.environ.get("BASE_DSPARK_EAGER", "").lower() in ("1", "true", "yes", "on"):
            cfg["enforce_eager"] = True
        cfg["method"] = "dspark"
        cfg["num_speculative_tokens"] = 7
        cfg["draft_decode_context_parallel_size"] = 1
        cfg["model"] = draft
        cfg["draft_sample_method"] = "greedy"
        cfg["rejection_sample_method"] = "standard"
        cfg["draft_enable_eplb"] = False
        for key in ("index_share_for_mtp_iteration", "dspark_draft_topk", "enable_adaptive_verification"):
            cfg.pop(key, None)

    def add(cfg):
        if is_hybrid:
            opts = {}
            for key, env in (("dspark_cudagraph", "DSPARK_CUDAGRAPH"), ("mtp_cudagraph", "MTP_CUDAGRAPH")):
                val = os.environ.get(env)
                if val is not None and val != "":
                    opts[key] = val.strip().lower() in ("1", "true", "yes", "on")
            cfg["mtp1_dspark6"] = opts
        else:
            cfg.pop("mtp1_dspark6", None)

    def comp(cfg):
        # 双臂都保持原 W 的 D 侧图优化配置；hybrid 代码已适配 FULL_DECODE_ONLY。
        cfg["cudagraph_mode"] = "FULL_DECODE_ONLY"
        cfg.setdefault("cudagraph_capture_sizes", DEFAULT_CAPTURE_SIZES)

    text = patch_json_arg(text, "--speculative-config", spec)
    text = patch_json_arg(text, "--additional-config", add)
    if is_dnode:
        text = patch_json_arg(text, "--compilation-config", comp)
        # 保留 --async-scheduling（原 W 配置，双臂一致）
    else:
        if "--enforce-eager" not in text:
            text = re.sub(
                r"(?m)^(\s*)(--speculative-config\s+)",
                r"\1--enforce-eager \\\n\1\2",
                text,
                count=1,
            )
    # 直接写进真正启动 vllm serve 的模板：不依赖 vllm.sh 的 kubectl exec
    # export 是否被继承；使用 :- 默认值，仍允许外部显式覆盖为 0/其他值。
    env_exports = (
        'export VLLM_ASCEND_FUSE_SFA_DCP_METADATA="${VLLM_ASCEND_FUSE_SFA_DCP_METADATA:-1}"\n'
        'export VLLM_PER_GROUP_KV_POOLS="${VLLM_PER_GROUP_KV_POOLS:-1}"\n'
        'export VLLM_PER_GROUP_KV_POOLS_PROMPT_LEN="${VLLM_PER_GROUP_KV_POOLS_PROMPT_LEN:-65536}"\n'
        'export VLLM_PER_GROUP_KV_POOLS_DEMAND_SCALE="${VLLM_PER_GROUP_KV_POOLS_DEMAND_SCALE:-0.5}"\n'
    )
    if "VLLM_ASCEND_FUSE_SFA_DCP_METADATA" not in text:
        text, n = re.subn(
            r"(?m)^(\s*)nohup vllm serve",
            lambda m: env_exports + m.group(1) + "nohup vllm serve",
            text,
            count=1,
        )
        if n != 1:
            raise SystemExit(f"[ERR] {path}: nohup vllm serve anchor not found for env exports")
    open(path, "w", encoding="utf-8").write(text)


for rel, is_d in (("pnode/run_dp_template.sh", False), ("dnode/run_dp_template.sh", True)):
    patch_template(f"{w}/{rel}", is_d)

vllm_sh = f"{w}/vllm.sh"
text = open(vllm_sh, encoding="utf-8").read()
if "VLLM_PER_GROUP_KV_POOLS=1" not in text:
    raise SystemExit(f"[ERR] {vllm_sh}: VLLM_PER_GROUP_KV_POOLS=1 missing; refusing to silently change env")
if "VLLM_ASCEND_FUSE_SFA_DCP_METADATA=1" not in text:
    raise SystemExit(f"[ERR] {vllm_sh}: VLLM_ASCEND_FUSE_SFA_DCP_METADATA=1 missing; refusing to silently change env")
print(f"[ok] prepared {arm}: W={w} hybrid={is_hybrid}")
PY
  log "===== $arm patched key lines ====="
  grep -nE 'speculative-config|additional-config|compilation-config|async-scheduling|enforce-eager|VLLM_ASCEND_FUSE_SFA_DCP_METADATA|VLLM_PER_GROUP_KV_POOLS' "$W/pnode/run_dp_template.sh" "$W/dnode/run_dp_template.sh" | sed 's/^/  /'
  log "===== $arm vllm.sh env lines ====="
  grep -nE 'VLLM_ASCEND_FUSE_SFA_DCP_METADATA|VLLM_PER_GROUP_KV_POOLS|kubectl exec' "$W/vllm.sh" | sed 's/^/  /'
}

prepare_all() {
  prepare_w_arm base || return 1
  prepare_w_arm hybrid || return 1
}

single_node_active() {
  local pod
  for pod in "${ALL_PODS[@]}"; do
    sudo kubectl exec -n "$NS" "$pod" -- bash -lc "ps -eo args | grep '[v]llm serve' | grep -q 'port 8010'" 2>/dev/null && return 0
  done
  return 1
}

any_vllm_workers() {
  local pod
  for pod in "${ALL_PODS[@]}"; do
    sudo kubectl exec -n "$NS" "$pod" -- bash -lc "ps -eo args | grep -E '[v]llm serve|[E]ngineCore|[V]LLM::|[D]PCoordinator' | grep -v defunct | head -1" 2>/dev/null | grep -q . && return 0
  done
  return 1
}

stop_single_node_engines() {
  if ! single_node_active; then
    if any_vllm_workers; then
      log "[ERR] residual vLLM workers present but no port-8010 vllm serve; inspect PIDs before starting PD"
      return 1
    fi
    log "[info] no single-node port-8010 engine"
    return 0
  fi
  local pod i alive
  for pod in "${ALL_PODS[@]}"; do
    log "stop single-node port-8010 engines pod=$pod (exact vllm-serve PIDs)"
    sudo kubectl exec -n "$NS" "$pod" -- bash -lc '
      pids=""
      for p in /proc/[0-9]*; do
        pid="${p#/proc/}"
        [ "$pid" = "$$" ] && continue
        args="$(tr "\0" " " < "$p/cmdline" 2>/dev/null || true)"
        case "$args" in
          *"vllm serve"*"--port 8010"*) pids="$pids $pid" ;;
        esac
      done
      if [ -n "$pids" ]; then
        echo "stopping 8010 PIDs:$pids"
        kill -TERM $pids 2>/dev/null || true
      else
        echo "no 8010 vllm serve"
      fi
    ' || log "[warn] exact 8010 stop nonzero pod=$pod"
  done
  for i in $(seq 1 60); do
    any_vllm_workers || { log "[ok] no vLLM workers"; return 0; }
    sleep 5
  done
  log "[ERR] vLLM workers still present after 300s; refusing to start PD"
  return 1
}

stop_pd_engines_for_w() {
  local W="$1" pod
  for pod in "${ALL_PODS[@]}"; do
    log "stop PD engines in pod=$pod W=$W"
    sudo kubectl exec -n "$NS" "$pod" -- env W="$W" bash -lc '
      set -u
      found=""
      for d in "$W/pnode" "$W/dnode"; do
        pids=""
        for p in /proc/[0-9]*; do
          pid="${p#/proc/}"
          cwd="$(readlink "$p/cwd" 2>/dev/null || true)"
          case "$cwd" in
            "$d"|"$d"/*) pids="$pids $pid" ;;
          esac
        done
        if [ -n "$pids" ]; then
          echo "stopping PIDs under $d:$pids"
          pids_csv="${pids// /,}"
          pids_csv="${pids_csv#,}"
          ps -o pid,ppid,args -p "$pids_csv" 2>/dev/null | head -20
          kill -TERM $pids 2>/dev/null || true
          found="$found $pids"
        fi
      done
      if [ -n "$found" ]; then
        for i in $(seq 1 60); do
          alive=""
          for d in "$W/pnode" "$W/dnode"; do
            for p in /proc/[0-9]*; do
              pid="${p#/proc/}"
              cwd="$(readlink "$p/cwd" 2>/dev/null || true)"
              case "$cwd" in "$d"|"$d"/*) alive="$alive $pid" ;; esac
            done
          done
          [ -z "$alive" ] && break
          sleep 5
        done
        if [ -n "$alive" ]; then
          echo "force stopping remaining PIDs:$alive"
          kill -KILL $alive 2>/dev/null || true
        fi
      else
        echo "no matching processes"
      fi
    ' || log "[warn] stop PD nonzero pod=$pod W=$W"
  done
}

stop_pd_all() {
  stop_pd_engines_for_w "$W_BASE"
  stop_pd_engines_for_w "$W_HYBRID"
  stop_proxy_exact
}

stop_proxy_exact() {
  # 只停 P master pod 内命令行明确是负载均衡 proxy 的进程，按 PID 精确终止。
  log "stop proxy in pod=$PNODE_MASTER (exact PIDs)"
  sudo kubectl exec -n "$NS" "$PNODE_MASTER" -- bash -lc '
    pids=""
    for p in /proc/[0-9]*; do
      pid="${p#/proc/}"
      [ "$pid" = "$$" ] && continue
      args="$(tr "\0" " " < "$p/cmdline" 2>/dev/null || true)"
      case "$args" in
        *python*load_balance_proxy_server_example.py*) pids="$pids $pid" ;;
      esac
    done
    if [ -n "$pids" ]; then
      echo "stopping proxy PIDs:$pids"
      kill -TERM $pids 2>/dev/null || true
      sleep 2
      kill -KILL $pids 2>/dev/null || true
    else
      echo "no proxy process"
    fi
  ' || log "[warn] stop proxy nonzero"
}

checkout_arm() {
  local arm="$1" va_sha va_branch vl_sha vl_branch pod
  if [[ "$arm" == base ]]; then
    va_sha="$VA_BASE"; va_branch="$VA_BASE_BRANCH"; vl_sha="$VL_BASE"; vl_branch="$VL_BASE_BRANCH"
  elif [[ "$arm" == hybrid ]]; then
    va_sha="$VA_HYBRID"; va_branch="$HYBRID_BRANCH"; vl_sha="$VL_HYBRID"; vl_branch="$HYBRID_BRANCH"
  else
    log "[ERR] arm must be base|hybrid"; return 1
  fi
  log "===== checkout $arm: vllm-ascend=$va_sha vllm=$vl_sha ====="
  for pod in "${ALL_PODS[@]}"; do
    log "checkout $arm pod=$pod"
    sudo kubectl exec -n "$NS" "$pod" -- env http_proxy="$PROXY_URL" https_proxy="$PROXY_URL" GIT_TERMINAL_PROMPT=0 \
      VA_SHA="$va_sha" VA_BRANCH="$va_branch" VL_SHA="$vl_sha" VL_BRANCH="$vl_branch" ARM="$arm" bash -lc '
      set -e
      cd /vllm-workspace/vllm-ascend
      rm -f vllm_ascend/worker/v2/spec_decode/mtp1_dspark6.py tests/ut/spec_decode/test_mtp1_dspark6_hybrid.py
      git fetch --no-tags https://github.com/dannyburger26/vllm-ascend.git "$VA_BRANCH" >/dev/null
      git checkout -f "$VA_SHA" >/dev/null
      test "$(git rev-parse HEAD)" = "$VA_SHA"
      git diff --quiet
      git diff --cached --quiet
      cd /vllm-workspace/vllm
      git fetch --no-tags https://github.com/dannyburger26/vllm.git "$VL_BRANCH" >/dev/null
      git checkout -f "$VL_SHA" >/dev/null
      test "$(git rev-parse HEAD)" = "$VL_SHA"
      git diff --quiet
      git diff --cached --quiet
      if [ "$ARM" = hybrid ]; then
        test -f /vllm-workspace/vllm-ascend/vllm_ascend/worker/v2/spec_decode/mtp1_dspark6.py
      else
        test ! -f /vllm-workspace/vllm-ascend/vllm_ascend/worker/v2/spec_decode/mtp1_dspark6.py
      fi
      echo "ascend=$(git -C /vllm-workspace/vllm-ascend log --oneline -1)"
      echo "vllm=$(git -C /vllm-workspace/vllm log --oneline -1)"
    ' || { log "[ERR] checkout failed pod=$pod arm=$arm"; return 1; }
  done
}

start_pd_arm() {
  local arm="$1" W marker pod i ok ip f p_logs=() d_logs=()
  W="$(w_for_arm "$arm")"
  marker="$(start_marker "$arm")"
  [[ -d "$W" && -f "$W/vllm.sh" ]] || { log "[ERR] $W missing; run prepare first"; return 1; }
  ensure_fixed_test || return 1
  log "===== start $arm: W=$W marker=$marker ====="
  stop_pd_all
  stop_single_node_engines || return 1
  for i in $(seq 1 24); do
    local busy=0
    for pod in "${ALL_PODS[@]}"; do
      ip="$(pod_ip "$pod")"
      [[ -n "$ip" && "$(curl -s --noproxy '*' -m 2 -o /dev/null -w '%{http_code}' "http://$ip:7100/v1/models" 2>/dev/null)" == "200" ]] && busy=1
    done
    [[ "$busy" -eq 0 ]] && break
    sleep 5
  done
  if [[ "${busy:-0}" -ne 0 ]]; then
    log "[ERR] port 7100 still serving after stop; refusing to start duplicate engines"
    return 1
  fi
  checkout_arm "$arm" || return 1
  touch "$marker"
  (cd "$W" && set +o pipefail && yes y | bash vllm.sh start) >> "$OUT_ROOT/logs/vllm_start_${arm}.log" 2>&1 \
    || log "[warn] vllm.sh start returned nonzero; engines may still be launching, checking 7100 readiness"
  for i in $(seq 1 90); do
    ok=0
    for pod in "${ALL_PODS[@]}"; do
      ip="$(pod_ip "$pod")"
      [[ -n "$ip" && "$(curl -s --noproxy '*' -m 3 -o /dev/null -w '%{http_code}' "http://$ip:7100/v1/models" 2>/dev/null)" == "200" ]] && ok=$((ok+1))
    done
    [[ "$ok" -eq 4 ]] && { log "[ok] 7100 ready 4/4"; break; }
    [[ $((i % 6)) -eq 0 ]] && log "7100 ready $ok/4 ..."
    sleep 30
  done
  [[ "${ok:-0}" -eq 4 ]] || { log "[ERR] 7100 not ready"; tail -n 80 "$W"/pnode/*.log 2>/dev/null | tail -80; return 1; }

  # 校验日志确实落在副本 W，而不是原工程 W_SRC
  if find "$W_SRC/pnode" "$W_SRC/dnode" -maxdepth 1 -name '*.log' -newer "$marker" 2>/dev/null | grep -q .; then
    log "[ERR] new logs found in W_SRC; start.sh still points to original W (no pod deleted)"; return 1
  fi
  mapfile -t p_logs < <(find "$W/pnode" -maxdepth 1 -name '*.log' -newer "$marker" 2>/dev/null)
  mapfile -t d_logs < <(find "$W/dnode" -maxdepth 1 -name '*.log' -newer "$marker" 2>/dev/null)
  log "new logs: P=${#p_logs[@]} D=${#d_logs[@]}"
  [[ ${#p_logs[@]} -ge 2 && ${#d_logs[@]} -ge 2 ]] || { log "[ERR] not all P/D logs landed in W copy"; find "$W/pnode" "$W/dnode" -maxdepth 1 -name '*.log' | tail -10; return 1; }
  for f in "${p_logs[@]}" "${d_logs[@]}"; do
    grep -aq 'Per-group KV pools enabled' "$f" && log "per-group enabled: $f" || log "[warn] per-group enabled not found: $f"
    if [[ "$arm" == hybrid ]]; then
      grep -aq 'MTP1+DSpark6 configured' "$f" || { log "[ERR] MTP1+DSpark6 configured missing in $f"; tail -n 60 "$f"; return 1; }
      grep -aq 'Hybrid KV groups' "$f" || { log "[ERR] Hybrid KV groups missing in $f"; tail -n 60 "$f"; return 1; }
    else
      grep -aq 'MTP1+DSpark6' "$f" && { log "[ERR] baseline log contains MTP1+DSpark6 in $f"; return 1; } || true
    fi
  done
  log "[ok] $arm logs verified (P/D hybrid config: $arm)"

  (cd "$W" && set +o pipefail && yes y | bash proxy.sh start) >> "$OUT_ROOT/logs/proxy_start_${arm}.log" 2>&1 || { log "[ERR] proxy.sh start failed"; return 1; }
  ip="$(pod_ip "$PNODE_MASTER")"
  for i in $(seq 1 30); do
    [[ "$(curl -s --noproxy '*' -m 3 -o /dev/null -w '%{http_code}' "http://$ip:8000/healthcheck" 2>/dev/null)" == "200" ]] && break
    sleep 5
  done
  log "proxy http://$ip:8000/healthcheck -> $(curl -s --noproxy '*' -m 5 -o /dev/null -w '%{http_code}' "http://$ip:8000/healthcheck" 2>/dev/null)"

  log "===== smoke $arm ====="
  run_replay "$arm" "${arm}_pd_smoke" 2 1 0 64 600 en || return 1
  if [[ "$arm" == hybrid ]]; then
    grep -Raq 'MTP1+DSpark6 active' "$W"/dnode/*.log || { log "[ERR] no MTP1+DSpark6 active in D logs after smoke"; return 1; }
  else
    grep -Raq 'MTP1+DSpark6 active' "$W"/dnode/*.log && { log "[ERR] baseline D log unexpectedly shows MTP1+DSpark6 active"; return 1; } || true
  fi
  log "[ok] $arm service ready and smoke passed"
}

run_replay() {
  local arm="$1" tag="$2" limit="$3" conc="$4" temp="$5" max_tokens="$6" timeout="$7" dataset="${8:-79dw4_full}"
  local pip dmip dwip tdir logf
  pip="$(pod_ip "$PNODE_MASTER")"
  dmip="$(pod_ip "$DNODE_MASTER")"
  dwip="$(pod_ip "$DNODE_WORKER")"
  tdir="$OUT_ROOT/runs/$tag"
  logf="$OUT_ROOT/logs/replay_${tag}.log"
  mkdir -p "$tdir"
  cp "$FIXED_TEST" "$tdir/test.py"
  log "replay arm=$arm tag=$tag dataset=$dataset limit=$limit conc=$conc temp=$temp max_tokens=$max_tokens timeout=$timeout P=$pip D=$dmip,$dwip"
  env SERVICE_URL="http://$pip:8000" PREFLIGHT_URL="http://$pip:7100" METRICS_URLS="http://$dmip:7100,http://$dwip:7100" \
    MODEL=TeleChat3-285B DATASET="$dataset" LIMIT="$limit" CONCURRENT="$conc" TEMPERATURE="$temp" TIMEOUT="$timeout" \
    PAYLOAD_MAX_TOKENS="$max_tokens" RUN_TAG="$tag" TATEST_DIR="$tdir" TEST_PY_SRC="$FIXED_TEST" \
    bash "$REPLAY" 2>&1 | tee "$logf"
  local rc=${PIPESTATUS[0]}
  grep -aE 'Δaccepted|per-position|AL =|失败请求|请求超时' "$logf" | tail -8 || true
  return "$rc"
}

check_service() {
  local arm="$1" pod ip ok=0
  for pod in "${ALL_PODS[@]}"; do
    ip="$(pod_ip "$pod")"
    [[ -n "$ip" && "$(curl -s --noproxy '*' -m 3 -o /dev/null -w '%{http_code}' "http://$ip:7100/v1/models" 2>/dev/null)" == "200" ]] && ok=$((ok+1))
  done
  [[ "$ok" -eq 4 ]] || { log "[ERR] service not ready ($ok/4)"; return 1; }
  ip="$(pod_ip "$PNODE_MASTER")"
  [[ "$(curl -s --noproxy '*' -m 5 -o /dev/null -w '%{http_code}' "http://$ip:8000/healthcheck" 2>/dev/null)" == "200" ]] || { log "[ERR] proxy not ready"; return 1; }
}

test100_arm() {
  local arm="$1"
  check_service "$arm" || return 1
  run_replay "$arm" "${arm}_pd_100_1221" 100 100 0.8 65536 "${TIMEOUT_100:-3600}" 79dw4_full
}

test2300_arm() {
  local arm="$1"
  check_service "$arm" || return 1
  run_replay "$arm" "${arm}_pd_2300_1221" 2300 100 0.8 65536 "${TIMEOUT_2300:-7200}" 79dw4_full
}

status_all() {
  local pod ip
  for pod in "${ALL_PODS[@]}"; do
    ip="$(pod_ip "$pod")"
    log "pod=$pod ip=$ip 7100=$(curl -s --noproxy '*' -m 3 -o /dev/null -w '%{http_code}' "http://$ip:7100/v1/models" 2>/dev/null)"
    sudo kubectl exec -n "$NS" "$pod" -- bash -lc 'echo "ascend=$(git -C /vllm-workspace/vllm-ascend log --oneline -1)"; echo "vllm=$(git -C /vllm-workspace/vllm log --oneline -1)"' 2>/dev/null | sed 's/^/  /'
  done
  ip="$(pod_ip "$PNODE_MASTER")"
  log "proxy http://$ip:8000/healthcheck=$(curl -s --noproxy '*' -m 3 -o /dev/null -w '%{http_code}' "http://$ip:8000/healthcheck" 2>/dev/null)"
}

cmd="${1:-prepare}"
case "$cmd" in
  prepare)
    prepare_all
    ;;
  deploy)
    arm="${2:-}"; [[ "$arm" == base || "$arm" == hybrid ]] || { echo "Usage: sudo bash $0 deploy base|hybrid" >&2; exit 2; }
    checkout_arm "$arm"
    ;;
  start)
    arm="${2:-}"; [[ "$arm" == base || "$arm" == hybrid ]] || { echo "Usage: sudo bash $0 start base|hybrid" >&2; exit 2; }
    start_pd_arm "$arm"
    ;;
  test100)
    arm="${2:-}"; [[ "$arm" == base || "$arm" == hybrid ]] || { echo "Usage: sudo bash $0 test100 base|hybrid" >&2; exit 2; }
    test100_arm "$arm"
    ;;
  test2300)
    arm="${2:-}"; [[ "$arm" == base || "$arm" == hybrid ]] || { echo "Usage: sudo bash $0 test2300 base|hybrid" >&2; exit 2; }
    test2300_arm "$arm"
    ;;
  all100)
    arm="${2:-}"; [[ "$arm" == base || "$arm" == hybrid ]] || { echo "Usage: sudo bash $0 all100 base|hybrid" >&2; exit 2; }
    start_pd_arm "$arm" && test100_arm "$arm"
    ;;
  all2300)
    arm="${2:-}"; [[ "$arm" == base || "$arm" == hybrid ]] || { echo "Usage: sudo bash $0 all2300 base|hybrid" >&2; exit 2; }
    start_pd_arm "$arm" && test2300_arm "$arm"
    ;;
  stop)
    stop_pd_all
    ;;
  stop-single)
    stop_single_node_engines
    ;;
  status)
    status_all
    ;;
  *)
    echo "Usage: sudo bash $0 {prepare|deploy|start|test100|test2300|all100|all2300|stop|stop-single|status} [base|hybrid]" >&2
    exit 2
    ;;
esac
