#!/usr/bin/env bash
# VLLM_PER_GROUP_KV_POOLS 开关 A/B：PG=1 / PG=0 各跑一次 300 题回放（79dw4_full 前 300 条）。
#
# 做法：
#   - 不动原 W（W_SRC），第一次运行把它 cp -a 到 W_EXP（默认 ...-cmp-pg-ab）并改写副本内的绝对路径；
#   - 由脚本改副本 W_EXP 的 vllm.sh + pnode/run_dp_template.sh + dnode/run_dp_template.sh 中的
#     VLLM_PER_GROUP_KV_POOLS；每臂：停 proxy + 停 4 台 pod 内该 W 的引擎（按 cwd 找精确 PID，
#     SIGTERM 等退出）→ 起引擎 → 等 7100 4/4 → 校验日志/进程环境 → 起 proxy → 回放 → 解析；
#   - 不删除、不重建 pod；代理/引擎停止只按 PID。
#
# 用法（root）：
#   sudo bash scripts/tmp/pg_ab_300_replay.sh both      # 默认：PG=1 然后 PG=0
#   sudo bash scripts/tmp/pg_ab_300_replay.sh on        # 只跑 PG=1
#   sudo bash scripts/tmp/pg_ab_300_replay.sh off       # 只跑 PG=0
#   sudo bash scripts/tmp/pg_ab_300_replay.sh status    # 只看当前状态
#   sudo bash scripts/tmp/pg_ab_300_replay.sh restore   # 把副本 W_EXP 的三个文件恢复成本次运行前
#
# 可选环境变量：
#   W_SRC=/hpfs/huawei/yfb/indexshare_TeleChat4-285B-4node-2P1D-1M-cmp-dspark   # 原 W，只读
#   W=/hpfs/huawei/yfb/indexshare_TeleChat4-285B-4node-2P1D-1M-cmp-pg-ab       # 实验副本
#   OUT_ROOT=/hpfs/huawei/yfb/mtp1-dspark6-285b/pg_ab_300
#   LIMIT=300 CONCURRENT=100 TEMPERATURE=0.8 TIMEOUT=3600 PAYLOAD_MAX_TOKENS=65536
#   DATASET=79dw4_full  RESYNC=1（重新从 W_SRC 覆盖副本 W，小心会清掉副本里的改动）
set -uo pipefail

if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then
  echo "[ERR] run as root: sudo bash $0 [both|on|off|status|restore]" >&2
  exit 1
fi

CMD="${1:-both}"
NS="${NS:-lql}"
REPO="${REPO:-/hpfs/huawei/yfb/dspark-eval-scripts}"
W_SRC="${W_SRC:-/hpfs/huawei/yfb/indexshare_TeleChat4-285B-4node-2P1D-1M-cmp-dspark}"
W="${W:-/hpfs/huawei/yfb/indexshare_TeleChat4-285B-4node-2P1D-1M-cmp-pg-ab}"
OUT_ROOT="${OUT_ROOT:-/hpfs/huawei/yfb/mtp1-dspark6-285b/pg_ab_300}"
DATASET="${DATASET:-79dw4_full}"
LIMIT="${LIMIT:-300}"
CONCURRENT="${CONCURRENT:-100}"
TEMPERATURE="${TEMPERATURE:-0.8}"
TIMEOUT="${TIMEOUT:-3600}"
PAYLOAD_MAX_TOKENS="${PAYLOAD_MAX_TOKENS:-65536}"
REPLAY="${REPLAY:-$REPO/scripts/exp/tatest_pod_replay.sh}"
SRC_TEST="${SRC_TEST:-/hpfs/huawei/lzx/dspark-train/infer/eval-for-test/285b/dspark/ta-test/test.py}"
FIXED_TEST="${FIXED_TEST:-$REPO/scripts/tmp/test_fixed_ts.py}"

POD_TAG="${POD_TAG:-mtp-nocache}"
PNODE_MASTER="${PNODE_MASTER:-tele-4nodes-1m-pnode-yfb-${POD_TAG}-master-0}"
PNODE_WORKER="${PNODE_WORKER:-tele-4nodes-1m-pnode-yfb-${POD_TAG}-worker-0}"
DNODE_MASTER="${DNODE_MASTER:-tele-4nodes-1m-dnode-yfb-${POD_TAG}-master-0}"
DNODE_WORKER="${DNODE_WORKER:-tele-4nodes-1m-dnode-yfb-${POD_TAG}-worker-0}"
ALL_PODS=("$PNODE_MASTER" "$PNODE_WORKER" "$DNODE_MASTER" "$DNODE_WORKER")

[[ "$W" != "$W_SRC" ]] || { echo "[ERR] W must differ from W_SRC (refusing to edit the original template)" >&2; exit 2; }
[[ "$CMD" == "both" || "$CMD" == "on" || "$CMD" == "off" || "$CMD" == "status" || "$CMD" == "restore" ]] || {
  echo "Usage: sudo bash $0 {both|on|off|status|restore}" >&2; exit 2;
}

mkdir -p "$OUT_ROOT/logs" "$OUT_ROOT/runs"
LOG="$OUT_ROOT/logs/pg_ab_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
log() { echo "[$(date '+%F %T')] $*"; }
pod_ip() { sudo kubectl get pod -n "$NS" "$1" -o jsonpath='{.status.podIP}' 2>/dev/null; }
pod_7100_ok() {
  local pod ip ok=0
  for pod in "${ALL_PODS[@]}"; do
    ip="$(pod_ip "$pod")"
    [[ -n "$ip" && "$(curl -s --noproxy '*' -m 3 -o /dev/null -w '%{http_code}' "http://$ip:7100/v1/models" 2>/dev/null)" == "200" ]] && ok=$((ok+1))
  done
  echo "$ok"
}
service_ready() {
  local ok ip hcp
  ok="$(pod_7100_ok)"
  [[ "$ok" -eq 4 ]] || return 1
  ip="$(pod_ip "$PNODE_MASTER")"
  for hcp in 8000 9000; do
    [[ "$(curl -s --noproxy '*' -m 5 -o /dev/null -w '%{http_code}' "http://$ip:$hcp/healthcheck" 2>/dev/null)" == "200" ]] && return 0
  done
  return 1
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

prepare_copy() {
  if [[ "${RESYNC:-0}" == "1" && -d "$W" ]]; then
    log "RESYNC=1: remove copy W=$W and recopy from W_SRC"
    rm -rf "$W" || { log "[ERR] cannot remove copy W=$W"; return 1; }
  fi
  if [[ -d "$W" && -f "$W/vllm.sh" ]]; then
    log "[info] reuse existing copy W=$W"
    return 0
  fi
  if [[ -d "$W" ]]; then
    log "[ERR] $W exists but has no vllm.sh; remove it or set RESYNC=1"; return 1
  fi
  log "===== copy W_SRC -> W: $W_SRC -> $W ====="
  cp -a "$W_SRC" "$W" || { log "[ERR] cp -a W_SRC -> W failed"; return 1; }
  # 副本内原工程绝对路径改写为副本路径（与 pd_start 脚本一致，只改 *.sh）
  grep -rl "$W_SRC" "$W" --include='*.sh' 2>/dev/null | while IFS= read -r f; do
    [[ -n "$f" ]] && sed -i "s#$W_SRC#$W#g" "$f"
  done || true
  # 清掉从 W_SRC 带过来的运行态与旧日志
  rm -f "$W"/pnode/master*.ip "$W"/pnode/*rank.lock* "$W"/dnode/master*.ip "$W"/dnode/*rank.lock* 2>/dev/null || true
  rm -f "$W"/pnode/*.log "$W"/dnode/*.log "$W"/proxy/*.log "$W"/proxy/*.pid 2>/dev/null || true
  rm -rf "$W/pnode/vllm_profile" "$W/dnode/vllm_profile" 2>/dev/null || true
  log "[ok] copy prepared: $W"
}

# 三个文件里改 VLLM_PER_GROUP_KV_POOLS：支持 "=1"/"=0" 与 ":-1"/":-0" 两种写法
set_pg() {
  local val="$1" from f
  from=$((1 - val))
  for f in "$W/vllm.sh" "$W/pnode/run_dp_template.sh" "$W/dnode/run_dp_template.sh"; do
    [[ -f "$f" ]] || { log "[warn] missing $f"; continue; }
    sed -i -E "s/VLLM_PER_GROUP_KV_POOLS=${from}/VLLM_PER_GROUP_KV_POOLS=${val}/g; s/VLLM_PER_GROUP_KV_POOLS:-${from}/VLLM_PER_GROUP_KV_POOLS:-${val}/g; s/VLLM_PER_GROUP_KV_POOLS:=${from}/VLLM_PER_GROUP_KV_POOLS:=${val}/g; s/VLLM_PER_GROUP_KV_POOLS=\"${from}\"/VLLM_PER_GROUP_KV_POOLS=\"${val}\"/g" "$f"
    if ! grep -q 'VLLM_PER_GROUP_KV_POOLS' "$f"; then
      case "$f" in
        */run_dp_template.sh)
          log "[warn] $f lacks VLLM_PER_GROUP_KV_POOLS; insert export before nohup vllm serve"
          sed -i "/^[[:space:]]*nohup vllm serve/i export VLLM_PER_GROUP_KV_POOLS=${val}" "$f"
          ;;
        *)
          log "[warn] $f lacks VLLM_PER_GROUP_KV_POOLS (left unchanged)"
          ;;
      esac
    fi
    log "  $(basename "$f"): $(grep -n 'VLLM_PER_GROUP_KV_POOLS' "$f" | tr '\n' ' ')"
  done
  for f in "$W/pnode/run_dp_template.sh" "$W/dnode/run_dp_template.sh"; do
    if ! grep -Eq "VLLM_PER_GROUP_KV_POOLS(=|:-|:=)${val}" "$f"; then
      log "[ERR] $f does not contain VLLM_PER_GROUP_KV_POOLS=${val} after edit"; return 1
    fi
    if [[ "$val" == 0 ]] && grep -Eq 'VLLM_PER_GROUP_KV_POOLS(=|:-|:=)1' "$f"; then
      log "[ERR] $f still contains VLLM_PER_GROUP_KV_POOLS=1 after edit"; return 1
    fi
  done
  return 0
}

stop_proxy_exact() {
  # 只停 P master pod 里命令行明确是负载均衡 proxy 的进程，按 PID 精确终止
  log "stop proxy in pod=$PNODE_MASTER (exact PIDs)"
  sudo kubectl exec -n "$NS" "$PNODE_MASTER" -- bash -lc '
    pids=""
    for p in /proc/[0-9]*; do
      pid="${p#/proc/}"
      [ "$pid" = "1" ] && continue
      [ "$pid" = "$$" ] && continue
      [ "$pid" = "$PPID" ] && continue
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

stop_engines_for_w() {
  local wpath="$1" pod
  [[ -d "$wpath" ]] || { log "[info] $wpath missing; skip stop"; return 0; }
  for pod in "${ALL_PODS[@]}"; do
    log "stop engines in pod=$pod W=$wpath (cwd + cmdline filtered PIDs; never PID 1/self)"
    sudo kubectl exec -n "$NS" "$pod" -- env W="$wpath" bash -lc '
      set -u
      match_pid() {
        local pid="$1" cwd args
        [ "$pid" = "1" ] && return 1
        [ "$pid" = "$$" ] && return 1
        [ "$pid" = "$PPID" ] && return 1
        cwd="$(readlink "/proc/$pid/cwd" 2>/dev/null || true)"
        case "$cwd" in
          "$W/pnode"|"$W/pnode/"*|"$W/dnode"|"$W/dnode/"*) ;;
          *) return 1 ;;
        esac
        args="$(tr "\0" " " < "/proc/$pid/cmdline" 2>/dev/null || true)"
        case "$args" in
          *"/vllm serve "*|*"VLLM::"*|*"multiprocessing.resource_tracker"*) return 0 ;;
          *) return 1 ;;
        esac
      }
      found=""
      for p in /proc/[0-9]*; do
        pid="${p#/proc/}"
        if match_pid "$pid"; then
          echo "stop candidate pid=$pid cmd=$(tr "\0" " " < "$p/cmdline" 2>/dev/null | cut -c1-140)"
          kill -TERM "$pid" 2>/dev/null || true
          found="$found $pid"
        fi
      done
      if [ -n "$found" ]; then
        for i in $(seq 1 60); do
          alive=""
          for p in /proc/[0-9]*; do
            pid="${p#/proc/}"
            if match_pid "$pid"; then alive="$alive $pid"; fi
          done
          [ -z "$alive" ] && break
          sleep 5
        done
        if [ -n "$alive" ]; then
          echo "force stopping remaining PIDs:$alive"
          for pid in $alive; do kill -KILL "$pid" 2>/dev/null || true; done
        fi
      else
        echo "no matching vllm processes"
      fi
      exit 0
    ' || log "[warn] stop nonzero pod=$pod W=$wpath"
  done
}

stop_everything() {
  stop_proxy_exact
  stop_engines_for_w "$W"
  [[ "$W_SRC" != "$W" ]] && stop_engines_for_w "$W_SRC"
  # 等 7100 不再返回 200
  local i ok
  for i in $(seq 1 60); do
    ok="$(pod_7100_ok)"
    [[ "$ok" -eq 0 ]] && { log "[ok] 7100 down on all pods"; return 0; }
    sleep 3
  done
  log "[ERR] 7100 still serving on $ok/4 pods after stop; refusing to start"; return 1
}

check_pg_env_in_pods() {
  local want="$1" pod out ok=1
  for pod in "${ALL_PODS[@]}"; do
    out="$(sudo kubectl exec -n "$NS" "$pod" -- bash -lc 'for p in /proc/[0-9]*; do pid="${p#/proc/}"; [ "$pid" = "$$" ] && continue; a="$(tr "\0" " " < "$p/cmdline" 2>/dev/null || true)"; case "$a" in *"/vllm serve "*) echo "$(tr "\0" "\n" < "$p/environ" 2>/dev/null | grep "^VLLM_PER_GROUP_KV_POOLS=" || echo "VLLM_PER_GROUP_KV_POOLS=<unset>")"; break;; esac; done' 2>/dev/null | tr -d '\r')"
    log "  env $pod: ${out:-<no vllm serve found>}"
    if [[ "$want" == 1 ]]; then
      [[ "$out" == *"VLLM_PER_GROUP_KV_POOLS=1"* ]] || { log "[ERR] pod=$pod expected VLLM_PER_GROUP_KV_POOLS=1 in vllm serve environ"; ok=0; }
    else
      [[ "$out" == *"VLLM_PER_GROUP_KV_POOLS=1"* ]] && { log "[ERR] pod=$pod still has VLLM_PER_GROUP_KV_POOLS=1"; ok=0; }
    fi
  done
  [[ "$ok" == 1 ]]
}

check_pg_logs() {
  local val="$1" marker="$2" f phits=0 dhits=0
  local -a plogs=() dlogs=()
  mapfile -t plogs < <(find "$W/pnode" -maxdepth 1 -name '*.log' -newer "$marker" 2>/dev/null | sort)
  mapfile -t dlogs < <(find "$W/dnode" -maxdepth 1 -name '*.log' -newer "$marker" 2>/dev/null | sort)
  log "new logs: P=${#plogs[@]} D=${#dlogs[@]}"
  if [[ ${#plogs[@]} -lt 2 || ${#dlogs[@]} -lt 2 ]]; then
    log "[ERR] not all P/D logs landed in copy W"; return 1
  fi
  if find "$W_SRC/pnode" "$W_SRC/dnode" -maxdepth 1 -name '*.log' -newer "$marker" 2>/dev/null | grep -q .; then
    log "[ERR] new logs found in W_SRC; start still writes to original W"; return 1
  fi
  for f in "${plogs[@]}"; do grep -aq 'Per-group KV pools enabled' "$f" && phits=$((phits+1)); done
  for f in "${dlogs[@]}"; do grep -aq 'Per-group KV pools enabled' "$f" && dhits=$((dhits+1)); done
  log "Per-group KV pools enabled: P ${phits}/${#plogs[@]} D ${dhits}/${#dlogs[@]}"
  if [[ "$val" == 1 ]]; then
    [[ $((phits + dhits)) -gt 0 ]] || { log "[ERR] PG=1 but 'Per-group KV pools enabled' not found in new logs"; return 1; }
  else
    [[ $((phits + dhits)) -eq 0 ]] || { log "[ERR] PG=0 but 'Per-group KV pools enabled' found in new logs"; return 1; }
  fi
  return 0
}

start_proxy_wait() {
  local ip i
  (cd "$W" && set +o pipefail && yes y | bash proxy.sh start) >> "$OUT_ROOT/logs/proxy_start.log" 2>&1 || log "[warn] proxy.sh start nonzero"
  ip="$(pod_ip "$PNODE_MASTER")"
  for i in $(seq 1 30); do
    [[ "$(curl -s --noproxy '*' -m 5 -o /dev/null -w '%{http_code}' "http://$ip:8000/healthcheck" 2>/dev/null)" == "200" ]] && { log "[ok] proxy ready http://$ip:8000"; return 0; }
    [[ "$(curl -s --noproxy '*' -m 5 -o /dev/null -w '%{http_code}' "http://$ip:9000/healthcheck" 2>/dev/null)" == "200" ]] && { log "[ok] proxy ready http://$ip:9000"; return 0; }
    sleep 5
  done
  log "[warn] proxy healthcheck not 200 after 150s"
  return 1
}

run_replay() {
  local arm="$1" tag="$2" rc=0 pip dmip dwip tdir logf
  pip="$(pod_ip "$PNODE_MASTER")"; dmip="$(pod_ip "$DNODE_MASTER")"; dwip="$(pod_ip "$DNODE_WORKER")"
  tdir="$OUT_ROOT/runs/$tag"; logf="$OUT_ROOT/logs/replay_${tag}.log"
  mkdir -p "$tdir"
  cp "$FIXED_TEST" "$tdir/test.py"
  log "replay arm=$arm tag=$tag dataset=$DATASET limit=$LIMIT conc=$CONCURRENT temp=$TEMPERATURE max_tokens=$PAYLOAD_MAX_TOKENS timeout=$TIMEOUT P=$pip D=$dmip,$dwip"
  env SERVICE_URL="http://$pip:8000" PREFLIGHT_URL="http://$pip:7100" METRICS_URLS="http://$dmip:7100,http://$dwip:7100" \
    MODEL=TeleChat3-285B DATASET="$DATASET" LIMIT="$LIMIT" CONCURRENT="$CONCURRENT" TEMPERATURE="$TEMPERATURE" TIMEOUT="$TIMEOUT" \
    PAYLOAD_MAX_TOKENS="$PAYLOAD_MAX_TOKENS" RUN_TAG="$tag" TATEST_DIR="$tdir" TEST_PY_SRC="$FIXED_TEST" \
    bash "$REPLAY" 2>&1 | tee "$logf"
  rc=${PIPESTATUS[0]}
  grep -aE 'Δaccepted|per-position|AL =|失败请求|请求超时' "$logf" | tail -8 || true
  return "$rc"
}

run_one_arm() {
  local label="$1" val="$2" tag="$3" marker i ok
  marker="$OUT_ROOT/start_${label}.marker"
  log "===== arm $label: VLLM_PER_GROUP_KV_POOLS=$val ====="
  stop_everything || return 1
  set_pg "$val" || return 1
  touch "$marker"
  log "start vllm via $W/vllm.sh start"
  (cd "$W" && set +o pipefail && yes y | bash vllm.sh start) >> "$OUT_ROOT/logs/vllm_start_${label}.log" 2>&1 \
    || log "[warn] vllm.sh start returned nonzero; checking 7100"
  for i in $(seq 1 90); do
    ok="$(pod_7100_ok)"
    [[ "$ok" -eq 4 ]] && { log "[ok] 7100 ready 4/4"; break; }
    [[ $((i % 6)) -eq 0 ]] && log "7100 ready $ok/4 ..."
    sleep 30
  done
  [[ "${ok:-0}" -eq 4 ]] || { log "[ERR] 7100 not ready (${ok:-0}/4)"; tail -n 40 "$W"/pnode/*.log 2>/dev/null | tail -40; return 1; }
  check_pg_env_in_pods "$val" || return 1
  check_pg_logs "$val" "$marker" || return 1
  start_proxy_wait || log "[warn] proxy not verified; continue to replay"
  run_replay "$label" "$tag"
}

tag_of() { [[ "$1" == 1 ]] && echo "pg1_${LIMIT}" || echo "pg0_${LIMIT}"; }

show_status() {
  local pod ip i
  log "W_SRC=$W_SRC"; log "W=$W"
  if [[ -d "$W" ]]; then
    for f in "$W/vllm.sh" "$W/pnode/run_dp_template.sh" "$W/dnode/run_dp_template.sh"; do
      [[ -f "$f" ]] && log "  $(basename "$f"): $(grep -n 'VLLM_PER_GROUP_KV_POOLS' "$f" | tr '\n' ' ')"
    done
    log "  latest per-group log lines:"
    for d in pnode dnode; do
      for f in $(ls -t "$W/$d"/*.log 2>/dev/null | head -2); do
        log "    $f : enabled=$(grep -ac 'Per-group KV pools enabled' "$f")"
      done
    done
  else
    log "  copy W not created yet"
  fi
  for pod in "${ALL_PODS[@]}"; do
    ip="$(pod_ip "$pod")"
    log "pod=$pod ip=$ip 7100=$(curl -s --noproxy '*' -m 3 -o /dev/null -w '%{http_code}' "http://$ip:7100/v1/models" 2>/dev/null)"
  done
  ip="$(pod_ip "$PNODE_MASTER")"
  log "proxy 8000/healthcheck=$(curl -s --noproxy '*' -m 3 -o /dev/null -w '%{http_code}' "http://$ip:8000/healthcheck" 2>/dev/null) 9000/healthcheck=$(curl -s --noproxy '*' -m 3 -o /dev/null -w '%{http_code}' "http://$ip:9000/healthcheck" 2>/dev/null)"
}

write_summary() {
  local on_tag off_tag
  on_tag="$(tag_of 1)"; off_tag="$(tag_of 0)"
  local summary="$OUT_ROOT/runs/pg_compare_summary.md"
  W="$W" OUT_ROOT="$OUT_ROOT" LIMIT="$LIMIT" DATASET="$DATASET" CONCURRENT="$CONCURRENT" TEMPERATURE="$TEMPERATURE" \
    PAYLOAD_MAX_TOKENS="$PAYLOAD_MAX_TOKENS" TIMEOUT="$TIMEOUT" ON_TAG="$on_tag" OFF_TAG="$off_tag" \
    python3 - "$summary" <<'PY'
import glob, os, re, sys

summary_path = sys.argv[1]
out_root = os.environ["OUT_ROOT"]
limit = os.environ["LIMIT"]
w = os.environ["W"]
arms = [("on", os.environ["ON_TAG"]), ("off", os.environ["OFF_TAG"])]

def read_report(tag):
    fs = sorted(glob.glob(os.path.join(out_root, "runs", tag, "teleagi_benchmark_report_*.md")))
    if not fs:
        return None, {}
    path = fs[-1]
    s = open(path, encoding="utf-8", errors="replace").read()
    d = {"report": os.path.basename(path)}

    def grab(pat, cast=float):
        m = re.search(pat, s)
        if not m:
            return None
        try:
            return cast(m.group(1))
        except Exception:
            return None

    d["ok"] = grab(r"- \*\*成功请求数\*\*: (\d+)", int)
    d["fail"] = grab(r"- \*\*失败请求数\*\*: (\d+)", int)
    d["elapsed"] = grab(r"- \*\*总耗时\*\*: ([\d.]+) 秒")
    d["otps"] = grab(r"\*\*输出 Tokens 吞吐量\(OTPS\)\*\* \| ([\d.]+)")

    def sec(title):
        m = re.search(r"### " + re.escape(title) + r"[^\n]*\n(.*?)(?=\n### |\n## )", s, re.S)
        out = {}
        if m:
            for line in m.group(1).splitlines():
                mm = re.match(r"\| \*\*([^*]+)\*\* \| ([^|]+) \|", line)
                if mm:
                    try:
                        out[mm.group(1).strip()] = float(mm.group(2).strip().replace(",", ""))
                    except ValueError:
                        out[mm.group(1).strip()] = mm.group(2).strip()
        return out

    ttft = sec("首Token延迟")
    typ = sec("打字率")
    cache = sec("缓存命中统计")
    d["ttft_mean"] = ttft.get("平均值")
    d["ttft_p50"] = ttft.get("中位数 (P50)")
    d["ttft_p90"] = ttft.get("P90")
    d["ttft_p99"] = ttft.get("P99")
    d["typing_mean"] = typ.get("平均值")
    d["typing_p50"] = typ.get("中位数 (P50)")
    d["typing_p90"] = typ.get("P90")
    d["cache"] = cache.get("缓存命中率")
    return path, d

rows = {}
for name, tag in arms:
    row = {"name": name, "tag": tag, "al": None, "pos": [], "fail": None, "cache": None, "report": None}
    logp = os.path.join(out_root, "logs", f"replay_{tag}.log")
    if os.path.isfile(logp):
        text = open(logp, encoding="utf-8", errors="replace").read()
        m = re.search(r"Δaccepted\s+(\d+)\s+Δdrafts\s+(\d+).*?AL\s*=\s*([0-9.]+)", text)
        if m:
            row["al"] = float(m.group(3))
        pm = re.search(r"per-position:\s*([^\n]+)", text)
        if pm:
            for x in pm.group(1).split():
                try:
                    row["pos"].append(round(float(x) - 1.0, 4))
                except ValueError:
                    pass
        fm = re.search(r"失败:\s*(\d+)", text)
        if fm:
            row["fail"] = int(fm.group(1))
        cm = re.search(r"缓存命中率:\s*([0-9.]+)%", text)
        if cm:
            row["cache"] = cm.group(1) + "%"
    rpath, rep = read_report(tag)
    row["report"] = rep
    if row["cache"] is None:
        row["cache"] = rep.get("cache")
    rows[name] = row

def f(v, digits=2, dash="-"):
    if v is None:
        return dash
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)

lines = []
lines.append("# VLLM_PER_GROUP_KV_POOLS 开关对比（PG=1 vs PG=0）")
lines.append("")
lines.append(f"- 数据：{os.environ['DATASET']} 前 {limit} 条；CONCURRENT={os.environ['CONCURRENT']}，TEMPERATURE={os.environ['TEMPERATURE']}，PAYLOAD_MAX_TOKENS={os.environ['PAYLOAD_MAX_TOKENS']}，TIMEOUT={os.environ['TIMEOUT']}")
lines.append(f"- 实验副本 W：`{w}`（原 W 未改；W 内 vllm.sh / pnode/run_dp_template.sh / dnode/run_dp_template.sh 的 VLLM_PER_GROUP_KV_POOLS 分别设为 1 / 0）")
lines.append(f"- PG=1 标签：`{arms[0][1]}`；PG=0 标签：`{arms[1][1]}`")
lines.append("")
lines.append("| 臂 | 题数 | AL | 真实 per-position（位1~位7） | 失败 | 缓存命中率 | TTFT 均值(s) | TTFT P50 | TTFT P90 | TTFT P99 | 打字率均值 | 打字率 P50 | 打字率 P90 | OTPS | 总耗时(s) |")
lines.append("|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for name, tag in arms:
    r = rows[name]
    rep = r["report"] or {}
    pos = " ".join(f"{x:.4f}" for x in r["pos"]) if r["pos"] else "-"
    lines.append(
        f"| PG={'1' if name=='on' else '0'} | {limit} | {f(r['al'],4)} | {pos} | {r['fail'] if r['fail'] is not None else '-'} | {r['cache'] or '-'} | "
        f"{f(rep.get('ttft_mean'),3)} | {f(rep.get('ttft_p50'),3)} | {f(rep.get('ttft_p90'),3)} | {f(rep.get('ttft_p99'),3)} | "
        f"{f(rep.get('typing_mean'))} | {f(rep.get('typing_p50'))} | {f(rep.get('typing_p90'))} | {f(rep.get('otps'))} | {f(rep.get('elapsed'))} |"
    )

on, off = rows["on"], rows["off"]
lines.append("")
lines.append("## 差值（PG=0 − PG=1）")
lines.append("")

def delta(label, a, b, digits=2, unit=""):
    if a is None or b is None:
        return f"- **{label}**：缺数据"
    d = b - a
    pct = d / a * 100 if a else 0.0
    return f"- **{label}**：{a:.{digits}f} → {b:.{digits}f}，{d:+.{digits}f}{unit}（{pct:+.2f}%）"

if on["al"] is not None and off["al"] is not None:
    lines.append(delta("AL", on["al"], off["al"], 4))
    if on["pos"] and off["pos"] and len(on["pos"]) == len(off["pos"]):
        lines.append("  - per-position 差值：" + " ".join(f"{b-a:+.4f}" for a, b in zip(on["pos"], off["pos"])))
onr, offr = on["report"] or {}, off["report"] or {}
lines.append(delta("TTFT 均值(s)", onr.get("ttft_mean"), offr.get("ttft_mean"), 3))
lines.append(delta("打字率 均值", onr.get("typing_mean"), offr.get("typing_mean"), 2))
lines.append(delta("OTPS", onr.get("otps"), offr.get("otps"), 2))
lines.append(delta("总耗时(s)", onr.get("elapsed"), offr.get("elapsed"), 2))
lines.append("")
lines.append("> 说明：TTFT 含客户端 CONCURRENT 排队；PG=1 与 PG=0 之间 prefix cache 命中率和输出 token 可能差异很大，AL/打字率对比请同时看缓存与输出长度。两臂各自重启了引擎，缓存状态由本次运行重新建立。")
text = "\n".join(lines) + "\n"
open(summary_path, "w", encoding="utf-8").write(text)
print(text)
print(f"[summary] {summary_path}")
PY
}

if [[ "$CMD" == "status" ]]; then
  show_status
  exit 0
fi

if [[ "$CMD" == "restore" ]]; then
  # 恢复副本 W 的三个文件为本次运行前快照（若存在）
  if [[ -d "$W/.pg_ab_original" ]]; then
    for f in vllm.sh pnode/run_dp_template.sh dnode/run_dp_template.sh; do
      [[ -f "$W/.pg_ab_original/$f" ]] && cp -a "$W/.pg_ab_original/$f" "$W/$f" && log "restored $W/$f"
    done
  else
    log "[warn] no backup $W/.pg_ab_original found"
  fi
  exit 0
fi

prepare_copy || exit 1
ensure_fixed_test || exit 1
grep -n 'VLLM_PER_GROUP_KV_POOLS' "$W/vllm.sh" "$W/pnode/run_dp_template.sh" "$W/dnode/run_dp_template.sh" 2>/dev/null | head -20 || true
log "Mooncake connector lines in copy templates: $(grep -h 'kv_connector' "$W/pnode/run_dp_template.sh" "$W/dnode/run_dp_template.sh" 2>/dev/null | grep -o 'MooncakeConnector[A-Za-z0-9]*' | sort -u | tr '\n' ' ')"

if [[ ! -d "$W/.pg_ab_original" ]]; then
  mkdir -p "$W/.pg_ab_original/pnode" "$W/.pg_ab_original/dnode"
  cp -a "$W/vllm.sh" "$W/.pg_ab_original/vllm.sh" 2>/dev/null || true
  cp -a "$W/pnode/run_dp_template.sh" "$W/.pg_ab_original/pnode/run_dp_template.sh" 2>/dev/null || true
  cp -a "$W/dnode/run_dp_template.sh" "$W/.pg_ab_original/dnode/run_dp_template.sh" 2>/dev/null || true
  log "backup original copy templates to $W/.pg_ab_original"
fi

rc_total=0
case "$CMD" in
  on)
    run_one_arm on 1 "$(tag_of 1)" || rc_total=1
    if [[ "$rc_total" == 0 ]]; then write_summary || true; fi
    ;;
  off)
    run_one_arm off 0 "$(tag_of 0)" || rc_total=1
    if [[ "$rc_total" == 0 ]]; then write_summary || true; fi
    ;;
  both)
    run_one_arm on 1 "$(tag_of 1)" || rc_total=1
    run_one_arm off 0 "$(tag_of 0)" || rc_total=1
    write_summary || true
    ;;
esac
log "===== done (rc=$rc_total). log=$LOG ====="
if [[ "$CMD" == "both" ]]; then
  log "===== summary: $OUT_ROOT/runs/pg_compare_summary.md ====="
fi
exit "$rc_total"
