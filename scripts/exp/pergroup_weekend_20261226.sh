#!/usr/bin/env bash
# 周末 per-group 实验自动跑批（E1 单请求300 / E2A 并发100 300x2 / E3 2300 / E4 固定输出micro）
# 必须 root 运行；所有运行数据/临时文件都在 WEEKEND_ROOT（不得用 /tmp）。
# 用法：
#   sudo env E3_REPS=1 MICRO_REPS=3 E2A_REPS=2 bash scripts/exp/pergroup_weekend_20261226.sh
# 输出：${WEEKEND_ROOT}/logs/driver.log、runs/<run_id>/、SUMMARY.md
set -uo pipefail
if [[ "${EUID}" -ne 0 ]]; then
  echo "请用 sudo 运行本脚本" >&2
  exit 1
fi

ROOT="${WEEKEND_ROOT:-/hpfs/huawei/yfb/exp-pergroup-weekend-20261226}"
REPO="${REPO:-/hpfs/huawei/yfb/dspark-eval-scripts}"
TEST_PY="$REPO/scripts/exp/test_py_timestamps.py"
TATEST="$REPO/scripts/exp/tatest_pod_replay.sh"
ANALYZE="$REPO/scripts/exp/pergroup_weekend_analyze.py"
DATASET="79dw4_full"
MODEL="TeleChat3-285B"
BASE_ENV=""

E2A_REPS="${E2A_REPS:-2}"
E3_REPS="${E3_REPS:-1}"
MICRO_REPS="${MICRO_REPS:-3}"
DO_E1="${DO_E1:-1}"
DO_E2A="${DO_E2A:-1}"
DO_E3="${DO_E3:-1}"
DO_E4="${DO_E4:-1}"

T_W="/hpfs/huawei/yfb/indexshare_TeleChat4-285B-4node-2P1D-1M-cmp-pergroup-ttft"
N_W="/hpfs/huawei/yfb/indexshare_TeleChat4-285B-4node-2P1D-1M-cmp-dspark"
T_SERVICE="http://10.126.16.144:8000"
N_SERVICE="http://10.126.16.117:8000"
T_PREFLIGHT="http://10.126.16.144:7100"
N_PREFLIGHT="http://10.126.16.117:7100"
T_IPS="10.126.16.144 10.126.16.138 10.126.16.139 10.126.16.123"
N_IPS="10.126.16.117 10.126.16.119 10.126.16.114 10.126.16.143"
T_METRICS="http://10.126.16.144:7100,http://10.126.16.138:7100,http://10.126.16.139:7100,http://10.126.16.123:7100"
N_METRICS="http://10.126.16.117:7100,http://10.126.16.119:7100,http://10.126.16.114:7100,http://10.126.16.143:7100"
T_D_IPS="10.126.16.139 10.126.16.123"
N_D_IPS="10.126.16.114 10.126.16.143"
MICRO_FILE="$ROOT/micro/micro32.jsonl"

mkdir -p "$ROOT"/{logs,runs,state,micro,tmp,invalid,analysis}
export TMPDIR="$ROOT/tmp"
LOG="$ROOT/logs/driver.log"
exec >> "$LOG" 2>&1
log() { echo "[$(date '+%F %T')] $*"; }

LOCK="$ROOT/state/driver.lock"
if [[ -f "$LOCK" ]]; then
  oldpid="$(cat "$LOCK" 2>/dev/null || true)"
  if [[ -n "$oldpid" ]] && kill -0 "$oldpid" 2>/dev/null; then
    echo "[$(date '+%F %T')] another driver is running pid=$oldpid; abort" >&2
    exit 1
  fi
fi
echo "$$" > "$LOCK"

group_W() { case "$1" in T) echo "$T_W";; N) echo "$N_W";; *) return 1;; esac; }
group_service() { case "$1" in T) echo "$T_SERVICE";; N) echo "$N_SERVICE";; *) return 1;; esac; }
group_preflight() { case "$1" in T) echo "$T_PREFLIGHT";; N) echo "$N_PREFLIGHT";; *) return 1;; esac; }
group_ips() { case "$1" in T) echo "$T_IPS";; N) echo "$N_IPS";; *) return 1;; esac; }
group_metrics() { case "$1" in T) echo "$T_METRICS";; N) echo "$N_METRICS";; *) return 1;; esac; }
group_d_ips() { case "$1" in T) echo "$T_D_IPS";; N) echo "$N_D_IPS";; *) return 1;; esac; }
group_pg() { case "$1" in T) echo 1;; N) echo 0;; *) return 1;; esac; }
group_tag() { case "$1" in T) echo pergroup-ttft;; N) echo mtp-nocache;; *) return 1;; esac; }

restart_proxy() {
  local g="$1" W hc i
  W="$(group_W "$g")"
  log "[$g] restart proxy ..."
  ( cd "$W" && { yes y | bash proxy.sh stop >/dev/null 2>&1 || true; } && { yes y | bash proxy.sh start >>"$ROOT/logs/proxy_${g}.log" 2>&1 || true; } )
  for i in $(seq 1 20); do
    hc="$(curl -s --noproxy '*' -m 3 "$(group_service "$g")/healthcheck" 2>/dev/null || true)"
    if [[ "$hc" == *'"prefill_instances":2'* && "$hc" == *'"decode_instances":2'* ]]; then
      log "[$g] proxy ready: $hc"
      return 0
    fi
    sleep 1
  done
  log "[$g][WARN] proxy healthcheck not 2/2: $hc"
  return 0
}

start_metrics() {
  local g="$1" out="$2" run_dir="$3" ips ip ts
  ips="$(group_ips "$g")"
  printf 'ts_us\tip\trun\twait\tacc\tdrafts\tkv\tpreempt\n' > "$out"
  (
    while true; do
      ts="$(date +%s%6N)"
      for ip in $ips; do
        curl -s --noproxy '*' -m 2 "http://${ip}:7100/metrics" 2>/dev/null | awk -v ts="$ts" -v ip="$ip" '
          BEGIN{r=w=a=d=k=p=0}
          /^vllm:num_requests_running\{/{r+=$NF}
          /^vllm:num_requests_waiting\{/{w+=$NF}
          /^vllm:spec_decode_num_accepted_tokens_total\{/{a+=$NF}
          /^vllm:spec_decode_num_drafts_total\{/{d+=$NF}
          /^vllm:kv_cache_usage_perc\{/{k+=$NF}
          /^vllm:num_preemptions_total\{/{p+=$NF}
          END{printf "%s\t%s\t%.0f\t%.0f\t%.0f\t%.0f\t%.6f\t%.0f\n", ts, ip, r, w, a, d, k, p}
        ' >> "$out"
      done
      sleep 1
    done
  ) &
  echo $! > "$run_dir/metrics.pid"
}

stop_metrics() {
  local run_dir="$1" pid
  if [[ -f "$run_dir/metrics.pid" ]]; then
    pid="$(cat "$run_dir/metrics.pid" 2>/dev/null || true)"
    if [[ -n "$pid" ]]; then
      kill "$pid" 2>/dev/null || true
      sleep 0.3
      kill -9 "$pid" 2>/dev/null || true
    fi
    rm -f "$run_dir/metrics.pid"
  fi
}

checksum_and_balance() {
  # args: metrics_file d_ips concurrent run_dir -> prints OK/BAD; writes balance.json
  python3 - "$1" "$2" "$3" "$4" <<'PY'
import csv, json, sys
mf, dips, conc, outdir = sys.argv[1], sys.argv[2].split(), int(sys.argv[3]), sys.argv[4]
rows = []
try:
    with open(mf, encoding='utf-8') as f:
        for r in csv.DictReader(f, delimiter='\t'):
            try:
                rows.append((int(r['ts_us']), r['ip'], float(r['run']), float(r['wait']), float(r['acc']), float(r['drafts'])))
            except Exception:
                pass
except Exception:
    rows = []
by = {ip: [] for ip in dips}
for r in rows:
    if r[1] in by:
        by[r[1]].append(r)
info = {}
bad = False
seen = []
for ip in dips:
    rs = sorted(by[ip])
    if not rs:
        info[ip] = {'rows': 0, 'acc_delta': None}
        if conc > 1:
            bad = True
        continue
    first, last = rs[0], rs[-1]
    accd = last[4] - first[4]
    drd = last[5] - first[5]
    runs = [r[2] for r in rs]
    info[ip] = {'rows': len(rs), 'first_us': first[0], 'last_us': last[0],
                'acc_delta': accd, 'draft_delta': drd,
                'run_mean': round(sum(runs)/len(runs), 3), 'run_max': max(runs)}
    if conc > 1:
        seen.append((accd + drd) > 0)
if conc > 1:
    if (not seen) or (not all(seen)):
        bad = True
json.dump({'concurrent': conc, 'ips': info, 'bad': bad}, open(outdir + '/balance.json', 'w'), indent=2)
print('BAD' if bad else 'OK')
PY
}

write_manifest() {
  python3 - "$@" <<'PY'
import json, os, sys, time
out, rid, g, exp, rep, conc, limit, mode, pg, start_us, end_us, rc, valid, attempt, run_dir = sys.argv[1:19]
rep = int(rep); conc = int(conc); limit = int(limit); pg = int(pg); rc = int(rc); attempt = int(attempt)
valid = valid == '1'
report = None; ts = None
for f in os.listdir(run_dir):
    if f.startswith('teleagi_benchmark_report_') and f.endswith('.md'):
        report = os.path.join(run_dir, f)
if os.path.exists(os.path.join(run_dir, 'request_timestamps.jsonl')):
    ts = os.path.join(run_dir, 'request_timestamps.jsonl')
metrics = os.path.join(run_dir, 'metrics.tsv')
obj = {'run_id': rid, 'group': g, 'node_group': g, 'exp': exp, 'rep': rep,
       'concurrent': conc, 'limit': limit, 'mode': mode, 'pg': pg,
       'attempt': attempt, 'replay_rc': rc, 'valid': valid,
       'start_us': int(start_us), 'end_us': int(end_us),
       'report': report, 'timestamps': ts, 'metrics': metrics,
       'has_balance': os.path.exists(os.path.join(run_dir, 'balance.json'))}
json.dump(obj, open(out, 'w'), indent=2, ensure_ascii=False)
PY
}

run_arm() {
  local g="$1" exp="$2" rep="$3" conc="$4" limit="$5" mode="$6"
  local W svc pref mets ips attempt rid dir rc start_us end_us bal counts_src retryable
  W="$(group_W "$g")"; svc="$(group_service "$g")"; pref="$(group_preflight "$g")"; mets="$(group_metrics "$g")"; ips="$(group_d_ips "$g")"
  retryable=0
  if [[ "$mode" == "standard" && ( "$exp" == E2A* || "$exp" == E3* ) ]]; then retryable=1; fi
  for attempt in 1 2; do
    rid="${exp}_${g}_c${conc}_L${limit}_r${rep}"
    if [[ "$attempt" -eq 2 ]]; then rid="${rid}_retry"; fi
    dir="$ROOT/runs/$rid"
    rm -rf "$dir"
    mkdir -p "$dir"
    restart_proxy "$g" >/dev/null 2>&1 || true
    start_metrics "$g" "$dir/metrics.tsv" "$dir"
    sleep 1.2
    start_us="$(date +%s%6N)"
    log "[$g] start $rid (conc=$conc limit=$limit mode=$mode attempt=$attempt) dir=$dir"
    if [[ "$mode" == "standard" ]]; then
      env RUN_TAG="$rid" DATASET="$DATASET" SERVICE_URL="$svc" PREFLIGHT_URL="$pref" METRICS_URLS="$mets" \
          MODEL="$MODEL" CONCURRENT="$conc" TEMPERATURE=0 TIMEOUT=1800 PAYLOAD_MAX_TOKENS=65536 LIMIT="$limit" \
          TATEST_DIR="$dir" TEST_PY_SRC="$TEST_PY" bash "$TATEST" >"$dir/replay.log" 2>&1
      rc=$?
    else
      env RUN_TAG="$rid" DATASET= ONLY=ta TA_SRC="$MICRO_FILE" SERVICE_URL="$svc" PREFLIGHT_URL="$pref" METRICS_URLS="$mets" \
          MODEL="$MODEL" CONCURRENT="$conc" TEMPERATURE=0 TIMEOUT=1800 PAYLOAD_MAX_TOKENS=128 LIMIT=0 \
          TATEST_DIR="$dir" TEST_PY_SRC="$TEST_PY" bash "$TATEST" >"$dir/replay.log" 2>&1
      rc=$?
    fi
    end_us="$(date +%s%6N)"
    stop_metrics "$dir"
    bal="$(checksum_and_balance "$dir/metrics.tsv" "$ips" "$conc" "$dir" 2>/dev/null || echo BAD)"
    log "[$g] end   $rid rc=$rc balance=$bal"
    local counts=0
    if [[ -f "$dir/request_timestamps.jsonl" ]]; then counts=$(wc -l < "$dir/request_timestamps.jsonl"); fi
    local valid=1
    if [[ "$rc" -ne 0 || "$counts" -lt "$limit" && "$mode" == "standard" && "$limit" -gt 0 ]]; then valid=0; fi
    if [[ "$bal" == "BAD" && "$conc" -gt 1 ]]; then valid=0; fi
    if [[ "$mode" == "micro" && "$counts" -eq 0 ]]; then valid=0; fi
    write_manifest "$dir/manifest.json" "$rid" "$g" "$exp" "$rep" "$conc" "$limit" "$mode" "$(group_pg "$g")" "$start_us" "$end_us" "$rc" "$valid" "$attempt" "$dir"
    if [[ "$bal" == "BAD" && "$conc" -gt 1 && "$retryable" -eq 1 && "$attempt" -eq 1 ]]; then
      log "[$g][WARN] $rid balance BAD -> move to invalid and retry once after proxy restart"
      mv "$dir" "$ROOT/invalid/$rid"
      continue
    fi
    break
  done
}

run_pair() {
  local exp="$1" conc="$2" limit="$3" rep="$4" mode="${5:-standard}"
  log "=== PAIR exp=$exp conc=$conc limit=$limit rep=$rep mode=$mode ==="
  run_arm T "$exp" "$rep" "$conc" "$limit" "$mode" &
  local pt=$!
  run_arm N "$exp" "$rep" "$conc" "$limit" "$mode" &
  local pn=$!
  wait "$pt" || true
  wait "$pn" || true
}

build_micro() {
  python3 - "$MICRO_FILE" <<'PY'
import json, sys
out = sys.argv[1]
filler = ("The following is a long technical specification for a hypothetical distributed storage service. "
          "Each shard replicates data across racks, maintains a write-ahead log, compacts segments, and repairs replicas after failures. "
          "Operators monitor latency, free space, replication lag, checksum mismatches, and leadership changes. "
          "Every decision must preserve durability while minimizing write amplification and tail latency. "
          "When a node fails, the controller elects a new leader, replays the log, reconciles divergent suffixes, and verifies block hashes. "
          "This paragraph is repeated to form a realistic long prompt for cache and decode measurements. ")
rows = []
for i in range(32):
    content = (f"[micro-case-{i:02d}] Please read the following operational notes and then write a concise but thorough explanation of why replication improves durability. "
               f"Focus on numbered items and finish with a short conclusion. Unique case id is {i:02d}.\n\n" + filler * 12)
    payload = {"model": "chat-pro", "max_tokens": 128, "temperature": 0.0,
               "messages": [{"role": "user", "content": content}]}
    entry = {"user_id": f"micro_u{i:02d}", "session_id": f"micro_s{i:02d}", "message_id": f"micro_m{i:02d}",
             "level": "INFO", "msg": "llm_io", "event_type": "llm_io", "direction": "input",
             "model": "chat-pro", "stream": True, "payload_format": "openai_chat_request",
             "payload": json.dumps(payload, ensure_ascii=False)}
    rows.append(json.dumps(entry, ensure_ascii=False))
open(out, 'w', encoding='utf-8').write('\n'.join(rows) + '\n')
print(out, len(rows))
PY
}

preflight() {
  log "================ PREFLIGHT ================"
  log "ROOT=$ROOT REPO=$REPO"
  if pgrep -f 'test.py --config' >/dev/null 2>&1; then
    log "[ERR] 发现已有 test.py --config 在运行，先等它结束再启动周末脚本"
    exit 1
  fi
  case "$ROOT" in /tmp*|/var/tmp*) log "[ERR] ROOT 不允许在 /tmp: $ROOT"; exit 1;; esac
  [[ -f "$TEST_PY" && -f "$TATEST" ]] || { log "[ERR] 缺 $TEST_PY 或 $TATEST"; exit 1; }
  for g in T N; do
    local W svc pref hc
    W="$(group_W "$g")"; svc="$(group_service "$g")"; pref="$(group_preflight "$g")"
    [[ -f "$W/proxy/load_balance_proxy_server_example.py" ]] || { log "[ERR] 缺 proxy: $W"; exit 1; }
    local PFILE="$W/proxy/load_balance_proxy_server_example.py"
    if grep -q '_affinity' "$PFILE"; then
      if [[ -f "$PFILE.bak.12190027" ]] && ! grep -q '_affinity' "$PFILE.bak.12190027"; then
        cp -a "$PFILE" "$PFILE.session-affinity-$(date +%Y%m%d_%H%M%S)"
        cp -a "$PFILE.bak.12190027" "$PFILE"
        log "[$g] 检测到 session affinity proxy，已自动回退到 .bak.12190027（原改动已备份为 .session-affinity-*）"
      else
        log "[ERR] $g proxy 仍含 session affinity 改动且没有可用 .bak.12190027，先手动回退再运行"; exit 1
      fi
    fi
    hc="$(curl -s --noproxy '*' -m 5 "$svc/healthcheck" 2>/dev/null || true)"
    log "[$g] proxy healthcheck: $hc"
    curl -fsS --noproxy '*' -m 5 -o /dev/null "$pref/v1/models" || { log "[ERR] $g preflight $pref/v1/models 不可达"; exit 1; }
  done
  {
    echo "=== preflight $(date '+%F %T') ==="
    for g in T N; do
      local W; W="$(group_W "$g")"
      echo "--- $g W=$W"
      md5sum "$W/proxy/load_balance_proxy_server_example.py" "$W/vllm.sh" "$W"/{pnode,dnode}/run_dp_template.sh 2>/dev/null || true
      grep -nE 'VLLM_PER_GROUP_KV_POOLS|VLLM_ASCEND_FUSE_SFA_DCP_METADATA|DEMAND_SCALE|kv-cache-memory|speculative-config' "$W/vllm.sh" "$W"/{pnode,dnode}/run_dp_template.sh 2>/dev/null | head -30 || true
      grep -nE '^weights=|speculative-config' "$W"/{pnode,dnode}/run_dp_template.sh 2>/dev/null || true
    done
    kubectl get pods -n lql -o wide 2>/dev/null | grep -E 'pergroup-ttft|mtp-nocache' || true
  } > "$ROOT/session_info.txt" 2>&1
  log "session_info -> $ROOT/session_info.txt"
  restart_proxy T
  restart_proxy N
  if [[ "$DO_E4" -eq 1 ]]; then
    log "build micro prompts -> $MICRO_FILE"
    build_micro >> "$ROOT/logs/micro_build.log" 2>&1
  fi
}

finalize() {
  local rc=$?
  log "finalize rc=$rc"
  for pidf in "$ROOT"/runs/*/metrics.pid; do
    [[ -f "$pidf" ]] || continue
    p="$(cat "$pidf" 2>/dev/null || true)"
    [[ -n "$p" ]] && kill -9 "$p" 2>/dev/null || true
  done
  if [[ -f "$ANALYZE" ]]; then
    log "run analysis -> $ROOT/SUMMARY.md"
    python3 "$ANALYZE" "$ROOT" >> "$ROOT/logs/analysis.log" 2>&1 || log "[WARN] analysis failed (see analysis.log)"
  fi
  rm -f "$LOCK"
}
trap finalize EXIT

preflight

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  log "DRY_RUN=1: preflight done, no replay started"
  exit 0
fi

if [[ "$DO_E1" -eq 1 ]]; then
  log "================ E1: c=1, 300题 ================"
  run_pair "E1_c1_300" 1 300 1 standard
fi

if [[ "$DO_E2A" -eq 1 ]]; then
  log "================ E2A: c=100, 300题 x ${E2A_REPS} ================"
  for r in $(seq 1 "$E2A_REPS"); do
    run_pair "E2A_c100_300" 100 300 "$r" standard
  done
fi

if [[ "$DO_E3" -eq 1 ]]; then
  log "================ E3: c=100, 2300题 x ${E3_REPS} ================"
  for r in $(seq 1 "$E3_REPS"); do
    run_pair "E3_c100_2300" 100 2300 "$r" standard
  done
fi

if [[ "$DO_E4" -eq 1 ]]; then
  log "================ E4: micro fixed-output sweep ================"
  log "E4 warm (32 prompts, c=32) ..."
  run_pair "E4_warm" 32 0 0 micro
  for r in $(seq 1 "$MICRO_REPS"); do
    for c in 1 2 4 8 16 32; do
      run_pair "E4_micro" "$c" 0 "$r" micro
    done
  done
fi

log "================ ALL PHASES DONE ================"
log "SUMMARY: $ROOT/SUMMARY.md"
