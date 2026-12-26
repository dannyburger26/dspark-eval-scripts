#!/usr/bin/env bash
# 同请求 cache-miss vs cache-hit 的 decode 算子/TPOT 对照（D1 rank0 profiling）
#
# 目的：在**同一个正在运行的 PG=1 服务**上，对同一条 prompt × N 份并发：
#   miss 腿 = 该 prompt 首次出现（prefix cache 冷）
#   hit  腿 = 同一 prompt 再发一遍（prefix cache 热；sender 日志会打印 cached_tokens 验证）
#   hit2 腿 = 同一 prompt 第三次（hit 重复，用于 A/A 噪声/顺序对照，可选）
# 采 D1 的 kernel_details / op_statistic / step_trace_time / api_statistic + 窗口前后 /metrics，
# 同时从客户端 timed.log 取每条请求的 cached_tokens / completion_tokens / tpot_s。
#
# 前提（脚本会检查，不满足就中止并说明）：
#   - 当前 pergroup-ttft 4 台引擎在跑（7100/8000 可达），PG=1、FUSE=1、无确定性三件套
#     （HCCL_DETERMINISTIC / ASCEND_LAUNCH_BLOCKING 会扭曲性能，实验前应移除）
#   - 目标 prompt 索引 > 300（当前引擎只跑过 79dw4 前 300 题；默认 600 1200 1800）
#   - 脚本**不重启引擎**；miss 腿要求 cached_tokens≈0；若被污染脚本会告警并打印
#
# 用法（跳板机，单行）：
#   sudo bash scripts/tmp/profile-decode-cachehit-20261226.sh bg
#   DRY_RUN=1 bash scripts/tmp/profile-decode-cachehit-20261226.sh
# 可覆盖环境变量：PROFILE_INDEXES="600 1200 1800" PROFILE_REQS=16 PROFILE_MAX_TOKENS=512
#                 PROFILE_STEPS=60 PROFILE_DECODE_DELAY=3 OUT=... POD_TAG=pergroup-ttft
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EVAL_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$EVAL_ROOT" || exit 1

NS=lql
POD_TAG="${POD_TAG:-pergroup-ttft}"
W="${W:-/hpfs/huawei/yfb/indexshare_TeleChat4-285B-4node-2P1D-1M-cmp-pergroup-ttft}"
OUT="${OUT:-/hpfs/huawei/yfb/cachehit-prof-20261226-v4}"
TA_SRC="${TA_SRC:-$(ls /hpfs/huawei/lzx/TA-dataset/100/*79dw4* 2>/dev/null | head -1)}"
EXPECT_PG="${EXPECT_PG:-1}"  # 1=per-group ON (默认 T 组)；0=对照组 N/PG off
PROFILE_INDEXES="${PROFILE_INDEXES:-600 1200}"
NONCE="${NONCE:-$(date +%s)-$$}"  # 每次运行唯一；拼到 prompt 开头强制真 miss，防共享前缀/外部存储命中
PROFILE_REQS="${PROFILE_REQS:-16}"
PROFILE_MAX_TOKENS="${PROFILE_MAX_TOKENS:-512}"
PROFILE_STEPS="${PROFILE_STEPS:-60}"
PROFILE_DECODE_DELAY="${PROFILE_DECODE_DELAY:-0}"
PROFILE_COLLECT_S="${PROFILE_COLLECT_S:-6}"  # start_profile 后固定采这么久就 stop（避免等 max_iterations 未达到而死等）
FIRST_TOKEN_WAIT="${FIRST_TOKEN_WAIT:-1200}"
PROF_WAIT="${PROF_WAIT:-300}"
ANALYSE="${ANALYSE:-1}"            # /stop_profile 只落原始 PROF_*；默认对 rank0 调 torch_npu.profiler.profiler.analyse 生成 kernel_details.csv
ANALYSE_RANK_RE="${ANALYSE_RANK_RE:-_rank0_}"
DPOD="${DPOD:-tele-4nodes-1m-dnode-yfb-${POD_TAG}-master-0}"
SEND_WAIT_S="${SEND_WAIT_S:-2400}"

log() { echo "[$(date '+%F %T')] $*"; }
pods() { sudo kubectl get pods -n "$NS" -o name | grep -- "-yfb-${POD_TAG}-" | cut -d/ -f2; }
pod_ip() { sudo kubectl get pod -n "$NS" "$1" -o wide 2>/dev/null | awk 'NR==2{print $6}'; }
get_pm() { sudo kubectl get pod -n "$NS" -o wide | grep -- "$POD_TAG" | grep pnode | grep master | awk '{print $6}' | head -1; }
get_dn() { sudo kubectl get pod -n "$NS" -o wide | grep -- "$POD_TAG" | grep dnode | awk '{print $6}'; }

self_bg() {
  sudo mkdir -p "$OUT"; sudo chmod 777 "$OUT"
  local f="$OUT/driver-$(date +%Y%m%d_%H%M%S).log"
  nohup bash "$0" > "$f" 2>&1 &
  echo "后台 PID=$!"
  echo "日志  : $f"
  echo "进度  : tail -f $f"
  exit 0
}
[[ "${1:-}" == "bg" ]] && self_bg

# ---------- 环境检查 ----------
check_env() {
  local pod="$1"
  sudo kubectl exec "$pod" -n "$NS" -- bash -lc 'pid=$(ps -eo pid,args | grep "bin/vllm serve" | grep -v grep | awk "{print \$1}" | head -1); echo "pid=$pid"; tr "\0" "\n" < /proc/$pid/environ | grep -E "VLLM_PER_GROUP_KV_POOLS|VLLM_ASCEND_FUSE_SFA_DCP_METADATA|HCCL_DETERMINISTIC|ASCEND_LAUNCH_BLOCKING|PYTHONHASHSEED|DEMAND_SCALE|PROMPT_LEN" | sort' 2>/dev/null
}
dry() {
  echo "OUT=$OUT"
  echo "POD_TAG=$POD_TAG  W=$W"
  echo "P master=$(get_pm)  D nodes=$(get_dn | tr '\n' ' ')"
  echo "EXPECT_PG=$EXPECT_PG indexes=$PROFILE_INDEXES reqs=$PROFILE_REQS max_tokens=$PROFILE_MAX_TOKENS steps=$PROFILE_STEPS ta_src=$TA_SRC"
  echo "--- env check P master ---"; check_env "tele-4nodes-1m-pnode-yfb-${POD_TAG}-master-0"
  echo "--- env check D master ---"; check_env "tele-4nodes-1m-dnode-yfb-${POD_TAG}-master-0"
}
if [[ "${DRY_RUN:-0}" == "1" ]]; then dry; exit 0; fi

# 必需文件/服务
[[ -f "$TA_SRC" ]] || { echo "[ERR] TA_SRC 不存在: $TA_SRC" >&2; exit 1; }
PM=$(get_pm); [[ -n "$PM" ]] || { echo "[ERR] 找不到 pnode master IP (POD_TAG=$POD_TAG)" >&2; exit 1; }
mapfile -t DN < <(get_dn); D1=$(sudo kubectl get pod -n "$NS" -o wide | grep -- "$POD_TAG" | grep dnode | grep master | awk '{print $6}' | head -1); [[ -n "$D1" ]] || { echo "[ERR] 找不到 dnode master IP (POD_TAG=$POD_TAG)" >&2; exit 1; }
echo "P master=$PM  D1(profiled)=$D1  D all=${DN[*]:-}"
for ip in $(sudo kubectl get pod -n "$NS" -o wide | grep -- "$POD_TAG" | awk '{print $6}'); do
  code=$(curl -s --noproxy '*' -m 3 -o /dev/null -w '%{http_code}' "http://$ip:7100/v1/models" 2>/dev/null)
  [[ "$code" == "200" ]] || { echo "[ERR] $ip:7100 not ready ($code); 本脚本不重启引擎，请先起好服务" >&2; exit 1; }
done
pcode=$(curl -s --noproxy '*' -m 5 -o /dev/null -w '%{http_code}' "http://$PM:8000/v1/models" 2>/dev/null); [[ "$pcode" != "000" ]] || { echo "[ERR] proxy http://$PM:8000 不可达（curl=%{http_code}，先 proxy.sh start）" >&2; exit 1; }; echo "[ok] proxy $PM:8000 reachable (GET /v1/models -> HTTP $pcode; 404 也说明端口在)"

ENV_P=$(check_env "tele-4nodes-1m-pnode-yfb-${POD_TAG}-master-0")
ENV_D=$(check_env "tele-4nodes-1m-dnode-yfb-${POD_TAG}-master-0")
echo "--- P env ---"; echo "$ENV_P"
echo "--- D env ---"; echo "$ENV_D"
if [[ "$EXPECT_PG" == "1" ]]; then echo "$ENV_P" | grep -q 'VLLM_PER_GROUP_KV_POOLS=1' || { echo "[ERR] P 没有 VLLM_PER_GROUP_KV_POOLS=1，当前不是 PG=1 服务" >&2; exit 1; }
else echo "$ENV_P" | grep -q 'VLLM_PER_GROUP_KV_POOLS=0' || { echo "[ERR] EXPECT_PG=0 但 P 没有 VLLM_PER_GROUP_KV_POOLS=0" >&2; exit 1; }; fi
echo "$ENV_P" | grep -q 'VLLM_ASCEND_FUSE_SFA_DCP_METADATA=1' || { echo "[ERR] P 没有 FUSE_SFA_DCP=1" >&2; exit 1; }
if echo "$ENV_P $ENV_D" | grep -qE 'HCCL_DETERMINISTIC=strict|ASCEND_LAUNCH_BLOCKING=1'; then
  echo "[ERR] 引擎里还有确定性三件套（HCCL_DETERMINISTIC/ASCEND_LAUNCH_BLOCKING）——会扭曲性能；请先从 vllm.sh 去掉并重启 T 组后再跑" >&2; exit 1
fi

# ---------- 工具函数 ----------
wait_marker() { local f="$1" pat="$2" t="$3" i=0; while (( i < t )); do grep -qa "$pat" "$f" 2>/dev/null && return 0; sleep 3; i=$((i+3)); done; return 1; }
wait_pid() { local pid="$1" t="$2" i=0; while (( i < t )); do kill -0 "$pid" 2>/dev/null || return 0; sleep 5; i=$((i+5)); done; return 1; }
metrics_snap() { curl -s --noproxy '*' -m 10 "http://$1:7100/metrics" | sudo tee "$2" >/dev/null; }
wait_trace() {  # wait_trace <leg> <tagfile> -> echo space-separated dirs that contain kernel_details.csv
  local leg="$1" marker="$2" i=0 d csv found=""
  while (( i < PROF_WAIT )); do
    found=""
    for d in $(sudo find "$W/dnode/vllm_profile" -maxdepth 1 -type d -name "*${leg}*ascend_pt" -newer "$marker" 2>/dev/null | sort); do
      csv=$(sudo find "$d" -maxdepth 4 -type f -name kernel_details.csv 2>/dev/null | head -1)
      [[ -n "$csv" ]] && found="$found $d"
    done
    if [[ -n "$found" ]]; then echo "${found# }"; return 0; fi
    if (( i % 30 == 0 )); then log "  wait kernel_details (${leg}): elapsed=${i}s dirs=$(sudo find "$W/dnode/vllm_profile" -maxdepth 1 -type d -name "*${leg}*ascend_pt" -newer "$marker" 2>/dev/null | wc -l)"; fi
    sleep 5; i=$((i+5))
  done
  return 1
}
collect() {  # collect <leg> <prof_dir> -> $OUT/<leg>/traces/<rank>/...
  local leg="$1" pd="$2" tag
  tag=$(basename "$pd" | sed -E 's/.*_rank([0-9]+)_.*/rank\1/')
  [[ "$tag" == rank* ]] || tag=$(basename "$pd")
  sudo mkdir -p "$OUT/$leg/traces/$tag"; sudo chmod 777 "$OUT/$leg/traces/$tag"
  sudo find "$pd" -maxdepth 5 -type f \( -name 'kernel_details.csv' -o -name 'op_statistic.csv' -o -name 'step_trace_time.csv' -o -name 'api_statistic.csv' \) -exec cp -p {} "$OUT/$leg/traces/$tag/" \; 2>/dev/null || true
  sudo chmod 644 "$OUT/$leg/traces/$tag/"*.csv 2>/dev/null || true
}

analyse_rank() {  # analyse_rank <raw_dir> <logfile>  (在 D pod 内运行 torch_npu analyse，~40s)
  local raw="$1" logf="$2"
  sudo kubectl exec "$DPOD" -n "$NS" -- bash -lc "PY=\$(ps -eo args | grep 'bin/[v]llm serve' | head -1 | awk '{print \$1}'); [ -x \"\$PY\" ] || PY=python3; \"\$PY\" -c \"from torch_npu.profiler.profiler import analyse; analyse('$raw')\"" >> "$logf" 2>&1
}

summarize_leg() {  # summarize_leg <leg>
  local leg="$1" d="$OUT/$leg"
  python3 - "$d/timed.log" "$d/metrics_win1.log" "$d/metrics_win2.log" <<'PY'
import re, sys
def load_metrics(p):
    d = {}
    for l in open(p, errors='replace'):
        m = re.match(r'^(\S+?)(\{[^}]*\})?\s+([0-9.eE+-]+)\s*$', l.strip())
        if m: d[m.group(1) + (m.group(2) or '')] = float(m.group(3))
    return d
def delta(a, b, suf):
    return sum(v - a.get(k, 0.0) for k, v in b.items() if k.split('{')[0].endswith(suf))
tpots, cached, ctoks, ptoks = [], [], [], []
for l in open(sys.argv[1], errors='replace'):
    if re.match(r'REQ \d+ OK ', l):
        m = re.search(r'cached_tokens=(\S+)', l); c = int(float(m.group(1))) if m and m.group(1) not in ('None','null') else None
        m2 = re.search(r'completion_tokens=(\S+)', l); ct = int(float(m2.group(1))) if m2 and m2.group(1) not in ('None','null') else None
        m3 = re.search(r'prompt_tokens=(\S+)', l); pt = int(float(m3.group(1))) if m3 and m3.group(1) not in ('None','null') else None
        m4 = re.search(r'tpot_s=(\S+)', l); tp = float(m4.group(1)) if m4 and m4.group(1) not in ('None','null') else None
        if c is not None: cached.append(c)
        if ct is not None: ctoks.append(ct)
        if pt is not None: ptoks.append(pt)
        if tp is not None: tpots.append(tp)
a = load_metrics(sys.argv[2]); b = load_metrics(sys.argv[3])
acc = delta(a, b, 'spec_decode_num_accepted_tokens_total'); dr = delta(a, b, 'spec_decode_num_drafts_total')
avg = lambda x: sum(x)/len(x) if x else None
print(f"OK_reqs={len(tpots) or len(cached)} avg_cached_tokens={avg(cached)} avg_prompt_tokens={avg(ptoks)} avg_completion_tokens={avg(ctoks)} avg_tpot_s={avg(tpots)} win_delta_acc={acc:.0f} win_delta_drafts={dr:.0f} win_AL={1+acc/dr if dr else float('nan'):.4f}")
PY
}

# ---------- 主流程 ----------
sudo mkdir -p "$OUT"; sudo chmod 777 "$OUT"
printf 'leg\tsummary\ttrace_dir\n' | sudo tee "$OUT/summary.tsv" >/dev/null
log "BEGIN OUT=$OUT indexes=[$PROFILE_INDEXES] reqs=$PROFILE_REQS max_tokens=$PROFILE_MAX_TOKENS steps=$PROFILE_STEPS collect_s=$PROFILE_COLLECT_S NONCE=$NONCE"
for idx in $PROFILE_INDEXES; do
  PREFIX="cachehit-${NONCE}-idx${idx}-req{i}: "  # {i} 由 sender 按请求号替换：16 条各用不同前缀，避免同批互相命中
  for cond in miss hit hit2; do
    leg="${cond}_${idx}"
    d="$OUT/$leg"
    sudo mkdir -p "$d"; sudo chmod 777 "$d"
    : > "$d/timed.log"; sudo touch "$d/timed_start.marker"
    log "==== leg $leg (index=$idx, cond=$cond, prefix='${PREFIX}') ===="
    nohup python3 "$SCRIPT_DIR/pergroup_prof_send.py" --src "$TA_SRC" --index "$idx" \
      --prefix-text "$PREFIX" --reqs "$PROFILE_REQS" --service "http://$PM:8000" \
      --max-tokens "$PROFILE_MAX_TOKENS" --temp 0 --out "$d/timed.log" >/dev/null 2>&1 &
    sender=$!; echo "$sender" > "$d/sender.pid"
    log "sender pid=$sender; waiting FIRST_TOKEN_ALL (up to ${FIRST_TOKEN_WAIT}s)"
    waited=0; okmark=0
    while (( waited < FIRST_TOKEN_WAIT )); do
      if grep -qa 'FIRST_TOKEN_ALL' "$d/timed.log" 2>/dev/null; then okmark=1; break; fi
      if ! kill -0 "$sender" 2>/dev/null; then log "[WARN] $leg sender exited before FIRST_TOKEN_ALL (see timed.log)"; break; fi
      if (( waited % 30 == 0 )); then nfirst=$(grep -ac 'FIRST_TOKEN ' "$d/timed.log" 2>/dev/null); nfirst=${nfirst:-0}; log "  wait FIRST_TOKEN_ALL: first=${nfirst}/${PROFILE_REQS} elapsed=${waited}s"; fi
      sleep 5; waited=$((waited+5))
    done
    if [[ "$okmark" != 1 ]]; then
      echo "[ERR] $leg: FIRST_TOKEN_ALL not reached within ${FIRST_TOKEN_WAIT}s" | sudo tee -a "$d/leg.log" >/dev/null
      kill "$sender" 2>/dev/null || true
      printf '%s\t%s\n' "$leg" "ERR_NO_FIRST_TOKEN_ALL" | sudo tee -a "$OUT/summary.tsv" >/dev/null
      continue
    fi
    log "FIRST_TOKEN_ALL seen; sleep ${PROFILE_DECODE_DELAY}s then start_profile on D1=$D1"
    sleep "$PROFILE_DECODE_DELAY"
    metrics_snap "$D1" "$d/metrics_win1.log"
    curl -s --noproxy '*' -m 10 -X POST "http://$D1:7100/start_profile" -H 'Content-Type: application/json' -d "{\"profile_prefix\":\"$leg\",\"max_iterations\":$PROFILE_STEPS}" | tee -a "$d/leg.log" >/dev/null
    log "start_profile sent; collecting ${PROFILE_COLLECT_S}s before stop_profile"
    sleep "$PROFILE_COLLECT_S"
    curl -s --noproxy '*' -m 10 -X POST "http://$D1:7100/stop_profile" | tee -a "$d/leg.log" >/dev/null
    metrics_snap "$D1" "$d/metrics_win2.log"
    log "stop_profile sent; waiting trace up to ${PROF_WAIT}s"
    if [[ "$ANALYSE" == "1" ]]; then
      raw=""; for _i in $(seq 1 12); do raw=$(sudo find "$W/dnode/vllm_profile" -maxdepth 1 -type d -name "*${leg}*${ANALYSE_RANK_RE}*_ascend_pt" -newer "$d/timed_start.marker" 2>/dev/null | sort | head -1); [[ -n "$raw" ]] && break; sleep 3; done
      if [[ -n "$raw" ]]; then
        log "manual analyse on $raw (torch_npu profiler.analyse, ~40s) via $DPOD"
        analyse_rank "$raw" "$d/analyse.log" &
        apid=$!
      else
        log "[WARN] $leg: raw *_ascend_pt dir for rank regex ${ANALYSE_RANK_RE} not found; skip analyse"
      fi
    fi
    pdlist=$(wait_trace "$leg" "$d/timed_start.marker")
    if [[ -n "${apid:-}" ]] && kill -0 "$apid" 2>/dev/null; then log "analyse still running (pid=$apid), keep waiting for CSV..."; fi
    if [[ -n "$pdlist" ]]; then
      for pd in $pdlist; do collect "$leg" "$pd"; done
      echo "trace_dirs=$pdlist" | tee -a "$d/leg.log" >/dev/null
      log "trace collected: $pdlist"
    else
      log "[WARN] $leg: no kernel_details.csv within ${PROF_WAIT}s (D1 may have received no steps; check leg.log/timed.log/analyse.log)"
      [[ -f "$d/analyse.log" ]] && { log "--- analyse.log tail ---"; tail -n 8 "$d/analyse.log"; }
    fi
    if ! wait_pid "$sender" "$SEND_WAIT_S"; then
      echo "[warn] $leg sender not done in ${SEND_WAIT_S}s" | tee -a "$d/leg.log" >/dev/null
      kill "$sender" 2>/dev/null || true
    fi
    sum=$(summarize_leg "$leg" 2>/dev/null || true)
    printf '%s\t%s\t%s\n' "$leg" "$sum" "$(echo ${pdlist:-NO_TRACE} | tr ' ' ',')" | sudo tee -a "$OUT/summary.tsv" >/dev/null
    log "== $leg 摘要: $sum"
    sleep 5
  done
done
log "ALL DONE"
echo "--- summary.tsv ---"
sudo cat "$OUT/summary.tsv" 2>/dev/null || true
echo
echo "产物目录: $OUT/{miss_*,hit_*,hit2_*}/ (traces/<rank>/kernel_details.csv)"
echo "打包 command: sudo tar -C $OUT -czf $OUT/results.tgz summary.tsv miss_* hit_* hit2_* 2>/dev/null; ls -lh $OUT/results.tgz"
echo "各 leg 关键文件: traces/rank*/kernel_details.csv / op_statistic.csv / step_trace_time.csv / metrics_win1.log / metrics_win2.log / timed.log / leg.log / analyse.log"
