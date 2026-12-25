#!/usr/bin/env bash
# per-group KV 池 开/关 两腿 decode 算子采集（285B 2P1D 集群）
#
# 目的：打字率下降根因排查（docs/output-consistency-4grp-20261225.md 状态板：待 profiling）。
#   每腿 = 同一集群 + 同权重 + **固定负载**（同一条 79dw4 prompt × PROFILE_REQS 份并发、temp=0、
#   固定 max_tokens——两腿的 step 数/batch/输出内容逐字对齐），只切两处：
#     pgoff: vllm-ascend sfa-dcp-only(385732477) + vllm 0d296ae037，per-group 环境变量删光（SFA/DCP 融合保留）
#     pgon : vllm-ascend dspark-merged(b2a9d314b)  + vllm c2674acb8b，per-group 环境变量 = 集群原状
#   工程目录：复制原工程 W_SRC → 实验副本 W（原工程零接触；per-group 开关/日志/profiler 全在副本）。
#   采集：① 预热（另一条 prompt，小 max_tokens，跑完即止）→ ② 定时负载（index=0 × PROFILE_REQS 份，
#         后台流式）→ ③ 等全部请求的首 token 到齐（= prefill 全部完成，进入纯 decode）
#         → ④ 对 D1 引擎 POST /start_profile（profile_prefix=腿名, max_iterations=PROFILE_STEPS，
#         到步数自动停）→ ⑤ 等 torch_npu profiler 落 kernel_details.csv（rank0）
#         → ⑥ /stop_profile 收尾，前后 /metrics 快照 + 定时负载摘要一起收进 OUT/<腿>/。
#   AL/步数核对：窗口 /metrics 的 Δdrafts 应≈PROFILE_STEPS；两腿 MD5_UNIQ 应完全一致（对齐校验）。
#
# 用法（服务器，cd /hpfs/huawei/yfb/dspark-eval-scripts 后单行粘贴；/hpfs 下目录均为 root 属主，写要 sudo）：
#   sudo bash scripts/tmp/profile-decode-pergroup-ab-20261225.sh bg        # 两腿全跑（pgoff → pgon，约 40~60min）【推荐】
#   DRY_RUN=1 bash scripts/tmp/profile-decode-pergroup-ab-20261225.sh  # 只打印口径，不动集群（只读，可不加 sudo）
#   sudo LEGS="pgoff" bash scripts/tmp/profile-decode-pergroup-ab-20261225.sh bg   # 只跑一腿（补跑/续跑）
#
# pod 集（用户指定，2026-12-25 在跑的 4 台）：
#   tele-4nodes-1m-{pnode,dnode}-yfb-pergroup-ttft-{master,worker}-0
#   用 POD_TAG=xxx 可切到其它 AscendJob（如老的 mtp-nocache）。
#
# 安全约定（沿用 docs/285b-mtp-nocache-ops.md）：
#   - 只在本 AscendJob 自己的 4 个 pod 里按 pattern 杀进程（TERM，绝不全局 pkill）；
#   - 每次停机后确认 活进程:0 / 7100:0 再重启；-9 会被 NPU driver 记仇，不用。
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EVAL_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$EVAL_ROOT"

# ---------------- 口径 ----------------
W_SRC="${W_SRC:-/hpfs/huawei/yfb/indexshare_TeleChat4-285B-4node-2P1D-1M-cmp-dspark}"  # 原工程（只读，绝不改）
W="${W:-/hpfs/huawei/yfb/indexshare_TeleChat4-285B-4node-2P1D-1M-pergroup-prof}"       # 实验副本
POD_TAG="${POD_TAG:-pergroup-ttft}"
OUT="${OUT:-/hpfs/huawei/yfb/pergroup-prof-20261225}"
LEGS="${LEGS:-pgoff pgon}"
PROFILE_REQS="${PROFILE_REQS:-16}"          # 同一 prompt 的并发份数（≈每引擎 decode batch 的一半）
PROFILE_STEPS="${PROFILE_STEPS:-60}"        # 采集的引擎 step 数（max_iterations，到数自动停）
PROFILE_MAX_TOKENS="${PROFILE_MAX_TOKENS:-512}"  # 每条 max_tokens（~120 步，窗口够深）
PROFILE_INDEX="${PROFILE_INDEX:-0}"         # 定时负载取 79dw4 第几条（0 起，含 messages 的序）
WARMUP_INDEX="${WARMUP_INDEX:-1}"           # 预热用另一条，避免污染定时负载的 prefix cache
WARMUP_MAX_TOKENS="${WARMUP_MAX_TOKENS:-64}"
PROFILE_DECODE_DELAY="${PROFILE_DECODE_DELAY:-3}"  # 首token到齐后再等几秒开profile
FIRST_TOKEN_WAIT="${FIRST_TOKEN_WAIT:-900}"  # 等全部首 token 的上限（长 prompt prefill 慢）
SEND_WAIT_S="${SEND_WAIT_S:-1800}"         # 等定时负载全部结束的上限
PROF_WAIT="${PROF_WAIT:-900}"               # 等 kernel_details.csv 落盘的上限
TA_SRC="${TA_SRC:-$(ls /hpfs/huawei/lzx/TA-dataset/100/*79dw4* 2>/dev/null | head -1)}"

# 代码版本（两腿唯一差异之二）
VA_OFF="${VA_OFF:-385732477}"         # vllm-ascend sfa-dcp-only
VL_OFF="${VL_OFF:-0d296ae037}"        # vllm 出厂
VA_ON="${VA_ON:-b2a9d314b}"           # vllm-ascend dspark-merged-20261222
VL_ON="${VL_ON:-c2674acb8b}"          # vllm dspark-merged-20261222

NS=lql
POD_PREFIX="-yfb-${POD_TAG}-"
GIT_PROXY='http://10.127.45.129:3128'

log()  { echo "[$(date '+%F %T')] $*"; }
pods() { sudo kubectl get pods -n "$NS" -o name | grep -- "$POD_PREFIX" | cut -d/ -f2; }
all_ips() { sudo kubectl get pod -n "$NS" -o wide | grep -- "$POD_TAG" | awk '{print $6}'; }
dn_ips() { sudo kubectl get pod -n "$NS" -o wide | grep -- "$POD_TAG" | grep dnode | awk '{print $6}'; }

self_bg() {
  # OUT 在 /hpfs 下（root 属主）：先 sudo 建目录并放开权限，driver 日志才写得了（无论 sudo 还是裸跑都兼容）
  sudo mkdir -p "$OUT"
  sudo chmod 777 "$OUT"
  BG_LOG="$OUT/driver-$(date +%Y%m%d_%H%M%S).log"
  nohup bash "$0" > "$BG_LOG" 2>&1 &
  echo "后台运行: PID=$!"
  echo "run 目录: $OUT"
  echo "日志    : $BG_LOG"
  echo "进度    : tail -f $BG_LOG"
  exit 0
}
[[ "${1:-}" == "bg" ]] && self_bg

echo "== 生效口径 =="
for v in W_SRC W POD_TAG OUT LEGS PROFILE_REQS PROFILE_STEPS PROFILE_MAX_TOKENS PROFILE_INDEX \
         WARMUP_INDEX WARMUP_MAX_TOKENS PROFILE_DECODE_DELAY FIRST_TOKEN_WAIT SEND_WAIT_S \
         PROF_WAIT TA_SRC; do
  printf '  %-22s = %s\n' "$v" "${!v}"
done
printf '  %-22s = pgoff: va=%s vl=%s | pgon: va=%s vl=%s\n' 代码 "$VA_OFF" "$VL_OFF" "$VA_ON" "$VL_ON"

[[ -n "$TA_SRC" && -f "$TA_SRC" ]] || { echo "[ERR] 找不到 79dw4 流量文件（TA_SRC=${TA_SRC:-空}），设 TA_SRC=<文件> 重跑"; exit 1; }

# ---- 前置检查：4 个 pod 都在 Running ----
mapfile -t ALL_PODS < <(pods)
if [[ ${#ALL_PODS[@]} -ne 4 ]]; then
  echo "[ERR] ${POD_TAG} pods 只有 ${#ALL_PODS[@]} 个（应为 4），先按 docs/285b-mtp-nocache-ops.md 第 1 节重建容器"
  exit 1
fi
not_running=$(sudo kubectl get pods -n "$NS" | grep -- "$POD_TAG" | awk '$3 != "Running" {print $1}' | wc -l)
if [[ "$not_running" != "0" ]]; then
  echo "[ERR] 有 $not_running 个 pod 非 Running，先处理（kubectl describe 看原因）"
  exit 1
fi
log "[ok] 4 pods Running: ${ALL_PODS[*]}"

# ---- 实验副本：复制原工程（原工程零接触）----
if [[ -f "$W/vllm.sh" ]]; then
  log "[ok] 实验副本已存在，复用：$W（要重建先删它）"
elif [[ ! -f "$W_SRC/vllm.sh" ]]; then
  echo "[ERR] 原工程不可用：$W_SRC（没有 vllm.sh）。确认后 W_SRC=<原工程> 重跑"
  exit 1
elif [[ "${DRY_RUN:-0}" == "1" ]]; then
  echo "[dry-run] 正式跑时将复制：$W_SRC → $W（排除 vllm_profile，并把副本 *.sh 内指向原工程的绝对路径改写为副本路径）"
else
  log "复制原工程 → 实验副本：$W_SRC → $W"
  if command -v rsync >/dev/null 2>&1; then
    sudo rsync -a --exclude 'vllm_profile' "$W_SRC/" "$W/"
  else
    sudo cp -a "$W_SRC" "$W"
    sudo rm -rf "$W/pnode/vllm_profile" "$W/dnode/vllm_profile"
  fi
  sudo grep -rl "$W_SRC" "$W" --include='*.sh' 2>/dev/null | while IFS= read -r f; do
    [[ -n "$f" ]] && sudo sed -i "s#$W_SRC#$W#g" "$f"
  done || true
  log "[ok] 实验副本就绪：$W"
fi
if [[ ! -f "$W/vllm.sh" && "${DRY_RUN:-0}" != "1" ]]; then
  echo "[ERR] 实验副本 $W 没准备好"; exit 1
fi

# ---- pod 名改写 + 校验：W_SRC 里可能烙着别的 AscendJob 名（如 mtp-nocache）----
# 实测坑（2026-12-25）：cmp-dspark 的 vllm.sh 指向 mtp-nocache pod，起引擎打到老集群上，
# 老引擎占着 7100 → 新引擎 OSError: Address already in use。这里把副本内的旧 job 名统一
# 改写到 POD_TAG，并硬校验副本不得再引用本集群之外的 tele-4nodes-1m-*-yfb-* pod。
if [[ "$POD_TAG" != "mtp-nocache" && -f "$W/vllm.sh" && "${DRY_RUN:-0}" != "1" ]]; then
  hits=$( (sudo grep -rl 'mtp-nocache' "$W" --include='*.sh' 2>/dev/null || true) )
  if [[ -n "$hits" ]]; then
    echo "$hits" | while IFS= read -r f; do
      [[ -n "$f" ]] && sudo sed -i "s/mtp-nocache/$POD_TAG/g" "$f"
    done
    log "[ok] 副本内 pod 名已改写：mtp-nocache → $POD_TAG"
  fi
fi
bad=$( (sudo grep -rho 'tele-4nodes-1m-[a-z]*-yfb-[a-z0-9]*' "$W" --include='*.sh' 2>/dev/null || true) \
      | grep -v -- "-yfb-${POD_TAG}" | sort -u | head -3)
if [[ -n "$bad" && "${DRY_RUN:-0}" != "1" ]]; then
  echo "[ERR] 副本里还引用了本集群之外的 pod 名：$bad"
  echo "      W_SRC($W_SRC) 可能不是 $POD_TAG 集群实际用的工程目录；用 W_SRC=<正确工程> 重跑"
  exit 1
fi

# ---- 空闲检查：集群上还有请求在跑就不动它（FORCE=1 强制）----
if [[ "${FORCE:-0}" != "1" ]]; then
  busy=0
  for ip in $(all_ips); do
    n=$( ( (curl -s --noproxy '*' -m 3 "http://$ip:7100/metrics" 2>/dev/null || true) \
         | grep -E '^vllm:num_requests_(running|waiting)' || true) \
        | awk '{s+=$NF} END{print s+0}')
    busy=$((busy + ${n:-0}))
  done
  if [[ "$busy" -gt 0 ]]; then
    echo "[ERR] 这 4 台上还有 $busy 个在跑/排队请求（可能有别的实验正在用），确认无碍后用 FORCE=1 重试"
    exit 1
  fi
  log "[ok] 集群空闲（running/waiting = 0）"
fi

# ---- 环境变量快照（只在两腿开始前做一次；pgon 腿用它恢复原状）----
sudo mkdir -p "$OUT/envbak-orig"
grep -rl 'VLLM_PER_GROUP_KV_POOLS' "$W" --include='*.sh' 2>/dev/null | sudo tee "$OUT/envbak-orig/files.txt" >/dev/null || true
if [[ ! -s "$OUT/envbak-orig/files.txt" && "${SKIP_ENVBAK_CHECK:-0}" != "1" && -f "$W/vllm.sh" ]]; then
  echo "[ERR] 在 $W 的 *.sh 里没找到 VLLM_PER_GROUP_KV_POOLS——pergroup300 当时的 per-group 开关不在这里"
  echo "      先手动定位（例如 sudo grep -rn VLLM_PER_GROUP_KV_POOLS $W），确认后把文件补进 $OUT/envbak-orig/files.txt 再跑；"
  echo "      或确认集群当前本来就没有 per-group 时，用 SKIP_ENVBAK_CHECK=1 跳过（此时 pgoff/pgon 两腿只差代码版本）"
  exit 1
fi
while IFS= read -r f; do
  [[ -z "$f" ]] && continue
  sudo cp -p "$f" "$OUT/envbak-orig/$(echo "$f" | sed "s#$W/##; s#/#_#g")"
done < "$OUT/envbak-orig/files.txt"
log "[ok] per-group 环境变量出现于：$(tr '\n' ' ' < "$OUT/envbak-orig/files.txt" 2>/dev/null || echo '(none)')"

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  echo "[dry-run] 只打印口径与检查，不跑"
  exit 0
fi

# ---------------- 引擎操作（docs/285b-mtp-nocache-ops.md §3~§7 原样） ----------------
eng_stop() {
  for p in $(pods); do
    sudo kubectl exec "$p" -n "$NS" -- bash -c \
      'for pat in "vllm serve" "EngineCore" "DPCoordinator" multiproc "VLLM::"; do ps -eo pid,args | grep "$pat" | grep -v grep | awk "{print \$1}" | xargs -r kill 2>/dev/null; done' >/dev/null 2>&1
  done
  sleep 90   # 等 NPU 显存正确释放
}

eng_clean() {
  for _ in 1 2 3 4 5; do
    ok=1
    for p in $(pods); do
      n=$(sudo kubectl exec "$p" -n "$NS" -- bash -c 'echo "$(ps -eo pid,args | grep -E "VLLM::|EngineCore|DPCoordinator|vllm serve|multiproc" | grep -v grep | grep -v defunct | wc -l)  $(netstat -tulpn 2>/dev/null | grep -c ":7100")"' 2>/dev/null)
      set -- $n; [[ "${1:-0}" == "0" && "${2:-0}" == "0" ]] || ok=0
    done
    [[ "$ok" == "1" ]] && return 0
    sleep 20
  done
  echo "[warn] 5 轮后仍有进程/端口残留，继续但风险自负" >&2
}

eng_start() {
  (cd "$W" && yes y | sudo bash vllm.sh start) >> "$1" 2>&1
}

eng_wait_ready() {
  for i in $(seq 1 40); do
    ok=0
    for ip in $(sudo kubectl get pod -n "$NS" -o wide | grep -- "$POD_TAG" | awk '{print $6}'); do
      [ "$(curl -s -m 3 -o /dev/null -w '%{http_code}' "http://$ip:7100/v1/models" 2>/dev/null)" = "200" ] && ok=$((ok+1))
    done
    [ "$ok" = "4" ] && { log "[ok] 7100 就绪 4/4"; return 0; }
    sleep 30
  done
  echo "[ERR] 引擎 20 分钟未就绪" >&2; return 1
}

code_checkout() {  # code_checkout <va_sha> <vl_sha> <logfile>
  local va="$1" vl="$2" lf="$3"
  for p in master-0 worker-0; do
    for j in pnode dnode; do
      pod="tele-4nodes-1m-${j}-yfb-${POD_TAG}-${p}"
      echo "== $pod ==" >> "$lf"
      sudo kubectl exec -n "$NS" "$pod" -- bash -lc "export http_proxy=$GIT_PROXY https_proxy=$GIT_PROXY; cd /vllm-workspace/vllm-ascend && git fetch https://github.com/dannyburger26/vllm-ascend.git dspark-merged-20261222 >/dev/null 2>&1; git fetch https://github.com/dannyburger26/vllm-ascend.git sfa-dcp-only >/dev/null 2>&1; git checkout -f $va 2>&1 | tail -1; cd /vllm-workspace/vllm && git fetch https://github.com/dannyburger26/vllm.git dspark-merged-20261222 >/dev/null 2>&1; git checkout -f $vl 2>&1 | tail -1; printf 'ascend='; cd /vllm-workspace/vllm-ascend && git log --oneline -1; printf 'vllm='; cd /vllm-workspace/vllm && git log --oneline -1" >> "$lf" 2>&1
    done
  done
}

env_off() {  # 删光 per-group 环境变量（保留 SFA/DCP 融合开关）
  while IFS= read -r f; do
    [[ -z "$f" ]] && continue
    sudo sed -i '/VLLM_PER_GROUP_KV_POOLS/d' "$f"
  done < "$OUT/envbak-orig/files.txt"
  log "[ok] per-group 环境变量已删（涉及 $(grep -rl VLLM_PER_GROUP_KV_POOLS "$W" --include='*.sh' 2>/dev/null | wc -l) 处残留，应为 0）"
}

env_restore() {  # 从 envbak-orig 恢复 = 集群原状（per-group ON）
  while IFS= read -r f; do
    [[ -z "$f" ]] && continue
    bak="$OUT/envbak-orig/$(echo "$f" | sed "s#$W/##; s#/#_#g")"
    sudo cp -p "$bak" "$f"
  done < "$OUT/envbak-orig/files.txt"
  log "[ok] per-group 环境变量已从快照恢复"
}

send_fixed() {  # send_fixed <m_ip> <index> <reqs> <max_tokens> <logfile>  → 前台跑完；退出码透传
  python3 "$SCRIPT_DIR/pergroup_prof_send.py" --src "$TA_SRC" --index "$2" \
    --reqs "$3" --service "http://$1:8000" --max-tokens "$4" --out "$5"
}

wait_marker() {  # wait_marker <file> <pattern> <timeout_s> → 0=等到，1=超时
  local f="$1" pat="$2" dl=$(( $(date +%s) + $3 ))
  while [[ $(date +%s) -lt $dl ]]; do
    grep -qa "$pat" "$f" 2>/dev/null && return 0
    sleep 3
  done
  return 1
}

wait_pid() {  # wait_pid <pid> <timeout_s> → 0=自然结束，1=超时
  local pid="$1" dl=$(( $(date +%s) + $2 ))
  while [[ $(date +%s) -lt $dl ]]; do
    kill -0 "$pid" 2>/dev/null || return 0
    sleep 5
  done
  return 1
}

metrics_snap() {  # metrics_snap <d1_ip> <outfile>
  curl -s --noproxy '*' -m 10 "http://$1:7100/metrics" | sudo tee "$2" >/dev/null
}

wait_trace() {  # wait_trace <leg> -> echo rank0 ASCEND_PROFILER_OUTPUT 路径（空=失败）
  local leg="$1" deadline=$(( $(date +%s) + PROF_WAIT )) dir=""
  while :; do
    dir=$(sudo find "$W/dnode/vllm_profile" -maxdepth 1 -type d -name "*${leg}*rank0*ascend_pt" -newer "$OUT/$leg/timed_start.marker" 2>/dev/null | head -1)
    if [[ -z "$dir" ]]; then
      # 兜底：前缀没进目录名（老版本）→ 取 timed_start 之后新生成且带 rank0 的最新目录
      dir=$(sudo find "$W/dnode/vllm_profile" -maxdepth 1 -type d -name "*rank0*ascend_pt" -newer "$OUT/$leg/timed_start.marker" 2>/dev/null | sort | tail -1)
    fi
    if [[ -n "$dir" ]]; then
      kcsv=$(sudo find "$dir" -name kernel_details.csv 2>/dev/null | head -1)
      [[ -n "$kcsv" ]] && { echo "$dir"; return 0; }
    fi
    [[ $(date +%s) -ge $deadline ]] && { echo ""; return 1; }
    sleep 30
  done
}

collect() {  # collect <leg> <prof_dir>
  local leg="$1" pd="$2"
  sudo find "$pd/ASCEND_PROFILER_OUTPUT" -maxdepth 1 -type f \( -name 'kernel_details.csv' -o -name 'op_statistic.csv' -o -name 'step_trace_time.csv' -o -name 'api_statistic.csv' \) -exec cp -p {} "$OUT/$leg/" \; 2>/dev/null || true
  sudo chmod 644 "$OUT/$leg/"*.csv 2>/dev/null || true
  (ls -t "$W"/pnode/*.log 2>/dev/null | head -1 | sudo xargs -r grep -ahE 'Per-group KV pools|NPU KV cache size' 2>/dev/null | tail -3 || true) | sudo tee "$OUT/$leg/engine_pools.log" >/dev/null
  (ls -t "$W"/dnode/*.log 2>/dev/null | head -1 | sudo xargs -r grep -ahE 'Per-group KV pools' 2>/dev/null | tail -3 || true) | sudo tee -a "$OUT/$leg/engine_pools.log" >/dev/null
  log "[ok] $leg 产物已收进 $OUT/$leg/"
}

leg_run() {  # leg_run <leg>
  local leg="$1" lf="$OUT/$leg/leg.log"
  sudo mkdir -p "$OUT/$leg"
  sudo chmod 777 "$OUT/$leg"
  : > "$OUT/$leg/warmup.log" 2>/dev/null || true
  : > "$OUT/$leg/timed.log" 2>/dev/null || true
  sudo touch "$OUT/$leg/leg_start.marker"
  log "======== 腿 $leg 开始 ========"

  # 1) 代码版本
  if [[ "$leg" == "pgoff" ]]; then code_checkout "$VA_OFF" "$VL_OFF" "$lf"; else code_checkout "$VA_ON" "$VL_ON" "$lf"; fi

  # 2) 环境变量
  if [[ "$leg" == "pgoff" ]]; then env_off; else env_restore; fi
  sudo grep -rhn 'VLLM_PER_GROUP_KV_POOLS\|VLLM_ASCEND_FUSE_SFA_DCP' "$W" --include='*.sh' 2>/dev/null | head -6 | sudo tee -a "$lf" >/dev/null

  # 3) 重启引擎（停 → 净 → 起 → 等 → proxy）
  eng_stop; eng_clean
  eng_start "$lf"
  eng_wait_ready

  # 3.1) 引擎日志必须落在实验副本（防止 pod 挂载钉死原工程目录）
  newest_log=$( (ls -t "$W"/pnode/*.log 2>/dev/null || true) | head -1)
  if [[ -z "$newest_log" || ! "$newest_log" -nt "$OUT/$leg/leg_start.marker" ]]; then
    echo "[ERR] 新引擎日志没落在 $W/pnode（最新：${newest_log:-无}）——启动可能仍写进了原工程（pod 挂载钉死）" | sudo tee -a "$lf" >/dev/null
    echo "      处置：用实验副本重建 pod（ACJOB_WORKING_DIR_* 指向 $W/{pnode,dnode}）后再跑" | sudo tee -a "$lf" >/dev/null
    exit 1
  fi
  log "[ok] 引擎日志落在实验副本：$newest_log"

  # 3.5) 配置生效性校验：pgoff 不能有 per-group 行、pgon 必须有——不匹配立即中止
  sleep 10
  pool_line=$( (ls -t "$W"/pnode/*.log 2>/dev/null | head -1 | sudo xargs -r grep -ah 'Per-group KV pools enabled' 2>/dev/null || true) | tail -1)
  if [[ "$leg" == "pgoff" && -n "$pool_line" ]]; then
    echo "[ERR] pgoff 腿引擎日志仍有 per-group（$pool_line）——环境变量没删干净，中止本腿" | sudo tee -a "$lf" >/dev/null
    exit 1
  fi
  if [[ "$leg" == "pgon" && -z "$pool_line" ]]; then
    echo "[ERR] pgon 腿引擎日志没有 'Per-group KV pools enabled'——per-group 没生效，中止本腿" | sudo tee -a "$lf" >/dev/null
    exit 1
  fi
  log "[ok] 配置校验通过：${pool_line:-pgoff（无 per-group 行，符合预期）}"

  (cd "$W" && yes y | sudo bash proxy.sh start) >> "$lf" 2>&1
  sleep 5

  # 4) 固定负载：预热（另一条 prompt，小 max_tokens）→ 定时负载（index=0，后台）
  m=$(sudo kubectl get pod -n "$NS" -o wide | grep -- "$POD_TAG" | grep pnode | grep master | awk '{print $6}')
  d1=$(dn_ips | head -1)
  log "P master=$m  D1=$d1（采集 D1 引擎）"
  log "预热：index=$WARMUP_INDEX × $PROFILE_REQS 份，max_tokens=$WARMUP_MAX_TOKENS（前台，跑完即止）"
  if ! send_fixed "$m" "$WARMUP_INDEX" "$PROFILE_REQS" "$WARMUP_MAX_TOKENS" "$OUT/$leg/warmup.log" >> "$lf" 2>&1; then
    echo "[warn] 预热有失败（见 $OUT/$leg/warmup.log），继续" | sudo tee -a "$lf" >/dev/null
  fi

  sudo touch "$OUT/$leg/timed_start.marker"
  nohup python3 "$SCRIPT_DIR/pergroup_prof_send.py" --src "$TA_SRC" --index "$PROFILE_INDEX" \
    --reqs "$PROFILE_REQS" --service "http://$m:8000" \
    --max-tokens "$PROFILE_MAX_TOKENS" --out "$OUT/$leg/timed.log" >/dev/null 2>&1 &
  sender_pid=$!
  echo "$sender_pid" > "$OUT/$leg/sender.pid"
  log "定时负载已起：index=$PROFILE_INDEX × $PROFILE_REQS 份，max_tokens=$PROFILE_MAX_TOKENS → $OUT/$leg/timed.log"
  if ! wait_marker "$OUT/$leg/timed.log" FIRST_TOKEN_ALL "$FIRST_TOKEN_WAIT"; then
    echo "[ERR] $leg: ${FIRST_TOKEN_WAIT}s 内没有等到 FIRST_TOKEN_ALL（首 token 未到齐，见 $OUT/$leg/timed.log），中止" | sudo tee -a "$lf" >/dev/null
    kill "$sender_pid" 2>/dev/null || true
    exit 1
  fi
  sleep "$PROFILE_DECODE_DELAY"

  # 5) 采集 PROFILE_STEPS 步（max_iterations 到数自动停；prefill 已完成，采的是纯 decode step）
  metrics_snap "$d1" "$OUT/$leg/metrics_win1.log"
  log "START_PROFILE leg=$leg max_iterations=$PROFILE_STEPS($(date '+%F %T'))"
  curl -s --noproxy '*' -X POST "http://$d1:7100/start_profile" \
    -H 'Content-Type: application/json' -d "{\"profile_prefix\":\"$leg\",\"max_iterations\":$PROFILE_STEPS}" | head -c 200
  echo
  pd=$(wait_trace "$leg")
  curl -s --noproxy '*' -X POST "http://$d1:7100/stop_profile" | head -c 200
  echo
  metrics_snap "$d1" "$OUT/$leg/metrics_win2.log"
  log "STOP_PROFILE 已发（worker 达到 $PROFILE_STEPS 步自动停），窗口后 metrics 已抓"
  if [[ -z "$pd" ]]; then
    echo "[ERR] $leg: $PROF_WAIT 秒内没等到 kernel_details.csv（找 $W/dnode/vllm_profile/*${leg}*）" | sudo tee -a "$lf" >/dev/null
  else
    log "[ok] $leg trace 目录: $pd"
    collect "$leg" "$pd"
  fi

  # 6) 等定时负载跑完 → 摘要（两腿对照：MD5_UNIQ/块数应一致；AL 来自窗口 metrics 差值）
  if ! wait_pid "$sender_pid" "$SEND_WAIT_S"; then
    echo "[warn] $leg 定时负载 ${SEND_WAIT_S}s 未结束（sender.pid=$sender_pid），先收现有产物" | sudo tee -a "$lf" >/dev/null
  fi
  al_line=$(python3 - "$OUT/$leg/metrics_win1.log" "$OUT/$leg/metrics_win2.log" <<'PY'
import re, sys
def load(p):
    d = {}
    for l in open(p, errors="replace"):
        m = re.match(r'^(\S+?)(\{[^}]*\})?\s+([0-9.eE+-]+)\s*$', l.strip())
        if m: d[m.group(1) + (m.group(2) or '')] = float(m.group(3))
    return d
a, b = load(sys.argv[1]), load(sys.argv[2])
def delta(suf):
    return sum(v - a.get(k, 0.0) for k, v in b.items() if k.split('{')[0].endswith(suf))
acc, dr = delta('spec_decode_num_accepted_tokens_total'), delta('spec_decode_num_drafts_total')
print(f"窗口 Δaccepted {acc:.0f}  Δdrafts {dr:.0f}  → AL = {1 + acc / dr:.4f}" if dr else "窗口没有 spec_decode 指标（AL 算不出）")
PY
)
  log "== $leg 摘要：$al_line"
  (grep -aE 'SEND_ALL|FIRST_TOKEN_ALL|ALL_DONE|MD5_UNIQ|REQ .* (OK|ERR)' "$OUT/$leg/timed.log" | tail -14 || true) | sudo tee -a "$lf" >/dev/null
  grep -aE 'FIRST_TOKEN_ALL|ALL_DONE|MD5_UNIQ' "$OUT/$leg/timed.log" || true
}

# ---------------- 主流程 ----------------
sudo mkdir -p "$OUT"
sudo chmod 777 "$OUT"
for leg in $LEGS; do leg_run "$leg"; done

log "======== 全部完成，产物在 $OUT =="
for leg in $LEGS; do
  echo "--- $leg ---"
  sudo ls -la "$OUT/$leg/" 2>/dev/null | grep -E 'csv|log$|pid' || true
done

cat <<EOF

下一步（把算子明细带回本地，两条单行命令，在终端里分别粘贴执行）：
  python3 /hpfs/huawei/yfb/dump_file.py $OUT/pgoff/kernel_details.csv $OUT/pgon/kernel_details.csv
  python3 /hpfs/huawei/yfb/dump_file.py $OUT/pgoff/op_statistic.csv $OUT/pgon/op_statistic.csv $OUT/pgoff/step_trace_time.csv $OUT/pgon/step_trace_time.csv $OUT/pgoff/metrics_win1.log $OUT/pgon/metrics_win1.log
终端输出存成文件后带回本地，用 scripts/decode_trace_dump.py 解码（dspark-analysis 仓库）。
磁盘清理（确认收完产物后手动执行，profiler 会给 16 个 rank 各写 ~1GB）：
  sudo rm -rf $W/dnode/vllm_profile/*_ascend_pt
EOF
