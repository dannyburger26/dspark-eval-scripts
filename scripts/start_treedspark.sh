#!/usr/bin/env bash
# Xing4-29B + DSpark tree speculative decode serving script
# Usage: ./start_treedspark.sh [start|stop|status|log]
set -euo pipefail

# Pin working dir to the script location so logs/.pid/.logpath land next to
# the script regardless of the caller's cwd.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# =====================================================================
# Config section
# =====================================================================
# 工作根：日志/结果等派生目录统一放这里，不用脚本所在目录（脚本在 scripts/ 下）
WORK_ROOT="${WORK_ROOT:-/path/to/work}"

MODEL_PATH="${MODEL_PATH:-/path/to/target-model-29b}"
DRAFT_PATH="${DRAFT_PATH:-/path/to/drafts/b15}"

SERVED_NAME="xing4_0"
PORT=8010
TP="${TP:-4}"             # tensor-parallel, needs TP NPUs
DP=1
MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"   # 默认单请求串行；提速可用 MAX_NUM_SEQS=8/16 覆盖
MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"   # 256k；en/zh 最长 prompt 约 14.4 万 token，128k(131072) 不够
MAX_BATCHED_TOKENS=8192
GPU_MEM_UTIL=0.85

# -- speculative decode ------------------------------------------------
SPEC_MODE="${SPEC_MODE:-tree}"  # tree = tree spec, linear = plain dspark chain
TREE_SPEC="${TREE_SPEC:-1}"     # 1=支持树投机(服务器1)，0=无树(服务器2)；0 时不传 tree_spec_config
NUM_SPEC="${NUM_SPEC:-7}"   # draft depth = draft 的 block_size（bs）。必须与草稿 config.json 的 block_size 一致（b7 草稿 = 7）
# 投机方法：dspark（独立草稿，默认）/ mtp（主模型内置 MTP 层，无独立草稿）。
# mtp 时用 --speculative-config method=mtp + index_share_for_mtp_iteration。
SPEC_METHOD="${SPEC_METHOD:-dspark}"
INDEX_SHARE_FOR_MTP_ITERATION="${INDEX_SHARE_FOR_MTP_ITERATION:-true}"
BUDGET=16               # tree node budget (excluding root)
TOPK=4                  # per-depth expansion width (scalar fallback)
# branch_ks: per-depth expansion widths. Empty = use fixed TOPK.
# WARNING: when set, TOPK must be > 1 (several gates still read topk; topk=1 breaks silently)
# Recommended: "1,1,2,2,2,2,2" - first two layers single-path, then two children
BRANCH_KS=""

# ASD (approximate speculative decoding): linear (single-chain) only; tree is rejected.
# 0=off (strict verifier, default) 1=on (equivalent to VLLM_ASCEND_ENABLE_ASD=1).
# Requires SPEC_MODE=linear and temperature=0 (bench.sh pins temperature=0).
ASD_ENABLE="${ASD_ENABLE:-0}"
if [[ "$ASD_ENABLE" == "1" && "$SPEC_MODE" != "linear" ]]; then
  echo "ERROR: ASD_ENABLE=1 requires SPEC_MODE=linear (ASD rejects branching token trees)" >&2
  exit 1
fi

# -- cudagraph ---------------------------------------------------------
# tree spec verify=1+16=17; linear verify=1+7=8
# production-verified sizes: 7=draft depth, 8=1+7(anchor+draft), 17=1+16(verify),
# then batch-expansion slots. Linear only needs [7, 8].
# ⚠️ 捕获尺寸必须覆盖「实际会出现的每步 token 数」= max_num_seqs × verify。
#    尺寸全部落在范围外时 vLLM 会把列表过滤空，并把 cudagraph_mode 降级成 NONE
#    → 全程 eager（decode 慢 ~7 倍，29B 实测 23 vs 178 tok/s）。
#    所以 NUM_SPEC≠7 时按 NUM_SPEC/BUDGET/MAX_NUM_SEQS 动态生成，不再硬编码 7 步。
if [[ "$SPEC_MODE" == "linear" ]]; then
  VERIFY=$(( NUM_SPEC + 1 ))        # anchor + draft depth
else
  VERIFY=$(( BUDGET + 1 ))          # 1 + tree budget
fi
MAX_STEP=$(( MAX_NUM_SEQS * VERIFY ))
if (( NUM_SPEC == 7 )) && [[ "$SPEC_MODE" == "linear" ]]; then
  CUDAGRAPH_SIZES="[7, 8, 12, 13, 15, 16]"
elif (( NUM_SPEC == 7 )); then
  CUDAGRAPH_SIZES="[7, 8, 11, 12, 13, 15, 16, 17, 19, 21, 23, 25, 27, 29, 31, 33, 66, 99, 132, 165, 198, 264, 396, 462, 528]"
else
  # 单请求每步 token 数 = 1..VERIFY（树被部分接受时宽度会变），满批再补一个 MAX_STEP
  CUDAGRAPH_SIZES=""
  for (( s = 1; s <= VERIFY; s++ )); do
    CUDAGRAPH_SIZES="${CUDAGRAPH_SIZES}${CUDAGRAPH_SIZES:+, }${s}"
  done
  if (( MAX_STEP > VERIFY )); then
    CUDAGRAPH_SIZES="${CUDAGRAPH_SIZES}, ${MAX_STEP}"
  fi
  CUDAGRAPH_SIZES="[${CUDAGRAPH_SIZES}]"
fi
CUDAGRAPH_MODE="FULL_DECODE_ONLY"

# -- profiler ----------------------------------------------------------
# 评测吞吐时建议 ENABLE_PROFILER=false（torch profiler 有开销会污染吞吐，且占磁盘）
ENABLE_PROFILER="${ENABLE_PROFILER:-true}"
# prefix caching：0=关（默认，保证可复现）；1=开（--enable-prefix-caching）
# 缓存命中会走不同的注意力计算路径，是「同实例第二遍漂移」的主要来源，评测口径上统一关掉。
ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-0}"
if [[ "$ENABLE_PREFIX_CACHING" == "1" ]]; then
  PREFIX_CACHE_ARGS=(--enable-prefix-caching)
else
  PREFIX_CACHE_ARGS=(--no-enable-prefix-caching)
fi
PROFILER_DIR="${PROFILER_DIR:-${WORK_ROOT}/vllm-prof}"   # 绝对路径，不散到 scripts/ 下
WITH_STACK=false          # true increases overhead and trace size

# -- runtime env vars (mirror the known-good launch command) -----------
# HCCL communication
export HCCL_INTRA_PCIE_ENABLE=1
export HCCL_INTRA_ROCE_ENABLE=0
export HCCL_OP_EXPANSION_MODE="AIV"
export HCCL_BUFFSIZE=1024
# 确定性口径（AL 可复现）：DETERMINISM=strict4（默认）| legacy
#   strict4 = HCCL + LCCL + 关掉 matmul K shuffle/shift（4 个变量，统一口径）
#   legacy  = 仅 HCCL_DETERMINISTIC=strict（历史基线口径；gsm8k MageTree 8.102 vs strict4 的 8.291）
# 两者数值不同，跨口径不可直接比。
DETERMINISM="${DETERMINISM:-strict4}"
if [[ "$DETERMINISM" == "legacy" ]]; then
  export HCCL_DETERMINISTIC=strict
  unset LCCL_DETERMINISTIC ATB_MATMUL_SHUFFLE_K_ENABLE CLOSE_MATMUL_K_SHIFT
else
  export HCCL_DETERMINISTIC=true
  export LCCL_DETERMINISTIC=1
  export ATB_MATMUL_SHUFFLE_K_ENABLE=0
  export CLOSE_MATMUL_K_SHIFT=1
fi

# model / inference
# BOTH tree and linear use v2. Linear = tree with enabled:false (same v2 speculator
# AscendDSparkSpeculator + FULL_DECODE_ONLY graph). The earlier "linear needs v1/
# eager" was a wrong guess; the real root cause was the dspark_bonus_anchor bug.
export VLLM_ASCEND_ENABLE_MLA_HOIST_PROJ=1
export VLLM_USE_V1=1
export VLLM_USE_V2_MODEL_RUNNER=1          # both tree and linear
export VLLM_ASCEND_TREE_KV_COMPACT_GRAPH=1   # tree KV compact graph
export VLLM_ASCEND_TREE_DEBUG=0              # disable tree debug
export VLLM_ASCEND_TREE_MASK_MODE="${VLLM_ASCEND_TREE_MASK_MODE:-0}"  # 0=defaultMask(rect) 9=treeMask(square); mode=0 is faster, keep 0
export VLLM_ASCEND_ENABLE_ASD="$ASD_ENABLE"  # ASD regret-budget acceptance (linear only)

# NPU / CPU resources
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3}"
export CPU_AFFINITY_CONF="${CPU_AFFINITY_CONF:-0}"   # 与 offline_tree_bench.py 对齐，默认 0 不绑定亲和
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=2
export TASK_QUEUE_ENABLE=0
export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"
# jemalloc is an optional perf optimization; only preload if present (some pods lack it)
if [[ -f /usr/lib/aarch64-linux-gnu/libjemalloc.so.2 ]]; then
  export LD_PRELOAD="/usr/lib/aarch64-linux-gnu/libjemalloc.so.2${LD_PRELOAD:+:${LD_PRELOAD}}"
fi

# NOTE: LOCAL_RANK and friends may be polluted by a previous TP=16 job as a
# multi-value string like "0,1,2,...,15", which crashes vllm startup. We do NOT
# unset here; instead start() uses `env -u` to clear them only inside the vllm
# process - no impact on the script shell or other tasks.

RUN_TAG="${RUN_TAG:-treedspark}"
# 日志用绝对路径，放到工作根下的专门子目录（WORK_ROOT 见配置区开头）。
LOG_DIR="${LOG_DIR:-${WORK_ROOT}/logs/treedspark}"
TS="$(date +%m%d-%H%M%S)"
LOG_FILE="${LOG_DIR}/test-${TS}-${RUN_TAG}.txt"
# 绝对路径：相对路径依赖调用方的 CWD，exp 脚本换个目录跑就会 "no PID file" → stop 杀不掉服务。
# 可被覆盖：online_core.sh 会传 run 专属路径，避免同机多个 run 互相覆盖同一个 PID 文件。
PID_FILE="${PID_FILE:-${WORK_ROOT}/.vllm-${PORT}.pid}"
# LOG_FILE is timestamped and recomputed on every run, so persist the real log
# path; otherwise log/status would tail a non-existent file.
LOG_PTR="${LOG_PTR:-${WORK_ROOT}/.vllm-${PORT}.logpath}"
# Refuse to start if another vllm job is already running (avoid stealing NPU and
# OOM-ing their task). Override with ALLOW_SHARED_NPU=1.
ALLOW_SHARED_NPU="${ALLOW_SHARED_NPU:-0}"

# =====================================================================
# PID identity check - prevent killing someone else's process via PID reuse
# =====================================================================
# kill -0 only proves "a process exists at this PID", not "it is our vllm".
# Container PID spaces are small and recycle fast, so after a crash the same
# PID may belong to a stranger. Verify the cmdline before any kill.
verify_pid() {
  local pid="$1" args
  [[ -n "$pid" ]] || return 1
  kill -0 "$pid" 2>/dev/null || return 1
  args="$(ps -p "$pid" -o args= 2>/dev/null || true)"
  [[ -n "$args" ]] || return 1
  [[ "$args" == *"vllm serve"* || "$args" == *"vllm.entrypoints"* ]] || return 1
  [[ "$args" == *"--port ${PORT}"* || "$args" == *"--port=${PORT}"* ]] || return 1
  return 0
}

pid_identity() {
  local pid="$1"
  if ! kill -0 "$pid" 2>/dev/null; then echo "(process gone)"; return; fi
  ps -p "$pid" -o args= 2>/dev/null | cut -c1-120 || echo "(unreadable)"
}

# 兜底检查：PID 文件不可靠时（记的是包装进程 / PID 被复用 / TERM 后进程换了身份
# 导致没敢 kill -9），按「端口 + 主模型」列出疑似残留。
# ⚠️ 默认**只报告不杀**：同一台机器上别的容器/任务很可能也跑着同端口同模型的 vllm，
#    历史上按端口/全局 pkill 误杀过别人的服务。确认候选都是自己的之后，
#    再用 SWEEP_LEFTOVER=kill 才会真杀，且只杀匹配进程及其子进程（不用 npu-smi 全局扫）。
sweep_leftover_vllm() {
  local mode="${SWEEP_LEFTOVER:-report}" pid args n=0
  for pid in $(pgrep -f "vllm serve" 2>/dev/null || true); do
    args="$(ps -p "$pid" -o args= 2>/dev/null || true)"
    [[ -n "$args" ]] || continue
    [[ "$args" == *"--port ${PORT}"* || "$args" == *"--port=${PORT}"* ]] || continue
    [[ "$args" == *"$MODEL_PATH"* ]] || continue
    n=$((n + 1))
    if [[ "$mode" == "kill" ]]; then
      echo "[STOP] 清理残留 vllm serve (pid=$pid) 及其子进程"
      kill -9 "$pid" 2>/dev/null || true
      pkill -9 -P "$pid" 2>/dev/null || true
    else
      echo "[STOP] 疑似残留 vllm serve (pid=$pid): $(pid_identity "$pid" | cut -c1-110)"
    fi
  done
  if [[ "$mode" != "kill" && $n -gt 0 ]]; then
    echo "[STOP] 共 $n 个候选。确认都是你自己的服务后再跑：SWEEP_LEFTOVER=kill bash $0 stop"
  fi
}

# 递归列出某进程的子孙（先深层后浅层），用于「主进程被杀后收尾它的 worker」
collect_descendants() {
  local p="$1" c
  for c in $(pgrep -P "$p" 2>/dev/null || true); do
    collect_descendants "$c"
    echo "$c"
  done
}

# 从 npu-smi info 的进程表里取出 PID（字段里所有纯数字且 >1 的都当候选，随后用 ps 校验）
npu_pids() {
  command -v npu-smi >/dev/null 2>&1 || return 0
  npu-smi info 2>/dev/null | awk -F'|' '
    NF>=3 {
      p=$3; gsub(/[ \t]/,"",p);
      if (p ~ /^[0-9]+$/ && p+0>1) { print p; next }
      if ($0 ~ /VLLM|python|Engine|Worker|vllm/) {
        for(i=2;i<=NF;i++){g=$i; gsub(/[ \t]/,"",g); if (g ~ /^[0-9]+$/ && g+0>1) print g}
      }
    }' | sort -un
}

# 判定某个 PID 是不是「我们这个服务」的：
#   1) 它自己的 cmdline 里带主模型或草稿路径；或
#   2) 沿 PPID 往上能找到 cmdline 带主模型/草稿路径的 vllm serve / vllm.entrypoints。
# 都不是 → 可能是别的容器/任务，只报告不动它。
is_ours_pid() {
  local pid="$1" args ppid pargs p i
  args="$(ps -p "$pid" -o args= 2>/dev/null || true)"
  [[ -n "$args" ]] || return 1
  [[ -n "$MODEL_PATH" && "$args" == *"$MODEL_PATH"* ]] && return 0
  [[ -n "$DRAFT_PATH" && "$args" == *"$DRAFT_PATH"* ]] && return 0
  p="$pid"
  for i in $(seq 1 12); do
    ppid="$(ps -p "$p" -o ppid= 2>/dev/null | tr -d ' ' || true)"
    [[ -n "$ppid" && "$ppid" != "0" && "$ppid" != "1" ]] || break
    pargs="$(ps -p "$ppid" -o args= 2>/dev/null || true)"
    if [[ "$pargs" == *"vllm serve"* || "$pargs" == *"vllm.entrypoints"* ]]; then
      [[ -n "$MODEL_PATH" && "$pargs" == *"$MODEL_PATH"* ]] && return 0
      [[ -n "$DRAFT_PATH" && "$pargs" == *"$DRAFT_PATH"* ]] && return 0
    fi
    p="$ppid"
  done
  return 1
}

# 自己或自己的祖先（绝不因为出现在 npu-smi 里就把调用方/run 脚本杀掉）
is_self_or_ancestor() {
  local target="$1" p="$$" ppid i
  for i in $(seq 1 20); do
    [[ "$p" == "$target" ]] && return 0
    ppid="$(ps -p "$p" -o ppid= 2>/dev/null | tr -d ' ' || true)"
    [[ -n "$ppid" && "$ppid" != "0" ]] || break
    p="$ppid"
  done
  return 1
}

# 用 npu-smi 找出仍占着 NPU 的进程，**按 PID** 清理（不按进程名，所以不会误伤同名进程）。
#   默认：npu-smi 列出的全部清掉；KILL_NPU_ONLY_OURS=1 时只清能归属到自己服务的。
#   兜底：**循环多轮**（STOP_ROUNDS=5、STOP_ROUND_WAIT=3）：第 1 轮 TERM → 5s → -9，
#   之后每轮重新扫 npu-smi，对还占着的直接 -9；全部清空就提前结束。
#   轮数用完还在的会明确报出来（stat 含 D 的进程 kill -9 无效，只能等或重启节点）。
stop_by_npu_smi() {
  command -v npu-smi >/dev/null 2>&1 || return 0
  local rounds="${STOP_ROUNDS:-5}" wait_s="${STOP_ROUND_WAIT:-3}" r pids targets p left=""
  for r in $(seq 1 "$rounds"); do
    pids="$(npu_pids)"
    targets=""
    for p in $pids; do
      [[ "$p" == "1" ]] && continue
      ps -p "$p" >/dev/null 2>&1 || continue          # npu-smi 里还列着但进程已退出
      is_self_or_ancestor "$p" && continue
      if [[ "${KILL_NPU_ONLY_OURS:-0}" == "1" ]] && ! is_ours_pid "$p"; then
        [[ "$r" == "1" ]] && echo "[STOP] 不能归属到本次服务，跳过：$(ps -p "$p" -o pid=,args= 2>/dev/null | cut -c1-120)"
        continue
      fi
      targets="$targets $p"
    done
    if [[ -z "${targets// /}" ]]; then
      echo "[STOP] npu-smi：第 ${r} 轮检查，已无残留进程"
      return 0
    fi
    echo "[STOP] npu-smi：第 ${r}/${rounds} 轮，按 PID 清理：$targets"
    for p in $targets; do
      echo "         $(ps -p "$p" -o pid=,stat=,etime=,args= 2>/dev/null | cut -c1-140)"
    done
    if [[ "$r" == "1" ]]; then
      for p in $targets; do kill "$p" 2>/dev/null || true; done
      sleep 5
    fi
    for p in $targets; do kill -9 "$p" 2>/dev/null || true; done
    sleep "$wait_s"
  done

  pids="$(npu_pids)"
  for p in $pids; do
    [[ "$p" == "1" ]] && continue
    ps -p "$p" >/dev/null 2>&1 || continue
    is_self_or_ancestor "$p" && continue
    left="$left $p"
  done
  if [[ -n "${left// /}" ]]; then
    echo "[STOP] ⚠️ ${rounds} 轮后仍占着 NPU 的进程：$left"
    for p in $left; do
      echo "         $(ps -p "$p" -o pid=,stat=,etime=,args= 2>/dev/null | cut -c1-140)"
    done
    echo "         stat 含 D 的进程 kill -9 无效（不可中断 I/O），只能等它自己退出或重启节点。"
    return 1
  fi
  echo "[STOP] npu-smi：${rounds} 轮内已清空"
  return 0
}

# Read the real log path for this run (fall back to the current timestamp name).
resolve_log() {
  if [[ -f "$LOG_PTR" ]]; then cat "$LOG_PTR"; else echo "$LOG_FILE"; fi
}

# =====================================================================
# Preflight checks
# =====================================================================
preflight() {
  local err=0

  [[ -d "$MODEL_PATH" ]] || { echo "[ERR] model path not found: $MODEL_PATH"; err=1; }
  if [[ "$SPEC_METHOD" != "mtp" ]]; then
    [[ -d "$DRAFT_PATH" ]] || { echo "[ERR] draft path not found: $DRAFT_PATH"; err=1; }
  fi

  if command -v ss >/dev/null 2>&1 && ss -ltn 2>/dev/null | grep -q ":${PORT}\b"; then
    echo "[ERR] port ${PORT} already in use:"; ss -ltnp 2>/dev/null | grep ":${PORT}\b" || true; err=1
  fi

  if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    local existing; existing="$(cat "$PID_FILE")"
    if verify_pid "$existing"; then
      echo "[ERR] instance already running (PID $existing); run: $0 stop"; err=1
    else
      echo "[WARN] stale PID file; PID $existing was reused by another process, cleaning up"
      echo "      that PID is now: $(pid_identity "$existing")"
      rm -f "$PID_FILE" "$LOG_PTR"
    fi
  fi

  # guard: refuse to start if another vllm job is running on this host
  if [[ "$ALLOW_SHARED_NPU" != "1" ]] && pgrep -f "vllm serve|vllm.entrypoints" >/dev/null 2>&1; then
    echo "[ERR] another vllm process detected; starting would steal NPU memory and may OOM it:"
    pgrep -af "vllm serve|vllm.entrypoints" 2>/dev/null | cut -c1-140 | head -5
    echo "      to share NPU explicitly, run: ALLOW_SHARED_NPU=1 $0 start"
    err=1
  fi

  local n_npu
  n_npu="$(echo "$ASCEND_RT_VISIBLE_DEVICES" | tr ',' '\n' | grep -c . || true)"
  if (( n_npu < TP )); then
    echo "[ERR] ASCEND_RT_VISIBLE_DEVICES has ${n_npu} device(s) but TP=${TP}"; err=1
  fi

  (( err == 0 )) || exit 1
  echo "[OK] preflight passed (NPU: ${ASCEND_RT_VISIBLE_DEVICES}, TP=${TP})"
}

# =====================================================================
# Build tree_spec_config JSON
# =====================================================================
build_tree_spec_config() {
  if [[ "$SPEC_MODE" == "linear" ]]; then
    # linear dspark: tree disabled, use the linear proposer path
    echo '{"enabled":false}'
    return
  fi
  # tree spec
  if [[ -n "$BRANCH_KS" ]]; then
    if (( TOPK <= 1 )); then
      echo "[ERR] branch_ks requires TOPK > 1 (otherwise use_tree_pos/tree_mask/rejection gates take the wrong branch)" >&2
      exit 1
    fi
    echo "{\"enabled\":true,\"method\":\"best_first\",\"budget\":${BUDGET},\"topk\":${TOPK},\"branch_ks\":[${BRANCH_KS}]}"
  else
    echo "{\"enabled\":true,\"method\":\"best_first\",\"budget\":${BUDGET},\"topk\":${TOPK}}"
  fi
}

# =====================================================================
# Start
# =====================================================================
start() {
  preflight
  mkdir -p "$LOG_DIR"

  local spec_cfg compile_cfg prof_cfg add_cfg
  if [[ "$SPEC_METHOD" == "mtp" ]]; then
    if [[ "$INDEX_SHARE_FOR_MTP_ITERATION" == "none" ]]; then
      spec_cfg=$(printf '{"num_speculative_tokens": %d, "method": "mtp"}' "$NUM_SPEC")
    else
      spec_cfg=$(printf '{"num_speculative_tokens": %d, "method": "mtp", "index_share_for_mtp_iteration": %s}' \
                 "$NUM_SPEC" "$INDEX_SHARE_FOR_MTP_ITERATION")
    fi
  else
    spec_cfg=$(printf '{"num_speculative_tokens": %d, "method": "dspark", "model": "%s"}' \
               "$NUM_SPEC" "$DRAFT_PATH")
  fi
  compile_cfg=$(printf '{"cudagraph_capture_sizes": %s, "cudagraph_mode": "%s"}' \
                "$CUDAGRAPH_SIZES" "$CUDAGRAPH_MODE")
  if [[ "$TREE_SPEC" == "1" ]]; then
    add_cfg=$(printf '{"tree_spec_config": %s, "enable_cpu_binding": true}' \
              "$(build_tree_spec_config)")
  else
    add_cfg='{}'
  fi

  local -a prof_args=()
  if [[ "$ENABLE_PROFILER" == "true" ]]; then
    prof_cfg=$(printf '{"profiler": "torch", "torch_profiler_dir": "%s", "torch_profiler_with_stack": %s}' \
               "$PROFILER_DIR" "$WITH_STACK")
    prof_args=(--profiler-config "$prof_cfg")
    mkdir -p "$PROFILER_DIR"
  fi

  # JSON self-check: full-width punctuation (e.g. U+FF0C comma) breaks JSON
  # parsing. python3 json.loads below catches it authoritatively.
  local j
  for j in "$spec_cfg" "$compile_cfg" "$add_cfg"; do
    if command -v python3 >/dev/null 2>&1; then
      python3 -c 'import json,sys; json.loads(sys.argv[1])' "$j" 2>/dev/null \
        || { echo "[ERR] JSON parse failed (check full-width chars like U+FF0C comma): $j"; exit 1; }
    fi
  done

  echo "----------------------------------------"
  echo "model     : $MODEL_PATH"
  echo "draft     : $DRAFT_PATH"
  echo "port/name : $PORT / $SERVED_NAME"
  echo "parallel  : TP=$TP DP=$DP  max_num_seqs=$MAX_NUM_SEQS"
  echo "determinism: $DETERMINISM"
  if [[ "$SPEC_MODE" == "linear" ]]; then
    echo "spec      : num_spec=$NUM_SPEC mode=linear (tree disabled)"
  else
    echo "spec      : num_spec=$NUM_SPEC mode=tree budget=$BUDGET topk=$TOPK${BRANCH_KS:+ branch_ks=[$BRANCH_KS]}"
  fi
  echo "ASD       : $ASD_ENABLE (linear only; 1=on)"
  echo "cudagraph : sizes=$CUDAGRAPH_SIZES mode=$CUDAGRAPH_MODE"
  echo "profiler  : $ENABLE_PROFILER (with_stack=$WITH_STACK)"
  echo "log       : $LOG_FILE"
  echo "----------------------------------------"

  # env -u clears polluted dist-env vars only inside the vllm process.
  nohup env -u LOCAL_RANK -u RANK -u WORLD_SIZE -u MASTER_ADDR -u MASTER_PORT \
    vllm serve \
    --model "$MODEL_PATH" \
    --port "$PORT" \
    --data-parallel-size "$DP" \
    --tensor-parallel "$TP" \
    --served-model-name "$SERVED_NAME" \
    --max-num-seqs "$MAX_NUM_SEQS" \
    --max-model-len "$MAX_MODEL_LEN" \
    --max-num-batched-tokens "$MAX_BATCHED_TOKENS" \
    --trust-remote-code \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    "${PREFIX_CACHE_ARGS[@]}" \
    --speculative-config "$spec_cfg" \
    --compilation-config "$compile_cfg" \
    "${prof_args[@]}" \
    --additional-config "$add_cfg" \
    > "$LOG_FILE" 2>&1 &

  local pid=$!
  # 第 1 行 PID，第 2 行进程启动时间：stop 时用它确认「还是同一个进程」（容器里 PID 复用很快）
  { echo "$pid"; ps -p "$pid" -o lstart= 2>/dev/null | sed 's/^[[:space:]]*//'; } > "$PID_FILE"
  echo "$LOG_FILE" > "$LOG_PTR"
  echo "[START] PID=$pid"
  echo "    logs   : $0 log"
  echo "    status : $0 status"
  echo "    stop   : $0 stop"

  # If interrupted (Ctrl+C) while waiting for ready, clean up the vllm we launched.
  trap 'echo; echo "[INT] interrupted during ready-wait, stopping PID=$pid"; kill "$pid" 2>/dev/null || true; rm -f "$PID_FILE" "$LOG_PTR"; exit 1' INT TERM

  # wait for ready (up to 4h; 285B 模型加载非常慢，给足时间)
  echo -n "    waiting for ready "
  for _ in $(seq 1 2880); do
    if ! kill -0 "$pid" 2>/dev/null; then
      echo; echo "[ERR] process exited; last 30 log lines:"; tail -30 "$LOG_FILE"; exit 1
    fi
    if ! verify_pid "$pid"; then
      echo; echo "[ERR] PID $pid changed owner, now: $(pid_identity "$pid")"; exit 1
    fi
    if curl -sf --noproxy '*' "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
      trap - INT TERM  # ready; service keeps running in background, stop via $0 stop
      echo; echo "[OK] service ready: http://127.0.0.1:${PORT}/v1  (model=$SERVED_NAME)"; return 0
    fi
    echo -n "."; sleep 5
  done
  echo; echo "[ERR] not ready in 4h; check: tail -f $(resolve_log)"; exit 1
}

stop() {
  stop_by_pidfile || true
  stop_by_npu_smi || echo "[STOP] ⚠️ npu-smi 兜底未清空，见上面的 PID 列表"
  sweep_leftover_vllm
  return 0
}

# 按 PID 文件停：优先 run 专属路径，找不到再回退到全局 ${WORK_ROOT}/.vllm-${PORT}.pid
stop_by_pidfile() {
  local f
  for f in "$PID_FILE" "${WORK_ROOT}/.vllm-${PORT}.pid"; do
    [[ -f "$f" ]] || continue
    _stop_one_pidfile "$f"
    return $?
  done
  echo "no PID file; service probably not started"
  return 0
}

_stop_one_pidfile() {
  local f="$1" pid lstart_rec lstart_now kids="" k i same=1
  pid="$(head -1 "$f" 2>/dev/null | tr -d '[:space:]')"
  lstart_rec="$(sed -n '2p' "$f" 2>/dev/null | sed 's/^[[:space:]]*//')"
  if [[ -z "$pid" ]]; then echo "[STOP] $f 内容异常，清理"; rm -f "$f" "$LOG_PTR"; return 0; fi

  if ! kill -0 "$pid" 2>/dev/null; then
    echo "process $pid already gone; cleaning state files"; rm -f "$f" "$LOG_PTR"; return 0
  fi

  # 身份校验：优先用启动时间（PID 复用后必然不同）；老格式没有第 2 行时退回 cmdline 校验
  if [[ -n "$lstart_rec" ]]; then
    lstart_now="$(ps -p "$pid" -o lstart= 2>/dev/null | sed 's/^[[:space:]]*//')"
    if [[ "$lstart_now" != "$lstart_rec" ]]; then
      echo "[STOP] PID $pid 已被复用（启动时间 '$lstart_now' ≠ 记录 '$lstart_rec'），不发信号，只清理状态文件"
      rm -f "$f" "$LOG_PTR"; return 1
    fi
    echo "stopping PID=$pid (启动时间校验通过: $lstart_now)"
  else
    if ! verify_pid "$pid"; then
      echo "[STOP] refused to kill: PID $pid is not our vllm (port $PORT mismatch)"
      echo "       that PID is actually: $(pid_identity "$pid")"
      rm -f "$f" "$LOG_PTR"; return 1
    fi
    echo "stopping PID=$pid (verified as our vllm serve --port $PORT)"
  fi

  # 先记下子孙（worker），主进程死后它们会被 reparent，之后按 PID 收尾
  kids="$(collect_descendants "$pid" | tr '\n' ' ')"

  kill "$pid" 2>/dev/null || true
  for i in $(seq 1 30); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
  if kill -0 "$pid" 2>/dev/null; then
    # 以前这里会因为 cmdline 变了而放弃 -9；现在只要还是同一个进程（PID + 启动时间）就强杀
    same=1
    if [[ -n "$lstart_rec" ]]; then
      [[ "$(ps -p "$pid" -o lstart= 2>/dev/null | sed 's/^[[:space:]]*//')" == "$lstart_rec" ]] || same=0
    else
      verify_pid "$pid" || same=0
    fi
    if [[ $same -eq 1 ]]; then
      echo "force kill -9 (TERM 30s 未退出)"; kill -9 "$pid" 2>/dev/null || true
    else
      echo "[STOP] PID $pid 已不是同一个进程，跳过 kill -9"
    fi
  fi

  for k in $kids; do
    kill -9 "$k" 2>/dev/null || true
  done
  [[ -n "$kids" ]] && echo "    已收尾子进程: $kids"

  echo "[OK] stopped"
  echo "    verify NPU memory is released: npu-smi info"
  rm -f "$f" "$LOG_PTR"
  return 0
}

status() {
  if [[ -f "$PID_FILE" ]]; then
    local pid; pid="$(cat "$PID_FILE")"
    if verify_pid "$pid"; then
      echo "[OK] running PID=$pid  port=$PORT  log=$(resolve_log)"
      curl -sf --noproxy '*' "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1 \
        && echo "   /health: OK" || echo "   /health: not ready yet"
    elif kill -0 "$pid" 2>/dev/null; then
      echo "[WARN] PID $pid exists but is not our vllm (PID reused)"
      echo "      actual process: $(pid_identity "$pid")"
    else
      echo "[ERR] not running (stale PID file)"
    fi
  else
    echo "[ERR] not running"
  fi
}

case "${1:-start}" in
  start)  start ;;
  stop)   stop ;;
  status) status ;;
  log)
    _log="$(resolve_log)"
    [[ -f "$_log" ]] || { echo "[ERR] log file not found: $_log (never started?)"; exit 1; }
    tail -f "$_log"
    ;;
  *)      echo "usage: $0 [start|stop|status|log]"; exit 1 ;;
esac
