#!/usr/bin/env bash
# 一条命令起 indexshare 2P1D（先 P 后 D）+ proxy。幂等：pod 上已有 vllm serve 就跳过。
#
#   bash scripts/indexshare/up.sh
#   POD_PREFIX=telechat4-285b-lzx-infer2-4node PROXY_PORT=8000 bash scripts/indexshare/up.sh
#
# 方案 A：复用已有的 4 个 pod —— P = master-0 + worker-0，D = worker-1 + worker-2。
set -uo pipefail

SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SELF_DIR/../.." && pwd)"
source "$SELF_DIR/env.sh"
source "$SELF_DIR/common.sh"
POD_ENV="$REPO_DIR/scripts/indexshare/pod_env.sh"

command -v kubectl >/dev/null 2>&1 || { echo "[ERR] 缺少 kubectl"; exit 1; }
echo "kubectl  : $(kctl config current-context 2>/dev/null || echo 未知)  (KUBECTL_SUDO=${KUBECTL_SUDO:-0})"

echo "==== indexshare 2P1D 启动（方案 A：复用现有 pod）===="
echo "工程目录 : $INDEXSHARE_DIR"
echo "namespace: $ACJOB_NS"
echo "P 引擎   : $P_MASTER + $P_SLAVE   port=$P_PORT engine_id=$P_ENGINE_ID"
echo "D 引擎   : $D_MASTER + $D_SLAVE   port=$D_PORT engine_id=$D_ENGINE_ID"
echo "权重     : $MODEL_PATH  (NUM_SPEC=$NUM_SPEC)"
echo "入口     : http://<P master podIP>:$PROXY_PORT/v1/chat/completions"

# 1) pod 状态
# 这次真正会用到的 pod（SLAVES=0 → 单节点模式，只用 master；ONLY 决定用哪一侧）
SLAVES="${SLAVES:-1}"
_only="${ONLY:-both}"

# 单节点（SLAVES=0）必须完全不传 --data-parallel-*：
# dp_size=1 时 vLLM 不启动 DP coordinator，但 EngineCore 仍会去连 data-parallel-address 的 TCP store → 卡死在 create_tcp_store。
if [[ "$SLAVES" != "1" ]]; then
  DP_SIZE=0
  DP_SIZE_LOCAL=1
  echo "[info] 单节点模式：强制 DP_SIZE=0（不传 --data-parallel-*）"
fi
CHECK_PODS=()
case "$_only" in
  pnode|both) CHECK_PODS+=("$P_MASTER"); [[ "$SLAVES" == "1" ]] && CHECK_PODS+=("$P_SLAVE") ;;
esac
case "$_only" in
  dnode|both) CHECK_PODS+=("$D_MASTER"); [[ "$SLAVES" == "1" ]] && CHECK_PODS+=("$D_SLAVE") ;;
esac
[[ "$_only" == "dspark" ]] && { CHECK_PODS+=("$DSPARK_MASTER"); [[ "$SLAVES" == "1" ]] && CHECK_PODS+=("$DSPARK_SLAVE"); }
for p in "${CHECK_PODS[@]}"; do
  pod_running "$p" || { echo "[ERR] pod 不存在或未 Running: $p"; exit 1; }
done
echo "[ok] ${#CHECK_PODS[@]} 个 pod 都在 Running: ${CHECK_PODS[*]}"

# 2) pod 内可见性：vendor 脚本 / launch_online_dp.py / proxy 实现 / pod_env / 权重
for p in "${CHECK_PODS[@]}"; do
  kexec "$p" "test -f '$POD_ENV' && test -f '$P_START' && test -f '$D_START' && test -f '$PROXY_SH'" \
    || { echo "[ERR] pod $p 里看不到仓库脚本（$POD_ENV / $P_START / $D_START / $PROXY_SH）——pod 是否挂载了 /hpfs/yfb？"; exit 1; }
  kexec "$p" "test -f '$P_LAUNCH_PY_DIR/launch_online_dp.py' && test -f '$P_LAUNCH_PY_DIR/run_dp_template.sh' && test -f '$D_LAUNCH_PY_DIR/launch_online_dp.py' && test -f '$D_LAUNCH_PY_DIR/run_dp_template.sh' && test -f '$PROXY_PY'" \
    || { echo "[ERR] pod $p 里看不到 vendor 的 launch/template 或工程的 proxy 实现（$PROXY_PY）——INDEXSHARE_DIR / 仓库路径是否正确？"; exit 1; }
  kexec "$p" "test -d '$MODEL_PATH'" \
    || { echo "[ERR] pod $p 里看不到权重 $MODEL_PATH"; exit 1; }
done
echo "[ok] pod 内可见 vendor 脚本 / launch_online_dp.py / proxy 实现 / 权重"

# 2.4) MMC（MemCache）检查：默认只告警；REQUIRE_MMC=1 时不满足直接退出
mmc_cfg="${MMC_LOCAL_CONFIG_PATH:-$INDEXSHARE_DIR/mmc/config/mmc-local-0.conf}"
if kexec "$P_MASTER" "test -f '$mmc_cfg'" 2>/dev/null; then mmc_ok=1; else mmc_ok=0; fi
mmc_proc="$(kexec "$P_MASTER" "ps -ef | grep -E 'mmc_local|MetaService' | grep -v grep | wc -l" 2>/dev/null || echo 0)"
mmc_proc="${mmc_proc//[[:space:]]/}"
if [[ "$mmc_ok" == "1" && "$mmc_proc" != "0" ]]; then
  echo "[ok] MMC 就绪（config=$mmc_cfg，进程 $mmc_proc 个）"
else
  echo "[warn] MMC 未就绪：config 存在=$mmc_ok（$mmc_cfg），进程=$mmc_proc"
  echo "       引擎若报连不上缓存池，先起 MemCache 或用 MMC_LOCAL_CONFIG_PATH 指到正确配置；"
  echo "       要让本脚本在 MMC 缺失时直接退出：REQUIRE_MMC=1"
  [[ "${REQUIRE_MMC:-0}" == "1" ]] && exit 1
fi

# 2.5) 清掉过期的 master ip / rank 锁（否则 slave 会立刻读到上一次运行的 master IP）
[[ "$_only" == "pnode" || "$_only" == "both" ]] && kexec "$P_MASTER" "rm -f '$P_SHARED_DIR'/master*.ip '$P_SHARED_DIR'/*rank.lock_r* 2>/dev/null || true"
[[ "$_only" == "dnode" || "$_only" == "both" ]] && kexec "$D_MASTER" "rm -f '$D_SHARED_DIR'/master*.ip '$D_SHARED_DIR'/*rank.lock_r* 2>/dev/null || true"
echo "[ok] 已清理过期 master ip / rank 锁"

# 3) 起引擎（先 P 后 D）；已在跑就跳过
start_engine() {  # start_engine <role> <node_type> <port> <engine_id> <pod>
  local role="$1" node_type="$2" port="$3" eid="$4" pod="$5"
  local start_sh shared launch_dir
  case "$node_type" in
    pnode)  start_sh="$P_START";      shared="$P_SHARED_DIR";      launch_dir="$P_LAUNCH_PY_DIR" ;;
    dnode)  start_sh="$D_START";      shared="$D_SHARED_DIR";      launch_dir="$D_LAUNCH_PY_DIR" ;;
    dspark) start_sh="$DSPARK_START"; shared="$DSPARK_SHARED_DIR"; launch_dir="$DSPARK_LAUNCH_PY_DIR" ;;
    *) echo "[ERR] 未知 node_type=$node_type"; return 1 ;;
  esac
  if [[ -n "$(engine_ports "$pod" | tr -d '[:space:]')" ]]; then
    echo "[skip] $pod 上已有 vllm serve 在监听"
    return 0
  fi
  local pod_ip; pod_ip="$(pod_ip "$pod")"
  [[ -n "$pod_ip" ]] || { echo "[ERR] 拿不到 $pod 的 podIP"; return 1; }
  echo "[engine] $node_type/$role  pod=$pod  ip=$pod_ip  port=$port  engine_id=$eid  start=$start_sh"
  # ⚠️ kubectl exec 不会把宿主机的环境变量带进 pod，所以权重/投机层数/index share 等必须显式转发，
  #    否则模板只会用 pod_env.sh 里的默认值（之前 INDEX_SHARE_FOR_MTP_ITERATION=none 就是这样失效的）。
  kexec "$pod" "source '$POD_ENV' && INDEXSHARE_DIR='$INDEXSHARE_DIR' SHARED_DIR='$shared' LAUNCH_PY_DIR='$launch_dir' LOCAL_IP='$pod_ip' NIC_NAME='${NIC_NAME:-}' MODEL_PATH='$MODEL_PATH' NUM_SPEC='$NUM_SPEC' NUM_SPECULATIVE_TOKENS='${NUM_SPECULATIVE_TOKENS:-$NUM_SPEC}' SERVED_MODEL_NAME='${SERVED_MODEL_NAME:-}' INDEX_SHARE_FOR_MTP_ITERATION='${INDEX_SHARE_FOR_MTP_ITERATION:-true}' MMC_LOCAL_CONFIG_PATH='${MMC_LOCAL_CONFIG_PATH:-}' CLEAN_LFK_CACHE='${CLEAN_LFK_CACHE:-0}' USE_FASTOKENS='${USE_FASTOKENS:-0}' REASONING_PARSER='${REASONING_PARSER:-xing4_0}' TOOL_CALL_PARSER='${TOOL_CALL_PARSER:-xing4_0}' CUDAGRAPH_MODE='${CUDAGRAPH_MODE:-none}' CUDAGRAPH_CAPTURE_SIZES='${CUDAGRAPH_CAPTURE_SIZES:-}' KV_TRANSFER='${KV_TRANSFER:-on}' ASYNC_SCHEDULING='${ASYNC_SCHEDULING:-1}' MAX_BATCHED_TOKENS='${MAX_BATCHED_TOKENS:-}' EXTRA_ADDITIONAL_CONFIG='${EXTRA_ADDITIONAL_CONFIG:-}' MAIN_MODEL='${MAIN_MODEL:-}' DRAFT_MODEL='${DRAFT_MODEL:-}' MAX_MODEL_LEN='${MAX_MODEL_LEN:-}' MAX_NUM_SEQS='${MAX_NUM_SEQS:-}' MAX_BATCHED_TOKENS='${MAX_BATCHED_TOKENS:-}' GPU_MEM_UTIL='${GPU_MEM_UTIL:-}' TREE_SPEC='${TREE_SPEC:-}' SPEC_MODE='${SPEC_MODE:-}' BUDGET='${BUDGET:-}' TOPK='${TOPK:-}' BRANCH_KS='${BRANCH_KS:-}' PREFIX_CACHING='${PREFIX_CACHING:-1}' DCP_SIZE='${DCP_SIZE:-}' CP_KV_INTERLEAVE='${CP_KV_INTERLEAVE:-}' ENABLE_PREFIX_CACHING='${ENABLE_PREFIX_CACHING:-}' ENABLE_PROFILER='${ENABLE_PROFILER:-}' DETERMINISM='${DETERMINISM:-}' ASD_ENABLE='${ASD_ENABLE:-}' TP_SIZE='${TP_SIZE:-}' DP_SIZE='${DP_SIZE:-}' DP_SIZE_LOCAL='${DP_SIZE_LOCAL:-}' bash '$start_sh' $role $port $eid" \
    || { echo "[ERR] 启动失败: $pod"; return 1; }
}

# ONLY=pnode|dnode|both|dspark（默认 both）；单侧 / dspark 模式不起 proxy，直接连该侧的 7100
ONLY="${ONLY:-both}"

if [[ "$ONLY" == "dspark" ]]; then
  [[ -n "$MAIN_MODEL" ]]  || { echo "[ERR] ONLY=dspark 必须指定 MAIN_MODEL（285B 主模型权重路径）"; exit 1; }
  [[ -n "$DRAFT_MODEL" ]] || { echo "[ERR] ONLY=dspark 必须指定 DRAFT_MODEL（dspark 草稿权重路径）"; exit 1; }
  echo "模式     : ONLY=dspark（不带 KV 传输）  NUM_SPEC=${NUM_SPEC:-7}  TREE_SPEC=${TREE_SPEC:-0}  MAX_NUM_SEQS=${MAX_NUM_SEQS:-1}"
  echo "主模型   : $MAIN_MODEL"
  echo "草稿     : $DRAFT_MODEL"
  # 预检：主模型 / 草稿在 pod 里可见（通用预检查的是 MODEL_PATH，不是 dspark 的权重）
  kexec "$DSPARK_MASTER" "test -d '$MAIN_MODEL' && test -d '$DRAFT_MODEL'" \
    || { echo "[ERR] pod $DSPARK_MASTER 里看不到主模型或草稿（$MAIN_MODEL / $DRAFT_MODEL）"; exit 1; }
  echo "[ok] pod 内可见主模型与草稿"
  mkdir -p "$DSPARK_SHARED_DIR" 2>/dev/null || true
  kexec "$DSPARK_MASTER" "rm -f '$DSPARK_SHARED_DIR'/master*.ip '$DSPARK_SHARED_DIR'/*rank.lock_r* 2>/dev/null || true"
  ok=1
  start_engine master dspark "$DSPARK_PORT" "$DSPARK_ENGINE_ID" "$DSPARK_MASTER" || ok=0
  [[ "$ok" == "1" && "$SLAVES" == "1" ]] && { start_engine slave dspark "$DSPARK_PORT" "$DSPARK_ENGINE_ID" "$DSPARK_SLAVE" || ok=0; }
  if [[ "$ok" != "1" ]]; then
    echo "[cleanup] 启动失败，自动清理"
    bash "$SELF_DIR/down.sh" || true
    exit 1
  fi
  wait_engine_ports "$DSPARK_MASTER" "dspark" || exit 1
  echo "==== 完成（dspark 模式，不起 proxy）===="
  for p in "${CHECK_PODS[@]}"; do
    echo "  http://$(pod_ip "$p"):${DSPARK_PORT}/v1/chat/completions"
  done
  echo "验证: curl -s --noproxy '*' http://<podIP>:${DSPARK_PORT}/v1/models | head -c 300"
  exit 0
fi

run_p=1; run_d=1
[[ "$ONLY" == "dnode" ]] && run_p=0
[[ "$ONLY" == "pnode" ]] && run_d=0
[[ "$run_p" == "1" || "$run_d" == "1" ]] || { echo "[ERR] ONLY 只能是 pnode / dnode / both / dspark"; exit 1; }
echo "模式     : ONLY=$ONLY  SLAVES=$SLAVES  KV_TRANSFER=${KV_TRANSFER:-on}  DP_SIZE=${DP_SIZE:-2}"

ok=1
[[ "$run_p" == "1" ]] && { start_engine master pnode "$P_PORT" "$P_ENGINE_ID" "$P_MASTER" || ok=0; }
[[ "$ok" == "1" && "$run_p" == "1" && "$SLAVES" == "1" ]] && { start_engine slave pnode "$P_PORT" "$P_ENGINE_ID" "$P_SLAVE" || ok=0; }
[[ "$ok" == "1" && "$run_d" == "1" ]] && { start_engine master dnode "$D_PORT" "$D_ENGINE_ID" "$D_MASTER" || ok=0; }
[[ "$ok" == "1" && "$run_d" == "1" && "$SLAVES" == "1" ]] && { start_engine slave dnode "$D_PORT" "$D_ENGINE_ID" "$D_SLAVE" || ok=0; }
if [[ "$ok" != "1" ]]; then
  echo "[cleanup] 启动失败，自动清理已起的引擎（避免残留占着 NPU / 端口）"
  bash "$SELF_DIR/down.sh" || true
  exit 1
fi

# 4) 等引擎端口
[[ "$run_p" == "1" ]] && { wait_engine_ports "$P_MASTER" "P" || exit 1; }
[[ "$run_d" == "1" ]] && { wait_engine_ports "$D_MASTER" "D" || exit 1; }

# 单侧模式：不起 proxy，直接用该侧 pod 的 7100
if [[ "$run_p" != "1" || "$run_d" != "1" ]]; then
  echo "==== 完成（单侧模式，不起 proxy）===="
  if [[ "$run_p" == "1" ]]; then pods="$P_MASTER"; [[ "$SLAVES" == "1" ]] && pods="$pods $P_SLAVE"; else pods="$D_MASTER"; [[ "$SLAVES" == "1" ]] && pods="$pods $D_SLAVE"; fi
  for p in $pods; do
    echo "  http://$(pod_ip "$p"):7100/v1/chat/completions"
  done
  echo "验证: curl -s --noproxy '*' http://<podIP>:7100/v1/models | head -c 300"
  exit 0
fi

# 5) 起 proxy（跑在 P master pod 内）
SVC_IP="$(pod_ip "$P_MASTER")"
P_IPS=(); P_PORTS=(); D_IPS=(); D_PORTS=()
for p in "$P_MASTER" "$P_SLAVE"; do
  ip="$(pod_ip "$p")"
  while read -r port; do
    [[ -n "$port" ]] && { P_IPS+=("$ip"); P_PORTS+=("$port"); }
  done < <(engine_ports "$p")
done
for p in "$D_MASTER" "$D_SLAVE"; do
  ip="$(pod_ip "$p")"
  while read -r port; do
    [[ -n "$port" ]] && { D_IPS+=("$ip"); D_PORTS+=("$port"); }
  done < <(engine_ports "$p")
done
echo "prefiller-hosts: ${P_IPS[*]}  ports: ${P_PORTS[*]}"
echo "decoder-hosts  : ${D_IPS[*]}  ports: ${D_PORTS[*]}"

kexec "$P_MASTER" "INDEXSHARE_DIR='$INDEXSHARE_DIR' PROXY_PY='$PROXY_PY' PROXY_LOG_DIR='$PROXY_LOG_DIR' bash '$PROXY_SH' $SVC_IP $PROXY_PORT '${P_IPS[*]}' '${P_PORTS[*]}' '${D_IPS[*]}' '${D_PORTS[*]}'" \
  || { echo "[ERR] proxy 启动失败"; exit 1; }

echo "==== 完成 ===="
echo "API : http://${SVC_IP}:${PROXY_PORT}/v1/chat/completions"
echo "验证: curl -s --noproxy '*' http://${SVC_IP}:${PROXY_PORT}/v1/models | head -c 300"
echo "状态: bash scripts/indexshare/status.sh    停止: bash scripts/indexshare/down.sh"
