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

echo "==== indexshare 2P1D 启动（方案 A：复用现有 pod）===="
echo "工程目录 : $INDEXSHARE_DIR"
echo "namespace: $ACJOB_NS"
echo "P 引擎   : $P_MASTER + $P_SLAVE   port=$P_PORT engine_id=$P_ENGINE_ID"
echo "D 引擎   : $D_MASTER + $D_SLAVE   port=$D_PORT engine_id=$D_ENGINE_ID"
echo "权重     : $MODEL_PATH  (NUM_SPEC=$NUM_SPEC)"
echo "入口     : http://<P master podIP>:$PROXY_PORT/v1/chat/completions"

# 1) pod 状态
for p in "$P_MASTER" "$P_SLAVE" "$D_MASTER" "$D_SLAVE"; do
  pod_running "$p" || { echo "[ERR] pod 不存在或未 Running: $p"; exit 1; }
done
echo "[ok] 4 个 pod 都在 Running"

# 2) pod 内可见性：工程目录 / 仓库 pod_env / 权重
for p in "$P_MASTER" "$D_MASTER"; do
  kexec "$p" "test -f '$INDEXSHARE_DIR/pnode/start.sh' || test -f '$INDEXSHARE_DIR/dnode/start.sh'" \
    || { echo "[ERR] pod $p 里看不到 $INDEXSHARE_DIR/{pnode,dnode}/start.sh（pod 是否挂载了 /hpfs/yfb？）"; exit 1; }
  kexec "$p" "test -f '$POD_ENV'" \
    || { echo "[ERR] pod $p 里看不到 $POD_ENV（仓库要在 pod 可见的路径下）"; exit 1; }
  kexec "$p" "test -d '$MODEL_PATH'" \
    || { echo "[ERR] pod $p 里看不到权重 $MODEL_PATH"; exit 1; }
done
echo "[ok] pod 内可见 工程目录 / pod_env / 权重"

# 3) 起引擎（先 P 后 D）；已在跑就跳过
start_engine() {  # start_engine <role> <node_type> <port> <engine_id> <pod>
  local role="$1" node_type="$2" port="$3" eid="$4" pod="$5"
  if [[ -n "$(engine_ports "$pod" | tr -d '[:space:]')" ]]; then
    echo "[skip] $pod 上已有 vllm serve 在监听"
    return 0
  fi
  echo "[engine] $node_type/$role  pod=$pod  port=$port  engine_id=$eid"
  kexec "$pod" "source '$POD_ENV' && bash '$INDEXSHARE_DIR/$node_type/start.sh' $role $port $eid" \
    || { echo "[ERR] 启动失败: $pod"; return 1; }
}

start_engine master pnode "$P_PORT" "$P_ENGINE_ID" "$P_MASTER" || exit 1
start_engine slave  pnode "$P_PORT" "$P_ENGINE_ID" "$P_SLAVE"  || exit 1
start_engine master dnode "$D_PORT" "$D_ENGINE_ID" "$D_MASTER" || exit 1
start_engine slave  dnode "$D_PORT" "$D_ENGINE_ID" "$D_SLAVE"  || exit 1

# 4) 等引擎端口
wait_engine_ports "$P_MASTER" "P" || exit 1
wait_engine_ports "$D_MASTER" "D" || exit 1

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

kexec "$P_MASTER" "bash '$INDEXSHARE_DIR/proxy/master_pnode_proxy.sh' $SVC_IP $PROXY_PORT '${P_IPS[*]}' '${P_PORTS[*]}' '${D_IPS[*]}' '${D_PORTS[*]}'" \
  || { echo "[ERR] proxy 启动失败"; exit 1; }

echo "==== 完成 ===="
echo "API : http://${SVC_IP}:${PROXY_PORT}/v1/chat/completions"
echo "验证: curl -s --noproxy '*' http://${SVC_IP}:${PROXY_PORT}/v1/models | head -c 300"
echo "状态: bash scripts/indexshare/status.sh    停止: bash scripts/indexshare/down.sh"
