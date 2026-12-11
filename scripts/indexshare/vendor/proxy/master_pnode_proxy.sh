#!/usr/bin/env bash
# 负载均衡 proxy（在 P master pod 内运行）—— vendored 自 indexshare 工程。
# 用法：bash master_pnode_proxy.sh <service_ip> <service_port> "<pnode_ips>" "<pnode_ports>" "<dnode_ips>" "<dnode_ports>"
# proxy 实现用的是工程里的 load_balance_proxy_server_example.py（不复制进仓库，按 PROXY_PY 路径引用）。
set -uo pipefail

# 优先用同目录（仓库 vendor）里的实现，没有再回退到工程目录
SELF_DIR_PXY="$(cd "$(dirname "$0")" && pwd)"
if [[ -f "$SELF_DIR_PXY/load_balance_proxy_server_example.py" ]]; then
  PROXY_PY="${PROXY_PY:-$SELF_DIR_PXY/load_balance_proxy_server_example.py}"
else
  PROXY_PY="${PROXY_PY:-${INDEXSHARE_DIR:-/hpfs/yfb/indexshare_TeleChat4-285B-4node-2P1D-1M}/proxy/load_balance_proxy_server_example.py}"
fi
[[ -f "$PROXY_PY" ]] || { echo "[ERR] 找不到 $PROXY_PY"; exit 1; }

LOG_DIR="${PROXY_LOG_DIR:-$(cd "$(dirname "$0")" && pwd)}"
read -ra prefiller_hosts <<< "$3"
read -ra prefiller_ports <<< "$4"
read -ra decoder_hosts <<< "$5"
read -ra decoder_ports <<< "$6"

nohup python "$PROXY_PY" \
  --host "$1" \
  --port "$2" \
  --prefiller-hosts "${prefiller_hosts[@]}" \
  --prefiller-ports "${prefiller_ports[@]}" \
  --decoder-hosts "${decoder_hosts[@]}" \
  --decoder-ports "${decoder_ports[@]}" \
  > "$LOG_DIR/proxy.log" 2>&1 &

echo "[proxy] pid=$! host=$1 port=$2"
echo "[proxy] prefiller=${prefiller_hosts[*]} : ${prefiller_ports[*]}"
echo "[proxy] decoder  =${decoder_hosts[*]} : ${decoder_ports[*]}"
echo "[proxy] log=$LOG_DIR/proxy.log"
