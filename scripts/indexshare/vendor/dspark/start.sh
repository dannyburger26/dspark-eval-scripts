#!/usr/bin/env bash
# P 引擎（kv_producer）启动 —— vendored 自 indexshare 工程，针对「方案 A：复用现有 4 个 pod」做了两点适配：
#   1) RANK 显式按角色赋值（master=0 / slave=1）。原脚本用 acjob 注入的 $RANK 算 dp_rank_start，
#      而方案 A 里 D 组用的是 worker-1/worker-2（RANK=2/3），不覆盖会让 DP rank 错位。
#   2) launch_online_dp.py 从 LAUNCH_PY_DIR 取（默认 $INDEXSHARE_DIR/pnode），权重/投机参数由 pod_env.sh 的环境变量带入。
#
# 用法（up.sh 调用）：bash start.sh <master|slave> <kv_port> <engine_id>
set -uo pipefail

ROLE="${1:?role}"; KV_PORT="${2:?kv_port}"; ENGINE_ID="${3:?engine_id}"
unset LOCAL_RANK
if [[ "$ROLE" == "master" ]]; then export RANK=0; else export RANK=1; fi

# local_ip：优先用 up.sh 传入的 podIP；pod 里可能没有 hostname 命令，所以多级回退
local_ip="${LOCAL_IP:-}"
[[ -n "$local_ip" ]] || local_ip="$(hostname -i 2>/dev/null | awk '{print $1}')"
[[ -n "$local_ip" ]] || local_ip="$(ip -4 -o addr show 2>/dev/null | awk '{split($4,a,"/"); if (a[1] !~ /^127\./) {print a[1]; exit}}')"
[[ -n "$local_ip" ]] || { echo "[ERR] 拿不到 local_ip（hostname/ip 都不可用），请传 LOCAL_IP=<podIP>"; exit 1; }

nic_name="${NIC_NAME:-}"
[[ -n "$nic_name" ]] || nic_name="$(ifconfig 2>/dev/null | grep -B 1 "$local_ip" | awk 'NR==1 {print substr($1, 1, length($1)-1)}')"
[[ -n "$nic_name" ]] || nic_name="$(ip -o -4 addr show 2>/dev/null | awk -v ip="$local_ip" '{split($4,a,"/"); if (a[1]==ip) {print $2; exit}}')"
[[ -n "$nic_name" ]] || { echo "[ERR] 拿不到 nic_name（ifconfig/ip 都不可用），请传 NIC_NAME=<网卡名>"; exit 1; }

# master_ip 文件必须放在两个 pod 都能看到的共享目录
SHARED_DIR="${SHARED_DIR:-$(cd "$(dirname "$0")" && pwd)}"
mkdir -p "$SHARED_DIR"
master_ip_file="${SHARED_DIR}/master${ENGINE_ID}.ip"

if [[ "$ROLE" == "master" ]]; then
  master_ip="$local_ip"
  echo "$local_ip" > "$master_ip_file"
else
  for _ in $(seq 1 600); do
    if [[ -s "$master_ip_file" ]]; then master_ip="$(cat "$master_ip_file")"; break; fi
    sleep 1
  done
  [[ -n "${master_ip:-}" ]] || { echo "[ERR] 等 master ip 超时: $master_ip_file"; exit 1; }
fi

# ---- TP/DP 并行策略：P 引擎 = 2 节点 32 卡，TP16 x DP2（每节点 1 个 DP rank）+ DCP16 + dsa_cp ----
tp_size="${TP_SIZE:-16}"
dp_size="${DP_SIZE:-2}"
dp_size_local="${DP_SIZE_LOCAL:-1}"
decode_tp_size="${TP_SIZE:-16}"      # 仅用于占位（dspark 不带 KV 传输）
decode_dp_size="${DP_SIZE:-2}"

# launch_online_dp.py 与 run_dp_template.sh 用仓库里参数化的版本（cd 到 vendor 目录后按 ./ 相对路径调用）
LAUNCH_PY_DIR="${LAUNCH_PY_DIR:-$(cd "$(dirname "$0")" && pwd)}"
LAUNCH_PY="${LAUNCH_PY_DIR}/launch_online_dp.py"
[[ -f "$LAUNCH_PY" ]] || { echo "[ERR] 找不到 $LAUNCH_PY（pod 内是否挂载了仓库目录？）"; exit 1; }
[[ -f "${LAUNCH_PY_DIR}/run_dp_template.sh" ]] || { echo "[ERR] 找不到 ${LAUNCH_PY_DIR}/run_dp_template.sh"; exit 1; }

echo "[dspark/$ROLE] RANK=$RANK local_ip=$local_ip nic=$nic_name master_ip=$master_ip kv_port=$KV_PORT engine_id=$ENGINE_ID"
echo "[dspark/$ROLE] main_model=${MAIN_MODEL:-（未设置）} draft_model=${DRAFT_MODEL:-（未设置）} num_spec=${NUM_SPEC:-（未设置）}"

dp_rank_start=$((RANK * dp_size_local))
# launch_online_dp.py 用 ./run_dp_template.sh 相对路径 → 必须 cd 到 vendor 目录；
# 日志 / rank 锁等产物由模板按 SHARED_DIR（工程 pnode|dnode 目录）落盘
cd "$LAUNCH_PY_DIR" || exit 1
exec python "$LAUNCH_PY" \
  --tp-size "$tp_size" \
  --dp-size "$dp_size" \
  --dp-size-local "$dp_size_local" \
  --dp-rank-start "$dp_rank_start" \
  --dp-address "$master_ip" \
  --dp-rpc-port 12321 \
  --vllm-start-port 7100 \
  --local-ip "$local_ip" \
  --nic-name "$nic_name" \
  --kv-port "$KV_PORT" \
  --engine-id "$ENGINE_ID" \
  --decode-tp-size "$decode_tp_size" \
  --decode-dp-size "$decode_dp_size"
