#!/usr/bin/env bash
# D 引擎（kv_consumer）启动 —— vendored 自 indexshare 工程，适配点同 pnode（见该文件头部说明）。
# 用法（up.sh 调用）：bash start.sh <master|slave> <kv_port> <engine_id>
set -uo pipefail

ROLE="${1:?role}"; KV_PORT="${2:?kv_port}"; ENGINE_ID="${3:?engine_id}"
unset LOCAL_RANK
if [[ "$ROLE" == "master" ]]; then export RANK=0; else export RANK=1; fi

# 清掉可能残留的 transformers 动态模块缓存（避免旧 tokenizer 代码干扰）
rm -rf ~/.cache/huggingface/modules/transformers_modules/ 2>/dev/null || true
# 原脚本还会删 /hpfs/huawei/lfk/convert/0429/quant/__pycache__（别人的目录），默认不动；需要时 CLEAN_LFK_CACHE=1
if [[ "${CLEAN_LFK_CACHE:-0}" == "1" ]]; then
  rm -rf /hpfs/huawei/lfk/convert/0429/quant/__pycache__ 2>/dev/null || true
fi

# local_ip：优先用 up.sh 传入的 podIP；pod 里可能没有 hostname 命令，所以多级回退
local_ip="${LOCAL_IP:-}"
[[ -n "$local_ip" ]] || local_ip="$(hostname -i 2>/dev/null | awk '{print $1}')"
[[ -n "$local_ip" ]] || local_ip="$(ip -4 -o addr show 2>/dev/null | awk '{split($4,a,"/"); if (a[1] !~ /^127\./) {print a[1]; exit}}')"
[[ -n "$local_ip" ]] || { echo "[ERR] 拿不到 local_ip（hostname/ip 都不可用），请传 LOCAL_IP=<podIP>"; exit 1; }

nic_name="${NIC_NAME:-}"
[[ -n "$nic_name" ]] || nic_name="$(ifconfig 2>/dev/null | grep -B 1 "$local_ip" | awk 'NR==1 {print substr($1, 1, length($1)-1)}')"
[[ -n "$nic_name" ]] || nic_name="$(ip -o -4 addr show 2>/dev/null | awk -v ip="$local_ip" '{split($4,a,"/"); if (a[1]==ip) {print $2; exit}}')"
[[ -n "$nic_name" ]] || { echo "[ERR] 拿不到 nic_name（ifconfig/ip 都不可用），请传 NIC_NAME=<网卡名>"; exit 1; }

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

# ---- TP/DP 并行策略：D 引擎 = 2 节点 32 卡，TP16 x DP2（每节点 1 个 DP rank）+ DCP16 + dsa_cp ----
tp_size="${TP_SIZE:-16}"
dp_size="${DP_SIZE:-2}"            # 0 = 单节点，不传 --data-parallel-*
dp_size_local="${DP_SIZE_LOCAL:-1}"
prefill_tp_size="${TP_SIZE:-16}"
prefill_dp_size="${DP_SIZE:-2}"

# launch_online_dp.py 与 run_dp_template.sh 用仓库里参数化的版本（cd 到 vendor 目录后按 ./ 相对路径调用）
LAUNCH_PY_DIR="${LAUNCH_PY_DIR:-$(cd "$(dirname "$0")" && pwd)}"
LAUNCH_PY="${LAUNCH_PY_DIR}/launch_online_dp.py"
[[ -f "$LAUNCH_PY" ]] || { echo "[ERR] 找不到 $LAUNCH_PY（pod 内是否挂载了仓库目录？）"; exit 1; }
[[ -f "${LAUNCH_PY_DIR}/run_dp_template.sh" ]] || { echo "[ERR] 找不到 ${LAUNCH_PY_DIR}/run_dp_template.sh"; exit 1; }

echo "[dnode/$ROLE] RANK=$RANK local_ip=$local_ip nic=$nic_name master_ip=$master_ip kv_port=$KV_PORT engine_id=$ENGINE_ID"
echo "[dnode/$ROLE] model=${MODEL_PATH:-（未设置，用 launch_online_dp.py 默认）} num_spec=${NUM_SPEC:-（未设置）}"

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
  --prefill-tp-size "$prefill_tp_size" \
  --prefill-dp-size "$prefill_dp_size"
