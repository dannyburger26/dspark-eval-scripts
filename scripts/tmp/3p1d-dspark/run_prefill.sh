#!/usr/bin/env bash
# A3 4-node 3P1D DSpark — P 节点（每个 P pod 1 个 vllm serve；3 个 P pod 组成 DP3 x TP16）
# 用法（pod 内，由 start_3p1d.sh 调起）：
#   bash run_prefill.sh <dp_rank 0|1|2> <dp_address=P0_pod_IP>
set -uo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true

RANK="${1:?dp_rank(0/1/2)}"
DP_ADDR="${2:?dp_address(P0 pod IP)}"
DP_SIZE="${DP_SIZE:-3}"
TP="${TP:-16}"
PORT="${PORT:-7100}"
KV_PORT="${KV_PORT:-30000}"
ENGINE_ID="${ENGINE_ID:-0}"
DP_RPC_PORT="${DP_RPC_PORT:-12321}"
DEPLOY="${DEPLOY:-$(cd "$(dirname "$0")" && pwd)}"
POD_IP="${POD_IP:-$(hostname -i 2>/dev/null | awk '{print $1}')}"
[[ -n "$POD_IP" ]] || POD_IP="$(ip -4 -o addr show 2>/dev/null | awk '{split($4,a,"/"); if (a[1] !~ /^127\./) {print a[1]; exit}}')"
NIC_NAME="${NIC_NAME:-eno0}"
WEIGHTS="${WEIGHTS:-/hpfs/nlp/yangzhihao/ckpts/Xing4_0-285B/285b_dsa_indexshare_id1_s2_mtpshare5_mtpindex_kv_share_1m_8_261207_5000_hf}"
DRAFT_MODEL="${DRAFT_MODEL:-/hpfs/huawei/xxd/train/weights/weights-285b-128k-gqa-swa-think-xuxun-1221/checkpoints/checkpoint_best}"
SERVED_MODEL="${SERVED_MODEL:-TeleChat3-285B}"
KV_CACHE_MEMORY="${KV_CACHE_MEMORY:-36852786688}"
LOG_DIR="${LOG_DIR:-$DEPLOY/logs}"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/prefill_${POD_IP}_${PORT}.log"

export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
export HCCL_IF_IP="$POD_IP"
export GLOO_SOCKET_IFNAME="$NIC_NAME"
export TP_SOCKET_IFNAME="$NIC_NAME"
export HCCL_SOCKET_IFNAME="$NIC_NAME"
export HCCL_BUFFSIZE=2048
export HCCL_EXEC_TIMEOUT=3600
export HCCL_CONNECT_TIMEOUT=3600
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export HCCL_ALGO=level0:fullmesh
export TASK_QUEUE_ENABLE=1
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_USE_FASTOKENS=1
export VLLM_USE_RUST_FRONTEND=0
export VLLM_SERVER_DEV_MODE=1
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export VLLM_ENGINE_READY_TIMEOUT_S=1800
export PYTHONHASHSEED=0
export VLLM_ASCEND_FUSE_SFA_DCP_METADATA="${VLLM_ASCEND_FUSE_SFA_DCP_METADATA:-1}"
export VLLM_PER_GROUP_KV_POOLS="${VLLM_PER_GROUP_KV_POOLS:-1}"
export VLLM_PER_GROUP_KV_POOLS_PROMPT_LEN="${VLLM_PER_GROUP_KV_POOLS_PROMPT_LEN:-65536}"
export VLLM_PER_GROUP_KV_POOLS_DEMAND_SCALE="${VLLM_PER_GROUP_KV_POOLS_DEMAND_SCALE:-0.5}"
export XING4_0_PLUGIN_OVERRIDE=1
export PYTHONPATH="/vllm-workspace/vllm-ascend:/vllm-workspace/vllm:${PYTHONPATH:-}"

KV_CFG="{
  \"kv_connector\": \"MooncakeConnectorV2\",
  \"kv_role\": \"kv_producer\",
  \"kv_port\": \"${KV_PORT}\",
  \"engine_id\": \"${ENGINE_ID}\",
  \"kv_connector_extra_config\": {
    \"prefill\": {\"dp_size\": ${DP_SIZE}, \"tp_size\": ${TP}},
    \"decode\": {\"dp_size\": 1, \"tp_size\": ${TP}}
  }
}"

cd "$DEPLOY" || exit 1
echo "[P] ip=$POD_IP nic=$NIC_NAME rank=$RANK/$DP_SIZE addr=$DP_ADDR port=$PORT tp=$TP log=$LOG_FILE" >> "$LOG_FILE"

nohup vllm serve "$WEIGHTS" \
  --host "$POD_IP" \
  --port "$PORT" \
  --data-parallel-size "$DP_SIZE" \
  --data-parallel-rank "$RANK" \
  --data-parallel-address "$DP_ADDR" \
  --data-parallel-rpc-port "$DP_RPC_PORT" \
  --tensor-parallel-size "$TP" \
  --prefill-context-parallel-size 1 \
  --enable-expert-parallel \
  --seed 1024 \
  --served-model-name "$SERVED_MODEL" \
  --max-model-len 262144 \
  --decode-context-parallel-size 16 \
  --cp-kv-cache-interleave-size 128 \
  --max-num-batched-tokens 16384 \
  --max-num-seqs 32 \
  --trust-remote-code \
  --kv-cache-memory="${KV_CACHE_MEMORY}" \
  --enforce-eager \
  --speculative-config "{\"method\": \"dspark\", \"num_speculative_tokens\": 7, \"draft_decode_context_parallel_size\": 1, \"model\": \"${DRAFT_MODEL}\"}" \
  --additional-config '{"enable_cpu_binding": true, "enable_flashcomm1": true, "ascend_compilation_config": {"enable_npugraph_ex": true}}' \
  --uvicorn-log-level error \
  --reasoning-parser xing4_0 \
  --enable-auto-tool-choice \
  --tool-call-parser xing4_0 \
  --chat-template "${WEIGHTS}/chat_template.jinja" \
  --tokenizer-mode hf \
  --enable-prompt-tokens-details \
  --kv-transfer-config "$KV_CFG" \
  >> "$LOG_FILE" 2>&1 < /dev/null &
echo "started P rank=$RANK port=$PORT pid=$! log=$LOG_FILE"
