#!/usr/bin/env bash
# A3 4-node 3P1D DSpark — D 节点（1 个 D pod，单节点 vllm serve：TP16, DP1）
# 用法（pod 内，由 start_3p1d.sh 调起）：bash run_decode.sh
set -uo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true

PORT="${PORT:-7600}"
TP="${TP:-16}"
KV_PORT="${KV_PORT:-35000}"
ENGINE_ID="${ENGINE_ID:-1}"
DEPLOY="${DEPLOY:-$(cd "$(dirname "$0")" && pwd)}"
POD_IP="${POD_IP:-$(hostname -i 2>/dev/null | awk '{print $1}')}"
[[ -n "$POD_IP" ]] || POD_IP="$(ip -4 -o addr show 2>/dev/null | awk '{split($4,a,"/"); if (a[1] !~ /^127\./) {print a[1]; exit}}')"
NIC_NAME="${NIC_NAME:-eno0}"
WEIGHTS="${WEIGHTS:-/hpfs/nlp/yangzhihao/ckpts/Xing4_0-285B/285b_dsa_indexshare_id1_s2_mtpshare5_mtpindex_kv_share_1m_8_261207_5000_hf}"
DRAFT_MODEL="${DRAFT_MODEL:-/hpfs/huawei/xxd/train/weights/weights-285b-128k-gqa-swa-think-xuxun-1221/checkpoints/checkpoint_best}"
SERVED_MODEL="${SERVED_MODEL:-TeleChat3-285B}"
KV_CACHE_MEMORY="${KV_CACHE_MEMORY:-20000000000}"
LOG_DIR="${LOG_DIR:-$DEPLOY/logs}"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/decode_${POD_IP}_${PORT}.log"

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
  \"kv_role\": \"kv_consumer\",
  \"kv_port\": \"${KV_PORT}\",
  \"engine_id\": \"${ENGINE_ID}\",
  \"kv_connector_extra_config\": {
    \"prefill\": {\"dp_size\": 3, \"tp_size\": ${TP}},
    \"decode\": {\"dp_size\": 1, \"tp_size\": ${TP}}
  }
}"

cd "$DEPLOY" || exit 1
echo "[D] ip=$POD_IP nic=$NIC_NAME port=$PORT tp=$TP log=$LOG_FILE" >> "$LOG_FILE"

nohup vllm serve "$WEIGHTS" \
  --host "$POD_IP" \
  --port "$PORT" \
  --tensor-parallel-size "$TP" \
  --prefill-context-parallel-size 1 \
  --enable-expert-parallel \
  --seed 1024 \
  --served-model-name "$SERVED_MODEL" \
  --max-model-len 262144 \
  --decode-context-parallel-size 16 \
  --cp-kv-cache-interleave-size 128 \
  --max-num-batched-tokens 1024 \
  --max-num-seqs 32 \
  --trust-remote-code \
  --kv-cache-memory="${KV_CACHE_MEMORY}" \
  --async-scheduling \
  --compilation-config '{"cudagraph_capture_sizes": [7, 8, 14, 16, 21, 24, 28, 32, 35, 42, 48, 56, 64, 70, 96, 98, 128, 133, 192, 196, 256, 259, 385, 448, 512], "cudagraph_mode": "FULL_DECODE_ONLY"}' \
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
echo "started D port=$PORT pid=$! log=$LOG_FILE"
