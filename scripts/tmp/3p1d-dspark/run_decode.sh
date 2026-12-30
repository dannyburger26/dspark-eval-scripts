#!/usr/bin/env bash
# A3 4-node 3P1D DSpark — D 节点（BF16 权重，复现 950 的“每 D 节点 dp=N × tp=1”结构）
# 1 个 D pod 起 16 个 vllm serve（DP16，每个 rank 1 卡，端口 7600-7615，DP RPC 12362）
# 用法（pod 内，由 start_3p1d.sh 调起）：bash run_decode.sh
set -uo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
unset LOCAL_RANK

DP="${DP:-16}"
TP="${TP:-1}"
PORT_BASE="${PORT_BASE:-7600}"
DP_RPC_PORT="${DP_RPC_PORT:-12362}"
KV_PORT="${KV_PORT:-35000}"
ENGINE_ID="${ENGINE_ID:-1}"
DEPLOY="${DEPLOY:-$(cd "$(dirname "$0")" && pwd)}"
POD_IP="${POD_IP:-$(hostname -i 2>/dev/null | awk '{print $1}')}"
[[ -n "$POD_IP" ]] || POD_IP="$(ip -4 -o addr show 2>/dev/null | awk '{split($4,a,"/"); if (a[1] !~ /^127\./) {print a[1]; exit}}')"
NIC_NAME="${NIC_NAME:-eno0}"
WEIGHTS="${WEIGHTS:-/hpfs/nlp/yangzhihao/ckpts/Xing4_0-285B/285b_dsa_indexshare_id1_s2_mtpshare5_mtpindex_kv_share_1m_8_261207_5000_hf}"
DRAFT_MODEL="${DRAFT_MODEL:-/hpfs/huawei/xxd/train/weights/weights-285b-128k-gqa-swa-think-xuxun-1221/checkpoints/checkpoint_best}"
SERVED_MODEL="${SERVED_MODEL:-TeleChat3-285B}"
QUANTIZATION="${QUANTIZATION:-}"
VLLM_KV_CACHE_LAYOUT="${VLLM_KV_CACHE_LAYOUT:-}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-1024}"
HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-2560}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.96}"
LOG_DIR="${LOG_DIR:-$DEPLOY/logs}"
mkdir -p "$LOG_DIR"

export HCCL_IF_IP="$POD_IP"
export GLOO_SOCKET_IFNAME="$NIC_NAME"
export TP_SOCKET_IFNAME="$NIC_NAME"
export HCCL_SOCKET_IFNAME="$NIC_NAME"
export HCCL_EXEC_TIMEOUT=3600
export HCCL_CONNECT_TIMEOUT=3600
export HCCL_BUFFSIZE="$HCCL_BUFFSIZE"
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
if [[ -n "$VLLM_KV_CACHE_LAYOUT" ]]; then export VLLM_KV_CACHE_LAYOUT; else unset VLLM_KV_CACHE_LAYOUT; fi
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
    \"prefill\": {\"dp_size\": 1, \"tp_size\": ${TP}},
    \"decode\": {\"dp_size\": ${DP}, \"tp_size\": ${TP}}
  }
}"

QUANT_ARGS=()
if [[ -n "$QUANTIZATION" ]]; then QUANT_ARGS+=(--quantization "$QUANTIZATION"); fi

cd "$DEPLOY" || exit 1

for r in $(seq 0 $((DP - 1))); do
  port=$((PORT_BASE + r))
  devs="$(seq -s, $((r * TP)) $((r * TP + TP - 1)))"
  log_file="$LOG_DIR/decode_${POD_IP}_${port}.log"
  echo "[D] rank=$r/$DP ip=$POD_IP nic=$NIC_NAME port=$port tp=$TP devices=$devs weights=$WEIGHTS quantization='${QUANTIZATION}' kv_cache_layout=${VLLM_KV_CACHE_LAYOUT:-unset} max_model_len=$MAX_MODEL_LEN gpu_mem_util=$GPU_MEM_UTIL max_num_batched_tokens=$MAX_NUM_BATCHED_TOKENS max_num_seqs=$MAX_NUM_SEQS hccl_buffsize=$HCCL_BUFFSIZE log=$log_file" >> "$log_file"
  ASCEND_RT_VISIBLE_DEVICES="$devs" nohup vllm serve "$WEIGHTS" \
    --host "$POD_IP" \
    --port "$port" \
    --data-parallel-size "$DP" \
    --data-parallel-rank "$r" \
    --data-parallel-address "$POD_IP" \
    --data-parallel-rpc-port "$DP_RPC_PORT" \
    --tensor-parallel-size "$TP" \
    --prefill-context-parallel-size 1 \
    --enable-expert-parallel \
    --seed 1024 \
    --served-model-name "$SERVED_MODEL" \
    --max-model-len "$MAX_MODEL_LEN" \
    --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" \
    --max-num-seqs "$MAX_NUM_SEQS" \
    --trust-remote-code \
  "${QUANT_ARGS[@]}" \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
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
    >> "$log_file" 2>&1 < /dev/null &
  echo "started D rank=$r port=$port pid=$! log=$log_file"
done
