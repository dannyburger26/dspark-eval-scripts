#!/usr/bin/env bash
# A5(950) 仿真 3P1D — D 节点（D pod 内由 start_3p1d.sh 调起）
# 拓扑：1 个 D pod 起 DP=4 个实例，每个实例 tp=4（4 卡），共 16 卡，EP=16
# 端口 7600-7603，DP RPC 12362
set -uo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
unset LOCAL_RANK

ARM="${ARM:-dspark}"
# A3 非 A5 设备 decode 侧 AscendStore KV pooling 需要 HDK >= 26.1.0；默认 D 不启用
USE_ASCEND_STORE="${USE_ASCEND_STORE_D:-0}"
DP="${DP:-1}"
TP="${TP:-16}"
DCP="${DCP:-16}"
CP_INTERLEAVE="${CP_INTERLEAVE:-128}"
PORT_BASE="${PORT_BASE:-7600}"
DP_RPC_PORT="${DP_RPC_PORT:-12362}"
KV_PORT="${KV_PORT:-30500}"
LOOKUP_RPC_PORT="${LOOKUP_RPC_PORT:-5}"
ENGINE_ID="${ENGINE_ID:-1}"
PREFILL_DP="${PREFILL_DP:-1}"
PREFILL_TP="${PREFILL_TP:-4}"
DEPLOY="${DEPLOY:-$(cd "$(dirname "$0")" && pwd)}"
POD_IP="${POD_IP:-$(hostname -i 2>/dev/null | awk '{print $1}')}"
[[ -n "$POD_IP" ]] || POD_IP="$(ip -4 -o addr show 2>/dev/null | awk '{split($4,a,"/"); if (a[1] !~ /^127\./) {print a[1]; exit}}')"
NIC_NAME="${NIC_NAME:-eno0}"
WEIGHTS="${WEIGHTS:-/hpfs/nlp/yangzhihao/ckpts/Xing4_0-285B/285b_dsa_indexshare_id1_s2_mtpshare5_mtpindex_kv_share_1m_8_261207_5000_hf}"
DRAFT_MODEL="${DRAFT_MODEL:-/hpfs/huawei/xxd/train/weights/weights-285b-128k-gqa-swa-think-xuxun-1221/checkpoints/checkpoint_best}"
SERVED_MODEL="${SERVED_MODEL:-xing4_285b}"
QUANTIZATION="${QUANTIZATION:-}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"

if [[ "$ARM" == "mtp" ]]; then
  GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
  MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-1024}"
  HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-2048}"
HCCL_IF_BASE_PORT_BASE="${HCCL_IF_BASE_PORT_BASE:-50000}"
export HCCL_IF_BASE_PORT_STEP=500
  BLOCK_SIZE="${BLOCK_SIZE:-128}"
  KV_DTYPE="${KV_DTYPE:-}"
  INDEXER_KV_DTYPE="${INDEXER_KV_DTYPE:-}"
  SPEC_CFG='{"method": "mtp", "num_speculative_tokens": 5, "enforce_eager": true}'
  CAPTURE_SIZES='[1, 2, 3, 4, 8, 16, 32, 60, 64]'
  ADD_CFG='{"enable_cpu_binding": true, "multistream_overlap_shared_expert": true, "enable_mlapo": true, "enable_shared_expert_dp": true, "enable_fused_mc2": 1, "ascend_compilation_config": {"enable_npugraph_ex": true, "enable_static_kernel": true, "enable_super_kernel": true}, "scheduler_config": {"recompute_scheduler_enable": true}}'
else
  GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
  MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-1024}"
  HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-2048}"
  BLOCK_SIZE="${BLOCK_SIZE:-128}"
  KV_DTYPE="${KV_DTYPE:-}"
  INDEXER_KV_DTYPE="${INDEXER_KV_DTYPE:-}"
  SPEC_CFG="{\"method\": \"dspark\", \"num_speculative_tokens\": 7, \"draft_decode_context_parallel_size\": 1, \"model\": \"${DRAFT_MODEL}\"}"
  CAPTURE_SIZES='[7, 8, 14, 16, 21, 24, 28, 32, 35, 42, 48, 56, 64, 70, 96, 98, 128, 133, 192, 196, 256]'
  ADD_CFG='{"enable_cpu_binding": true, "multistream_overlap_shared_expert": true, "recompute_scheduler_enable": true, "enable_mlapo": true, "enable_shared_expert_dp": true, "enable_fused_mc2": 1, "ascend_compilation_config": {"enable_npugraph_ex": true}, "scheduler_config": {"recompute_scheduler_enable": true}}'
fi
COMPILE_CFG="{\"cudagraph_capture_sizes\": ${CAPTURE_SIZES}, \"cudagraph_mode\": \"FULL_DECODE_ONLY\"}"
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
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export VLLM_ENGINE_READY_TIMEOUT_S=1800
export PYTHONHASHSEED=0
export XING4_0_PLUGIN_OVERRIDE=1
unset VLLM_PER_GROUP_KV_POOLS_ALLOW_SHARED_FALLBACK
# KV layout：默认由引擎自动解析；DSpark 臂 TP4 的 GQA draft 每 rank 有多个 KV head，
# MooncakeConnectorV2 在 NHD(LBNHC) 下要求每 TP rank 恰好 1 个 KV head，因此
# DSpark 臂必须使用 block-outer HND 布局 BLHNC（覆盖为显式 BLHNC）。
if [[ "$ARM" == "dspark" && -z "${VLLM_KV_CACHE_LAYOUT:-}" ]]; then
  export VLLM_KV_CACHE_LAYOUT=BLHNC
elif [[ -z "${VLLM_KV_CACHE_LAYOUT:-}" ]]; then
  unset VLLM_KV_CACHE_LAYOUT
fi
export PYTHONPATH="/vllm-workspace/vllm-ascend:/vllm-workspace/vllm:${PYTHONPATH:-}"
# AscendStoreConnector (MemCache) env (same as 950/A3 2-node reference)
export PYTHON_ROOT="${PYTHON_ROOT:-/usr/local/python3.12.16}"
export INSTALL_PATH="${INSTALL_PATH:-${PYTHON_ROOT}/lib/python3.12/site-packages/memcache_hybrid/}"
export MMC_CONFIG_PATH="${MMC_CONFIG_PATH:-/mnt/tdsc-rw/huawei/yl/xing4.1_285B_TA/mmc}"
export MMC_LOCAL_CONFIG_PATH="${MMC_LOCAL_CONFIG_PATH:-${MMC_CONFIG_PATH}/mmc-local.conf}"
export MEMCACHE_LIB_DIR="${MEMCACHE_LIB_DIR:-${INSTALL_PATH}lib}"
export MEMFABRIC_LIB_DIR="${MEMFABRIC_LIB_DIR:-${PYTHON_ROOT}/lib/python3.12/site-packages/memfabric_hybrid/lib}"
export LD_LIBRARY_PATH="${MEMCACHE_LIB_DIR}:${MEMFABRIC_LIB_DIR}:${PYTHON_LIB_DIR:-}:${LD_LIBRARY_PATH:-}"
if [[ -z "${ASCEND_LOCAL_COMM_RES:-}" ]]; then export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'; fi

if [[ "$ARM" == "dspark" ]]; then
  export VLLM_ASCEND_FUSE_SFA_DCP_METADATA="${VLLM_ASCEND_FUSE_SFA_DCP_METADATA:-1}"
  export VLLM_PER_GROUP_KV_POOLS="${VLLM_PER_GROUP_KV_POOLS:-0}"
  export VLLM_PER_GROUP_KV_POOLS_PROMPT_LEN="${VLLM_PER_GROUP_KV_POOLS_PROMPT_LEN:-65536}"
  export VLLM_PER_GROUP_KV_POOLS_DEMAND_SCALE="${VLLM_PER_GROUP_KV_POOLS_DEMAND_SCALE:-0.5}"
else
  unset VLLM_ASCEND_FUSE_SFA_DCP_METADATA VLLM_PER_GROUP_KV_POOLS VLLM_PER_GROUP_KV_POOLS_PROMPT_LEN VLLM_PER_GROUP_KV_POOLS_DEMAND_SCALE
fi

if [[ "$USE_ASCEND_STORE" == "1" ]]; then
  export ACL_OP_INIT_MODE="${ACL_OP_INIT_MODE:-1}"
  export ASCEND_ENABLE_USE_FABRIC_MEM="${ASCEND_ENABLE_USE_FABRIC_MEM:-1}"
  KV_CFG="{
    \"kv_connector\": \"MultiConnector\",
    \"kv_role\": \"kv_consumer\",
    \"kv_port\": \"${KV_PORT}\",
    \"engine_id\": \"${ENGINE_ID}\",
    \"kv_connector_extra_config\": {
      \"connectors\": [
        {
          \"kv_connector\": \"MooncakeConnectorV2\",
          \"kv_role\": \"kv_consumer\",
          \"kv_port\": \"${KV_PORT}\",
          \"kv_connector_extra_config\": {
            \"prefill\": {\"dp_size\": ${PREFILL_DP}, \"tp_size\": ${PREFILL_TP}},
            \"decode\": {\"dp_size\": ${DP}, \"tp_size\": ${TP}}
          }
        },
        {
          \"kv_connector\": \"AscendStoreConnector\",
          \"kv_role\": \"kv_consumer\",
          \"kv_connector_extra_config\": {
            \"lookup_rpc_port\": \"${LOOKUP_RPC_PORT}\",
            \"backend\": \"memcache\",
            \"use_layerwise\": true,
            \"layerwise_prefetch_layers\": 3
          }
        }
      ]
    }
  }"
else
KV_CFG="{
  \"kv_connector\": \"MooncakeConnectorV2\",
  \"kv_role\": \"kv_consumer\",
  \"kv_port\": \"${KV_PORT}\",
  \"engine_id\": \"${ENGINE_ID}\",
  \"kv_connector_extra_config\": {
    \"prefill\": {\"dp_size\": ${PREFILL_DP}, \"tp_size\": ${PREFILL_TP}},
    \"decode\": {\"dp_size\": ${DP}, \"tp_size\": ${TP}}
  }
}"
fi

DCP_ARGS=()
if [[ "$DCP" -gt 1 ]]; then DCP_ARGS+=(--decode-context-parallel-size "$DCP" --cp-kv-cache-interleave-size "$CP_INTERLEAVE"); fi

QUANT_ARGS=()
if [[ -n "$QUANTIZATION" ]]; then QUANT_ARGS+=(--quantization "$QUANTIZATION"); fi
KV_ARGS=()
if [[ -n "$KV_DTYPE" ]]; then KV_ARGS+=(--kv-cache-dtype "$KV_DTYPE"); fi
ATTN_ARGS=()
if [[ -n "$INDEXER_KV_DTYPE" ]]; then ATTN_ARGS+=(--attention-config "{\"indexer_kv_dtype\": \"${INDEXER_KV_DTYPE}\"}"); fi

cd "$DEPLOY" || exit 1

for r in $(seq 0 $((DP - 1))); do
  port=$((PORT_BASE + r))
  devs="$(seq -s, $((r * TP)) $((r * TP + TP - 1)))"
  log_file="$LOG_DIR/decode_${POD_IP}_${port}.log"
  echo "[D] arm=$ARM rank=$r/$DP ip=$POD_IP nic=$NIC_NAME port=$port tp=$TP ep=$((DP*TP)) dcp=$DCP cp_interleave=$CP_INTERLEAVE devices=$devs weights=$WEIGHTS quantization='${QUANTIZATION}' kv_dtype='${KV_DTYPE}' indexer_kv_dtype='${INDEXER_KV_DTYPE}' kv_cache_layout=${VLLM_KV_CACHE_LAYOUT:-auto} max_model_len=$MAX_MODEL_LEN max_num_batched_tokens=$MAX_NUM_BATCHED_TOKENS max_num_seqs=$MAX_NUM_SEQS block_size=$BLOCK_SIZE hccl_buffsize=$HCCL_BUFFSIZE gpu_mem_util=$GPU_MEM_UTIL per_group=${VLLM_PER_GROUP_KV_POOLS:-0} log=$log_file" >> "$log_file"
  export HCCL_IF_BASE_PORT="$((HCCL_IF_BASE_PORT_BASE + r * 1000))"
  DP_ARGS=()
  if [[ "$DP" -gt 1 ]]; then DP_ARGS=(--data-parallel-size "$DP" --data-parallel-rank "$r" --data-parallel-address "$POD_IP" --data-parallel-rpc-port "$DP_RPC_PORT"); fi
  ASCEND_RT_VISIBLE_DEVICES="$devs" nohup vllm serve "$WEIGHTS" \
    --host "$POD_IP" \
    --port "$port" \
    "${DP_ARGS[@]}" \
    --tensor-parallel-size "$TP" \
    --prefill-context-parallel-size 1 \
    "${DCP_ARGS[@]}" \
    --enable-expert-parallel \
    --seed 1024 \
    --served-model-name "$SERVED_MODEL" \
    --max-model-len "$MAX_MODEL_LEN" \
    --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" \
    --max-num-seqs "$MAX_NUM_SEQS" \
    --block-size "$BLOCK_SIZE" \
    --enable-prefix-caching \
    --trust-remote-code \
    "${QUANT_ARGS[@]}" \
    "${KV_ARGS[@]}" \
    "${ATTN_ARGS[@]}" \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --async-scheduling \
    --compilation-config "$COMPILE_CFG" \
    --speculative-config "$SPEC_CFG" \
    --additional-config "$ADD_CFG" \
    --model-loader-extra-config '{"enable_multithread_load": true, "num_threads": 128}' \
    --uvicorn-log-level error \
    --reasoning-parser xing4_0 \
    --enable-auto-tool-choice \
    --tool-call-parser xing4_0 \
    --chat-template "${WEIGHTS}/chat_template.jinja" \
    --tokenizer-mode hf \
    --enable-prompt-tokens-details \
    --kv-transfer-config "$KV_CFG" \
    >> "$log_file" 2>&1 < /dev/null &
  echo "started D arm=$ARM rank=$r port=$port devs=$devs pid=$! log=$log_file"
done
