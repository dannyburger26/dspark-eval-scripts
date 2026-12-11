# dspark 引擎启动模板 —— 与 4 节点 P 模板（vendor/pnode/run_dp_template.sh）**同一套骨架**
# （TP16 / DCP16 / cp-kv-cache-interleave / enforce-eager / parser / chat-template / env / additional-config 全部一致），
# 只有两处不同：
#   1) 投机：--speculative-config 用 dspark（主模型 + 草稿权重）
#   2) 不传 --kv-transfer-config（单节点，没有 D 侧）
#
# 与原文件的差别只有「参数化」三处（其余 flag 一字不改）：
#   1) 权重：      weights=${MODEL_PATH:-<mtp5 默认>}
#   2) 投机层数：  --speculative-config 用 ${NUM_SPEC:-5} + ${INDEX_SHARE_FOR_MTP_ITERATION:-true}
#   3) served 名： ${SERVED_MODEL_NAME:-TeleChat3-285B}
# 另外日志 / MMC 配置路径改成跟随 SHARED_DIR / INDEXSHARE_DIR（模板本身在仓库里，不再用 $(dirname $0)）。
#
# 位置参数（由 launch_online_dp.py 传入）：
#   $1 visible_devices  $2 port  $3 dp_size  $4 dp_rank  $5 dp_address  $6 dp_rpc_port  $7 tp_size
#   $8 local_ip  $9 nic_name  $10 kv_port  $11 engine_id  $12 decode_dp_size  $13 decode_tp_size  $14 pcp_size

local_ip=$8
nic_name=$9

main_model="${MAIN_MODEL:-}"
draft_model="${DRAFT_MODEL:-}"
[[ -n "$main_model" ]]  || { echo "[ERR] 必须指定 MAIN_MODEL（主模型权重路径）"; exit 1; }
[[ -n "$draft_model" ]] || { echo "[ERR] 必须指定 DRAFT_MODEL（dspark 草稿权重路径）"; exit 1; }
weights="$main_model"
num_spec="${NUM_SPEC:-7}"                     # 必须等于草稿 config.json 的 block_size
served_name="${SERVED_MODEL_NAME:-TeleChat3-285B}"

# reasoning / tool parser：默认 xing4_0（与权重配套）。
# 但这版 vllm 的 xing4_0 插件可能 import 失败（ModuleNotFoundError: vllm.entrypoints.generate.base.protocol），
# 用 REASONING_PARSER=none / TOOL_CALL_PARSER=none 去掉（代价：输出不做 reasoning/tool 结构化解析）。
rp="${REASONING_PARSER:-xing4_0}"
tp="${TOOL_CALL_PARSER:-xing4_0}"
parser_args=()
[[ "$rp" != "none" ]] && parser_args+=(--reasoning-parser "$rp")
[[ "$tp" != "none" ]] && parser_args+=(--enable-auto-tool-choice --tool-call-parser "$tp")

# kv-transfer（Mooncake PD 分离）：KV_TRANSFER=none 时不传，引擎就是普通 vllm serve（不需要 D 侧 / MMC）。
# additional-config：原模板的三项 + 可注入的额外字段。
# 例：EXTRA_ADDITIONAL_CONFIG='"enable_sparse_sfa_c8": false, "enable_sparse_li_c8": false'
add_items='"enable_cpu_binding": true, "enable_flashcomm1": true, "ascend_compilation_config": {"enable_npugraph_ex": true}'

# tree_spec_config（与 scripts/start_treedspark.sh 一致；TREE_SPEC=1 才加）
tree_cfg='{"enabled":false}'
if [[ "${SPEC_MODE:-tree}" != "linear" ]]; then
  if [[ -n "${BRANCH_KS:-}" ]]; then
    tree_cfg="{\"enabled\":true,\"method\":\"best_first\",\"budget\":${BUDGET:-16},\"topk\":${TOPK:-4},\"branch_ks\":[${BRANCH_KS}]}"
  else
    tree_cfg="{\"enabled\":true,\"method\":\"best_first\",\"budget\":${BUDGET:-16},\"topk\":${TOPK:-4}}"
  fi
fi
[[ "${TREE_SPEC:-0}" == "1" ]] && add_items="${add_items}, \"tree_spec_config\": ${tree_cfg}"
[[ -n "${EXTRA_ADDITIONAL_CONFIG:-}" ]] && add_items="${add_items}, ${EXTRA_ADDITIONAL_CONFIG}"
add_cfg="{${add_items}}"

# prefix caching：默认不传（保持原工程行为，vllm 默认开）；评测口径统一关 → PREFIX_CACHING=0
prefix_args=()
if [[ "${PREFIX_CACHING:-1}" == "0" ]]; then
  prefix_args+=(--no-enable-prefix-caching)
elif [[ "${PREFIX_CACHING:-1}" == "1" ]]; then
  prefix_args+=(--enable-prefix-caching)
fi

# 确定性：strict/strict4 → HCCL_DETERMINISTIC=strict；true/1 → true；其它不设
case "${DETERMINISM:-}" in
  strict|strict4) export HCCL_DETERMINISTIC=strict ;;
  true|1)         export HCCL_DETERMINISTIC=true ;;
esac

# 数据并行：$3=0 时**完全不传** --data-parallel-*。
# 单节点（DP_SIZE=0）必须这样：dp_size=1 时 vLLM 不启动 DP coordinator，
# 但 EngineCore 仍会去连 --data-parallel-address:<rpc_port> 的 TCP store → 卡死在 create_tcp_store。
dp_args=()
if [[ "$3" != "0" ]]; then
  dp_args+=(--data-parallel-size "$3" --data-parallel-rank "$4" --data-parallel-address "$5" --data-parallel-rpc-port "$6")
fi



# 上下文并行：dspark 草稿是 GQA/MQA（16 个 KV head），开 DCP16 会被 vLLM 拒绝：
#   "size 16 must be greater than total num kv heads 16 when enable decode context parallel for GQA/MQA draft model"
# 所以默认不开（DCP_SIZE=1，只保留 prefill CP=1）；要开就 DCP_SIZE=16 CP_KV_INTERLEAVE=128。
cp_args=(--prefill-context-parallel-size 1)
if [[ "${DCP_SIZE:-1}" != "1" ]]; then
  cp_args+=(--decode-context-parallel-size "${DCP_SIZE}" --cp-kv-cache-interleave-size "${CP_KV_INTERLEAVE:-128}")
fi

# dspark 投机配置
spec_cfg="{\"num_speculative_tokens\": ${num_spec}, \"method\": \"dspark\", \"model\": \"${draft_model}\"}"

##################################
# 日志落工程目录（SHARED_DIR = $INDEXSHARE_DIR/pnode），与原工程一致
current_dir="${SHARED_DIR:-$(cd $(dirname $0);pwd)}"
log_file="${current_dir}/${local_ip}_$(date +%Y%m%d_%H%M).log"
echo "master_ip is ${5}" >> $log_file 2>&1
echo "local_ip is ${local_ip}" >> $log_file 2>&1
echo "nic_name is ${nic_name}" >> $log_file 2>&1
echo "main_model=${main_model}  draft_model=${draft_model}  num_spec=${num_spec}  served=${served_name}" >> $log_file 2>&1
echo "tree_spec=${TREE_SPEC:-0}  spec_mode=${SPEC_MODE:-tree}  budget=${BUDGET:-16}  topk=${TOPK:-4}  branch_ks=${BRANCH_KS:-}" >> $log_file 2>&1
echo "speculative_config=${spec_cfg}  reasoning_parser=${rp}  tool_call_parser=${tp}" >> $log_file 2>&1
echo "data_parallel_size=$3  dp_args=${dp_args[*]:-<未传，单节点>}" >> $log_file 2>&1
echo "additional_config=${add_cfg}" >> $log_file 2>&1
echo "gpu_memory_utilization=${GPU_MEM_UTIL:-0.85}" >> $log_file 2>&1
echo "max_model_len=${MAX_MODEL_LEN:-524288}  max_num_seqs=${MAX_NUM_SEQS:-32}  max_num_batched_tokens=${MAX_BATCHED_TOKENS:-16384}" >> $log_file 2>&1
echo "prefix_caching=${PREFIX_CACHING:-1}  determinism=${DETERMINISM:-<未设>}" >> $log_file 2>&1
echo "dcp_size=${DCP_SIZE:-1}  cp_kv_interleave=${CP_KV_INTERLEAVE:-128}" >> $log_file 2>&1
echo "max_num_batched_tokens=${MAX_BATCHED_TOKENS:-16384}  async_scheduling=${ASYNC_SCHEDULING:-1}" >> $log_file 2>&1
echo "MMC_LOCAL_CONFIG_PATH=${MMC_LOCAL_CONFIG_PATH:-<未设置>}  exists=$([[ -f "${MMC_LOCAL_CONFIG_PATH:-}" ]] && echo yes || echo no)" >> $log_file 2>&1
###################################

export HCCL_IF_IP=$local_ip
export GLOO_SOCKET_IFNAME=$nic_name
export TP_SOCKET_IFNAME=$nic_name
export HCCL_SOCKET_IFNAME=$nic_name

export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=600
export HCCL_CONNECT_TIMEOUT=600

export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=768
export TASK_QUEUE_ENABLE=1
export HCCL_OP_EXPANSION_MODE="AIV"
export USE_MULTI_BLOCK_POOL=1
export VLLM_USE_V1=1
export ASCEND_RT_VISIBLE_DEVICES=$1
export ASCEND_BUFFER_POOL=0:0
export LD_PRELOAD=/usr/lib/aarch64-linux-gnu/libjemalloc.so.2:$LD_PRELOAD

export LD_LIBRARY_PATH=/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:/usr/local/lib:$LD_LIBRARY_PATH

export VLLM_ASCEND_ENABLE_FLASHCOMM1=1
export VLLM_ASCEND_ENABLE_MLAPO=1
export CPU_AFFINITY_CONF=1
export ASCEND_AGGREGATE_ENABLE=1
export ASCEND_TRANSPORT_PRINT=1
export ACL_OP_INIT_MODE=1
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export VLLM_LOGGING_LEVEL=INFO
export PYTHONHASHSEED=0
export MMC_LOCAL_CONFIG_PATH="${MMC_LOCAL_CONFIG_PATH:-${INDEXSHARE_DIR}/mmc/config/mmc-local-0.conf}"
export LD_LIBRARY_PATH=/usr/local/python3.12.13/lib/python3.12/site-packages/memcache_hybrid/lib:/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:/usr/local/lib:$LD_LIBRARY_PATH

# fastokens：原工程模板里是 =1，但有些镜像没装这个包（会 ImportError: The 'fastokens' package (>= 0.2.0) is required）。
# 默认不启用；确认 pod 里装了再用 USE_FASTOKENS=1 打开。
if [[ "${USE_FASTOKENS:-0}" == "1" ]]; then
  export VLLM_USE_FASTOKENS=1
else
  unset VLLM_USE_FASTOKENS
fi

# P 引擎 (1M 混部 P 引擎同构): TP16 x DP2 x DCP16 + dsa_cp + FlashComm1; 1M KV = 63.31/16 ≈ 3.96GB/卡
nohup vllm serve "$weights" \
 --host 0.0.0.0 \
 --port $2 \
 "${dp_args[@]+"${dp_args[@]}"}" \
 --tensor-parallel-size $7 \
 --enable-expert-parallel \
 --seed 1024 \
 --served-model-name "$served_name" \
 --max-model-len "${MAX_MODEL_LEN:-524288}" \
 --max-num-batched-tokens "${MAX_BATCHED_TOKENS:-16384}" \
 --max-num-seqs "${MAX_NUM_SEQS:-32}" \
 --trust-remote-code \
 --gpu-memory-utilization "${GPU_MEM_UTIL:-0.85}" \
 "${cp_args[@]+"${cp_args[@]}"}" \
 --enforce-eager \
 "${prefix_args[@]+"${prefix_args[@]}"}" \
 --speculative-config "$spec_cfg" \
 --profiler-config '{"profiler": "torch", "torch_profiler_dir": "./vllm_profile", "torch_profiler_with_stack": false}' \
 --additional-config "$add_cfg" \
 --uvicorn-log-level "error" \
 "${parser_args[@]+"${parser_args[@]}"}" \
 --chat-template "$weights/chat_template.jinja" \
 --tokenizer-mode hf \
 --enable-prompt-tokens-details \
 >> $log_file 2>&1 &
