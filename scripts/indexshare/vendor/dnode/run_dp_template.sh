# D 引擎（kv_consumer）启动模板 —— vendored 自 indexshare 工程的 dnode/run_dp_template.sh。
#
# 与原文件的差别只有「参数化」三处（其余 flag 一字不改）：
#   1) 权重：      weights=${MODEL_PATH:-<mtp5 默认>}
#   2) 投机层数：  --speculative-config 用 ${NUM_SPEC:-5} + ${INDEX_SHARE_FOR_MTP_ITERATION:-true}
#   3) served 名： ${SERVED_MODEL_NAME:-TeleChat3-285B}
# 日志 / MMC 配置路径改成跟随 SHARED_DIR / INDEXSHARE_DIR（模板本身在仓库里）。
#
# 位置参数（由 launch_online_dp.py 传入）：
#   $1 visible_devices  $2 port  $3 dp_size  $4 dp_rank  $5 dp_address  $6 dp_rpc_port  $7 tp_size
#   $8 local_ip  $9 nic_name  $10 kv_port  $11 engine_id  $12 prefill_dp_size  $13 prefill_tp_size

local_ip=$8
nic_name=$9

weights="${MODEL_PATH:-/hpfs/nlp/yangzhihao/ckpts/Xing4_0-285B/285b_dsa_indexshare_id1_s2_mtpshare5_mtpindexshare_1m_8_261204_5000_hf}"
num_spec="${NUM_SPEC:-5}"
index_share="${INDEX_SHARE_FOR_MTP_ITERATION:-true}"
served_name="${SERVED_MODEL_NAME:-TeleChat3-285B}"

# reasoning / tool parser：默认 xing4_0（与权重配套）。
# 但这版 vllm 的 xing4_0 插件可能 import 失败（ModuleNotFoundError: vllm.entrypoints.generate.base.protocol），
# 用 REASONING_PARSER=none / TOOL_CALL_PARSER=none 去掉（代价：输出不做 reasoning/tool 结构化解析）。
rp="${REASONING_PARSER:-xing4_0}"
tp="${TOOL_CALL_PARSER:-xing4_0}"
parser_args=()
[[ "$rp" != "none" ]] && parser_args+=(--reasoning-parser "$rp")
[[ "$tp" != "none" ]] && parser_args+=(--enable-auto-tool-choice --tool-call-parser "$tp")

# --async-scheduling：原模板默认开；ASYNC_SCHEDULING=0 可关掉（纯调度选项，不影响 PD 分离架构）
async_args=()
[[ "${ASYNC_SCHEDULING:-1}" != "0" ]] && async_args+=(--async-scheduling)

# kv-transfer（Mooncake PD 分离）：KV_TRANSFER=none 时不传，引擎就是普通 vllm serve（不需要 D 侧 / MMC）。
# additional-config：原模板的三项 + 可注入的额外字段。
# 例：EXTRA_ADDITIONAL_CONFIG='"enable_sparse_sfa_c8": false, "enable_sparse_li_c8": false'
extra_add="${EXTRA_ADDITIONAL_CONFIG:-}"
if [[ -n "$extra_add" ]]; then
  add_cfg="{\"enable_cpu_binding\": true, \"enable_flashcomm1\": true, \"ascend_compilation_config\": {\"enable_npugraph_ex\": true}, ${extra_add}}"
else
  add_cfg='{"enable_cpu_binding": true, "enable_flashcomm1": true, "ascend_compilation_config": {"enable_npugraph_ex": true}}'
fi

# 数据并行：$3=0 时**完全不传** --data-parallel-*。
# 单节点（DP_SIZE=0）必须这样：dp_size=1 时 vLLM 不启动 DP coordinator，
# 但 EngineCore 仍会去连 --data-parallel-address:<rpc_port> 的 TCP store → 卡死在 create_tcp_store。
dp_args=()
if [[ "$3" != "0" ]]; then
  dp_args+=(--data-parallel-size "$3" --data-parallel-rank "$4" --data-parallel-address "$5" --data-parallel-rpc-port "$6")
fi

kv_args=()
if [[ "${KV_TRANSFER:-on}" != "none" ]]; then
  kv_args+=(--kv-transfer-config "{
    \"kv_connector\": \"MooncakeConnectorV1\",
    \"kv_role\": \"kv_consumer\",
    \"kv_port\": \"${10}\",
    \"engine_id\": \"${11}\",
    \"kv_connector_extra_config\": {
        \"prefill\": {\"dp_size\": ${12}, \"tp_size\": ${13}}, \"decode\":  {\"dp_size\": $3, \"tp_size\": $7}
    }
  }")
fi


# D 侧 cudagraph：spec-decode 要求 capture shape 是 (num_spec+1) 的倍数，序列并行要求是 TP(16) 的倍数。
# 原模板写死 [1,2,4,8,16,32,64]，在 num_spec=5（→6）时和 16 没有公倍数 → 引擎报
#   "Can't determine cudagraph shapes that are both a multiple of 6 ... and 16 ..."
# 默认关掉图捕获（最稳，链路验证够用）；要开就 CUDAGRAPH_MODE=FULL_DECODE_ONLY，
# capture_sizes 默认取 lcm(num_spec+1, 16) 的 1/2 倍（num_spec=5 → [48, 96]），也可用 CUDAGRAPH_CAPTURE_SIZES 覆盖。
gcd() { local a=$1 b=$2 t; while (( b )); do t=$((a % b)); a=$b; b=$t; done; echo "$a"; }
lcm() { local a=$1 b=$2; echo $(( a * b / $(gcd "$a" "$b") )); }
cg_mode="${CUDAGRAPH_MODE:-none}"
cg_sizes="${CUDAGRAPH_CAPTURE_SIZES:-}"
if [[ -z "$cg_sizes" ]]; then
  base=$(lcm $((num_spec + 1)) 16)
  cg_sizes="[$((base)), $((base * 2))]"
fi
comp_args=()
if [[ "$cg_mode" == "none" ]]; then
  # 必须**显式**关掉：不传 --compilation-config 时 vllm 用默认配置，仍然会抓图并撞上同一个 shape 冲突
  comp_args+=(--compilation-config '{"cudagraph_mode": "NONE"}')
else
  comp_args+=(--compilation-config "{\"cudagraph_mode\": \"${cg_mode}\", \"cudagraph_capture_sizes\": ${cg_sizes}}")
fi

# speculative-config：默认带 index_share_for_mtp_iteration；
# 若这版 vllm 的 SpeculativeConfig 不认这个字段（会报 unexpected_keyword_argument），
# 用 INDEX_SHARE_FOR_MTP_ITERATION=none 去掉它先跑起来（注意：Index Share for MTP 迭代就不会生效）。
if [[ "${INDEX_SHARE_FOR_MTP_ITERATION:-true}" == "none" ]]; then
  spec_cfg="{\"method\": \"mtp\", \"num_speculative_tokens\": ${num_spec}}"
else
  spec_cfg="{\"method\": \"mtp\", \"num_speculative_tokens\": ${num_spec}, \"index_share_for_mtp_iteration\": ${index_share}}"
fi

##################################
# 日志落工程目录（SHARED_DIR = $INDEXSHARE_DIR/dnode），与原工程一致
current_dir="${SHARED_DIR:-$(cd $(dirname $0);pwd)}"
log_file="${current_dir}/${local_ip}_$(date +%Y%m%d_%H%M).log"
echo "master_ip is ${5}" >> $log_file 2>&1
echo "nic_name is ${nic_name}" >> $log_file 2>&1
echo "local_ip is ${local_ip}" >> $log_file 2>&1
echo "weights is ${weights}  num_spec=${num_spec}  index_share=${index_share}  served=${served_name}" >> $log_file 2>&1
echo "speculative_config=${spec_cfg}  reasoning_parser=${rp}  tool_call_parser=${tp}" >> $log_file 2>&1
echo "kv_transfer=${KV_TRANSFER:-on}" >> $log_file 2>&1
echo "data_parallel_size=$3  dp_args=${dp_args[*]:-<未传，单节点>}" >> $log_file 2>&1
echo "additional_config=${add_cfg}" >> $log_file 2>&1
echo "max_num_batched_tokens=${MAX_BATCHED_TOKENS:-1024}  async_scheduling=${ASYNC_SCHEDULING:-1}" >> $log_file 2>&1
echo "cudagraph_mode=${cg_mode}  cudagraph_capture_sizes=${cg_sizes}" >> $log_file 2>&1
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
export VLLM_USE_V1=1
export ASCEND_RT_VISIBLE_DEVICES=$1
export ASCEND_BUFFER_POOL=0:0
export LD_LIBRARY_PATH=/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:/usr/local/lib:$LD_LIBRARY_PATH
export LD_PRELOAD=/usr/lib/aarch64-linux-gnu/libjemalloc.so.2:$LD_PRELOAD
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
export VLLM_ASCEND_ENABLE_FLASHCOMM1=1

# fastokens：原工程模板里是 =1，但有些镜像没装这个包（会 ImportError: The 'fastokens' package (>= 0.2.0) is required）。
# 默认不启用；确认 pod 里装了再用 USE_FASTOKENS=1 打开。
if [[ "${USE_FASTOKENS:-0}" == "1" ]]; then
  export VLLM_USE_FASTOKENS=1
else
  unset VLLM_USE_FASTOKENS
fi


nohup vllm serve "$weights" \
 --host 0.0.0.0 \
 --port $2 \
 "${dp_args[@]+"${dp_args[@]}"}" \
 --tensor-parallel-size $7 \
 --prefill-context-parallel-size 1 \
 --decode-context-parallel-size 16 \
 --cp-kv-cache-interleave-size 128 \
 --enable-expert-parallel \
 --seed 1024 \
 --profiler-config '{"profiler": "torch", "torch_profiler_dir": "./vllm_profile", "torch_profiler_with_stack": false}' \
 --served-model-name "$served_name" \
 --max-model-len 524288 \
 --max-num-batched-tokens "${MAX_BATCHED_TOKENS:-1024}" \
 --max-num-seqs 32 \
 --trust-remote-code \
 --gpu-memory-utilization "${GPU_MEM_UTIL:-0.85}" \
 "${async_args[@]+"${async_args[@]}"}" \
 --speculative-config "$spec_cfg" \
 "${comp_args[@]+"${comp_args[@]}"}" \
 --additional-config "$add_cfg" \
 --uvicorn-log-level "error" \
 "${parser_args[@]+"${parser_args[@]}"}" \
 --chat-template "$weights/chat_template.jinja" \
 --tokenizer-mode hf \
 --enable-prompt-tokens-details \
 "${kv_args[@]+"${kv_args[@]}"}" \
  >> $log_file 2>&1 &
