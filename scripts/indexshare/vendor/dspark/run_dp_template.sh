# dspark 引擎模板（2 节点 TP16 × DP2，**不带 KV 传输**）
#
# 参数化自我们自己的 scripts/start_treedspark.sh（285B 权威口径）：
#   - 投机：{"num_speculative_tokens": NUM_SPEC, "method": "dspark", "model": DRAFT_MODEL}
#   - 默认关 prefix cache、MAX_NUM_SEQS=1（串行权威口径）
#   - 不传 --kv-transfer-config（否则会变成 kv_consumer → 撞 vllm-ascend 的 PROLOG_V3 崩溃）
#
# 位置参数（由 launch_online_dp.py 传入）：
#   $1 visible_devices  $2 port  $3 dp_size  $4 dp_rank  $5 dp_address  $6 dp_rpc_port  $7 tp_size
#   $8 local_ip  $9 nic_name  $10 kv_port(未用)  $11 engine_id  $12/$13 decode_*(未用)  $14 pcp_size(未用)

local_ip=$8
nic_name=$9

main_model="${MAIN_MODEL:-}"
draft_model="${DRAFT_MODEL:-}"
[[ -n "$main_model" ]]  || { echo "[ERR] 必须指定 MAIN_MODEL（285B 主模型权重路径）"; exit 1; }
[[ -n "$draft_model" ]] || { echo "[ERR] 必须指定 DRAFT_MODEL（dspark 草稿权重路径）"; exit 1; }

num_spec="${NUM_SPEC:-7}"                       # 必须与草稿 config.json 的 block_size 一致（b7 草稿 = 7）
max_model_len="${MAX_MODEL_LEN:-196608}"        # 285B 口径
max_num_seqs="${MAX_NUM_SEQS:-1}"               # 串行权威口径；提速可设 8/16
max_batched_tokens="${MAX_BATCHED_TOKENS:-8192}"
gpu_mem_util="${GPU_MEM_UTIL:-0.85}"
spec_mode="${SPEC_MODE:-tree}"                  # tree | linear
tree_spec="${TREE_SPEC:-0}"                     # 1 = 传 tree_spec_config（285B 权威口径默认 0）
budget="${BUDGET:-16}"
topk="${TOPK:-4}"
branch_ks="${BRANCH_KS:-}"
served_name="${SERVED_MODEL_NAME:-xing4_0}"
enable_prefix_caching="${ENABLE_PREFIX_CACHING:-0}"   # 评测口径统一关
enable_profiler="${ENABLE_PROFILER:-false}"           # 测吞吐时保持 false
asd_enable="${ASD_ENABLE:-0}"
determinism="${DETERMINISM:-strict}"

# ---- cudagraph（与 start_treedspark.sh 一致；CUDAGRAPH_MODE=none 可彻底关掉）----
if [[ "$spec_mode" == "linear" ]]; then
  default_sizes="[7, 8, 12, 13, 15, 16]"
else
  default_sizes="[7, 8, 11, 12, 13, 15, 16, 17, 19, 21, 23, 25, 27, 29, 31, 33, 66, 99, 132, 165, 198, 264, 396, 462, 528]"
fi
cg_sizes="${CUDAGRAPH_SIZES:-$default_sizes}"
cg_mode="${CUDAGRAPH_MODE:-FULL_DECODE_ONLY}"

# ---- speculative / compilation / additional config ----
# 数据并行：$3=0 时**完全不传** --data-parallel-*。
# 单节点（DP_SIZE=0）必须这样：dp_size=1 时 vLLM 不启动 DP coordinator，
# 但 EngineCore 仍会去连 --data-parallel-address:<rpc_port> 的 TCP store → 卡死在 create_tcp_store。
dp_args=()
if [[ "$3" != "0" ]]; then
  dp_args+=(--data-parallel-size "$3" --data-parallel-rank "$4" --data-parallel-address "$5" --data-parallel-rpc-port "$6")
fi

spec_cfg="{\"num_speculative_tokens\": ${num_spec}, \"method\": \"dspark\", \"model\": \"${draft_model}\"}"
if [[ "$cg_mode" == "none" ]]; then
  compile_cfg='{"cudagraph_mode": "NONE"}'
else
  compile_cfg="{\"cudagraph_capture_sizes\": ${cg_sizes}, \"cudagraph_mode\": \"${cg_mode}\"}"
fi

tree_cfg='{"enabled":false}'
if [[ "$spec_mode" != "linear" ]]; then
  if [[ -n "$branch_ks" ]]; then
    tree_cfg="{\"enabled\":true,\"method\":\"best_first\",\"budget\":${budget},\"topk\":${topk},\"branch_ks\":[${branch_ks}]}"
  else
    tree_cfg="{\"enabled\":true,\"method\":\"best_first\",\"budget\":${budget},\"topk\":${topk}}"
  fi
fi
if [[ "$tree_spec" == "1" ]]; then
  add_cfg="{\"tree_spec_config\": ${tree_cfg}, \"enable_cpu_binding\": true}"
else
  add_cfg='{"enable_cpu_binding": true}'
fi
extra_add="${EXTRA_ADDITIONAL_CONFIG:-}"
if [[ -n "$extra_add" ]]; then
  add_cfg="${add_cfg%\}}, ${extra_add}}"
fi

# ---- parser：这批 pod 的 vllm 没有 xing4_0 插件，默认不传 ----
rp="${REASONING_PARSER:-none}"
tp="${TOOL_CALL_PARSER:-none}"
parser_args=()
[[ "$rp" != "none" ]] && parser_args+=(--reasoning-parser "$rp")
[[ "$tp" != "none" ]] && parser_args+=(--enable-auto-tool-choice --tool-call-parser "$tp")

prefix_args=()
if [[ "$enable_prefix_caching" == "1" ]]; then
  prefix_args+=(--enable-prefix-caching)
else
  prefix_args+=(--no-enable-prefix-caching)
fi

prof_args=()
if [[ "$enable_profiler" == "true" ]]; then
  prof_dir="${PROFILER_DIR:-${SHARED_DIR:-$(pwd)}/vllm-prof}"
  mkdir -p "$prof_dir"
  prof_args+=(--profiler-config "{\"profiler\": \"torch\", \"torch_profiler_dir\": \"${prof_dir}\", \"torch_profiler_with_stack\": false}")
fi

##################################
# 日志落共享目录（SHARED_DIR = $INDEXSHARE_DIR/dspark）
current_dir="${SHARED_DIR:-$(cd $(dirname $0);pwd)}"
log_file="${current_dir}/${local_ip}_$(date +%Y%m%d_%H%M).log"
{
  echo "master_ip is ${5}"
  echo "local_ip is ${local_ip}"
  echo "nic_name is ${nic_name}"
  echo "main_model=${main_model}"
  echo "draft_model=${draft_model}"
  echo "num_spec=${num_spec} spec_mode=${spec_mode} tree_spec=${tree_spec} budget=${budget} topk=${topk} branch_ks=${branch_ks}"
  echo "max_model_len=${max_model_len} max_num_seqs=${max_num_seqs} max_batched_tokens=${max_batched_tokens} gpu_mem_util=${gpu_mem_util} prefix_caching=${enable_prefix_caching}"
  echo "speculative_config=${spec_cfg}"
  echo "compilation_config=${compile_cfg}"
  echo "additional_config=${add_cfg}"
  echo "reasoning_parser=${rp} tool_call_parser=${tp} determinism=${determinism} asd=${asd_enable}"
} >> "$log_file" 2>&1
###################################

# ---- 通信（跨节点 DP 必需）----
export HCCL_IF_IP=$local_ip
export GLOO_SOCKET_IFNAME=$nic_name
export TP_SOCKET_IFNAME=$nic_name
export HCCL_SOCKET_IFNAME=$nic_name
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=600
export HCCL_CONNECT_TIMEOUT=600

# ---- 与 start_treedspark.sh 一致的运行时环境 ----
export HCCL_INTRA_PCIE_ENABLE=1
export HCCL_INTRA_ROCE_ENABLE=0
export HCCL_OP_EXPANSION_MODE="AIV"
export HCCL_BUFFSIZE=1024
case "$determinism" in
  strict|strict4) export HCCL_DETERMINISTIC=strict ;;
  true|1)         export HCCL_DETERMINISTIC=true ;;
  *)              : ;;
esac
export VLLM_ASCEND_ENABLE_MLA_HOIST_PROJ=1
export VLLM_USE_V1=1
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_ASCEND_TREE_KV_COMPACT_GRAPH=1
export VLLM_ASCEND_TREE_DEBUG=0
export VLLM_ASCEND_TREE_MASK_MODE="${VLLM_ASCEND_TREE_MASK_MODE:-0}"
export VLLM_ASCEND_ENABLE_ASD="$asd_enable"
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=2
export TASK_QUEUE_ENABLE=0
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export ASCEND_RT_VISIBLE_DEVICES=$1
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export VLLM_LOGGING_LEVEL=INFO
export PYTHONHASHSEED=0

nohup vllm serve "$main_model" \
 --host 0.0.0.0 \
 --port $2 \
 "${dp_args[@]+"${dp_args[@]}"}" \
 --tensor-parallel-size $7 \
 --seed 1024 \
 --served-model-name "$served_name" \
 --max-model-len "$max_model_len" \
 --max-num-batched-tokens "$max_batched_tokens" \
 --max-num-seqs "$max_num_seqs" \
 --trust-remote-code \
 --gpu-memory-utilization "$gpu_mem_util" \
 "${prefix_args[@]}" \
 --speculative-config "$spec_cfg" \
 --compilation-config "$compile_cfg" \
 "${parser_args[@]+"${parser_args[@]}"}" \
 "${prof_args[@]+"${prof_args[@]}"}" \
 --additional-config "$add_cfg" \
 >> "$log_file" 2>&1 &
