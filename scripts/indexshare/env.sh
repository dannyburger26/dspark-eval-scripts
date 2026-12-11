#!/usr/bin/env bash
# indexshare 2P1D（4 节点 PD 分离）部署的变量定义 —— **方案 A：复用已有的 4 个 pod**。
#
#   P 引擎（kv_producer）= P_MASTER + P_SLAVE
#   D 引擎（kv_consumer）= D_MASTER + D_SLAVE
#
# 全部可用环境变量覆盖，例如：
#   POD_PREFIX=telechat4-285b-lzx-infer2-4node ACJOB_NS=lql PROXY_PORT=8000 bash scripts/indexshare/up.sh
#
# ⚠️ 工程目录（INDEXSHARE_DIR）必须 **pod 内也能看到**：vllm 引擎是在 pod 里执行
#    ${INDEXSHARE_DIR}/pnode/start.sh 的。默认放在 /hpfs/yfb 下（确认 pod 挂载了 /hpfs/yfb）。

# 服务化工程目录（拷贝出来的那个；原件不要改）
INDEXSHARE_DIR="${INDEXSHARE_DIR:-/hpfs/yfb/indexshare_TeleChat4-285B-4node-2P1D-1M}"

ACJOB_NS="${ACJOB_NS:-lql}"
POD_PREFIX="${POD_PREFIX:-telechat4-285b-lzx-infer2-4node}"

P_MASTER="${P_MASTER:-${POD_PREFIX}-master-0}"
P_SLAVE="${P_SLAVE:-${POD_PREFIX}-worker-0}"
D_MASTER="${D_MASTER:-${POD_PREFIX}-worker-1}"
D_SLAVE="${D_SLAVE:-${POD_PREFIX}-worker-2}"

# vllm.sh 里传给 pnode/dnode start.sh 的端口与 engine_id
P_PORT="${P_PORT:-30000}"
D_PORT="${D_PORT:-35000}"
P_ENGINE_ID="${P_ENGINE_ID:-0}"
D_ENGINE_ID="${D_ENGINE_ID:-1}"

# 对外入口（proxy）
PROXY_PORT="${PROXY_PORT:-8000}"

# mtp5 权重（MTP 五层参数共享 + Index Share，整包：主模型 + MTP）
MODEL_PATH="${MODEL_PATH:-/hpfs/nlp/yangzhihao/ckpts/Xing4_0-285B/285b_dsa_indexshare_id1_s2_mtpshare5_mtpindexshare_1m_8_261204_5000_hf}"
NUM_SPEC="${NUM_SPEC:-5}"          # mtp5 → 5；checkpoint 里 num_nextn_predict_layers=1，靠参数共享用 5 次

# ---- vendored 脚本（仓库内，方案 A 适配版）----
SELF_DIR_ENV="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENDOR_DIR="${VENDOR_DIR:-$SELF_DIR_ENV/vendor}"
P_START="${P_START:-$VENDOR_DIR/pnode/start.sh}"
D_START="${D_START:-$VENDOR_DIR/dnode/start.sh}"

# ---- dspark 引擎（默认用另外 2 台：worker-1 + worker-2；不带 KV 传输）----
DSPARK_START="${DSPARK_START:-$VENDOR_DIR/dspark/start.sh}"
DSPARK_LAUNCH_PY_DIR="${DSPARK_LAUNCH_PY_DIR:-$VENDOR_DIR/dspark}"
DSPARK_SHARED_DIR="${DSPARK_SHARED_DIR:-$INDEXSHARE_DIR/dspark}"
DSPARK_MASTER="${DSPARK_MASTER:-$D_MASTER}"
DSPARK_SLAVE="${DSPARK_SLAVE:-$D_SLAVE}"
DSPARK_PORT="${DSPARK_PORT:-7100}"
DSPARK_ENGINE_ID="${DSPARK_ENGINE_ID:-2}"
# 必填（up.sh 会检查）：285B 主模型 / dspark 草稿权重
MAIN_MODEL="${MAIN_MODEL:-}"
DRAFT_MODEL="${DRAFT_MODEL:-}"
PROXY_SH="${PROXY_SH:-$VENDOR_DIR/proxy/master_pnode_proxy.sh}"
PROXY_STOP="${PROXY_STOP:-$VENDOR_DIR/proxy/stop.sh}"

# master_ip 文件 / rank 锁 / 引擎日志等相对路径产物的落盘目录（同一引擎的两个 pod 必须都能看到）。
# 默认沿用工程习惯：pnode/ 与 dnode/（我们拷贝的那份，可以写）。
P_SHARED_DIR="${P_SHARED_DIR:-$INDEXSHARE_DIR/pnode}"
D_SHARED_DIR="${D_SHARED_DIR:-$INDEXSHARE_DIR/dnode}"
PROXY_LOG_DIR="${PROXY_LOG_DIR:-$INDEXSHARE_DIR/proxy}"

# launch_online_dp.py + run_dp_template.sh 用仓库里参数化的版本（权重/投机层数走 MODEL_PATH/NUM_SPEC）
P_LAUNCH_PY_DIR="${P_LAUNCH_PY_DIR:-$VENDOR_DIR/pnode}"
D_LAUNCH_PY_DIR="${D_LAUNCH_PY_DIR:-$VENDOR_DIR/dnode}"
# proxy 实现（load_balance_proxy_server_example.py）：优先用仓库里 vendor 的那份，
# 没有就回退到工程目录（这样文件还没搬进来时也能跑）。
if [[ -f "$VENDOR_DIR/proxy/load_balance_proxy_server_example.py" ]]; then
  PROXY_PY="${PROXY_PY:-$VENDOR_DIR/proxy/load_balance_proxy_server_example.py}"
else
  PROXY_PY="${PROXY_PY:-$INDEXSHARE_DIR/proxy/load_balance_proxy_server_example.py}"
fi

# 有些机器上普通用户的 kubeconfig 指向另一个集群（看不到目标 namespace），需要用 root 的：
#   KUBECTL_SUDO=1 bash scripts/indexshare/up.sh
KUBECTL_SUDO="${KUBECTL_SUDO:-0}"
