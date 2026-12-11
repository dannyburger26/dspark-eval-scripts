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
