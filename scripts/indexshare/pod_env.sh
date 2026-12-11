#!/usr/bin/env bash
# 在 **pod 内** 被 source：把仓库里的权重/投机参数导出给 pnode/dnode 的 start.sh 用。
#
# 用法（up.sh 会自动这么调）：
#   kubectl exec <pod> -n <ns> -- bash -c "source /hpfs/yfb/dspark-eval-scripts/scripts/indexshare/pod_env.sh && bash <INDEXSHARE_DIR>/pnode/start.sh master 30000 0"
#
# 说明：只有当工程里的 start.sh 用 ${MODEL_PATH} / ${NUM_SPEC} 这类变量（或允许 env 覆盖）时才会生效；
#       如果 start.sh 把权重路径写死了，就需要把 start.sh 也纳入仓库（见 README「完全自包含」一节）。

export MODEL_PATH="${MODEL_PATH:-/hpfs/nlp/yangzhihao/ckpts/Xing4_0-285B/285b_dsa_indexshare_id1_s2_mtpshare5_mtpindexshare_1m_8_261204_5000_hf}"
export NUM_SPEC="${NUM_SPEC:-5}"
export NUM_SPECULATIVE_TOKENS="${NUM_SPECULATIVE_TOKENS:-$NUM_SPEC}"
