#!/usr/bin/env bash
# 在**指定 pod** 里起一次 dspark vllm（主模型 + 草稿），等 ready 后打印入口。
# 之后跑多个数据集时**不需要重启**（回放脚本会各自建目录）。
#
# 用法（单行）：
#   POD=telechat4-285b-yfb-infer2-4node-worker-0 \
#   MAIN_MODEL=/hpfs/huawei/lzx/weights/Xing4.1-Preview-RL-1114 \
#   DRAFT_MODEL=/hpfs/huawei/lzx/weights-285b-71W18W-RL-SWA-8-think/checkpoints/checkpoint_best \
#   NUM_SPEC=7 bash scripts/exp/dspark_pod_start.sh
#
# 可调：PORT(7100) MAX_MODEL_LEN(196608) MAX_NUM_SEQS(32) MAX_BATCHED_TOKENS(16384)
#       TREE_SPEC(0) PREFIX_CACHING(0) DETERMINISM(strict) ACJOB_NS(lql)
#       POD_PREFIX(telechat4-285b-yfb-infer2-4node) KUBECTL_SUDO(1)
# 停：POD=<同一个 pod> ONLY=dspark SLAVES=0 POD_PREFIX=... ACJOB_NS=... KUBECTL_SUDO=1 bash scripts/indexshare/down.sh
set -uo pipefail

SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SELF_DIR/../.." && pwd)"

POD="${POD:?必须指定 POD（pod 名）}"
MAIN_MODEL="${MAIN_MODEL:?必须指定 MAIN_MODEL（主模型权重路径）}"
DRAFT_MODEL="${DRAFT_MODEL:?必须指定 DRAFT_MODEL（dspark 草稿权重路径）}"
NUM_SPEC="${NUM_SPEC:-7}"                 # 必须等于草稿 config.json 的 block_size
PORT="${PORT:-7100}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-196608}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"        # 与 4 节点 P 模板一致
MAX_BATCHED_TOKENS="${MAX_BATCHED_TOKENS:-16384}"   # 与 4 节点 P 模板一致
TREE_SPEC="${TREE_SPEC:-0}"
PREFIX_CACHING="${PREFIX_CACHING:-0}"     # 评测口径统一关
DETERMINISM="${DETERMINISM:-strict}"
ACJOB_NS="${ACJOB_NS:-lql}"
POD_PREFIX="${POD_PREFIX:-telechat4-285b-yfb-infer2-4node}"
KUBECTL_SUDO="${KUBECTL_SUDO:-1}"

echo "pod      : $POD"
echo "主模型   : $MAIN_MODEL"
echo "草稿     : $DRAFT_MODEL"
echo "参数     : NUM_SPEC=$NUM_SPEC TREE_SPEC=$TREE_SPEC max_model_len=$MAX_MODEL_LEN max_num_seqs=$MAX_NUM_SEQS max_batched_tokens=$MAX_BATCHED_TOKENS prefix_caching=$PREFIX_CACHING determinism=$DETERMINISM"

cd "$REPO" || exit 1
POD_PREFIX="$POD_PREFIX" ACJOB_NS="$ACJOB_NS" ONLY=dspark SLAVES=0 \
  DSPARK_MASTER="$POD" DSPARK_SLAVE="$POD" DSPARK_PORT="$PORT" \
  MAIN_MODEL="$MAIN_MODEL" DRAFT_MODEL="$DRAFT_MODEL" NUM_SPEC="$NUM_SPEC" \
  MAX_MODEL_LEN="$MAX_MODEL_LEN" MAX_NUM_SEQS="$MAX_NUM_SEQS" MAX_BATCHED_TOKENS="$MAX_BATCHED_TOKENS" \
  TREE_SPEC="$TREE_SPEC" PREFIX_CACHING="$PREFIX_CACHING" DETERMINISM="$DETERMINISM" \
  KUBECTL_SUDO="$KUBECTL_SUDO" bash scripts/indexshare/up.sh
