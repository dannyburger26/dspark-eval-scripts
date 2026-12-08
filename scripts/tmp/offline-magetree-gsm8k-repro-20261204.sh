#!/usr/bin/env bash
# 复现：MageTree（树投机 best_first, CANDIDATE_SIZE=256）在 gsm8k 500 题上的 AL = 8.102
#
# 口径来源（2026-11-27 记录）：
#   notes/树投机后续优化计划.md  「500 题 evaldata：beam AL 8.170 / 185.8 tok/s；
#                                 best_first C=256 AL 8.102 / 203.1 tok/s」
#   data-summary/magetree-experiment.md  MageTree 行 gsm8k = 8.102
# 当时是用 bench_all_datasets.sh 跑的（DATASETS=gsm8k LIMITS=500），本脚本把口径钉死。
#
# 用法：
#   bash scripts/tmp/offline-magetree-gsm8k-repro-20261204.sh bg
#   DRY_RUN=1 bash scripts/tmp/offline-magetree-gsm8k-repro-20261204.sh      # 只打印生效口径
#
# 对照实验（不改脚本，环境变量覆盖即可）：
#   METHOD=beam bash ...    # 树投机基线，期望 8.170
#   CANDIDATE_SIZE=64 bash ...   # 验证 C=64 会掉 AL（notes 记录 −8.2%）
#   ENABLE_PREFIX_CACHING=0 bash ...   # 验证 prefix caching 口径的影响
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BENCH_PY="$REPO_ROOT/scripts/offline_tree_bench.py"

# ---- 统一输出目录（本次实验 = 一个编号目录）----
SELF="$SCRIPT_DIR/$(basename "${BASH_SOURCE[0]}")"
source "$REPO_ROOT/scripts/lib/paths.sh"
run_init tmp "$(basename "${BASH_SOURCE[0]%.sh}")"

# ---- 后台运行模式 ----
if [[ "${1:-}" == "bg" ]]; then
  mkdir -p "$RUN_LOG_DIR"
  BG_LOG="$RUN_LOG_DIR/$(basename "${BASH_SOURCE[0]%.sh}")-$(date +%Y%m%d_%H%M%S).log"
  nohup bash "$SELF" > "$BG_LOG" 2>&1 &
  echo "后台运行: PID=$!"
  echo "run 目录: $RUN_DIR"
  echo "日志    : $BG_LOG"
  echo "进度    : tail -f $BG_LOG"
  exit 0
fi

# ================= 钉死的口径（改这里 = 换实验） =================
: "${SPEC_MODE:=tree}"                 # 树投机（不是 linear）
: "${METHOD:=best_first}"              # MageTree = 全局 best-first；beam = 逐层 beam 基线
: "${NUM_SPEC:=15}"                    # b15 草稿 block_size=15
: "${BUDGET:=16}"
: "${TOPK:=4}"
: "${CANDIDATE_SIZE:=256}"             # 关键：默认 64 会 AL −8.2%（patches/0031）
: "${DRAFT_PATH:=/hpfs/huawei-2607/shangxt/Telecom-29B/open_perfect_80w_no_thinking_full_vocab_1014_32_96_b15/checkpoints/checkpoint_best}"
: "${MODEL_PATH:=/hpfs/huawei/lzx/weights/xingchen4/29b_12.05T_wodsa_id20_s3_256k_8_260903_1000_final_hf}"
: "${DATASET_DIR:=/hpfs/huawei-2607/shangxt/evaldata}"
: "${DATASET_NAME:=gsm8k}"
: "${NUM_PROMPTS:=500}"
: "${TENSOR_PARALLEL_SIZE:=4}"         # bench_all_datasets.sh 未传，走脚本默认 4
: "${MAX_TOKENS:=2048}"
: "${MAX_MODEL_LEN:=131072}"
: "${ENABLE_THINKING:=true}"
: "${ENABLE_PREFIX_CACHING:=1}"        # 历史口径是开；core 默认已改成 0，必须显式给 1
: "${PRECHECK_ENABLE:=1}"
: "${PRECHECK_NUM:=10}"
: "${PRECHECK_RATIO:=0.5}"
: "${NUM_WARMUP:=16}"
: "${DETERMINISM:=legacy}"             # 本脚本目的=复现历史 8.102 → 默认 legacy（仅 HCCL strict）
: "${MAX_NUM_SEQS:=1}"                # 复现历史口径=单请求；>1 属新口径
: "${MAX_NUM_BATCHED_TOKENS:=8192}"
: "${BATCH_SUBMIT:=0}"
: "${CUDAGRAPH_SIZES_OVERRIDE:=}"
: "${RESULTS_DIR:=${RUN_RESULTS_DIR}/${METHOD}_c${CANDIDATE_SIZE}_${DATASET_NAME}}"
export DETERMINISM SPEC_MODE METHOD NUM_SPEC BUDGET TOPK CANDIDATE_SIZE DRAFT_PATH MODEL_PATH \
       DATASET_DIR DATASET_NAME NUM_PROMPTS TENSOR_PARALLEL_SIZE MAX_TOKENS MAX_MODEL_LEN \
       ENABLE_THINKING ENABLE_PREFIX_CACHING PRECHECK_ENABLE PRECHECK_NUM PRECHECK_RATIO \
       NUM_WARMUP RESULTS_DIR

# ---- 打印生效口径（进日志，便于以后核对）----
echo "== 生效口径 $(date '+%F %T') =="
for v in SPEC_MODE METHOD NUM_SPEC BUDGET TOPK CANDIDATE_SIZE DRAFT_PATH MODEL_PATH \
         DATASET_DIR DATASET_NAME NUM_PROMPTS TENSOR_PARALLEL_SIZE MAX_TOKENS MAX_MODEL_LEN \
         ENABLE_THINKING ENABLE_PREFIX_CACHING NUM_WARMUP RESULTS_DIR DETERMINISM \
         MAX_NUM_SEQS MAX_NUM_BATCHED_TOKENS BATCH_SUBMIT CUDAGRAPH_SIZES_OVERRIDE; do
  printf '  %-22s = %s\n' "$v" "${!v}"
done
echo "  期望 AL               = 8.102（best_first C=256） / 8.170（beam）"

[[ "${DRY_RUN:-0}" == "1" ]] && { echo "[dry-run] 只打印口径，不跑"; exit 0; }

# ---- 环境自检：vllm_ascend 必须带 best_first（MegaTree 补丁，分支 xing4-patches）----
# 注意：import vllm_ascend 会往 stdout 打一堆 INFO 日志，必须用标记行把路径摘出来，
# 否则 $V 会变成「日志+路径」多行文本，拼出来的路径是坏的（之前就因此误报过）。
V=$(python3 -c "import vllm_ascend, os; print('DSH_VLLM_ASCEND_DIR=' + os.path.dirname(vllm_ascend.__file__))" 2>/dev/null \
    | sed -n 's/^DSH_VLLM_ASCEND_DIR=//p' | tail -1 || true)
echo "== vllm_ascend =="
echo "  ${V:-未找到}"
if [[ -z "$V" ]]; then
  echo "[ERR] 找不到 vllm_ascend" >&2
  exit 1
fi
BF=$(find "$V" -name "best_first.py" -print -quit 2>/dev/null || true)
if [[ -z "$BF" ]]; then
  echo "[ERR] ${V} 下没有 best_first.py（缺 MegaTree 补丁；只在 fork 的 xing4-patches 分支上有）" >&2
  echo "      当前 tree 目录: $(ls "${V}/worker/v2/spec_decode/tree" 2>/dev/null | tr '\n' ' ')" >&2
  exit 1
fi
echo "  best_first: ${BF}"
grep -n "CANDIDATE_SIZE" "$BF" | head -3 || true

# ---- 跑（precheck 失败 rc=3 时重试，与 bench_all_datasets.sh 一致）----
mkdir -p "$RESULTS_DIR"
max_attempt="${PRECHECK_RETRY:-5}"
rc=1
for attempt in $(seq 1 "$max_attempt"); do
  echo "== $(date '+%F %T') attempt ${attempt}/${max_attempt} =="
  set +e
  python3 "$BENCH_PY" > "$RESULTS_DIR/bench.log" 2>&1
  rc=$?
  set -e
  [[ $rc -eq 0 ]] && break
  echo "[warn] rc=${rc}（precheck 异常或运行失败），${WAIT_RELEASE:-15}s 后重试"
  sleep "${WAIT_RELEASE:-15}"
done

echo "== 结果（$RESULTS_DIR/bench.log）=="
grep -E "^AL: |^per-position: |^输出吞吐: " "$RESULTS_DIR/bench.log" || true
if [[ $rc -ne 0 ]]; then
  echo "[ERR] 连续 ${max_attempt} 次失败，最后 rc=$rc" >&2
  exit 1
fi
echo "==== DONE ===="
