#!/usr/bin/env bash
# 统一口径基线：线性 dspark vs 树投机(best_first / MageTree) × 9 个开源数据集，离线。
#   产出：summary.csv + report.md（格式同 data-summary/treespark-baseline.md：
#         汇总表 Mean AL + 每数据集 AL、每位置接受率 p1~p15）
#
# 用法：
#   bash scripts/exp/offline-linear-vs-tree-20261204.sh bg
#   DRY_RUN=1 bash scripts/exp/offline-linear-vs-tree-20261204.sh          # 只打印口径与任务清单
#   MODES=linear DATASETS=gsm8k LIMITS=30 bash ... bg                     # 小规模试跑
#
# 统一测评规则（2026-12-04 定，之后所有实验都按这套）：
#   离线单请求（offline_tree_bench.py 固定 max_num_seqs=1，bit 级确定）
#   prefix caching 关（ENABLE_PREFIX_CACHING=0）——缓存命中会走不同注意力路径，导致 AL 漂移
#   b15 草稿 + num_spec=15；树 = best_first(MageTree)、budget=16、topk=4、CANDIDATE_SIZE=256
#   TP=16、max_tokens=2048、max_model_len=262144、think=true、warmup=16 + precheck(10, 0.5)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BENCH_PY="${BENCH_PY:-$REPO_ROOT/scripts/offline_tree_bench.py}"

SELF="$SCRIPT_DIR/$(basename "${BASH_SOURCE[0]}")"
source "$REPO_ROOT/scripts/lib/paths.sh"
run_init exp "$(basename "${BASH_SOURCE[0]%.sh}")"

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

# ================= 统一口径（钉死；环境变量可覆盖做对照） =================
: "${DRAFT_PATH:=/hpfs/huawei-2607/shangxt/Telecom-29B/open_perfect_80w_no_thinking_full_vocab_1014_32_96_b15/checkpoints/checkpoint_best}"
: "${MODEL_PATH:=/hpfs/huawei/lzx/weights/xingchen4/29b_12.05T_wodsa_id20_s3_256k_8_260903_1000_final_hf}"
: "${DATASET_DIR:=/hpfs/huawei-2607/shangxt/evaldata}"
: "${TENSOR_PARALLEL_SIZE:=16}"
: "${NUM_SPEC:=15}"                     # b15 草稿 block_size=15
: "${BUDGET:=16}"
: "${TOPK:=4}"
: "${METHOD:=best_first}"               # 树投机方法（MageTree）
: "${CANDIDATE_SIZE:=256}"
: "${MAX_TOKENS:=2048}"
: "${MAX_MODEL_LEN:=262144}"
: "${ENABLE_THINKING:=true}"
: "${ENABLE_PREFIX_CACHING:=0}"         # 统一关
: "${NUM_WARMUP:=16}"
: "${PRECHECK_ENABLE:=1}"
: "${PRECHECK_NUM:=10}"
: "${PRECHECK_RATIO:=0.5}"
: "${PRECHECK_RETRY:=5}"
: "${WAIT_RELEASE:=15}"
export DRAFT_PATH MODEL_PATH DATASET_DIR TENSOR_PARALLEL_SIZE NUM_SPEC BUDGET TOPK METHOD \
       CANDIDATE_SIZE MAX_TOKENS MAX_MODEL_LEN ENABLE_THINKING ENABLE_PREFIX_CACHING \
       NUM_WARMUP PRECHECK_ENABLE PRECHECK_NUM PRECHECK_RATIO

# ---- 任务清单：2 模式 × 9 数据集 ----
MODES="${MODES:-linear tree}"
DATASETS="${DATASETS:-gsm8k math500 aime25 humaneval mbpp livecodebench mt-bench alpaca arena-hard-v2}"
LIMITS="${LIMITS:-500 500 30 164 256 500 80 500 500}"
read -r -a MODE_ARR <<< "$MODES"
read -r -a DS_ARR <<< "$DATASETS"
read -r -a LIMIT_ARR <<< "$LIMITS"

# ---- 打印生效口径 ----
echo "== 生效口径 $(date '+%F %T') =="
for v in DRAFT_PATH MODEL_PATH DATASET_DIR TENSOR_PARALLEL_SIZE NUM_SPEC BUDGET TOPK METHOD \
         CANDIDATE_SIZE MAX_TOKENS MAX_MODEL_LEN ENABLE_THINKING ENABLE_PREFIX_CACHING NUM_WARMUP; do
  printf '  %-22s = %s\n' "$v" "${!v}"
done
echo "  MODES                  = ${MODE_ARR[*]}"
echo "  DATASETS               = ${DS_ARR[*]}"
echo "  LIMITS                 = ${LIMIT_ARR[*]}"
echo "  RUN_DIR                = ${RUN_DIR}"

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  echo "[dry-run] 只打印口径与任务清单，不跑"
  exit 0
fi

# ---- 环境自检：树投机需要 vllm_ascend 的 best_first ----
if [[ " ${MODE_ARR[*]} " == *" tree "* ]]; then
  V=$(python3 -c "import vllm_ascend, os; print('DSH_VLLM_ASCEND_DIR=' + os.path.dirname(vllm_ascend.__file__))" 2>/dev/null \
      | sed -n 's/^DSH_VLLM_ASCEND_DIR=//p' | tail -1 || true)
  BF=""
  if [[ -n "$V" ]]; then BF=$(find "$V" -name "best_first.py" -print -quit 2>/dev/null || true); fi
  if [[ -z "$BF" && "${SKIP_ENV_CHECK:-0}" != "1" ]]; then
    echo "[ERR] 树投机需要 vllm_ascend 的 best_first.py，当前环境找不到（vllm_ascend=${V:-未找到}）" >&2
    echo "      只能跑线性：MODES=linear bash $0 bg；或换带 MegaTree 补丁的环境。" >&2
    exit 1
  fi
  echo "== vllm_ascend =="
  echo "  ${V:-未找到}"
  if [[ -n "$BF" ]]; then
    echo "  best_first: ${BF}"
    grep -n "CANDIDATE_SIZE" "$BF" | head -2 || true
  fi
fi

# ---- 主循环 ----
mkdir -p "$RUN_RESULTS_DIR"
ROWS="$RUN_RESULTS_DIR/.rows.tsv"
: > "$ROWS"
run_write_meta

for mode in "${MODE_ARR[@]}"; do
  spec_mode="linear"
  if [[ "$mode" == "tree" ]]; then spec_mode="tree"; fi
  for i in "${!DS_ARR[@]}"; do
    ds="${DS_ARR[$i]}"
    limit="${LIMIT_ARR[$i]:-500}"
    if [[ ! -f "${DATASET_DIR}/${ds}.jsonl" ]]; then
      echo "[skip] ${mode}/${ds}：无 ${DATASET_DIR}/${ds}.jsonl"
      continue
    fi
    outdir="${RUN_RESULTS_DIR}/${mode}__${ds}"
    mkdir -p "$outdir"
    log="${outdir}/bench.log"
    echo "== $(date '+%F %T') ${mode}/${ds} (limit=${limit}, SPEC_MODE=${spec_mode}) =="

    rc=1
    for attempt in $(seq 1 "$PRECHECK_RETRY"); do
      echo "   attempt ${attempt}/${PRECHECK_RETRY}"
      set +e
      SPEC_MODE="$spec_mode" python3 "$BENCH_PY" > "$log" 2>&1
      rc=$?
      set -e
      if [[ $rc -eq 0 ]]; then break; fi
      echo "   [warn] rc=${rc}，${WAIT_RELEASE}s 后重试"
      sleep "$WAIT_RELEASE"
    done

    al=$(grep -E '^AL: ' "$log" | tail -1 | grep -oE '[0-9]+\.[0-9]+' | tail -1 || true)
    pos=$(grep -E '^per-position: ' "$log" | tail -1 | sed -E 's/^per-position: //; s/p[0-9]+=//g' || true)
    thr=$(grep -E '^输出吞吐: ' "$log" | tail -1 | grep -oE '[0-9]+\.[0-9]+' | head -1 || true)
    st="OK"
    if [[ $rc -ne 0 ]]; then st="FAIL"; fi
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$mode" "$ds" "$limit" "$st" "${al:--}" "${thr:--}" "${pos:--}" >> "$ROWS"
    echo ">>> ${mode}/${ds}  status=${st}  AL=${al:--}  throughput_tok_s=${thr:--}  pos=[${pos:--}]"
    sleep "$WAIT_RELEASE"
  done
done

# ---- 汇总：summary.csv + report.md（基线表格式）----
ROWS="$ROWS" OUT_DIR="$RUN_RESULTS_DIR" RUN_DIR="$RUN_DIR" python3 - <<'PY'
import csv, os, datetime

rows_file, out_dir, run_dir = os.environ["ROWS"], os.environ["OUT_DIR"], os.environ["RUN_DIR"]
recs = []
for line in open(rows_file, encoding="utf-8"):
    line = line.rstrip("\n")
    if not line:
        continue
    parts = line.split("\t")
    mode, ds, limit, status, al, thr = parts[:6]
    pos = parts[6].split() if len(parts) > 6 and parts[6] != "-" else []
    recs.append({"mode": mode, "dataset": ds, "limit": limit, "status": status,
                 "AL": al, "thr": thr, "pos": pos})

if not recs:
    raise SystemExit("[err] 没有任何评测结果")

# ---- summary.csv ----
max_pos = max((len(r["pos"]) for r in recs), default=0)
cols = ["mode", "dataset", "limit", "status", "AL", "throughput_tok_s"] + [f"pos{i}" for i in range(max_pos)]
with open(os.path.join(out_dir, "summary.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    for r in recs:
        row = {k: r[k] for k in ("mode", "dataset", "limit", "status", "AL", "thr")}
        row["throughput_tok_s"] = row.pop("thr")
        for i in range(max_pos):
            row[f"pos{i}"] = r["pos"][i] if i < len(r["pos"]) else ""
        w.writerow(row)

# ---- report.md ----
datasets, modes = [], []
for r in recs:
    if r["dataset"] not in datasets:
        datasets.append(r["dataset"])
    if r["mode"] not in modes:
        modes.append(r["mode"])
label = {"linear": "dspark(线性)", "tree": "treedspark(树/best_first)"}

L = []
L.append("# 线性 dspark vs 树投机 基线（统一口径）")
L.append("")
L.append(f"> 生成时间：{datetime.datetime.now():%Y-%m-%d %H:%M}；run：`{run_dir}`")
L.append("> 统一口径：离线单请求（max_num_seqs=1）、prefix caching **关**、TP=16、b15 草稿、num_spec=15、")
L.append("> max_tokens=2048、max_model_len=262144、think=true、warmup=16 + precheck(10, 0.5)；")
L.append("> 树投机 = best_first(MageTree)，budget=16、topk=4、CANDIDATE_SIZE=256。")
L.append("")
L.append("## 一、汇总表")
L.append("")
L.append("| 模式 | **Mean AL** | " + " | ".join(datasets) + " |")
L.append("|---:|" + "---:|" * (len(datasets) + 1))
for m in modes:
    als = []
    cells = []
    for d in datasets:
        r = next((x for x in recs if x["mode"] == m and x["dataset"] == d), None)
        v = r["AL"] if r and r["AL"] not in ("-", "") else "-"
        cells.append(v)
        if v != "-":
            als.append(float(v))
    mean = f"**{sum(als)/len(als):.3f}**" if als else "-"
    L.append(f"| {label.get(m, m)} | {mean} | " + " | ".join(cells) + " |")
L.append("")
L.append("## 二、接受率表（每位置接受率）")
for m in modes:
    L.append("")
    L.append(f"### {label.get(m, m)}")
    L.append("")
    L.append("| 数据集 | " + " | ".join(f"p{i+1}" for i in range(max_pos)) + " |")
    L.append("|---|" + "---:|" * max_pos)
    for d in datasets:
        r = next((x for x in recs if x["mode"] == m and x["dataset"] == d), None)
        pos = (r["pos"] if r else []) + ["-"] * (max_pos - len(r["pos"] if r else []))
        L.append(f"| {d} | " + " | ".join(pos[:max_pos]) + " |")
L.append("")
L.append("## 三、吞吐（tok/s，参考）")
L.append("")
L.append("| 模式 | " + " | ".join(datasets) + " |")
L.append("|---:|" + "---:|" * len(datasets))
for m in modes:
    cells = []
    for d in datasets:
        r = next((x for x in recs if x["mode"] == m and x["dataset"] == d), None)
        cells.append(r["thr"] if r and r["thr"] not in ("-", "") else "-")
    L.append(f"| {label.get(m, m)} | " + " | ".join(cells) + " |")
L.append("")

open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8").write("\n".join(L))
print(f"[ok] 汇总 {len(recs)} 条 -> {out_dir}/summary.csv, {out_dir}/report.md")
PY

echo "==== ALL DONE ===="
echo "报告: ${RUN_RESULTS_DIR}/report.md"
echo "CSV : ${RUN_RESULTS_DIR}/summary.csv"
