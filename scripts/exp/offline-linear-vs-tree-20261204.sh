#!/usr/bin/env bash
# 统一口径基线：线性 dspark vs 树投机(best_first / MageTree) × 多草稿 × 9 个开源数据集，离线。
#   产出：summary.csv + report.md（格式同 data-summary/treespark-baseline.md：
#         汇总表 Mean AL + 每数据集 AL、每位置接受率 p1~p15、吞吐参考）
#
# 用法：
#   bash scripts/exp/offline-linear-vs-tree-20261204.sh bg
#   DRY_RUN=1 bash scripts/exp/offline-linear-vs-tree-20261204.sh          # 只打印口径与任务清单
#   MODES=linear DATASETS=gsm8k LIMITS=30 bash ... bg                     # 小规模试跑
#   DRAFTS="b15|/path/to/b15" bash ... bg                                 # 只跑一个草稿
#
# 统一测评规则（2026-12-04 定，之后所有实验都按这套）：
#   离线单请求（offline_tree_bench.py 固定 max_num_seqs=1，bit 级确定）
#   prefix caching 关（ENABLE_PREFIX_CACHING=0）——缓存命中会走不同注意力路径，导致 AL 漂移
#   草稿 block_size 必须 = num_spec=15；树 = best_first(MageTree)、budget=16、topk=4、CANDIDATE_SIZE=256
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
USER_DRAFT_PATH="${DRAFT_PATH:-}"          # 记住用户是否显式给了单个草稿
: "${DRAFT_PATH:=/hpfs/huawei-2607/shangxt/Telecom-29B/open_perfect_80w_no_thinking_full_vocab_1014_32_96_b15/checkpoints/checkpoint_best}"
: "${DRAFT_TAG:=b15}"
: "${MODEL_PATH:=/hpfs/huawei/lzx/weights/xingchen4/29b_12.05T_wodsa_id20_s3_256k_8_260903_1000_final_hf}"
: "${DATASET_DIR:=/hpfs/huawei-2607/shangxt/evaldata}"
: "${TENSOR_PARALLEL_SIZE:=16}"
: "${NUM_SPEC:=15}"                     # 必须等于草稿 block_size
: "${BUDGET:=16}"
: "${TOPK:=4}"
: "${METHOD:=best_first}"               # 树投机方法（MageTree）
: "${CANDIDATE_SIZE:=256}"
: "${MAX_TOKENS:=2048}"
: "${MAX_MODEL_LEN:=262144}"
: "${ENABLE_THINKING:=true}"
: "${ENABLE_PREFIX_CACHING:=0}"         # 统一关
: "${DETERMINISM:=strict4}"             # strict4=默认(4 变量)；legacy=仅 HCCL strict（对齐历史基线，如 gsm8k 8.102）
: "${MAX_NUM_SEQS:=1}"                # 1=单请求（bit 级确定，AL 权威）；>1=饱和批处理（新口径）
: "${MAX_NUM_BATCHED_TOKENS:=8192}"
: "${BATCH_SUBMIT:=0}"                  # 1=每批 MAX_NUM_SEQS 条提交（延迟不含排队）
: "${CUDAGRAPH_SIZES_OVERRIDE:=}"
: "${NUM_WARMUP:=16}"
: "${PRECHECK_ENABLE:=1}"
: "${PRECHECK_NUM:=10}"
: "${PRECHECK_RATIO:=0.5}"
: "${PRECHECK_RETRY:=5}"
: "${WAIT_RELEASE:=15}"
export MODEL_PATH DATASET_DIR TENSOR_PARALLEL_SIZE NUM_SPEC BUDGET TOPK METHOD \
       CANDIDATE_SIZE MAX_TOKENS MAX_MODEL_LEN ENABLE_THINKING ENABLE_PREFIX_CACHING \
       NUM_WARMUP PRECHECK_ENABLE PRECHECK_NUM PRECHECK_RATIO DETERMINISM \
       MAX_NUM_SEQS MAX_NUM_BATCHED_TOKENS BATCH_SUBMIT CUDAGRAPH_SIZES_OVERRIDE

# ---- 草稿清单：DRAFTS="tag|path tag|path"；没给则默认 2 个（b15 基线 + logq1203）----
if [[ -z "${DRAFTS:-}" ]]; then
  if [[ -n "$USER_DRAFT_PATH" ]]; then
    DRAFTS="${DRAFT_TAG}|${USER_DRAFT_PATH}"     # 显式给了 DRAFT_PATH → 只跑它
  else
    DRAFTS="${DRAFT_TAG}|${DRAFT_PATH}"
    DRAFTS="${DRAFTS} logq1203|/hpfs/huawei-2607/shangxt/Telecom-29B/ce_topk_atom_fkl_bs15_logq_shuaishuai_1203/checkpoints/0"
  fi
fi
read -r -a DRAFT_ARR <<< "$DRAFTS"

# ---- 任务清单：草稿 × 模式 × 数据集 ----
MODES="${MODES:-linear tree}"
DATASETS="${DATASETS:-gsm8k math500 aime25 humaneval mbpp livecodebench mt-bench alpaca arena-hard-v2}"
LIMITS="${LIMITS:-500 500 30 164 256 500 80 500 500}"
read -r -a MODE_ARR <<< "$MODES"
read -r -a DS_ARR <<< "$DATASETS"
read -r -a LIMIT_ARR <<< "$LIMITS"

# ---- 打印生效口径（含草稿 block_size 校验）----
echo "== 生效口径 $(date '+%F %T') =="
for v in MODEL_PATH DATASET_DIR TENSOR_PARALLEL_SIZE NUM_SPEC BUDGET TOPK METHOD \
         CANDIDATE_SIZE MAX_TOKENS MAX_MODEL_LEN ENABLE_THINKING ENABLE_PREFIX_CACHING NUM_WARMUP \
         DETERMINISM MAX_NUM_SEQS MAX_NUM_BATCHED_TOKENS BATCH_SUBMIT CUDAGRAPH_SIZES_OVERRIDE; do
  printf '  %-22s = %s\n' "$v" "${!v}"
done
for entry in "${DRAFT_ARR[@]}"; do
  dtag="${entry%%|*}"
  dpath="${entry#*|}"
  bs="?"
  if [[ -f "${dpath}/config.json" ]]; then
    bs=$(python3 -c "import json, sys; print(json.load(open(sys.argv[1])).get('block_size', '?'))" "${dpath}/config.json" 2>/dev/null || echo "?")
  fi
  note=""
  if [[ ! -d "$dpath" ]]; then
    note="  [warn] 路径不存在"
  elif [[ "$bs" != "?" && "$bs" != "$NUM_SPEC" ]]; then
    note="  [warn] block_size=${bs} 与 NUM_SPEC=${NUM_SPEC} 不一致"
  fi
  printf '  draft:%-16s = %s (block_size=%s)%s\n' "$dtag" "$dpath" "$bs" "$note"
done
echo "  MODES                  = ${MODE_ARR[*]}"
echo "  DATASETS               = ${DS_ARR[*]}"
echo "  LIMITS                 = ${LIMIT_ARR[*]}"
echo "  任务数                 = $(( ${#DRAFT_ARR[@]} * ${#MODE_ARR[@]} * ${#DS_ARR[@]} ))"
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

# ---- 主循环：草稿 → 模式 → 数据集 ----
mkdir -p "$RUN_RESULTS_DIR"
ROWS="$RUN_RESULTS_DIR/.rows.tsv"
: > "$ROWS"
run_write_meta

for entry in "${DRAFT_ARR[@]}"; do
  dtag="${entry%%|*}"
  dpath="${entry#*|}"
  if [[ ! -d "$dpath" ]]; then
    echo "[skip] 草稿 ${dtag}：路径不存在 ${dpath}"
    continue
  fi
  for mode in "${MODE_ARR[@]}"; do
    spec_mode="linear"
    if [[ "$mode" == "tree" ]]; then spec_mode="tree"; fi
    for i in "${!DS_ARR[@]}"; do
      ds="${DS_ARR[$i]}"
      limit="${LIMIT_ARR[$i]:-500}"
      if [[ ! -f "${DATASET_DIR}/${ds}.jsonl" ]]; then
        echo "[skip] ${dtag}/${mode}/${ds}：无 ${DATASET_DIR}/${ds}.jsonl"
        continue
      fi
      outdir="${RUN_RESULTS_DIR}/${dtag}__${mode}__${ds}"
      mkdir -p "$outdir"
      log="${outdir}/bench.log"
      echo "== $(date '+%F %T') ${dtag}/${mode}/${ds} (limit=${limit}, SPEC_MODE=${spec_mode}) =="

      rc=1
      for attempt in $(seq 1 "$PRECHECK_RETRY"); do
        echo "   attempt ${attempt}/${PRECHECK_RETRY}"
        set +e
        # DATASET_NAME / NUM_PROMPTS 必须显式传：offline_tree_bench.py 默认 gsm8k / 300，
        # 不传就会「所有数据集都跑 gsm8k、且只跑 300 题」。
        SPEC_MODE="$spec_mode" DRAFT_PATH="$dpath" DATASET_NAME="$ds" NUM_PROMPTS="$limit" \
          python3 "$BENCH_PY" > "$log" 2>&1
        rc=$?
        set -e
        if [[ $rc -eq 0 ]]; then break; fi
        echo "   [warn] rc=${rc}，${WAIT_RELEASE}s 后重试"
        sleep "$WAIT_RELEASE"
      done

      al=$(grep -E '^AL: ' "$log" | tail -1 | grep -oE '[0-9]+\.[0-9]+' | tail -1 || true)
      pos=$(grep -E '^per-position: ' "$log" | tail -1 | sed -E 's/^per-position: //; s/p[0-9]+=//g' || true)
      thr=$(grep -E '^输出吞吐: ' "$log" | tail -1 | grep -oE '[0-9]+\.[0-9]+' | head -1 || true)
      n_act=$(sed -n 's/^数据集: .*(\([0-9]\{1,\}\) 题).*/\1/p' "$log" | head -1 || true)
      st="OK"
      if [[ $rc -ne 0 ]]; then st="FAIL"; fi
      printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$dtag" "$mode" "$ds" "$limit" "${n_act:--}" "$st" "${al:--}" "${thr:--}" "${pos:--}" >> "$ROWS"
      echo ">>> ${dtag}/${mode}/${ds}  status=${st}  n=${n_act:--}/${limit}  AL=${al:--}  throughput_tok_s=${thr:--}  pos=[${pos:--}]"
      sleep "$WAIT_RELEASE"
    done
  done
done

# ---- 汇总：summary.csv + report.md（基线表格式，按草稿分组）----
ROWS="$ROWS" OUT_DIR="$RUN_RESULTS_DIR" RUN_DIR="$RUN_DIR" python3 - <<'PY'
import csv, os, datetime

rows_file, out_dir, run_dir = os.environ["ROWS"], os.environ["OUT_DIR"], os.environ["RUN_DIR"]
recs = []
for line in open(rows_file, encoding="utf-8"):
    line = line.rstrip("\n")
    if not line:
        continue
    parts = line.split("\t")
    draft, mode, ds, limit, n_act, status, al, thr = parts[:8]
    pos = parts[8].split() if len(parts) > 8 and parts[8] != "-" else []
    recs.append({"draft": draft, "mode": mode, "dataset": ds, "limit": limit, "n": n_act,
                 "status": status, "AL": al, "thr": thr, "pos": pos})

if not recs:
    raise SystemExit("[err] 没有任何评测结果")

def uniq(key):
    out = []
    for r in recs:
        if r[key] not in out:
            out.append(r[key])
    return out

drafts, modes, datasets = uniq("draft"), uniq("mode"), uniq("dataset")
max_pos = max((len(r["pos"]) for r in recs), default=0)
label = {"linear": "dspark(线性)", "tree": "treedspark(树/best_first)"}

def get(draft, mode, ds):
    return next((x for x in recs if x["draft"] == draft and x["mode"] == mode and x["dataset"] == ds), None)

def cell(r, key):
    if not r or r[key] in ("-", ""):
        return "-"
    return r[key]

# ---- summary.csv ----
cols = ["draft", "mode", "dataset", "limit", "n_actual", "status", "AL", "throughput_tok_s"] + [f"pos{i}" for i in range(max_pos)]
with open(os.path.join(out_dir, "summary.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    for r in recs:
        row = {"draft": r["draft"], "mode": r["mode"], "dataset": r["dataset"],
               "limit": r["limit"], "n_actual": r["n"], "status": r["status"], "AL": r["AL"],
               "throughput_tok_s": r["thr"]}
        for i in range(max_pos):
            row[f"pos{i}"] = r["pos"][i] if i < len(r["pos"]) else ""
        w.writerow(row)

# ---- report.md ----
L = []
L.append("# 线性 dspark vs 树投机 基线（统一口径）")
L.append("")
L.append(f"> 生成时间：{datetime.datetime.now():%Y-%m-%d %H:%M}；run：`{run_dir}`")
L.append("> 统一口径：离线 max_num_seqs=" + os.environ.get("MAX_NUM_SEQS", "1")
         + ("（单请求）" if os.environ.get("MAX_NUM_SEQS", "1") == "1" else "（饱和批处理，新口径）")
         + "、batch_submit=" + os.environ.get("BATCH_SUBMIT", "0")
         + "、prefix caching **关**、TP=16、num_spec=15、")
L.append("> max_tokens=2048、max_model_len=262144、think=true、warmup=16 + precheck(10, 0.5)；")
L.append("> 树投机 = best_first(MageTree)，budget=16、topk=4、CANDIDATE_SIZE=256。")
L.append("> 确定性口径：DETERMINISM=" + os.environ.get("DETERMINISM", "strict4")
         + ("（仅 HCCL_DETERMINISTIC=strict，历史基线口径）" if os.environ.get("DETERMINISM", "strict4") == "legacy"
            else "（HCCL+LCCL+matmul K shuffle/shift，默认）") + "。")
L.append("> 草稿：" + "、".join(drafts))
L.append("")
L.append("## 一、汇总表")
L.append("")
L.append("| 草稿 | 模式 | **Mean AL** | " + " | ".join(datasets) + " |")
L.append("|---|---|---:|" + "---:|" * len(datasets))
for d in drafts:
    for m in modes:
        als, cells = [], []
        for ds in datasets:
            v = cell(get(d, m, ds), "AL")
            cells.append(v)
            if v != "-":
                als.append(float(v))
        mean = f"**{sum(als)/len(als):.3f}**" if als else "-"
        L.append(f"| {d} | {label.get(m, m)} | {mean} | " + " | ".join(cells) + " |")
L.append("")
L.append("## 二、接受率表（每位置接受率）")
for d in drafts:
    for m in modes:
        L.append("")
        L.append(f"### {d} / {label.get(m, m)}")
        L.append("")
        L.append("| 数据集 | " + " | ".join(f"p{i+1}" for i in range(max_pos)) + " |")
        L.append("|---|" + "---:|" * max_pos)
        for ds in datasets:
            r = get(d, m, ds)
            pos = (r["pos"] if r else [])
            pos = pos + ["-"] * (max_pos - len(pos))
            L.append(f"| {ds} | " + " | ".join(pos[:max_pos]) + " |")
L.append("")
L.append("## 三、吞吐（tok/s，参考）")
L.append("")
L.append("| 草稿 | 模式 | " + " | ".join(datasets) + " |")
L.append("|---|---|" + "---:|" * len(datasets))
for d in drafts:
    for m in modes:
        cells = [cell(get(d, m, ds), "thr") for ds in datasets]
        L.append(f"| {d} | {label.get(m, m)} | " + " | ".join(cells) + " |")
L.append("")
L.append("## 四、题数（请求上限 vs 实际）")
L.append("")
L.append("| 数据集 | limit | 实际 |")
L.append("|---|---:|---:|")
for ds in datasets:
    r = next((x for x in recs if x["dataset"] == ds), None)
    L.append(f"| {ds} | {r['limit'] if r else '-'} | {r['n'] if r else '-'} |")
L.append("")

open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8").write("\n".join(L))
print(f"[ok] 汇总 {len(recs)} 条 -> {out_dir}/summary.csv, {out_dir}/report.md")
PY

echo "==== ALL DONE ===="
echo "报告: ${RUN_RESULTS_DIR}/report.md"
echo "CSV : ${RUN_RESULTS_DIR}/summary.csv"
