#!/usr/bin/env bash
# 算子级阶段时延（固定形状 batch=N）：dspark(线性) vs MageTree(best_first)，各 REPEAT 遍取中位数。
#   beam 默认不跑（不在对比范围）；需要时 MODES="linear tree:best_first tree:beam"。
#   产出：stage_summary.md（对齐 data-summary/magetree-experiment.md 第二节结构）+ stage_summary.csv
#
# 用法：
#   bash scripts/tmp/profile-batch4-stages-20261208.sh bg
#   DRY_RUN=1 bash scripts/tmp/profile-batch4-stages-20261208.sh          # 只打印口径
#   PROFILE_BATCH=1 bash ... bg                                          # 退回 batch=1（与旧文档同量纲）
#   MODES="linear tree:best_first" REPEAT=1 bash ... bg                   # 快速验证
#
# 形状固定三要素（bench 内已实现）：
#   ① PROFILE_BATCH 条相同 prompt ② ignore_eos + min_tokens=max_tokens ③ MAX_NUM_SEQS>=PROFILE_BATCH（自动抬）
# 每遍 parse 时 --skip-steps 丢掉前几步（prefill / 首步污染）。
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BENCH_PY="${BENCH_PY:-$REPO_ROOT/scripts/offline_tree_bench.py}"
PARSE_PY="${PARSE_PY:-$REPO_ROOT/scripts/parse_stage_timing.py}"

SELF="$SCRIPT_DIR/$(basename "${BASH_SOURCE[0]}")"
source "$REPO_ROOT/scripts/lib/paths.sh"
run_init tmp "$(basename "${BASH_SOURCE[0]%.sh}")"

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

# ================= 口径 =================
: "${DRAFT_PATH:=/hpfs/huawei-2607/shangxt/Telecom-29B/open_perfect_80w_no_thinking_full_vocab_1014_32_96_b15/checkpoints/checkpoint_best}"
: "${MODEL_PATH:=/hpfs/huawei/lzx/weights/xingchen4/29b_12.05T_wodsa_id20_s3_256k_8_260903_1000_final_hf}"
: "${TENSOR_PARALLEL_SIZE:=16}"
: "${NUM_SPEC:=15}"                     # 必须等于草稿 block_size
: "${BUDGET:=16}"
: "${TOPK:=4}"
: "${METHOD:=best_first}"
: "${CANDIDATE_SIZE:=256}"
: "${MAX_MODEL_LEN:=262144}"
: "${DETERMINISM:=strict4}"
: "${PROFILE_BATCH:=4}"                 # 本脚本目的：batch=4 固定形状
: "${PROFILE_MAX_TOKENS:=512}"          # ~70 步/请求，阶段 median 更稳
: "${REPEAT:=3}"                        # 每个模式 profile 几遍（同一次启动内）
: "${SKIP_STEPS:=5}"                    # 每遍丢掉前几步
: "${MODES:=linear tree:best_first}"   # 默认只比 dspark(线性) 与 MageTree(best_first)
export MODEL_PATH TENSOR_PARALLEL_SIZE NUM_SPEC BUDGET TOPK METHOD CANDIDATE_SIZE MAX_MODEL_LEN DETERMINISM
read -r -a MODE_ARR <<< "$MODES"

echo "== 生效口径 $(date '+%F %T') =="
for v in MODEL_PATH DRAFT_PATH TENSOR_PARALLEL_SIZE NUM_SPEC BUDGET TOPK METHOD CANDIDATE_SIZE \
         MAX_MODEL_LEN DETERMINISM PROFILE_BATCH PROFILE_MAX_TOKENS REPEAT SKIP_STEPS; do
  printf '  %-22s = %s\n' "$v" "${!v}"
done
echo "  MODES                  = ${MODE_ARR[*]}"
echo "  RUN_DIR                = ${RUN_DIR}"
if [[ -f "${DRAFT_PATH}/config.json" ]]; then
  bs=$(python3 -c "import json, sys; print(json.load(open(sys.argv[1])).get('block_size', '?'))" "${DRAFT_PATH}/config.json" 2>/dev/null || echo "?")
  [[ "$bs" != "?" && "$bs" != "$NUM_SPEC" ]] && echo "  [warn] block_size=${bs} 与 NUM_SPEC=${NUM_SPEC} 不一致"
fi

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  echo "[dry-run] 只打印口径，不跑"
  exit 0
fi

# ---- 环境自检：树投机需要 best_first ----
need_tree=0
for m in "${MODE_ARR[@]}"; do [[ "$m" == tree* ]] && need_tree=1; done
if [[ "$need_tree" == "1" ]]; then
  V=$(python3 -c "import vllm_ascend, os; print('DSH_VLLM_ASCEND_DIR=' + os.path.dirname(vllm_ascend.__file__))" 2>/dev/null \
      | sed -n 's/^DSH_VLLM_ASCEND_DIR=//p' | tail -1 || true)
  BF=""
  if [[ -n "$V" ]]; then BF=$(find "$V" -name "best_first.py" -print -quit 2>/dev/null || true); fi
  if [[ -z "$BF" && "${SKIP_ENV_CHECK:-0}" != "1" ]]; then
    echo "[ERR] 树投机需要 vllm_ascend 的 best_first.py（vllm_ascend=${V:-未找到}）" >&2
    exit 1
  fi
  echo "== vllm_ascend =="; echo "  ${V:-未找到}"; [[ -n "$BF" ]] && echo "  best_first: ${BF}"
fi

mkdir -p "$RUN_RESULTS_DIR"
run_write_meta

# ---- 主循环：每个模式起一次服务，profile REPEAT 遍，逐遍解析 ----
for mode in "${MODE_ARR[@]}"; do
  spec_mode="linear"; method="$METHOD"
  case "$mode" in
    linear) spec_mode="linear" ;;
    tree)   spec_mode="tree" ;;
    tree:*) spec_mode="tree"; method="${mode#tree:}" ;;
    *) echo "[skip] 未知模式 ${mode}"; continue ;;
  esac
  tag="${mode//:/_}"
  prof_dir="$RUN_RESULTS_DIR/profile_${tag}"
  log="$RUN_RESULTS_DIR/${tag}.profile.log"
  echo "== $(date '+%F %T') profile ${mode} (SPEC_MODE=${spec_mode}, METHOD=${method}, batch=${PROFILE_BATCH}, repeat=${REPEAT}) =="

  rc=0
  set +e
  SPEC_MODE="$spec_mode" METHOD="$method" MODE=profile DRAFT_PATH="$DRAFT_PATH" \
    PROFILE_BATCH="$PROFILE_BATCH" PROFILE_MAX_TOKENS="$PROFILE_MAX_TOKENS" \
    PROFILE_REPEAT="$REPEAT" PROFILER_DIR="$prof_dir" MAX_NUM_SEQS="$PROFILE_BATCH" \
    python3 "$BENCH_PY" > "$log" 2>&1
  rc=$?
  set -e
  if [[ $rc -ne 0 ]]; then
    echo "   [warn] profile 退出码 ${rc}，见 ${log}"
    continue
  fi

  manifest="$prof_dir/csv_list.txt"
  if [[ ! -f "$manifest" ]]; then
    echo "   [warn] 没有 CSV 清单（${manifest}），见 ${log}"
    continue
  fi
  i=0
  while read -r csv; do
    [[ -z "$csv" ]] && continue
    i=$((i + 1))
    out_json="$prof_dir/stage_${i}.json"
    if python3 "$PARSE_PY" "$csv" --num-spec "$NUM_SPEC" --budget "$BUDGET" \
         --batch "$PROFILE_BATCH" --skip-steps "$SKIP_STEPS" --json "$out_json" \
         --key "${tag}_r${i}" --out "$RUN_RESULTS_DIR/stage_rows.csv" < /dev/null >> "$log" 2>&1; then
      echo "   pass ${i}: $(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print('steps=%d bad=%d skipped=%d total=%.2fms' % (d['steps'], d['bad'], d['skipped'], d['stage_stats']['total']['median']))" "$out_json")"
    else
      echo "   [warn] pass ${i} 解析失败（batch/形状不匹配？），见 ${log}"
    fi
  done < "$manifest"
done

# ---- 汇总：stage_summary.md + stage_summary.csv ----
OUT_DIR="$RUN_RESULTS_DIR" RUN_DIR="$RUN_DIR" PROFILE_BATCH="$PROFILE_BATCH" REPEAT="$REPEAT" \
MODES="$MODES" SKIP_STEPS="$SKIP_STEPS" MEASURED_JSON="${MEASURED_JSON:-}" python3 - <<'PY'
import csv, glob, json, os, statistics as st

out_dir = os.environ["OUT_DIR"]
run_dir = os.environ["RUN_DIR"]
batch = int(os.environ.get("PROFILE_BATCH", "1"))
repeat = os.environ.get("REPEAT", "1")
measured = {}
mp = os.environ.get("MEASURED_JSON") or ""
if mp and os.path.exists(mp):
    measured = json.load(open(mp, encoding="utf-8"))

STAGES = [
    ("draft_forward", "draft 前向"),
    ("build", "建树/markov"),
    ("layout", "树布局"),
    ("mask", "树 mask"),
    ("pre_verify", "verify 前准备"),
    ("verify_forward", "verify 40 层前向"),
    ("post_verify", "verify 收尾"),
    ("total", "合计"),
]


def norm_mode(m):
    """目录名用下划线（tree_best_first）→ 还原成 tree:best_first。"""
    return m.replace("tree_", "tree:", 1) if m.startswith("tree_") else m


def mode_label(m):
    m = norm_mode(m)
    if m == "linear":
        return "dspark(线性)"
    if m.startswith("tree:"):
        return f"treedspark(树/{m.split(':', 1)[1]})"
    return f"treedspark(树/{m})"


def measured_for(tag):
    for k in (tag, norm_mode(tag), norm_mode(tag).split(":", 1)[0]):
        if k in measured:
            return measured[k]
    return {}


runs = {}
for path in sorted(glob.glob(os.path.join(out_dir, "profile_*", "stage_*.json"))):
    tag = os.path.basename(os.path.dirname(path)).replace("profile_", "")
    d = json.load(open(path, encoding="utf-8"))
    runs.setdefault(tag, []).append(d)

# 按 MODES 声明顺序排（没声明的按字母序追加）
order = [m.replace(":", "_") for m in os.environ.get("MODES", "").split()]
runs = {k: runs[k] for k in order if k in runs} | {k: v for k, v in runs.items() if k not in order}

if not runs:
    raise SystemExit("[err] 没有任何解析结果（检查各模式 profile 日志）")

# ---- stage_summary.csv（逐遍原始）----
with open(os.path.join(out_dir, "stage_summary.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["mode", "pass", "steps", "bad", "skipped", "batch"]
               + [f"{k}_median" for k, _ in STAGES] + [f"{k}_p10" for k, _ in STAGES] + [f"{k}_p90" for k, _ in STAGES])
    for tag, ds in runs.items():
        for i, d in enumerate(ds, 1):
            s = d["stage_stats"]
            w.writerow([tag, i, d["steps"], d["bad"], d["skipped"], d["batch"]]
                       + [f"{s[k]['median']:.4f}" for k, _ in STAGES]
                       + [f"{s[k]['p10']:.4f}" for k, _ in STAGES]
                       + [f"{s[k]['p90']:.4f}" for k, _ in STAGES])


def med_of(tag, key):
    return st.median([d["stage_stats"][key]["median"] for d in runs[tag]])


L = []
L.append(f"# 算子级阶段时延（batch={batch} 固定形状）")
L.append("")
L.append(f"> run：`{run_dir}`；每模式 profile {repeat} 遍、每遍丢弃前 {os.environ.get('SKIP_STEPS', '?')} 步；跨遍取中位数。")
L.append(f"> 形状固定：{batch} 条相同 prompt + ignore_eos/min_tokens（等长输出）+ max_num_seqs={batch}。")
L.append("> ⚠️ 与 `data-summary/magetree-experiment.md` 第二节（batch=1）的量纲不同：")
L.append(f"> 这里的 ms/step 是 **batch={batch} 的一个引擎 step**；单请求等效 = 合计 / {batch}。")
L.append("")
L.append("## 一、阶段时延（ms/step，跨遍中位数）")
L.append("")
L.append("| 模式 | " + " | ".join(label for _, label in STAGES) + " |")
L.append("|---|" + "---:|" * len(STAGES))
for tag in runs:
    cells = []
    for k, _ in STAGES:
        v = med_of(tag, k)
        cells.append(f"**{v:.2f}**" if k == "total" else f"{v:.2f}")
    L.append(f"| {mode_label(tag)} | " + " | ".join(cells) + " |")
L.append("")
L.append("## 二、跨遍离散度（各 stage median 的 min–max）")
L.append("")
L.append("| 模式 | " + " | ".join(label for _, label in STAGES) + " |")
L.append("|---|" + "---:|" * len(STAGES))
for tag, ds in runs.items():
    cells = []
    for k, _ in STAGES:
        vs = [d["stage_stats"][k]["median"] for d in ds]
        cells.append("-" if len(vs) < 2 else f"{min(vs):.2f}–{max(vs):.2f}")
    L.append(f"| {mode_label(tag)} | " + " | ".join(cells) + " |")
L.append("")
L.append("## 三、单请求等效 + 一致性校验")
L.append("")
L.append("| 模式 | ms/step(batch=%d) | ms/step(单请求等效) | 实测 ms/step等效 | Δ%% |" % batch)
L.append("|---|---:|---:|---:|---:|")
for tag in runs:
    tot = med_of(tag, "total")
    per_req = tot / batch
    m = measured_for(tag)
    if m.get("al") and m.get("thr"):
        meas = 1000.0 / float(m["thr"]) * float(m["al"])
        delta = (per_req - meas) / meas * 100 if meas else float("nan")
        L.append(f"| {mode_label(tag)} | {tot:.2f} | {per_req:.2f} | {meas:.2f} | {delta:+.1f}% |")
    else:
        L.append(f"| {mode_label(tag)} | {tot:.2f} | {per_req:.2f} | - | - |")
L.append("")
L.append("> 实测 ms/step等效 = (1000 / 输出吞吐) × AL，来自同 batch 的 bench 跑；")
L.append("> 要填这一列就传 `MEASURED_JSON=<json>`，格式 `{\"linear\": {\"al\": 6.858, \"thr\": 556.7}, ...}`。")
L.append("> 两者差应在几个 % 内；差很大说明 profile 窗口不代表稳态（prefill 混入 / host gap 大 / 退回 eager）。")
L.append("")
L.append("## 四、原始逐遍数据")
L.append("")
L.append("| 模式 | 遍 | steps | bad | skipped | 合计 median | p10 | p90 |")
L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
for tag, ds in runs.items():
    for i, d in enumerate(ds, 1):
        s = d["stage_stats"]["total"]
        L.append(f"| {mode_label(tag)} | {i} | {d['steps']} | {d['bad']} | {d['skipped']} | "
                 f"{s['median']:.2f} | {s['p10']:.2f} | {s['p90']:.2f} |")
L.append("")

open(os.path.join(out_dir, "stage_summary.md"), "w", encoding="utf-8").write("\n".join(L))
print(f"[ok] 汇总 {sum(len(v) for v in runs.values())} 遍 -> {out_dir}/stage_summary.md, stage_summary.csv")
PY

echo "==== ALL DONE ===="
echo "报告: ${RUN_RESULTS_DIR}/stage_summary.md"
echo "CSV : ${RUN_RESULTS_DIR}/stage_summary.csv"
