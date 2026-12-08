#!/usr/bin/env bash
# batch=4 版「dspark vs MageTree」离线实验 —— 对应 data-summary/magetree-experiment.md 的 batch=1 结论。
#
# 产出：summary.csv + report.md，结构对齐 magetree-experiment.md：
#   一、汇总表（Mean AL / Mean 输出吞吐 / Mean TPOT·TTFT·E2E p50 + 每数据集 AL）
#   二、接受率表（每位置 p1~p15）
#   三、吞吐与延迟（每数据集）
#   四、题数（limit vs 实际）
#   五、重复离散度（REPEAT>1 时 AL/吞吐极差）
#
# 用法：
#   bash scripts/exp/offline-batch4-linear-vs-tree-20261208.sh bg
#   DRY_RUN=1 bash scripts/exp/offline-batch4-linear-vs-tree-20261208.sh        # 只打印口径与任务清单
#   MODES=linear DATASETS=gsm8k LIMITS=100 bash ... bg                          # 小规模试跑
#   MODES="linear tree:best_first tree:beam" bash ... bg                        # 复刻旧文档三行（线性/beam/best_first）
#   MAX_NUM_SEQS=1 bash ... bg                                                  # 退回 batch=1 做对照
#   BATCH_SUBMIT=1 bash ... bg                                                  # 每批 4 条提交（延迟不含排队）
#   REPEAT=3 bash ... bg                                                        # batch>1 非 bit 级，重复看离散度
#
# 口径（与 magetree-experiment.md 的 batch=1 版只差 batch）：
#   离线、prefix caching 关、TP=16、num_spec=15、budget=16、topk=4、CANDIDATE_SIZE=256、
#   max_tokens=2048、max_model_len=262144、think=true、warmup=16 + precheck(10, 0.5)
#   batch：MAX_NUM_SEQS=4（饱和连续批处理；离线一次性提交全部 prompt，队列常满）
#
# ⚠️ batch>1 是新口径：AL 会低于 batch=1（prefill 分块交错/抢占）、不再 bit 级可复现，
#    不能与 magetree-experiment.md / treespark-baseline.md 的 batch=1 数混比。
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

# ================= 口径（钉死；环境变量可覆盖做对照） =================
USER_DRAFT_PATH="${DRAFT_PATH:-}"
: "${DRAFT_PATH:=/hpfs/huawei-2607/shangxt/Telecom-29B/open_perfect_80w_no_thinking_full_vocab_1014_32_96_b15/checkpoints/checkpoint_best}"
: "${DRAFT_TAG:=b15}"                     # magetree-experiment.md 用的就是 b15（num_spec=15）
: "${MODEL_PATH:=/hpfs/huawei/lzx/weights/xingchen4/29b_12.05T_wodsa_id20_s3_256k_8_260903_1000_final_hf}"
: "${DATASET_DIR:=/hpfs/huawei-2607/shangxt/evaldata}"
: "${TENSOR_PARALLEL_SIZE:=16}"
: "${NUM_SPEC:=15}"                       # 必须等于草稿 block_size
: "${BUDGET:=16}"
: "${TOPK:=4}"
: "${METHOD:=best_first}"                 # MODES=tree 时用的树方法（MageTree）
: "${CANDIDATE_SIZE:=256}"
: "${MAX_TOKENS:=2048}"
: "${MAX_MODEL_LEN:=262144}"
: "${ENABLE_THINKING:=true}"
: "${ENABLE_PREFIX_CACHING:=0}"           # 统一关
: "${DETERMINISM:=strict4}"
: "${MAX_NUM_SEQS:=4}"                    # 本脚本目的：batch=4（饱和连续批处理）
: "${MAX_NUM_BATCHED_TOKENS:=8192}"
: "${BATCH_SUBMIT:=0}"                    # 1=每批 MAX_NUM_SEQS 条提交（延迟不含排队）
: "${CUDAGRAPH_SIZES_OVERRIDE:=}"
: "${NUM_WARMUP:=16}"
: "${PRECHECK_ENABLE:=1}"
: "${PRECHECK_NUM:=10}"
: "${PRECHECK_RATIO:=0.5}"
: "${PRECHECK_RETRY:=5}"
: "${WAIT_RELEASE:=15}"
: "${REPEAT:=1}"                          # batch>1 非 bit 级；要离散度就设 2~3
export MODEL_PATH DATASET_DIR TENSOR_PARALLEL_SIZE NUM_SPEC BUDGET TOPK METHOD \
       CANDIDATE_SIZE MAX_TOKENS MAX_MODEL_LEN ENABLE_THINKING ENABLE_PREFIX_CACHING \
       NUM_WARMUP PRECHECK_ENABLE PRECHECK_NUM PRECHECK_RATIO DETERMINISM \
       MAX_NUM_SEQS MAX_NUM_BATCHED_TOKENS BATCH_SUBMIT CUDAGRAPH_SIZES_OVERRIDE REPEAT

# ---- 草稿清单：默认只 b15（对齐 magetree-experiment.md）；DRAFTS="tag|path tag|path" 可加 ----
if [[ -z "${DRAFTS:-}" ]]; then
  DRAFTS="${DRAFT_TAG}|${USER_DRAFT_PATH:-$DRAFT_PATH}"
fi
read -r -a DRAFT_ARR <<< "$DRAFTS"

# ---- 模式：linear | tree（用 $METHOD）| tree:best_first | tree:beam ----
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
         DETERMINISM MAX_NUM_SEQS MAX_NUM_BATCHED_TOKENS BATCH_SUBMIT CUDAGRAPH_SIZES_OVERRIDE REPEAT; do
  printf '  %-24s = %s\n' "$v" "${!v}"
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
  printf '  draft:%-18s = %s (block_size=%s)%s\n' "$dtag" "$dpath" "$bs" "$note"
done
echo "  MODES                    = ${MODE_ARR[*]}"
echo "  DATASETS                 = ${DS_ARR[*]}"
echo "  LIMITS                   = ${LIMIT_ARR[*]}"
echo "  任务数                   = $(( ${#DRAFT_ARR[@]} * ${#MODE_ARR[@]} * ${#DS_ARR[@]} * REPEAT ))"
echo "  RUN_DIR                  = ${RUN_DIR}"
if [[ "$MAX_NUM_SEQS" == "1" ]]; then
  echo "  [note] MAX_NUM_SEQS=1 → 这是 batch=1 对照跑（bit 级可复现），不是 batch=4 结论"
fi

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  echo "[dry-run] 只打印口径与任务清单，不跑"
  exit 0
fi

# ---- 环境自检：树投机需要 vllm_ascend 的 best_first ----
need_tree=0
for m in "${MODE_ARR[@]}"; do [[ "$m" == tree* ]] && need_tree=1; done
if [[ "$need_tree" == "1" ]]; then
  V=$(python3 -c "import vllm_ascend, os; print('DSH_VLLM_ASCEND_DIR=' + os.path.dirname(vllm_ascend.__file__))" 2>/dev/null \
      | sed -n 's/^DSH_VLLM_ASCEND_DIR=//p' | tail -1 || true)
  BF=""
  if [[ -n "$V" ]]; then BF=$(find "$V" -name "best_first.py" -print -quit 2>/dev/null || true); fi
  if [[ -z "$BF" && "${SKIP_ENV_CHECK:-0}" != "1" ]]; then
    echo "[ERR] 树投机需要 vllm_ascend 的 best_first.py，当前环境找不到（vllm_ascend=${V:-未找到}）" >&2
    echo "      只能跑线性：MODES=linear bash $0 bg" >&2
    exit 1
  fi
  echo "== vllm_ascend =="
  echo "  ${V:-未找到}"
  if [[ -n "$BF" ]]; then
    echo "  best_first: ${BF}"
    grep -n "CANDIDATE_SIZE" "$BF" | head -2 || true
  fi
fi

# ---- 主循环：草稿 → 模式 → 数据集 → repeat ----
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
    spec_mode="linear"; method="$METHOD"
    case "$mode" in
      linear) spec_mode="linear" ;;
      tree)   spec_mode="tree" ;;
      tree:*) spec_mode="tree"; method="${mode#tree:}" ;;
      *) echo "[skip] 未知模式 ${mode}（支持 linear / tree / tree:best_first / tree:beam）"; continue ;;
    esac
    for i in "${!DS_ARR[@]}"; do
      ds="${DS_ARR[$i]}"
      limit="${LIMIT_ARR[$i]:-500}"
      if [[ ! -f "${DATASET_DIR}/${ds}.jsonl" ]]; then
        echo "[skip] ${dtag}/${mode}/${ds}：无 ${DATASET_DIR}/${ds}.jsonl"
        continue
      fi
      for rpt in $(seq 1 "$REPEAT"); do
        outdir="${RUN_RESULTS_DIR}/${dtag}__${mode//:/_}__${ds}"
        [[ "$REPEAT" -gt 1 ]] && outdir="${outdir}__r${rpt}"
        mkdir -p "$outdir"
        log="${outdir}/bench.log"
        echo "== $(date '+%F %T') ${dtag}/${mode}/${ds} (limit=${limit}, SPEC_MODE=${spec_mode}, METHOD=${method}, batch=${MAX_NUM_SEQS}, r${rpt}/${REPEAT}) =="

        rc=1
        for attempt in $(seq 1 "$PRECHECK_RETRY"); do
          echo "   attempt ${attempt}/${PRECHECK_RETRY}"
          set +e
          # DATASET_NAME / NUM_PROMPTS 必须显式传：bench 默认 gsm8k / 300。
          SPEC_MODE="$spec_mode" METHOD="$method" DRAFT_PATH="$dpath" \
            DATASET_NAME="$ds" NUM_PROMPTS="$limit" \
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
        lat=$(grep -E '^延迟: ' "$log" | tail -1 || true)
        ttft50=$(sed -n 's/.*TTFT p50=\([0-9.]*\)ms.*/\1/p' <<<"$lat" | head -1 || true)
        tpot50=$(sed -n 's/.*TPOT p50=\([0-9.]*\)ms.*/\1/p' <<<"$lat" | head -1 || true)
        e2e50=$(sed -n 's/.*E2E p50=\([0-9.]*\)ms.*/\1/p' <<<"$lat" | head -1 || true)
        # 延迟来源：per_request（RequestOutput.metrics）/ histogram（get_metrics 直方图）/ aggregate（聚合推导）
        lat_src=$(sed -n 's/.*来源=\([a-z_]*\).*/\1/p' <<<"$lat" | head -1 || true)
        [[ -z "$lat_src" ]] && lat_src="aggregate"
        st="OK"
        if [[ $rc -ne 0 ]]; then st="FAIL"; fi

        # KV 是否真够 MAX_NUM_SEQS 并发。
        # vLLM 打印的 "Maximum concurrency for <max_model_len> tokens per request: X.XXx" 是按满长请求算的，
        # 短 prompt 数据集会被误判 → 改为比对本数据集实际需求（bench 打印的 KV需求）与 GPU KV cache size。
        kv_size=$(grep -oE 'GPU KV cache size: [0-9,]+ tokens' "$log" | tail -1 | grep -oE '[0-9,]+' | tr -d ',' || true)
        kv_need=$(sed -n 's/^KV需求: .* = \([0-9]\{1,\}\) tokens.*/\1/p' "$log" | head -1 || true)
        maxc=$(grep -oE 'Maximum concurrency for [^:]*: [0-9.]+x' "$log" | tail -1 | grep -oE '[0-9.]+x$' || true)
        if [[ -n "$kv_size" && -n "$kv_need" ]] && (( kv_size < kv_need )); then
          echo "   [warn] KV 不够：GPU KV cache ${kv_size} tokens < batch=${MAX_NUM_SEQS} 的需求 ${kv_need} tokens → 实际 batch 达不到 ${MAX_NUM_SEQS}"
        elif [[ -n "$maxc" ]]; then
          echo "   [info] 满长请求(${MAX_MODEL_LEN} token)并发上限 ${maxc}；本数据集 KV 需求 ${kv_need:-?} / 现有 ${kv_size:-?} tokens"
        fi

        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
          "$dtag" "$mode" "$ds" "$limit" "${n_act:--}" "$rpt" "$st" "${al:--}" "${thr:--}" \
          "${ttft50:--}" "${tpot50:--}" "${e2e50:--}" "$lat_src" "${pos:--}" >> "$ROWS"
        echo ">>> ${dtag}/${mode}/${ds} r${rpt}  status=${st}  n=${n_act:--}/${limit}  AL=${al:--}  thr=${thr:--} tok/s  TPOT_p50=${tpot50:--}ms  TTFT_p50=${ttft50:--}ms"
        sleep "$WAIT_RELEASE"
      done
    done
  done
done

# ---- 汇总：summary.csv + report.md ----
ROWS="$ROWS" OUT_DIR="$RUN_RESULTS_DIR" RUN_DIR="$RUN_DIR" METHOD="$METHOD" python3 - <<'PY'
import csv, os, datetime

rows_file, out_dir, run_dir = os.environ["ROWS"], os.environ["OUT_DIR"], os.environ["RUN_DIR"]
default_method = os.environ.get("METHOD", "best_first")

recs = []
for line in open(rows_file, encoding="utf-8"):
    line = line.rstrip("\n")
    if not line:
        continue
    p = line.split("\t")
    draft, mode, ds, limit, n_act, rpt, status, al, thr, ttft, tpot, e2e, lat_src = p[:13]
    pos = p[13].split() if len(p) > 13 and p[13] != "-" else []
    recs.append({"draft": draft, "mode": mode, "dataset": ds, "limit": limit, "n": n_act,
                 "rpt": rpt, "status": status, "AL": al, "thr": thr,
                 "ttft": ttft, "tpot": tpot, "e2e": e2e, "lat_src": lat_src, "pos": pos})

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
repeats = sorted({r["rpt"] for r in recs}, key=lambda x: int(x))


def mode_label(m):
    if m == "linear":
        return "dspark(线性)"
    if m == "tree":
        return f"treedspark(树/{default_method})"
    if m.startswith("tree:"):
        return f"treedspark(树/{m.split(':', 1)[1]})"
    return m


def nums(vals):
    return [float(v) for v in vals if v not in ("-", "", None)]


def mean(vals):
    v = nums(vals)
    return sum(v) / len(v) if v else None


def agg(draft, mode, ds):
    """同一 (草稿,模式,数据集) 跨 repeat 聚合：数值取均值，pos 逐位置取均值。"""
    rs = [r for r in recs if r["draft"] == draft and r["mode"] == mode
          and r["dataset"] == ds and r["status"] == "OK"]
    if not rs:
        return None
    als = nums([r["AL"] for r in rs])
    thrs = nums([r["thr"] for r in rs])
    plen = max((len(r["pos"]) for r in rs), default=0)
    pos = []
    for i in range(plen):
        vs = nums([r["pos"][i] for r in rs if len(r["pos"]) > i])
        pos.append(f"{sum(vs) / len(vs):.3f}" if vs else "-")
    a = {
        "al": mean([r["AL"] for r in rs]), "thr": mean([r["thr"] for r in rs]),
        "ttft": mean([r["ttft"] for r in rs]), "tpot": mean([r["tpot"] for r in rs]),
        "e2e": mean([r["e2e"] for r in rs]),
        "al_spread": (max(als) - min(als)) if len(als) > 1 else None,
        "thr_spread": (max(thrs) - min(thrs)) if len(thrs) > 1 else None,
        "pos": pos, "n": rs[0]["n"], "limit": rs[0]["limit"], "reps": len(rs),
        "lat_src": rs[0]["lat_src"],
    }
    # 推导量（零额外采集）：
    #   ms/token(实测) = 1000 / 输出吞吐          —— 旧文档 ms/token 是「阶段合计/Mean AL」，这里用实测更干净
    #   ms/step(等效)  = ms/token × AL            —— 与旧文档 ms/token = ms/step/AL 同一恒等式，跨 batch 语义一致
    #   等效并发       = TPOT_p50(ms) × 吞吐/1000 —— Little's law；稳态应 ≈ MAX_NUM_SEQS（prefill 主导时天然偏小）
    a["mspt"] = (1000.0 / a["thr"]) if a["thr"] else None
    a["msps"] = (a["mspt"] * a["al"]) if (a["mspt"] is not None and a["al"] is not None) else None
    a["sat"] = (a["tpot"] * a["thr"] / 1000.0) if (a["tpot"] is not None and a["thr"]) else None
    return a


def f3(v):
    return "-" if v is None else f"{v:.3f}"


def f1(v):
    return "-" if v is None else f"{v:.1f}"


# ---- summary.csv（逐 repeat 原始行）----
cols = ["draft", "mode", "dataset", "limit", "n_actual", "repeat", "status", "AL",
        "throughput_tok_s", "ms_per_token", "ms_per_step_equiv", "ttft_p50_ms", "tpot_p50_ms",
        "e2e_p50_ms", "sat_concurrency", "latency_source"] + [f"pos{i}" for i in range(max_pos)]
with open(os.path.join(out_dir, "summary.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    for r in recs:
        thr_v = float(r["thr"]) if r["thr"] not in ("-", "") else None
        al_v = float(r["AL"]) if r["AL"] not in ("-", "") else None
        tpot_v = float(r["tpot"]) if r["tpot"] not in ("-", "") else None
        mspt_v = (1000.0 / thr_v) if thr_v else None
        row = {"draft": r["draft"], "mode": r["mode"], "dataset": r["dataset"], "limit": r["limit"],
               "n_actual": r["n"], "repeat": r["rpt"], "status": r["status"], "AL": r["AL"],
               "throughput_tok_s": r["thr"],
               "ms_per_token": f"{mspt_v:.3f}" if mspt_v is not None else "",
               "ms_per_step_equiv": f"{mspt_v * al_v:.3f}" if (mspt_v is not None and al_v is not None) else "",
               "ttft_p50_ms": r["ttft"], "tpot_p50_ms": r["tpot"], "e2e_p50_ms": r["e2e"],
               "sat_concurrency": f"{tpot_v * thr_v / 1000.0:.3f}" if (tpot_v is not None and thr_v) else "",
               "latency_source": r["lat_src"]}
        for i in range(max_pos):
            row[f"pos{i}"] = r["pos"][i] if i < len(r["pos"]) else ""
        w.writerow(row)

# ---- report.md ----
mns = os.environ.get("MAX_NUM_SEQS", "?")
bsub = os.environ.get("BATCH_SUBMIT", "0")
L = []
L.append("# dspark vs MageTree 离线实验（batch=%s）" % mns)
L.append("")
L.append(f"> 生成时间：{datetime.datetime.now():%Y-%m-%d %H:%M}；run：`{run_dir}`")
L.append(f"> 口径：离线、**max_num_seqs={mns}**"
         + ("（单请求，bit 级可复现）" if mns == "1" else "（饱和连续批处理）")
         + f"、batch_submit={bsub}、prefix caching **关**、TP=16、num_spec=15、")
L.append("> max_tokens=2048、max_model_len=262144、think=true、warmup=16 + precheck(10, 0.5)；")
L.append("> 树投机 = budget=16、topk=4、CANDIDATE_SIZE=256。")
L.append("> 确定性口径：DETERMINISM=" + os.environ.get("DETERMINISM", "strict4") + "。")
L.append("> 草稿：" + "、".join(drafts) + f"；repeat={len(repeats)}")
if mns != "1":
    L.append(">")
    L.append("> ⚠️ **batch>1 是新口径**：AL 会低于 batch=1（prefill 分块交错/抢占）、不再 bit 级可复现，")
    L.append("> 不能与 `data-summary/magetree-experiment.md` / `treespark-baseline.md` 的 batch=1 数混比。")
    L.append("> 吞吐是饱和值；TTFT 含排队等待（BATCH_SUBMIT=1 时基本不含）。")
L.append("")

L.append("## 一、汇总表")
L.append("")
L.append("| 模式 | **Mean AL** | Mean 输出吞吐 (tok/s) | **Mean ms/token** | **Mean ms/step(等效)** | Mean TPOT p50 (ms) | Mean TTFT p50 (ms) | Mean E2E p50 (ms) | Mean 等效并发 | "
         + " | ".join(datasets) + " |")
L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|" + "---:|" * len(datasets))
for d in drafts:
    for m in modes:
        cells = []
        keys = ("al", "thr", "mspt", "msps", "tpot", "ttft", "e2e", "sat")
        acc = {k: [] for k in keys}
        for ds in datasets:
            a = agg(d, m, ds)
            cells.append(f3(a["al"]) if a else "-")
            if a:
                for k in keys:
                    if a[k] is not None:
                        acc[k].append(a[k])
        L.append(f"| {d} / {mode_label(m)} | **{f3(mean(acc['al']))}** | {f1(mean(acc['thr']))} | "
                 f"{f3(mean(acc['mspt']))} | {f3(mean(acc['msps']))} | {f1(mean(acc['tpot']))} | "
                 f"{f1(mean(acc['ttft']))} | {f1(mean(acc['e2e']))} | {f3(mean(acc['sat']))} | "
                 + " | ".join(cells) + " |")
L.append("")
L.append("> Mean AL = 各数据集 AL 的算术平均（与 magetree-experiment.md 一致）；其余列同样是各数据集平均，仅作同 batch 内对比。")
L.append(">")
L.append("> **ms/token(实测)** = 1000 / 输出吞吐；**ms/step(等效)** = ms/token × AL —— 与旧文档 `ms/token = ms/step / AL` "
         "是同一恒等式，所以这两列与 batch=1 的语义一致、可跨 batch 对比。")
L.append("> 旧文档第二节的「阶段合计 ms/step」来自 **batch=1 单请求 profiling**，batch>1 时一个引擎 step 含多条请求"
         "并可能交错 prefill chunk，无法直接沿用；需要真·batch step 时延分布时得开 iteration 详情日志或 profiler。")
L.append("> **等效并发** = TPOT_p50(ms) × 吞吐 / 1000（Little's law）：稳态应 ≈ " + os.environ.get("MAX_NUM_SEQS", "?")
         + "；明显偏小说明没跑满（KV 抢占 / 尾批），prefill 主导的长 prompt 数据集天然偏小。")
L.append("")

L.append("## 二、接受率表（每位置接受率）")
for d in drafts:
    for m in modes:
        L.append("")
        L.append(f"### {d} / {mode_label(m)}")
        L.append("")
        L.append("| 数据集 | " + " | ".join(f"p{i+1}" for i in range(max_pos)) + " |")
        L.append("|---|" + "---:|" * max_pos)
        for ds in datasets:
            a = agg(d, m, ds)
            pos = (a["pos"] if a else [])
            pos = pos + ["-"] * (max_pos - len(pos))
            L.append(f"| {ds} | " + " | ".join(pos[:max_pos]) + " |")
L.append("")

L.append("## 三、吞吐与延迟（每数据集）")
L.append("")
L.append("| 模式 | 指标 | " + " | ".join(datasets) + " |")
L.append("|---|---|" + "---:|" * len(datasets))
for d in drafts:
    for m in modes:
        for name, key, fmt in (("输出吞吐 tok/s", "thr", f1), ("ms/token(实测)", "mspt", f3),
                               ("ms/step(等效)", "msps", f3), ("TPOT p50 ms", "tpot", f1),
                               ("TTFT p50 ms", "ttft", f1), ("E2E p50 ms", "e2e", f1),
                               ("等效并发", "sat", f3)):
            cells = []
            for ds in datasets:
                a = agg(d, m, ds)
                cells.append(fmt(a[key]) if a and a[key] is not None else "-")
            L.append(f"| {d} / {mode_label(m)} | {name} | " + " | ".join(cells) + " |")
L.append("")

L.append("### 延迟来源")
L.append("")
L.append("| 模式 | 数据集 | 来源 |")
L.append("|---|---|---|")
for d in drafts:
    for m in modes:
        for ds in datasets:
            a = agg(d, m, ds)
            if a:
                L.append(f"| {d} / {mode_label(m)} | {ds} | {a['lat_src']} |")
L.append("")
L.append("> `per_request` = RequestOutput.metrics（逐请求，最准）；`histogram` = get_metrics() 的延迟直方图"
         "（已尽量减掉 warmup/precheck）；`aggregate` = 仅有聚合推导（ms/token 与等效 TPOT）。")
L.append("")
L.append("## 四、题数（请求上限 vs 实际）")
L.append("")
L.append("| 数据集 | limit | 实际 |")
L.append("|---|---:|---:|")
for ds in datasets:
    r = next((x for x in recs if x["dataset"] == ds), None)
    L.append(f"| {ds} | {r['limit'] if r else '-'} | {r['n'] if r else '-'} |")
L.append("")

L.append("## 五、重复离散度")
L.append("")
if len(repeats) <= 1:
    L.append("> 本次 REPEAT=1，无离散度数据。batch>1 非 bit 级可复现，建议 `REPEAT=3` 看极差。")
else:
    L.append("| 模式 | 数据集 | AL 极差 | 吞吐极差 (tok/s) |")
    L.append("|---|---|---:|---:|")
    for d in drafts:
        for m in modes:
            for ds in datasets:
                a = agg(d, m, ds)
                if not a:
                    continue
                L.append(f"| {d} / {mode_label(m)} | {ds} | {f3(a['al_spread'])} | {f1(a['thr_spread'])} |")
L.append("")

open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8").write("\n".join(L))
print(f"[ok] 汇总 {len(recs)} 条 -> {out_dir}/summary.csv, {out_dir}/report.md")
PY

echo "==== ALL DONE ===="
echo "报告: ${RUN_RESULTS_DIR}/report.md"
echo "CSV : ${RUN_RESULTS_DIR}/summary.csv"
