#!/usr/bin/env bash
# 用**客户的 test.py 回放方式**压一个**已经在跑**的服务（pod 里的 mtp5 / dspark 都行），不起服务、不停服务。
#
# 与 scripts/exp/tatest_285b_enzh.sh 的区别：那个脚本自己起 vllm；这个只回放 + 前后抓 /metrics 算 AL。
#
# 用法（单行）：
#   bash scripts/exp/tatest_pod_replay.sh                      # 默认回放 en + zh
#   ONLY=ta TA_SRC=/hpfs/huawei/lzx/TA-dataset/100/xxx.txt bash scripts/exp/tatest_pod_replay.sh
#   SERVICE_URL=http://10.126.16.208:7100 CONCURRENT=1 TEMPERATURE=0 bash scripts/exp/tatest_pod_replay.sh
#
# 可调环境变量：
#   SERVICE_URL         默认 http://10.126.16.229:7100（另一个 DP rank 是 http://10.126.16.208:7100）
#   MODEL               默认 TeleChat3-285B（= served-model-name）
#   CONCURRENT          默认 16（客户口径）；我们串行权威口径用 1
#   TEMPERATURE         默认 0.8（客户口径）；我们权威口径用 0
#   TIMEOUT             默认 600
#   PAYLOAD_MAX_TOKENS  默认 2048（对齐我们评测的 MAX_TOKENS）；客户全量回放用 65536
#   LIMIT               只回放前 N 条（默认 0=全部）；排查长 prompt 崩溃时先设小值
#   ONLY                en | zh | both | ta（默认 both）
#   TA_SRC              ONLY=ta 时的客户流量文件（llm_io 或 {"prompt"/"turns"} 均可）
#   TATEST_DIR          工作目录，默认 /hpfs/yfb/dspark-eval-scripts/tatest/<RUN_TAG>_<DATASET>_<MMDD_HHMM>
#   RUN_TAG             标签，如 mtp5 / dspark_71w18w / dspark_xuxun（进目录名，区分服务）
#   DATASET             79dw4_full | s9fkf_full | en | zh（自动选源文件；不设则用 ONLY + *_SRC）
#   TEST_PY_SRC         客户 test.py，默认 /hpfs/huawei/lzx/dspark-train/infer/eval-for-test/285b/dspark/ta-test/test.py
#
# AL = 1 + Δaccepted_tokens / Δdrafts（drafts = 投机**步数**），per-position = Δ…_per_pos[i] / Δdrafts。
set -uo pipefail

SERVICE_URL="${SERVICE_URL:-http://10.126.16.229:7100}"
# PD 分离用：预检和抓 metrics 可以指向引擎（proxy 没有 /v1/models 和 /metrics）。
# METRICS_URLS 逗号分隔多个引擎，抓取结果会合并进同一个 metrics 文件（各引擎 engine= 标签不同，不会重复）。
PREFLIGHT_URL="${PREFLIGHT_URL:-$SERVICE_URL}"
METRICS_URLS="${METRICS_URLS:-$SERVICE_URL}"
MODEL="${MODEL:-TeleChat3-285B}"
CONCURRENT="${CONCURRENT:-16}"
TEMPERATURE="${TEMPERATURE:-0.8}"
TIMEOUT="${TIMEOUT:-600}"
PAYLOAD_MAX_TOKENS="${PAYLOAD_MAX_TOKENS:-2048}"
LIMIT="${LIMIT:-0}"
ONLY="${ONLY:-both}"
# RUN_TAG / DATASET：让目录名带上「哪个服务 + 哪个数据集」，多任务并行也不混。
RUN_TAG="${RUN_TAG:-}"
DATASET="${DATASET:-}"
TA_DIR="${TA_DIR:-/hpfs/huawei/lzx/TA-dataset/100}"

if [[ -n "$DATASET" ]]; then
  case "$DATASET" in
    79dw4_full) ONLY=ta; TA_SRC="${TA_SRC:-$(ls "$TA_DIR"/*79dw4* 2>/dev/null | head -1)}" ;;
    s9fkf_full) ONLY=ta; TA_SRC="${TA_SRC:-$(ls "$TA_DIR"/*s9fkf* 2>/dev/null | head -1)}" ;;
    en)         ONLY=en ;;
    zh)         ONLY=zh ;;
    *) echo "[ERR] DATASET 只能是 79dw4_full / s9fkf_full / en / zh"; exit 1 ;;
  esac
  [[ "$ONLY" != "ta" || -n "$TA_SRC" ]] || { echo "[ERR] 在 $TA_DIR 里找不到 $DATASET 的流量文件（可用 TA_SRC 指定）"; exit 1; }
fi

# 默认每次回放一个独立子目录（带标签 + 时间戳），避免多任务/多轮的产物互相覆盖。
_dir_tag="${RUN_TAG:+${RUN_TAG}_}${DATASET:+${DATASET}_}"
TATEST_DIR="${TATEST_DIR:-/hpfs/yfb/dspark-eval-scripts/tatest/${_dir_tag}$(date +%m%d_%H%M)}"
TEST_PY_SRC="${TEST_PY_SRC:-/hpfs/huawei/lzx/dspark-train/infer/eval-for-test/285b/dspark/ta-test/test.py}"
EN_SRC="${EN_SRC:-/hpfs/huawei/lpb/300b/1node/server/dataset/data_en_prompt.jsonl}"
ZH_SRC="${ZH_SRC:-/hpfs/huawei/lpb/300b/1node/server/dataset/data_zh_prompt.jsonl}"
TA_SRC="${TA_SRC:-}"

mkdir -p "$TATEST_DIR" && cd "$TATEST_DIR" || { echo "[ERR] 进不去 $TATEST_DIR"; exit 1; }

echo "服务       : $SERVICE_URL  model=$MODEL"
echo "预检/metrics: preflight=$PREFLIGHT_URL  metrics=$METRICS_URLS"
echo "回放       : concurrent=$CONCURRENT temperature=$TEMPERATURE timeout=$TIMEOUT payload_max_tokens=$PAYLOAD_MAX_TOKENS limit=$LIMIT  ONLY=$ONLY"
echo "工作目录   : $TATEST_DIR"

# ---- 0) 健康检查 ----
if ! curl -sf --noproxy '*' "${PREFLIGHT_URL}/v1/models" >/dev/null 2>&1; then
  echo "[ERR] 服务不可达：${PREFLIGHT_URL}/v1/models"; exit 1
fi
echo "[ok] 服务可达"

# ---- 1) 准备 test.py 与回放流量 ----
[[ -f test.py ]] || cp "$TEST_PY_SRC" ./test.py || { echo "[ERR] 拷不到 $TEST_PY_SRC"; exit 1; }

# test.py 的 _load_log_payloads 要求每行是**日志条目**：顶层有 payload 字段（字符串化的 OpenAI chat request，
# 含 messages），外加 user_id / session_id / message_id。裸 {"messages": ...} 会被跳过。
conv() {  # conv <src> <dst>
  if [[ -f "$2" ]] && head -1 "$2" | grep -q '"payload"'; then
    echo "[skip] $2 已是 log-entry 格式"; return 0
  fi
  python3 - "$1" "$2" "$PAYLOAD_MAX_TOKENS" "$LIMIT" <<'PY'
import json, sys
src, dst, max_tokens, limit = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
rows = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()]
if limit > 0:
    rows = rows[:limit]
out = []
for i, r in enumerate(rows):
    if "payload" in r:                      # 已经是 log-entry
        out.append(r); continue
    if "messages" in r:
        text = json.dumps(r["messages"], ensure_ascii=False)
    elif "turns" in r:
        text = r["turns"][0] if isinstance(r["turns"][0], str) else json.dumps(r["turns"][0], ensure_ascii=False)
    elif "prompt" in r:
        text = r["prompt"] if isinstance(r["prompt"], str) else json.dumps(r["prompt"], ensure_ascii=False)
    else:
        text = json.dumps(r, ensure_ascii=False)
    payload = {"model": "chat-pro", "max_tokens": max_tokens,
               "messages": [{"role": "user", "content": text}]}
    out.append({
        "user_id": f"u{i}", "session_id": f"s{i}", "message_id": f"m{i}",
        "level": "INFO", "msg": "llm_io", "event_type": "llm_io", "direction": "input",
        "model": "chat-pro", "stream": True, "payload_format": "openai_chat_request",
        "payload": json.dumps(payload, ensure_ascii=False),
    })
open(dst, "w", encoding="utf-8").write("\n".join(json.dumps(o, ensure_ascii=False) for o in out) + "\n")
print(dst, len(out), "条（log-entry 格式，payload.max_tokens=%d）" % max_tokens)
PY
}

# 文件名用数据集标签：DATASET=79dw4_full → replay_79dw4_full.jsonl / config_79dw4_full.json / metrics_79dw4_full_{1,2}.log
LBL_EN="${DATASET:-en}"
LBL_ZH="${DATASET:-zh}"
LBL_TA="${DATASET:-ta}"
case "$ONLY" in
  en|both) conv "$EN_SRC" "replay_${LBL_EN}.jsonl" ;;
  zh|both) conv "$ZH_SRC" "replay_${LBL_ZH}.jsonl" ;;
  ta)      [[ -n "$TA_SRC" ]] || { echo "[ERR] ONLY=ta 需要 TA_SRC=<客户流量文件>"; exit 1; }
           conv "$TA_SRC" "replay_${LBL_TA}.jsonl" ;;
esac

# ---- 2) 写 config（不读客户的 config.json）----
write_config() {  # write_config <label> <replay_file>
  python3 - "$SERVICE_URL" "$MODEL" "$CONCURRENT" "$TIMEOUT" "$TEMPERATURE" "$1" "$2" <<'PY'
import json, sys
url, model, conc, timeout, temp, label, f = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]), sys.argv[6], sys.argv[7]
base = {"backend": "null", "url": url.rstrip("/") + "/v1/chat/completions",
        "x_app_id": "null", "x_app_key": "null",
        "model": model, "concurrent": conc, "timeout": timeout, "temperature": temp, "mode": "stream"}
req = sum(1 for _ in open(f, encoding="utf-8") if _.strip())
json.dump(dict(base, requests=req, input_log_file=f), open(f"config_{label}.json", "w"), indent=4, ensure_ascii=False)
print(f"config_{label}.json 已生成（requests={req}，input_log_file={f}）")
PY
}

# ---- 3) 回放 + 算 AL ----
# 抓 /metrics；METRICS_URLS 里多个引擎的结果合并到同一个文件
fetch_metrics() {  # fetch_metrics <输出文件>
  local out="$1" u
  : > "$out"
  IFS=',' read -ra _murls <<< "$METRICS_URLS"
  for u in "${_murls[@]}"; do
    [[ -n "$u" ]] || continue
    curl -s --noproxy '*' "${u}/metrics" >> "$out"
  done
}

run_one() {  # run_one <label> <replay_file>
  local n="$1" f="$2"
  write_config "$n" "$f" || { echo "[ERR] 写 config 失败（$n）"; return 1; }
  echo "==== 回放 $n（$(date '+%F %T')）===="
  fetch_metrics "metrics_${n}_1.log"
  python3 test.py --config "config_${n}.json" || echo "[warn] test.py 返回非 0（$n）"
  fetch_metrics "metrics_${n}_2.log"
  python3 - "metrics_${n}_1.log" "metrics_${n}_2.log" <<'PY'
import re, sys
def load(p):
    d = {}
    for l in open(p, errors="replace"):
        if not l or l[0] == "#":
            continue
        m = re.match(r"^(\S+?)(\{[^}]*\})?\s+([0-9.eE+-]+)\s*$", l.strip())
        if m:
            d[m.group(1) + (m.group(2) or "")] = float(m.group(3))
    return d
a, b = load(sys.argv[1]), load(sys.argv[2])
def delta(suffix):
    return sum(v - a.get(k, 0.0) for k, v in b.items() if k.split("{")[0].endswith(suffix))
acc, dr = delta("spec_decode_num_accepted_tokens_total"), delta("spec_decode_num_drafts_total")
print(f"Δaccepted {acc:.0f}  Δdrafts {dr:.0f}  →  AL = {1 + acc / dr:.4f}" if dr else "没有 spec_decode 指标（AL 算不出来）")
per = {}
for k, v in b.items():
    if "per_pos" in k:
        m = re.search(r'position="(\d+)"', k)
        if m:
            per[int(m.group(1))] = per.get(int(m.group(1)), 0.0) + (v - a.get(k, 0.0))
if per and dr:
    print("per-position: " + "  ".join(f"{per[i] / dr:.4f}" for i in sorted(per)))
PY
}

case "$ONLY" in
  en)   run_one "$LBL_EN" "replay_${LBL_EN}.jsonl" ;;
  zh)   run_one "$LBL_ZH" "replay_${LBL_ZH}.jsonl" ;;
  ta)   run_one "$LBL_TA" "replay_${LBL_TA}.jsonl" ;;
  both) run_one "$LBL_EN" "replay_${LBL_EN}.jsonl"; run_one "$LBL_ZH" "replay_${LBL_ZH}.jsonl" ;;
  *) echo "[ERR] ONLY 只能是 en / zh / both / ta"; exit 1 ;;
esac

echo "==== 完成：报告与 metrics 在 $TATEST_DIR ===="
ls -1t "$TATEST_DIR"/teleagi_benchmark_report_*.md 2>/dev/null | head -3 || true
