#!/usr/bin/env bash
# 285B 单节点起 vllm + 用**客户的 teleagi 回放方式**（test.py）跑 agent_telechat_en / agent_telechat_zh。
#
# 全流程：转换流量 → 写 config → 起服务 → 等 ready → 回放（前后各抓一次 /metrics）→ 算 AL → 停服务。
# 所有产物都在 TATEST_DIR（默认 /hpfs/yfb/dspark-eval-scripts/tatest，已 gitignore），**不写客户目录**。
#
# 用法：
#   bash scripts/exp/tatest_285b_enzh.sh              # en + zh 都跑
#   ONLY=en bash scripts/exp/tatest_285b_enzh.sh     # 只跑 en
#   DRY_RUN=1 bash scripts/exp/tatest_285b_enzh.sh   # 只打印命令与 config，不起服务
#   KEEP_SERVICE=1 bash scripts/exp/tatest_285b_enzh.sh   # 跑完不停服务（方便接着手动测）
#
# ⚠️ 关键：这台机器的 shell 里 LOCAL_RANK 被污染成 "0,1,...,15"，vllm worker 会 int() 失败
#    （ValueError: invalid literal for int() with base 10: '0,1,2,...'），所以必须先 unset。
# ⚠️ 草稿 NUM_SPEC 必须等于 config.json 的 block_size（7）。
set -uo pipefail

TATEST_DIR="${TATEST_DIR:-/hpfs/yfb/dspark-eval-scripts/tatest}"
TEST_PY_SRC="${TEST_PY_SRC:-/hpfs/huawei/lzx/dspark-train/infer/eval-for-test/285b/dspark/ta-test/test.py}"

MODEL_PATH="${MODEL_PATH:-/hpfs/huawei/lzx/weights/285b_id1_stage2_261008_15986_hf}"
DRAFT_PATH="${DRAFT_PATH:-/hpfs/huawei/lzx/weights-285b-128k-gqa-swa-think-xuxun-ckpt7-1209/checkpoints/checkpoint_best}"
SERVED_NAME="${SERVED_NAME:-xing4_285b}"
PORT="${PORT:-9000}"
TP="${TP:-16}"
NUM_SPEC="${NUM_SPEC:-7}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-196608}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"            # 配 concurrent=16；客户原版是 4（会排队 → 上次 193 次超时）
MAX_BATCHED_TOKENS="${MAX_BATCHED_TOKENS:-16384}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.9}"
CHAT_TEMPLATE="${CHAT_TEMPLATE:-/hpfs/huawei/lvchao/weight/300B/chat_template.jinja}"
TOOL_PARSER_PLUGIN="${TOOL_PARSER_PLUGIN:-/hpfs/huawei/lvchao/weight/300B/telechat3_tool_parser.py}"
REASONING_PARSER_PLUGIN="${REASONING_PARSER_PLUGIN:-/hpfs/huawei/lvchao/weight/300B/telechat_reasoning_parser.py}"
EXTRA_ARGS="${EXTRA_ARGS:-}"                  # 例如 "--enable-expert-parallel --async-scheduling"

# 回放 payload 里的 max_tokens：默认 2048（对齐我们评测的 MAX_TOKENS）；客户全量回放用的是 65536
PAYLOAD_MAX_TOKENS="${PAYLOAD_MAX_TOKENS:-2048}"
CONCURRENT="${CONCURRENT:-16}"
TEMPERATURE="${TEMPERATURE:-0.8}"
TIMEOUT="${TIMEOUT:-1000}"
EN_SRC="${EN_SRC:-/hpfs/huawei/lpb/300b/1node/server/dataset/data_en_prompt.jsonl}"
ZH_SRC="${ZH_SRC:-/hpfs/huawei/lpb/300b/1node/server/dataset/data_zh_prompt.jsonl}"
ONLY="${ONLY:-both}"                          # en | zh | both
KEEP_SERVICE="${KEEP_SERVICE:-0}"
READY_TIMEOUT_S="${READY_TIMEOUT_S:-2700}"    # 285B 起服务 20~30 分钟

# ---- 清掉被污染的分布式环境变量（否则 worker 起不来）----
unset LOCAL_RANK RANK WORLD_SIZE MASTER_ADDR MASTER_PORT 2>/dev/null || true

mkdir -p "$TATEST_DIR"
cd "$TATEST_DIR" || { echo "[ERR] 进不去 $TATEST_DIR"; exit 1; }
LOG="vllm_single_$(date +%Y%m%d_%H%M%S).log"
PIDF="$TATEST_DIR/.vllm-${PORT}.pid"

SPEC_CFG="{\"num_speculative_tokens\":${NUM_SPEC},\"method\":\"dspark\",\"model\":\"${DRAFT_PATH}\"}"

echo "========================================================"
echo "TATEST_DIR : $TATEST_DIR"
echo "主模型     : $MODEL_PATH"
echo "草稿       : $DRAFT_PATH  (NUM_SPEC=$NUM_SPEC)"
echo "服务       : port=$PORT  served=$SERVED_NAME  TP=$TP  max_num_seqs=$MAX_NUM_SEQS  max_model_len=$MAX_MODEL_LEN"
echo "回放       : concurrent=$CONCURRENT temperature=$TEMPERATURE timeout=$TIMEOUT  ONLY=$ONLY"
echo "日志       : $TATEST_DIR/$LOG"
echo "========================================================"

# ---- 1) 准备 test.py 与回放流量 ----
if [[ "${DRY_RUN:-0}" != "1" ]]; then
  [[ -f "$TATEST_DIR/test.py" ]] || cp "$TEST_PY_SRC" "$TATEST_DIR/test.py" || { echo "[ERR] 拷不到 $TEST_PY_SRC"; exit 1; }
fi

# test.py 的 _load_log_payloads 要求每行是**日志条目**：顶层有 payload 字段（字符串化的 OpenAI chat request，
# 里面必须有 messages），并会读 user_id / session_id / message_id。裸的 {"messages": ...} 会被全部跳过。
conv() {  # $1=源 $2=目标
  if [[ -f "$2" ]] && head -1 "$2" | grep -q '"payload"'; then
    echo "[skip] $2 已存在且格式正确"; return 0
  fi
  python3 - "$1" "$2" "$PAYLOAD_MAX_TOKENS" <<'INNER_PY' || { echo "[ERR] 转换失败: $1"; exit 1; }
import json, sys
src, dst, max_tokens = sys.argv[1], sys.argv[2], int(sys.argv[3])
rows = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()]
out = []
for i, r in enumerate(rows):
    if isinstance(r.get("prompt"), str):
        text = r["prompt"]
    elif isinstance(r.get("turns"), list) and r["turns"]:
        text = r["turns"][0] if isinstance(r["turns"][0], str) else json.dumps(r["turns"][0], ensure_ascii=False)
    else:
        text = json.dumps(r, ensure_ascii=False)
    payload = {"model": "chat-pro", "max_tokens": max_tokens,
               "messages": [{"role": "user", "content": text}]}
    out.append({
        "level": "INFO", "msg": "llm_io", "event_type": "llm_io", "direction": "input",
        "model": "chat-pro", "stream": True, "payload_format": "openai_chat_request",
        "payload": json.dumps(payload, ensure_ascii=False),
        "session_id": "s%d" % i, "user_id": "u%d" % i, "message_id": "m%d" % i,
        "request_id": "r%d" % i, "trace_id": "t%d" % i,
    })
open(dst, "w", encoding="utf-8").write("\n".join(json.dumps(o, ensure_ascii=False) for o in out) + "\n")
print(dst, len(out), "条（log-entry 格式，payload.max_tokens=%d）" % max_tokens)
INNER_PY
}
conv "$EN_SRC" replay_en.jsonl
conv "$ZH_SRC" replay_zh.jsonl

# ---- 2) 写 config（不读客户的 config.json）----
python3 -c '
import json,sys
base={"backend":"null","url":f"http://127.0.0.1:{sys.argv[1]}/v1/chat/completions","x_app_id":"null","x_app_key":"null",
      "model":sys.argv[2],"concurrent":int(sys.argv[3]),"timeout":int(sys.argv[4]),"temperature":float(sys.argv[5]),"mode":"stream"}
for name,req,f in (("en",int(sys.argv[6]),"replay_en.jsonl"),("zh",int(sys.argv[7]),"replay_zh.jsonl")):
    json.dump(dict(base,requests=req,input_log_file=f),open(f"config_{name}.json","w"),indent=4,ensure_ascii=False)
print("config_en.json / config_zh.json 已生成")
' "$PORT" "$SERVED_NAME" "$CONCURRENT" "$TIMEOUT" "$TEMPERATURE" \
  "$(wc -l < replay_en.jsonl)" "$(wc -l < replay_zh.jsonl)" || { echo "[ERR] 写 config 失败"; exit 1; }

SERVE_CMD=(
  env -u LOCAL_RANK -u RANK -u WORLD_SIZE -u MASTER_ADDR -u MASTER_PORT
  ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
  vllm serve "$MODEL_PATH"
  --served-model-name "$SERVED_NAME" --host 0.0.0.0 --port "$PORT"
  --tensor-parallel-size "$TP" --max-model-len "$MAX_MODEL_LEN"
  --max-num-seqs "$MAX_NUM_SEQS" --max-num-batched-tokens "$MAX_BATCHED_TOKENS"
  --enable-chunked-prefill --no-enable-prefix-caching
  --gpu-memory-utilization "$GPU_MEM_UTIL" --trust-remote-code --seed 1024
  --chat-template "$CHAT_TEMPLATE"
  --enable-auto-tool-choice --tool-call-parser telechat3 --tool-parser-plugin "$TOOL_PARSER_PLUGIN"
  --reasoning-parser telechat --reasoning-parser-plugin "$REASONING_PARSER_PLUGIN"
  --speculative-config "$SPEC_CFG"
)
# shellcheck disable=SC2206
[[ -n "$EXTRA_ARGS" ]] && SERVE_CMD+=($EXTRA_ARGS)

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  echo "==== DRY RUN ===="
  printf '%q ' "${SERVE_CMD[@]}"; echo
  echo "---- config_en.json ----"; cat config_en.json
  echo "---- config_zh.json ----"; cat config_zh.json
  exit 0
fi

# ---- 3) 起服务（已在跑就复用）----
if curl -sf --noproxy '*' "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
  echo "[svc] 端口 $PORT 已有健康服务，直接复用"
else
  # 上一次失败的 vllm 可能还占着 NPU / 端口，先报出来（不清，只提示）
  if pgrep -f "vllm serve" >/dev/null 2>&1; then
    echo "[warn] 机器上已有 vllm serve 进程，可能占着 NPU 或端口 ${PORT}："
    pgrep -af "vllm serve" 2>/dev/null | cut -c1-150 | sed 's/^/       /'
    echo "       如果是上次失败的残留，先清：WORK_ROOT=/hpfs/yfb bash scripts/start_treedspark.sh stop"
  fi
  echo "[svc] 启动中，日志 $TATEST_DIR/$LOG"
  nohup "${SERVE_CMD[@]}" > "$LOG" 2>&1 &
  echo $! > "$PIDF"
  echo "[svc] PID=$(cat "$PIDF")"
  t0=$(date +%s)
  until curl -sf --noproxy '*' "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; do
    if ! kill -0 "$(cat "$PIDF")" 2>/dev/null; then
      echo "[ERR] 服务进程已退出（$(date '+%F %T')），日志尾部："; tail -40 "$LOG"
      echo "---- 日志里的 ERROR 行 ----"
      grep -E "ERROR|Error|Traceback|ValueError|RuntimeError|OutOfMemory|address already in use" "$LOG" | tail -20 || true
      exit 1
    fi
    if (( $(date +%s) - t0 > READY_TIMEOUT_S )); then
      echo "[ERR] 等 ready 超时 ${READY_TIMEOUT_S}s，日志尾部："; tail -40 "$LOG"; exit 1
    fi
    sleep 20
  done
  echo "[svc] READY（用时 $(( $(date +%s) - t0 )) 秒）"
fi

# ---- 4) 回放 + 算 AL ----
run_one() {  # $1=en|zh
  local n="$1"
  echo "==== 回放 $n（$(date '+%F %T')）===="
  curl -s --noproxy '*' "http://127.0.0.1:${PORT}/metrics" > "metrics_${n}_1.log"
  python3 test.py --config "config_${n}.json" || echo "[warn] test.py 返回非 0（$n）"
  curl -s --noproxy '*' "http://127.0.0.1:${PORT}/metrics" > "metrics_${n}_2.log"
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
  en) run_one en ;;
  zh) run_one zh ;;
  both) run_one en; run_one zh ;;
  *) echo "[ERR] ONLY 只能是 en / zh / both"; exit 1 ;;
esac

# ---- 5) 停服务 ----
if [[ "$KEEP_SERVICE" == "1" ]]; then
  echo "[svc] KEEP_SERVICE=1，保留服务（PID=$(cat "$PIDF" 2>/dev/null || echo 未知)），日志 $TATEST_DIR/$LOG"
else
  if [[ -f "$PIDF" ]] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then
    p="$(cat "$PIDF")"
    echo "[svc] 停止服务 PID=$p"
    for c in $(pgrep -P "$p" 2>/dev/null || true); do kill -9 "$c" 2>/dev/null || true; done
    kill "$p" 2>/dev/null || true
    for _ in $(seq 1 30); do kill -0 "$p" 2>/dev/null || break; sleep 1; done
    kill -9 "$p" 2>/dev/null || true
    rm -f "$PIDF"
  fi
  echo "[svc] 已停（残留可用新版 stop 的 npu-smi 兜底清：WORK_ROOT=/hpfs/yfb bash scripts/start_treedspark.sh stop）"
fi

echo "==== 完成：报告与 metrics 在 $TATEST_DIR ===="
ls -1t "$TATEST_DIR"/teleagi_benchmark_report_*.md 2>/dev/null | head -3 || true
