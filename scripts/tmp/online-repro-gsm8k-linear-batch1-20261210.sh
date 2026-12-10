#!/usr/bin/env bash
# 在线复现：dspark(线性) × gsm8k 500 × batch=1，期望 AL = 7.291
#
# 7.291 的出处 = data-summary/magetree-experiment.md 的**离线**口径：
#   TP=4、batch=1（max_num_seqs=1）、max_model_len=131072、prefix caching **开**、
#   DETERMINISM=legacy、num_spec=15、b15 草稿、max_tokens=2048、think=true、warmup=16
# 本脚本把这套口径搬到在线（vllm serve + evaluate.py/guidellm），唯一变量是「在线 vs 离线」。
#
# 前置：在线评测用 --data-column-mapper '{"text_column":"prompt"}'，需要带 prompt 字段的数据集；
#       evaldata/gsm8k.jsonl 是 question/answer → 脚本会自动转换前 500 条到
#       ${DATASET_DIR}/gsm8k.jsonl（已存在则不覆盖，只校验字段）。
#
# 用法：
#   DSH_ENV=env/server1.env bash scripts/tmp/online-repro-gsm8k-linear-batch1-20261210.sh bg
#   DRY_RUN=1 DSH_ENV=env/server1.env bash scripts/tmp/online-repro-gsm8k-linear-batch1-20261210.sh
set -euo pipefail

SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
source "$(dirname "$SELF")/../lib/online_core.sh"
core_bg online_repro_gsm8k_linear_batch1 "$@"

# ---- 对齐离线口径（env/server1.env 会给 TP=16/NUM_SPEC=7/MAX_MODEL_LEN=262144/prefix 关，
#      所以这几个必须硬覆盖；common.sh 只补未设置变量，命令行显式传的值优先）----
TP=4
NUM_SPEC=15                              # 必须等于 b15 草稿 config.json 的 block_size
MAX_MODEL_LEN=131072
ENABLE_PREFIX_CACHING=1                  # 历史口径是开
DETERMINISM=legacy                       # 仅 HCCL_DETERMINISTIC=strict

MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-1}"
WARMUP_MODE="${WARMUP_MODE:-eval}"
WARMUP_DATASET="${WARMUP_DATASET:-gsm8k}"
WARMUP_N="${WARMUP_N:-16}"               # 对齐离线 warmup=16
REPEAT="${REPEAT:-2}"                    # 2 遍独立重启，验证可复现
PER_TASK_RESTART="${PER_TASK_RESTART:-1}"

DRAFT_TAG="${DRAFT_TAG:-b15}"
B15="${B15:-/hpfs/huawei-2607/shangxt/Telecom-29B/open_perfect_80w_no_thinking_full_vocab_1014_32_96_b15/checkpoints/checkpoint_best}"

# ---- 数据集：离线 gsm8k（只有 turns 字段）→ 在线需要 prompt 字段 ----
OFFLINE_DS="${OFFLINE_DS:-/hpfs/huawei-2607/shangxt/evaldata/gsm8k.jsonl}"
ONLINE_DS="${DATASET_DIR:-/hpfs/yfb/datasets}/gsm8k.jsonl"
python3 - "$OFFLINE_DS" "$ONLINE_DS" <<'PY'
import json, os, sys, tempfile
src, out = sys.argv[1], sys.argv[2]


PROMPT_FIELD = os.environ.get("PROMPT_FIELD", "").strip()   # 与离线 bench 同名同义


PROMPT_TURNS_MODE = os.environ.get("PROMPT_TURNS_MODE", "first").strip().lower()  # first | join | json


def turn_text(x):
    if isinstance(x, dict):
        return str(x.get("content") or x.get("text") or json.dumps(x, ensure_ascii=False))
    return str(x)


def render_turns(v):
    if not isinstance(v, list) or not v:
        return json.dumps(v, ensure_ascii=False) if isinstance(v, list) else str(v)
    if PROMPT_TURNS_MODE == "json":
        return json.dumps(v, ensure_ascii=False)
    parts = [turn_text(x) for x in v]
    if PROMPT_TURNS_MODE == "join" or len(parts) == 1:
        return "\n".join(parts)
    return parts[0]


KNOWN_KEYS = ("prompt", "question", "problem", "instruction", "input", "text", "turns")


def extract(row):
    """与 offline_tree_bench.py 的 _extract_prompt 完全一致（否则 prompt 文本不同，AL 不可比）。"""
    if PROMPT_FIELD == "json_row":          # 复现历史口径：整行 JSON
        return json.dumps(row, ensure_ascii=False)
    if PROMPT_FIELD:
        if PROMPT_FIELD not in row:
            raise SystemExit(f"PROMPT_FIELD={PROMPT_FIELD} 但该行没有这个字段: {list(row)}")
        v = row[PROMPT_FIELD]
        return render_turns(v) if PROMPT_FIELD == "turns" else (
            json.dumps(v, ensure_ascii=False) if isinstance(v, list) else str(v))
    for key in KNOWN_KEYS:
        if key in row and row[key]:
            v = row[key]
            if key == "turns":
                return render_turns(v)
            return json.dumps(v, ensure_ascii=False) if isinstance(v, list) else str(v)
    return json.dumps(row, ensure_ascii=False)


def usable(path):
    """已存在、且每一行都有 prompt 字段才算可用（上次失败可能留下空文件/半截文件）。"""
    try:
        n = 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                if "prompt" not in json.loads(line):
                    return False, n
                n += 1
        return n > 0, n
    except Exception:
        return False, 0


# 每次都重新生成：转换只要几百行，但"复用"无法区分新旧 prompt 内容
# （旧文件有 prompt 字段却装着降级的 {"turns": ...}，复用会悄悄跑回老口径）。
if os.path.exists(out) and os.environ.get("REUSE_ONLINE_DS") == "1":
    ok, n = usable(out)
    if ok:
        print(f"[ds] REUSE_ONLINE_DS=1 → 复用已有数据集 {out}（{n} 条）")
        sys.exit(0)
    print(f"[ds] {out} 存在但不可用（空文件或缺 prompt 字段）→ 重新生成")
elif os.path.exists(out):
    print(f"[ds] {out} 已存在 → 覆盖重写（确保用当前 prompt 口径）")

rows = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()]
fd, tmp = tempfile.mkstemp(dir=os.path.dirname(out) or ".", suffix=".tmp")
with os.fdopen(fd, "w", encoding="utf-8") as f:
    for r in rows[:500]:
        f.write(json.dumps({"prompt": extract(r)}, ensure_ascii=False) + "\n")
os.replace(tmp, out)          # 原子替换：中途失败不会留下空/半截文件
first = extract(rows[0])
print(f"[ds] {src}（{len(rows)} 行，字段 {list(rows[0])}）-> {out}（前 500 条，仅 prompt 字段）")
print(f"[ds] 首条 prompt 前 160 字符: {first[:160]}")
PY

online_run_tasks <<TASKS
# 草稿标签|草稿路径|数据集|条数|think
${DRAFT_TAG}|$B15|gsm8k|500|true
TASKS
