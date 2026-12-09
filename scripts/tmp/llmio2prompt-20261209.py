#!/usr/bin/env python3
"""把 TeleAgent 的 llm_io 原始日志（JSONL）全量转成评测数据集格式 {"prompt": ...}。

规则（与 /hpfs/yfb/datasets/agent_telechat_*.jsonl 现有产物一致）：
    rec     = json.loads(行)
    payload = json.loads(rec["payload"])            # payload 是 JSON 字符串
    prompt  = "\\n\\n".join(f"[{m['role']}] {content}" for m in payload["messages"])
    输出    = {"prompt": prompt}                     # 一行一条

只拼 payload["messages"]；payload["tools"] / tool_choice / stream 等全部丢弃。
默认**全量转换，不筛选、不去重、不排序**。

用法：
    python3 scripts/tmp/llmio2prompt-20261209.py <输入.txt> <输出.jsonl>
    python3 scripts/tmp/llmio2prompt-20261209.py <输入.txt> <输出.jsonl> --max-chars 600000
    python3 scripts/tmp/llmio2prompt-20261209.py <输入.txt> <输出.jsonl> --limit 100

参数：
    --max-chars N   丢掉 prompt 超过 N 字符的记录（默认不丢）
    --limit N       只转换前 N 条（默认全量）
    --quiet         不打印每条统计

注意：prompt 很长的记录在评测时可能超过 MAX_MODEL_LEN（262144 token ≈ 60 万字符），
      先看脚本打印的 max 字符数，再决定要不要加 --max-chars。
"""
import argparse
import json
import re
import statistics
import sys

# 原始数据里常见没配对的 emoji 转义（如单独的 \ud83d），json.loads 会还原成孤立 surrogate，
# 写 UTF-8 时会抛 UnicodeEncodeError。统一替换成 U+FFFD（替换字符），保留长度并标记数据损坏。
SURROGATE_RE = re.compile("[\ud800-\udfff]")


def to_text(content):
    """content 可能是 str，也可能是 list/dict（多模态或结构化块）—— 非 str 时转成 JSON 文本。"""
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    return json.dumps(content, ensure_ascii=False)


def build_prompt(rec):
    """返回 (prompt, None) 或 (None, 跳过原因)。"""
    payload = rec.get("payload")
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except Exception:
            return None, "payload 不是合法 JSON"
    if not isinstance(payload, dict):
        return None, "没有 payload 对象"
    msgs = payload.get("messages")
    if not isinstance(msgs, list) or not msgs:
        return None, "payload 里没有 messages"
    parts = []
    for m in msgs:
        if not isinstance(m, dict):
            continue
        parts.append(f"[{m.get('role', 'unknown')}] {to_text(m.get('content'))}")
    if not parts:
        return None, "messages 里没有可用消息"
    return "\n\n".join(parts), None


def main():
    ap = argparse.ArgumentParser(description="llm_io 原始日志 → {'prompt': ...} 数据集（全量）")
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--max-chars", type=int, default=0, help="丢掉 prompt 超过该字符数的记录")
    ap.add_argument("--limit", type=int, default=0, help="只转换前 N 条")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    n_lines = n_ok = n_skip = n_long = 0
    n_fixed = n_fixed_chars = 0
    reasons = {}
    lengths = []

    with open(a.src, "r", encoding="utf-8", errors="replace") as fin, \
         open(a.dst, "w", encoding="utf-8", errors="replace") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            n_lines += 1
            if a.limit and n_ok >= a.limit:
                break
            try:
                rec = json.loads(line)
            except Exception:
                n_skip += 1
                reasons["整行不是 JSON"] = reasons.get("整行不是 JSON", 0) + 1
                continue
            prompt, why = build_prompt(rec)
            if prompt is None:
                n_skip += 1
                reasons[why] = reasons.get(why, 0) + 1
                continue
            if a.max_chars and len(prompt) > a.max_chars:
                n_long += 1
                continue
            n_sur = len(SURROGATE_RE.findall(prompt))
            if n_sur:
                prompt = SURROGATE_RE.sub("\ufffd", prompt)
                n_fixed += 1
                n_fixed_chars += n_sur
            fout.write(json.dumps({"prompt": prompt}, ensure_ascii=False) + "\n")
            n_ok += 1
            lengths.append(len(prompt))

    print(f"输入行数        : {n_lines}")
    print(f"写出条数        : {n_ok}  -> {a.dst}")
    print(f"跳过            : {n_skip}" + (f"  明细: {reasons}" if reasons else ""))
    if n_long:
        print(f"超长丢弃        : {n_long} (--max-chars {a.max_chars})")
    if n_fixed:
        print(f"孤立代理字符修复: {n_fixed} 条记录 / {n_fixed_chars} 个字符 → U+FFFD")
    if lengths:
        print(f"prompt 字符数   : min={min(lengths)}  p50={int(statistics.median(lengths))}  max={max(lengths)}")
        print(f"约合 token 上限 : ~{max(lengths)//2}（按 ~2 字符/token 粗估，评测前用 tokenizer 复核）")


if __name__ == "__main__":
    sys.exit(main())
