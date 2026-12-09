#!/usr/bin/env python3
"""校验 llmio2prompt 的转换结果是否忠实于原始 llm_io 日志。

做法：不用转换脚本的代码，而是**独立重建**每条记录的 prompt，再和数据集里的那一行逐条比对；
同时检查条数是否一致、有没有把 tools schema 混进 prompt。

用法：
    python3 scripts/tmp/verify-llmio2prompt-20261209.py <原始.txt> <数据集.jsonl>
    python3 scripts/tmp/verify-llmio2prompt-20261209.py <原始.txt> <数据集.jsonl> --limit 200 --show 2

输出：
    原始行数 / 数据集行数 / 逐条一致 / 不一致（打印前 3 条的差异位置）
    角色标记数与 messages 条数不符的记录数
    tools schema 是否泄漏进 prompt
    --show K：打印前 K 条的 role 序列与首尾片段，供人工看一眼
"""
import argparse
import json
import re
import sys

SURROGATE_RE = re.compile("[\ud800-\udfff]")


def rebuild(rec):
    """独立实现：payload.messages → "[role] content" 用 \\n\\n 连接。"""
    pl = rec.get("payload")
    if isinstance(pl, str):
        pl = json.loads(pl)
    if not isinstance(pl, dict):
        return None, None, None
    msgs = pl.get("messages")
    if not isinstance(msgs, list) or not msgs:
        return None, None, None
    segs = []
    for m in msgs:
        if not isinstance(m, dict):
            continue
        c = m.get("content")
        if not isinstance(c, str):
            c = "" if c is None else json.dumps(c, ensure_ascii=False)
        segs.append("[" + str(m.get("role", "unknown")) + "] " + c)
    tools = pl.get("tools") or []
    names = [t.get("function", {}).get("name") for t in tools
             if isinstance(t, dict) and isinstance(t.get("function"), dict)]
    return "\n\n".join(segs), len(msgs), [n for n in names if n]


def norm(s):
    return SURROGATE_RE.sub("\ufffd", s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--limit", type=int, default=0, help="只校验前 N 条")
    ap.add_argument("--show", type=int, default=0, help="打印前 K 条的 role 序列与首尾片段")
    a = ap.parse_args()

    n_raw = n_out = n_same = n_diff = n_nomsg = n_markbad = n_toolleak = 0
    diffs = []
    shown = 0

    with open(a.src, encoding="utf-8", errors="replace") as fin, \
         open(a.dst, encoding="utf-8") as fout:
        for raw in fin:
            raw = raw.strip()
            if not raw:
                continue
            n_raw += 1
            if a.limit and n_raw > a.limit:
                break
            # 先看这条原始记录该不该转换；不该转的（无 messages / 非 JSON）**不能**消耗数据集的行
            try:
                rec = json.loads(raw)
            except Exception:
                n_nomsg += 1
                continue
            exp, n_msgs, tool_names = rebuild(rec)
            if exp is None:
                n_nomsg += 1
                continue

            out_line = fout.readline()
            if not out_line:
                n_diff += 1
                diffs.append((n_raw, "数据集行数不足（原始比数据集多）"))
                continue
            n_out += 1
            try:
                got = json.loads(out_line)["prompt"]
            except Exception as e:
                n_diff += 1
                diffs.append((n_raw, f"数据集行不是合法 JSON: {e}"))
                continue

            if norm(exp) == got:
                n_same += 1
            else:
                n_diff += 1
                if len(diffs) < 3:
                    i = next((k for k in range(min(len(exp), len(got))) if exp[k] != got[k]), min(len(exp), len(got)))
                    diffs.append((n_raw, f"首个差异在第 {i} 字符；期望长度 {len(exp)}，实际 {len(got)}"))

            # role 标记数应等于 messages 条数（内容里本身可能含 "[user]" 之类，所以只做参考）
            marks = len(re.findall(r"\[(?:system|user|assistant|tool)\]", got))
            if n_msgs and marks < n_msgs:
                n_markbad += 1

            # 只认「段首」出现的 [工具名]（真正的泄漏会是这种伪消息）；内容里出现的同名字符串不算。
            # 注：逐条一致本身就是「prompt 只由 messages 构成」的字节级证明，这里只是额外兜底。
            if tool_names and any(got.startswith("[" + t + "] ") or ("\n\n[" + t + "] ") in got
                                  for t in tool_names if t):
                n_toolleak += 1

            if a.show and shown < a.show:
                shown += 1
                roles = re.findall(r"\[(system|user|assistant|tool)\]", got)
                print(f"--- 第 {n_raw} 条：role 序列前 10 = {roles[:10]}（共 {len(roles)} 个标记 / messages {n_msgs} 条）")
                print(f"    开头 120 字: {got[:120]!r}")
                print(f"    结尾 120 字: {got[-120:]!r}")

        # 必须在 with 块内数：出了块文件已关闭
        extra = sum(1 for l in fout if l.strip())
    print()
    print(f"原始行数        : {n_raw}")
    print(f"原始无 messages : {n_nomsg}（这些行本来就不该转换）")
    print(f"应转换条数      : {n_raw - n_nomsg}")
    print(f"数据集行数      : {n_out}" + (f"（多出 {extra} 行！）" if extra else ""))
    print(f"逐条一致        : {n_same}")
    print(f"不一致          : {n_diff}")
    if diffs:
        for i, why in diffs:
            print(f"    第 {i} 条: {why}")
    print(f"role 标记偏少   : {n_markbad}（标记数 < messages 条数，可能丢消息；内容里含同名字符串会造成误报）")
    print(f"tools 段首泄漏  : {n_toolleak}（0 即可；逐条一致已从字节级保证 prompt 只含 messages）")
    return 0 if (n_diff == 0 and extra == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
