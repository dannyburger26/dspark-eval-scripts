#!/usr/bin/env python3
"""把 `{"turns": [...]}` 格式的数据集统一转成在线评测用的 `{"prompt": ...}`（一次转好，之后直接用）。

背景：29B 的 `/hpfs/huawei-2607/shangxt/evaldata/*.jsonl` 是 turns 格式，离线 bench 能读，
但在线 core 用 `--data-column-mapper '{"text_column":"prompt"}'`，必须先转成 prompt 字段。

规则（与 offline_tree_bench.py 的 `_render_turns` 一致）：
  - `turns` 是单轮 → 直接取那一轮；多轮 → `--mode first`（默认）取首轮，`--mode join` 用换行拼接；
  - turns 元素是 dict → 取 `content` / `text`，都没有就 dump 成 JSON；
  - 已经是 `prompt` 字段的行 → 原样保留；
  - 其它字段（question / problem / instruction / input / text）→ 取第一个非空的；
  - 都没有 → 整行 JSON（会计数并告警）。

用法：
    python3 scripts/tmp/turns2prompt-20261211.py --src <输入目录> --dst <输出目录> [--mode first|join] [--limit N] [--overwrite]

输出每个文件的：条数 / 多轮数 / 整行 JSON 数 / 空 prompt 数；已存在的输出文件默认跳过（幂等）。
"""
import argparse
import json
import os
import sys

KNOWN_KEYS = ("prompt", "question", "problem", "instruction", "input", "text")


def turn_text(t) -> str:
    if isinstance(t, dict):
        return str(t.get("content") or t.get("text") or json.dumps(t, ensure_ascii=False))
    return str(t)


def render_turns(v, mode: str) -> str:
    if not isinstance(v, list) or not v:
        return json.dumps(v, ensure_ascii=False) if isinstance(v, list) else str(v)
    parts = [turn_text(t) for t in v]
    if mode == "join" or len(parts) == 1:
        return "\n".join(parts)
    return parts[0]


def extract(row: dict, mode: str):
    """返回 (prompt, 来源, 是否多轮)。"""
    if isinstance(row.get("turns"), list) and row["turns"]:
        return render_turns(row["turns"], mode), "turns", len(row["turns"]) > 1
    for k in KNOWN_KEYS:
        v = row.get(k)
        if v:
            if isinstance(v, list):
                return json.dumps(v, ensure_ascii=False), k, False
            return str(v), k, False
    return json.dumps(row, ensure_ascii=False), "json_row", False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="输入目录（扫描其下 *.jsonl）")
    ap.add_argument("--dst", required=True, help="输出目录（不存在会创建）")
    ap.add_argument("--mode", choices=["first", "join"], default="first")
    ap.add_argument("--limit", type=int, default=0, help="每个文件只取前 N 行（0=全部）")
    ap.add_argument("--overwrite", action="store_true", help="覆盖已存在的输出文件")
    a = ap.parse_args()

    files = sorted(f for f in os.listdir(a.src) if f.endswith(".jsonl"))
    if not files:
        print(f"[err] {a.src} 下没有 .jsonl")
        return 1
    os.makedirs(a.dst, exist_ok=True)

    total = 0
    for fn in files:
        src = os.path.join(a.src, fn)
        dst = os.path.join(a.dst, fn)
        if os.path.exists(dst) and not a.overwrite:
            print(f"{fn:28s} 跳过（输出已存在，加 --overwrite 才重转）")
            continue
        n = multi = jsonrow = empty = 0
        out = []
        with open(src, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if a.limit and n >= a.limit:
                    break
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    empty += 1
                    continue
                prompt, source, is_multi = extract(row, a.mode)
                if not prompt.strip():
                    empty += 1
                    continue
                n += 1
                multi += 1 if is_multi else 0
                jsonrow += 1 if source == "json_row" else 0
                out.append(json.dumps({"prompt": prompt}, ensure_ascii=False))
        with open(dst, "w", encoding="utf-8") as f:
            f.write("\n".join(out) + ("\n" if out else ""))
        total += n
        flag = ""
        if multi:
            flag += f"  [多轮 {multi}，mode={a.mode}]"
        if jsonrow:
            flag += f"  [warn 整行 JSON {jsonrow}]"
        if empty:
            flag += f"  [warn 空/坏行 {empty}]"
        print(f"{fn:28s} {n:6d} 条{flag}")
    print(f"合计写出 {total} 条 -> {a.dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
