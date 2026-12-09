#!/usr/bin/env python3
"""统计 {"prompt": ...} 数据集的语言分布：按「最后一条 [user] 消息」判断中/英。

用法：
    python3 scripts/tmp/prompt-lang-stats-20261209.py <数据集.jsonl> [<数据集.jsonl> ...]

输出每个文件的：条数、最后一条 user 消息「中文为主 / 英文为主 / 无法判断」的条数、
以及整条 prompt 的中文字符占比 p50。
"""
import json
import re
import statistics
import sys

CJK = re.compile(r"[\u4e00-\u9fff]")
LAT = re.compile(r"[A-Za-z]")


def last_user_text(prompt):
    """取最后一条 [user] 段的内容（消息之间用 \\n\\n 分隔）。"""
    i = prompt.rfind("[user]")
    if i < 0:
        return None
    seg = prompt[i + len("[user]"):]
    j = seg.find("\n\n[")
    return seg if j < 0 else seg[:j]


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    for fn in sys.argv[1:]:
        n = zh = en = unk = 0
        ratios = []
        with open(fn, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                p = json.loads(line)["prompt"]
                n += 1
                t = last_user_text(p)
                if t is None:
                    unk += 1
                else:
                    z, e = len(CJK.findall(t)), len(LAT.findall(t))
                    if z > e:
                        zh += 1
                    elif e > z:
                        en += 1
                    else:
                        unk += 1
                total = len(p)
                ratios.append(len(CJK.findall(p)) / total if total else 0.0)
        print(f"{fn.split('/')[-1]}")
        print(f"    条数 {n} | 最后一条 user 消息：中文为主 {zh}，英文为主 {en}，无法判断 {unk}")
        if ratios:
            print(f"    整条 prompt 中文字符占比 p50 = {statistics.median(ratios):.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
