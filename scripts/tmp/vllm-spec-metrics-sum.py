#!/usr/bin/env python3
"""从 vllm 日志的 `SpecDecoding metrics` 行按时间窗汇总 AL 与 per-position。

vllm 每 10 秒打一条，里面的 `Accepted / Drafted` 是**该区间**的计数（不是累计），
所以要把区间内的值相加：AL = 1 + Σaccepted / Σdrafted。
per-position 只有区间内的比率，按该区间的 drafted 数加权平均。

用法：
    python3 scripts/tmp/vllm-spec-metrics-sum.py <vllm日志> [--from "12-10 20:27:10"] [--to "12-11 05:30:00"]

时间戳格式与日志一致（`MM-DD HH:MM:SS`，同年可直接按字符串比较）；不给时间窗就汇总整个日志。
"""
import argparse
import re
import sys

TS = re.compile(r"INFO (\d\d-\d\d \d\d:\d\d:\d\d)")
ACC = re.compile(r"Accepted: (\d+) tokens")
DRAFT = re.compile(r"Drafted: (\d+) tokens")
POS = re.compile(r"Per-position acceptance rate: ([0-9., ]+)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--from", dest="t_from", help='起始时间，如 "12-10 20:27:10"')
    ap.add_argument("--to", dest="t_to", help='结束时间，如 "12-11 05:30:00"')
    a = ap.parse_args()

    n = acc = dr = 0
    pos_sum = None
    first = last = None
    with open(a.log, errors="replace") as f:
        for line in f:
            if "SpecDecoding metrics" not in line:
                continue
            m = TS.search(line)
            ts = m.group(1) if m else ""
            if a.t_from and ts and ts < a.t_from:
                continue
            if a.t_to and ts and ts > a.t_to:
                continue
            ma, md = ACC.search(line), DRAFT.search(line)
            if not (ma and md):
                continue
            d = int(md.group(1))
            n += 1
            acc += int(ma.group(1))
            dr += d
            mp = POS.search(line)
            if mp:
                vals = [float(x) for x in mp.group(1).replace(",", " ").split()]
                if pos_sum is None:
                    pos_sum = [0.0] * len(vals)
                for i, v in enumerate(vals[:len(pos_sum)]):
                    pos_sum[i] += v * d
            first = first or ts
            last = ts or last

    if n == 0 or dr == 0:
        print("没匹配到 SpecDecoding metrics 行（或时间窗内为空）")
        return 1
    print(f"区间条数 {n}   时间 {first} → {last}")
    print(f"Σaccepted {acc}   Σdrafted {dr}   →   AL = {1 + acc / dr:.4f}")
    if pos_sum:
        print("per-position（按 drafted 加权）: " + "  ".join(f"{v / dr:.4f}" for v in pos_sum))
    return 0


if __name__ == "__main__":
    sys.exit(main())
