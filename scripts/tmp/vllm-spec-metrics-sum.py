#!/usr/bin/env python3
"""从 vllm 日志的 `SpecDecoding metrics` 行按时间窗汇总 AL 与 per-position。

vllm 每 10 秒打一条，里面的 `Accepted / Drafted` 是**该区间**的计数（不是累计），要按区间求和。

注意口径：`Drafted` 是**草稿 token 总数**（每步 NUM_SPEC 个），不是步数；
步数 = Accepted / (Mean acceptance length − 1)，所以
    AL = 1 + Σaccepted / Σ步数 = 1 + NUM_SPEC × Σaccepted / Σdrafted
（工具会从每条日志的 `Mean acceptance length` 反推步数，不硬编码 NUM_SPEC；也可用 --num-spec 指定。）
per-position 只有区间内的比率，按该区间的 drafted 数加权平均。

用法：
    python3 scripts/tmp/vllm-spec-metrics-sum.py <vllm日志> [--from "12-10 20:27:10"] [--to "12-11 05:30:00"]

时间戳格式与日志一致（`MM-DD HH:MM:SS`，同年可直接按字符串比较）；不给时间窗就汇总整个日志。
"""
import argparse
import re
import sys

TS = re.compile(r"INFO (\d\d-\d\d \d\d:\d\d:\d\d)")
MAL = re.compile(r"Mean acceptance length: ([0-9.]+)")
ACC = re.compile(r"Accepted: (\d+) tokens")
DRAFT = re.compile(r"Drafted: (\d+) tokens")
POS = re.compile(r"Per-position acceptance rate: ([0-9., ]+)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--from", dest="t_from", help='起始时间，如 "12-10 20:27:10"')
    ap.add_argument("--to", dest="t_to", help='结束时间，如 "12-11 05:30:00"')
    ap.add_argument("--num-spec", type=float, default=0, help="每步草稿 token 数；默认从日志反推")
    a = ap.parse_args()

    n = acc = dr = steps = 0
    spec_lens = []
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
            a_i = int(ma.group(1))
            n += 1
            acc += a_i
            dr += d
            # 步数：优先用日志里的 Mean acceptance length 反推（AL = 1 + accepted/步数）
            mm = MAL.search(line)
            if a.num_spec > 0:
                steps_i = d / a.num_spec
            elif mm and float(mm.group(1)) > 1.0 and a_i > 0:
                steps_i = a_i / (float(mm.group(1)) - 1.0)
            else:
                steps_i = 0.0
            if steps_i > 0:
                steps += steps_i
                spec_lens.append(d / steps_i)
            mp = POS.search(line)
            if mp:
                vals = [float(x) for x in mp.group(1).replace(",", " ").split()]
                if pos_sum is None:
                    pos_sum = [0.0] * len(vals)
                for i, v in enumerate(vals[:len(pos_sum)]):
                    pos_sum[i] += v * d
            first = first or ts
            last = ts or last

    if n == 0 or dr == 0 or steps <= 0:
        print("没匹配到 SpecDecoding metrics 行（或时间窗内为空 / 无法反推步数）")
        return 1
    spec = sorted(spec_lens)[len(spec_lens) // 2] if spec_lens else float("nan")
    print(f"区间条数 {n}   时间 {first} → {last}")
    print(f"Σaccepted {acc}   Σdrafted {dr}   Σ步数 {steps:.0f}   每步草稿 token(中位) {spec:.2f}")
    print(f"AL = 1 + Σaccepted/Σ步数 = {1 + acc / steps:.4f}")
    if pos_sum:
        print("per-position（按 drafted 加权）: " + "  ".join(f"{v / dr:.4f}" for v in pos_sum))
        print(f"（交叉校验：1 + Σper-position = {1 + sum(v / dr for v in pos_sum):.4f}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
