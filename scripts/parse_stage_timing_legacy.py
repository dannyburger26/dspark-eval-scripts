#!/usr/bin/env python3
"""Stage timing with the *legacy* (v1) boundary definitions, batch-aware.

Why: magetree-experiment.md's stage table was produced by parse_stage_timing.py
(v1) at batch=1 / TP=4. Its boundaries differ from v2's, so v2's stage numbers
cannot be dropped into that table column by column. This script keeps v1's exact
formulas but (a) scales the anchor token dims by --batch, (b) detects the vocab
shard / hidden dims from the data (TP=16 gives shard 8192, TP=4 gives 32768) and
(c) works inside combine-to-combine cycle windows instead of pairing anchor lists
by index, which silently mis-pairs as soon as one anchor has an extra hit.

v1 boundaries (linear):
  s1 draft 前向      chain Embedding            -> op after last AddRmsNormBias before chain lm_head
  s2 建树/markov      that op                    -> combine   (chain lm_head + draft steps + combine)
  s5 verify 前准备    combine                    -> verify Embedding
  s6 verify 40层前向  verify Embedding           -> op after last RmsNorm before verify lm_head
  s7 verify 收尾      that op                    -> next chain Embedding
  total              chain Embedding            -> next chain Embedding
Tree adds s3 树布局 (prune -> gather) and s4 树 mask (gather -> first Fill after mask TensorMove).

Usage:
    python3 parse_stage_timing_legacy.py <kernel_details.csv> --num-spec 15 --budget 16 \
        --batch 4 [--skip-steps 5] [--json out.json] [--out rows.csv --key k]

Pure stdlib.
"""
from __future__ import annotations

import argparse
import bisect
import collections
import csv
import json
import re
import statistics as st
import sys
from pathlib import Path

STAGE_KEYS = ["s1", "s2", "s3", "s4", "s5", "s6", "s7"]
STAGE_LABELS = {
    "s1": "draft 前向", "s2": "建树/markov", "s3": "树布局", "s4": "树 mask",
    "s5": "verify 前准备", "s6": "verify 40层前向", "s7": "verify 收尾",
}


def dims(shape: str) -> list[list[int]]:
    out = []
    for grp in (shape or "").strip().strip('"').split(";"):
        ns = [int(x) for x in re.findall(r"\d+", grp)]
        if ns:
            out.append(ns)
    return out


def percentile(xs, q):
    if not xs:
        return float("nan")
    s = sorted(xs)
    if len(s) == 1:
        return s[0]
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def parse(csv_path, num_spec, budget, batch=1, skip_steps=0):
    rows, rn = [], 0
    with open(csv_path, newline="", encoding="utf-8", errors="replace") as f:
        rd = csv.reader(f)
        try:
            header = next(rd)
        except StopIteration:
            print("  [parse] empty CSV", file=sys.stderr)
            return None
        col = {n: i for i, n in enumerate(header)}
        for key in ("Name", "Input Shapes", "Start Time(us)"):
            if key not in col:
                print(f"  [parse] missing column: {key}", file=sys.stderr)
                return None
        ni, si, ti = col["Name"], col["Input Shapes"], col["Start Time(us)"]
        for r in rd:
            rn += 1
            if len(r) <= max(ni, si, ti):
                continue
            try:
                ts = float(r[ti])
            except ValueError:
                continue
            rows.append((rn, ts, r[ni], r[si]))
    if not rows:
        print("  [parse] no usable rows", file=sys.stderr)
        return None
    ts_of = {r[0]: r[1] for r in rows}

    # vocab 分片按出现次数选；hidden 取最大值（draft 的小 hidden 出现次数更多）
    voc, hid = collections.Counter(), collections.Counter()
    for _rn, _ts, nm, sh in rows:
        if "Embedding" in nm:
            d = dims(sh)
            if len(d) >= 2 and len(d[0]) == 2:
                voc[d[0][0]] += 1
                hid[d[0][1]] += 1
    if not hid:
        print("  [parse] 找不到 Embedding 形状，无法推断 vocab 分片 / hidden", file=sys.stderr)
        return None
    V, TH = max(voc, key=voc.get), max(hid)
    CT = batch * num_spec                 # chain / markov 宽度
    VT = batch * (1 + num_spec)           # linear verify 宽度
    VT_TREE = batch * (1 + budget)        # tree verify 宽度

    def is_emb(sh, hid_, tok):
        d = dims(sh)
        return len(d) >= 2 and d[0] == [V, hid_] and d[1] in ([tok], [tok, 1])

    def is_lm(sh, tok, hid_):
        d = dims(sh)
        return len(d) >= 2 and d[0] == [tok, hid_] and d[1] == [V, hid_]

    comb, ve, vl, ce, cl = [], [], [], [], []
    prune, gather, fills = [], [], []
    addnorm, rmsnorm, idxput = [], [], []
    for rn_, ts, nm, sh in rows:
        if nm == "_combine_sampled_and_draft_tokens_kernel":
            comb.append((rn_, ts))
        elif nm.startswith("prune_tree_layout_kernel") or nm.startswith("_build_tree_best_first_kernel"):
            prune.append((rn_, ts))
        elif nm == "_gather_block_tables_kernel":
            gather.append((rn_, ts))
        elif "Embedding" in nm and (is_emb(sh, TH, VT) or is_emb(sh, TH, VT_TREE)):
            ve.append((rn_, ts))
        elif "Embedding" in nm and is_emb(sh, TH, CT):
            ce.append((rn_, ts))
        elif "MatMul" in nm and (is_lm(sh, VT, TH) or is_lm(sh, VT_TREE, TH)):
            vl.append((rn_, ts))
        elif "MatMul" in nm and is_lm(sh, CT, TH):
            cl.append((rn_, ts))
        if "AddRmsNormBias" in nm:
            addnorm.append(rn_)
        if nm == "RmsNorm" or ("RmsNorm" in nm and "AddRmsNorm" not in nm):
            rmsnorm.append(rn_)
        if nm == "Fill" or nm.startswith("aclnnInplaceFillScalar"):
            fills.append(rn_)
        if "IndexPutImpl" in nm:
            idxput.append(rn_)

    if len(comb) < 2:
        print(f"  [parse] combine 锚点不足（{len(comb)}）", file=sys.stderr)
        return None

    def after(lst, before_rn):
        j = bisect.bisect_left(lst, before_rn) - 1
        return ts_of[lst[j] + 1] if j >= 0 and lst[j] + 1 in ts_of else None

    S = {k: [] for k in STAGE_KEYS}
    bad = 0
    is_tree = bool(prune)
    for i in range(len(comb) - 1):
        lo, hi, c0, c1 = comb[i][0], comb[i + 1][0], comb[i][1], comb[i + 1][1]

        def first(lst):
            for rn_, ts in lst:
                if lo <= rn_ < hi:
                    return (rn_, ts)
            return None

        v_e, v_l, c_e, c_l = first(ve), first(vl), first(ce), first(cl)
        if not all([v_e, v_l, c_e, c_l]):
            bad += 1
            continue
        p7 = after(rmsnorm, v_l[0])
        p2 = after(addnorm, c_l[0])
        if p7 is None or p2 is None:
            bad += 1
            continue
        S["s5"].append((v_e[1] - c0) / 1000)
        S["s6"].append((p7 - v_e[1]) / 1000)
        S["s7"].append((c_e[1] - p7) / 1000)
        S["s1"].append((p2 - c_e[1]) / 1000)
        S["s2"].append((c1 - p2) / 1000)
        if is_tree:
            pr, ga = first(prune), first(gather)
            if not pr or not ga:
                bad += 1
                continue
            j = bisect.bisect_right(idxput, pr[0])
            s3s = ts_of.get(idxput[j] - 1) if j < len(idxput) else None
            jf = bisect.bisect_right(fills, ga[0])
            s5s = ts_of.get(fills[jf]) if jf < len(fills) else None
            if s3s is None or s5s is None:
                bad += 1
                continue
            S["s3"].append((ga[1] - s3s) / 1000)
            S["s4"].append((s5s - ga[1]) / 1000)

    if not S["s1"]:
        print("  [parse] 没有完整 cycle", file=sys.stderr)
        return None

    if skip_steps > 0:
        for k in list(S):
            S[k] = S[k][skip_steps:]
        S = {k: v for k, v in S.items() if v}
        if "s1" not in S:
            print(f"  [parse] skip-steps={skip_steps} 之后没有剩余 cycle", file=sys.stderr)
            return None

    stats = {k: {"median": st.median(v), "p10": percentile(v, 0.10), "p90": percentile(v, 0.90), "n": len(v)}
             for k, v in S.items() if v}
    tot = st.median([sum(S[k][i] for k in S if S[k]) for i in range(len(S["s1"]))])
    return {"cycles": len(S["s1"]), "bad": bad, "skipped": skip_steps, "batch": batch, "tree": is_tree,
            "detected": {"vocab_shard": V, "target_hidden": TH, "chain_tokens": CT,
                         "verify_tokens": [VT, VT_TREE]},
            "stage_stats": stats, "total_median": tot}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--num-spec", type=int, required=True)
    ap.add_argument("--budget", type=int, required=True)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--skip-steps", type=int, default=0)
    ap.add_argument("--json", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--key", default="")
    args = ap.parse_args()

    if not Path(args.csv).exists():
        print(f"  [parse] CSV not found: {args.csv}", file=sys.stderr)
        sys.exit(1)
    r = parse(args.csv, args.num_spec, args.budget, args.batch, args.skip_steps)
    if r is None:
        sys.exit(2)

    d = r["detected"]
    print(f"  [parse] cycles={r['cycles']} bad={r['bad']} skipped={r['skipped']} batch={args.batch} "
          f"tree={r['tree']} vocab_shard={d['vocab_shard']} hidden={d['target_hidden']}")
    # 完整性告警：--batch 选错时，尾步里恰好有那个 batch 的 shape，会「静默只解析出一小部分 cycle」
    total_w = r["cycles"] + r["bad"]
    if total_w and r["bad"] / total_w > 0.5:
        print(f"  [WARN] 只有 {r['cycles']}/{total_w} 个 cycle 完整 —— --batch={args.batch} 很可能不对"
              f"（期望 token 维 chain={d['chain_tokens']} verify={d['verify_tokens']}）", file=sys.stderr)
    print(f"  {'阶段':<16s} {'median':>8s} {'p10':>8s} {'p90':>8s}")
    for k in STAGE_KEYS:
        if k in r["stage_stats"]:
            s = r["stage_stats"][k]
            print(f"  {STAGE_LABELS[k]:<16s} {s['median']:8.2f} {s['p10']:8.2f} {s['p90']:8.2f}")
    print(f"  {'合计':<16s} {r['total_median']:8.2f}")
    print(f"  ms/token = 合计 / (batch*(1+num_spec)) = {r['total_median'] / (args.batch * (1 + args.num_spec)):.3f}")
    print(f"  ms/step(单请求等效) = 合计 / batch = {r['total_median'] / args.batch:.2f}")

    if args.json:
        Path(args.json).write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  [parse] JSON -> {args.json}")
    if args.out:
        keys = [k for k in STAGE_KEYS if k in r["stage_stats"]]
        new = not Path(args.out).exists()
        with open(args.out, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["key"] + [STAGE_LABELS[k] for k in keys] + ["合计"])
            w.writerow([args.key] + [f"{r['stage_stats'][k]['median']:.4f}" for k in keys]
                       + [f"{r['total_median']:.4f}"])
        print(f"  [parse] appended to {args.out}")


if __name__ == "__main__":
    main()
