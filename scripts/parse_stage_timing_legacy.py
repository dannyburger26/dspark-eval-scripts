#!/usr/bin/env python3
"""Stage timing with the *legacy* (v1) boundary definitions, batch-aware.

Why: magetree-experiment.md's stage table came from parse_stage_timing.py (v1) at
batch=1 / TP=4. v2's boundaries differ, so v2's numbers cannot be dropped into that
table column by column. This script keeps v1's exact formulas but
  (a) scales the anchor token dims by --batch,
  (b) detects the vocab shard / target hidden from the data (TP=16 -> 8192, TP=4 -> 32768),
  (c) works inside v1 cycle windows [draft Embedding, next draft Embedding) and looks up
      every other anchor by *first occurrence inside the window*, instead of pairing
      anchor lists by index (which silently mis-pairs as soon as one list has an extra hit).

Observed anatomy (batch=4, num_spec=15, budget=16):
  linear  draft Embedding(4*ns) -> draft lm_head -> [markov 15 steps] -> COMBINE
          -> VERIFY Embedding(4*(1+ns)) -> verify lm_head -> next draft Embedding
  tree    draft Embedding(4*ns) -> draft lm_head -> PRUNE(build) -> IndexPut(layout)
          -> COMBINE -> GATHER -> mask TensorMove -> Fill -> VERIFY Embedding(4*(1+budget))
          -> verify lm_head -> next draft Embedding

v1 stage boundaries:
  s1 draft 前向      draft Embedding   -> op after last AddRmsNormBias before draft lm_head
  s2 建树/markov      that op           -> (tree) op before first IndexPutImpl after PRUNE
                                          (linear) COMBINE
  s3 树布局           (tree) that op    -> GATHER
  s4 树 mask          (tree) GATHER     -> first Fill after the mask TensorMove
  s5 verify 前准备    (tree) that Fill  / (linear) COMBINE  -> verify Embedding
  s6 verify 40层前向  verify Embedding  -> op after last RmsNorm before verify lm_head
  s7 verify 收尾      that op           -> next draft Embedding
  total               draft Embedding   -> next draft Embedding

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

    # vocab 分片按出现次数选；target hidden 取最大值（draft/markov 的小 hidden 出现次数更多）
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
    CT = batch * num_spec                 # draft / chain 宽度
    VT = batch * (1 + num_spec)           # linear verify 宽度
    VT_TREE = batch * (1 + budget)        # tree verify 宽度

    def is_emb(sh, tok):
        d = dims(sh)
        return len(d) >= 2 and d[0] == [V, TH] and d[1] in ([tok], [tok, 1])

    def is_lm(sh, tok):
        d = dims(sh)
        return len(d) >= 2 and d[0] == [tok, TH] and d[1] == [V, TH]

    draft_emb, draft_lm, verify_emb, verify_lm = [], [], [], []
    comb, prune, gather, tmove = [], [], [], []
    addnorm, rmsnorm, idxput, fills = [], [], [], []
    for rn_, ts, nm, sh in rows:
        if nm == "_combine_sampled_and_draft_tokens_kernel":
            comb.append((rn_, ts))
        elif nm.startswith("prune_tree_layout_kernel") or nm.startswith("_build_tree_best_first_kernel"):
            prune.append((rn_, ts))
        elif nm == "_gather_block_tables_kernel":
            gather.append((rn_, ts))
        elif "TensorMove" in nm:
            tmove.append((rn_, ts))
        elif "Embedding" in nm and is_emb(sh, CT):
            draft_emb.append((rn_, ts))
        elif "Embedding" in nm and (is_emb(sh, VT) or is_emb(sh, VT_TREE)):
            verify_emb.append((rn_, ts))
        elif "MatMul" in nm and is_lm(sh, CT):
            draft_lm.append((rn_, ts))
        elif "MatMul" in nm and (is_lm(sh, VT) or is_lm(sh, VT_TREE)):
            verify_lm.append((rn_, ts))
        if "AddRmsNormBias" in nm:
            addnorm.append(rn_)
        if nm == "RmsNorm" or ("RmsNorm" in nm and "AddRmsNorm" not in nm):
            rmsnorm.append(rn_)
        if "IndexPutImpl" in nm:
            idxput.append(rn_)
        if nm == "Fill" or nm.startswith("aclnnInplaceFillScalar"):
            fills.append(rn_)

    if len(draft_emb) < 2:
        print(f"  [parse] draft Embedding 锚点不足（{len(draft_emb)}），无法切 cycle", file=sys.stderr)
        print(f"  [parse] 推断 vocab_shard={V} target_hidden={TH}，期望 draft token 维 {CT}", file=sys.stderr)
        return None

    is_tree = bool(prune)

    def after(lst, before_rn):
        j = bisect.bisect_left(lst, before_rn) - 1
        return ts_of[lst[j] + 1] if j >= 0 and lst[j] + 1 in ts_of else None

    S = {k: [] for k in STAGE_KEYS}
    totals = []
    bad = 0
    for i in range(len(draft_emb) - 1):
        lo, hi = draft_emb[i][0], draft_emb[i + 1][0]
        t_de, t_next = draft_emb[i][1], draft_emb[i + 1][1]

        def first(lst, after_rn=None):
            for rn_, ts in lst:
                if lo <= rn_ < hi and (after_rn is None or rn_ > after_rn):
                    return (rn_, ts)
            return None

        d_l, v_e, v_l = first(draft_lm), first(verify_emb), first(verify_lm)
        if not all([d_l, v_e, v_l]):
            bad += 1
            continue
        p2 = after(addnorm, d_l[0])      # 建树/markov 起点
        p7 = after(rmsnorm, v_l[0])      # verify 收尾起点
        if p2 is None or p7 is None:
            bad += 1
            continue
        s1 = (p2 - t_de) / 1000
        if is_tree:
            pr, ga = first(prune), first(gather)
            if not pr or not ga:
                bad += 1
                continue
            j = bisect.bisect_right(idxput, pr[0])
            s3s = ts_of.get(idxput[j] - 1) if j < len(idxput) else None
            tm = first(tmove, after_rn=ga[0])           # mask TensorMove（gather 之后第一个）
            jf = bisect.bisect_right(fills, tm[0]) if tm else -1
            f_ts = ts_of.get(fills[jf]) if 0 <= jf < len(fills) else None
            if s3s is None or f_ts is None:
                bad += 1
                continue
            S["s2"].append((s3s - p2) / 1000)
            S["s3"].append((ga[1] - s3s) / 1000)
            S["s4"].append((f_ts - ga[1]) / 1000)
            S["s5"].append((v_e[1] - f_ts) / 1000)
        else:
            cb = first(comb)
            if not cb:
                bad += 1
                continue
            S["s2"].append((cb[1] - p2) / 1000)
            S["s5"].append((v_e[1] - cb[1]) / 1000)
        S["s1"].append(s1)
        S["s6"].append((p7 - v_e[1]) / 1000)
        S["s7"].append((t_next - p7) / 1000)
        totals.append((t_next - t_de) / 1000)

    if not totals:
        print("  [parse] 没有完整 cycle", file=sys.stderr)
        return None

    if skip_steps > 0:
        for k in list(S):
            S[k] = S[k][skip_steps:]
        totals = totals[skip_steps:]
        S = {k: v for k, v in S.items() if v}
        if not totals:
            print(f"  [parse] skip-steps={skip_steps} 之后没有剩余 cycle", file=sys.stderr)
            return None

    stats = {k: {"median": st.median(v), "p10": percentile(v, 0.10), "p90": percentile(v, 0.90), "n": len(v)}
             for k, v in S.items() if v}
    return {"cycles": len(totals), "bad": bad, "skipped": skip_steps, "batch": batch, "tree": is_tree,
            "detected": {"vocab_shard": V, "target_hidden": TH, "draft_tokens": CT,
                         "verify_tokens": [VT, VT_TREE]},
            "stage_stats": stats, "total_median": st.median(totals),
            "total_range": [min(totals), max(totals)]}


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
          f"tree={r['tree']} vocab_shard={d['vocab_shard']} hidden={d['target_hidden']} "
          f"draft_tok={d['draft_tokens']} verify_tok={d['verify_tokens']}")
    # --batch 选错时只会命中少数尾步 cycle（它们的 shape 恰好等于那个 batch）→ 明确告警
    total_w = r["cycles"] + r["bad"]
    if (total_w and r["bad"] / total_w > 0.5) or r["cycles"] < 20:
        print(f"  [WARN] 完整 cycle 只有 {r['cycles']} 个（bad={r['bad']}）—— --batch={args.batch} 很可能不对",
              file=sys.stderr)
    print(f"  {'阶段':<16s} {'median':>8s} {'p10':>8s} {'p90':>8s}")
    for k in STAGE_KEYS:
        if k in r["stage_stats"]:
            s = r["stage_stats"][k]
            print(f"  {STAGE_LABELS[k]:<16s} {s['median']:8.2f} {s['p10']:8.2f} {s['p90']:8.2f}")
    print(f"  {'合计':<16s} {r['total_median']:8.2f}   (跨 cycle {r['total_range'][0]:.2f}–{r['total_range'][1]:.2f})")
    vtok = d["verify_tokens"][1] if r["tree"] else d["verify_tokens"][0]
    print(f"  ms/token = 合计 / {vtok} = {r['total_median'] / vtok:.3f}")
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
