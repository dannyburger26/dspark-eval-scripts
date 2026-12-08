#!/usr/bin/env python3
"""Parse kernel_details.csv into per-stage timing for one spec-decode cycle (v2).

Why v2: the v1 anchors were written for a batch=1 / TP=4 profile (vocab shard 32768,
exact shape strings). At batch>1 and TP=16 the vocab shard changes (131072/TP) and the
kernel shapes scale, so v1 silently parsed zero steps. v2 detects the shapes from the
data and segments a cycle by `_combine_sampled_and_draft_tokens_kernel`, which exists
in both linear and tree modes.

Observed anatomy (linear, batch=4, num_spec=15, TP=16, 29B + b15 draft):
    COMBINE → GATHER → VERIFY_EMB(4*(1+ns) tokens, 40 layers) → VERIFY_LM
            → CHAIN_EMB(4*ns tokens, 5 layers) → CHAIN_LM
            → DRAFT_EMB/DRAFT_LM × ns (draft model, hidden 256, 4 tokens each)
            → COMBINE
Stages are the wall-clock spans between the first occurrence of each anchor inside a
cycle; the anchor order is discovered from the data, so tree mode works without
hardcoding (validate with a tree CSV).

Usage:
    python3 parse_stage_timing_v2.py <kernel_details.csv> --num-spec 15 --budget 16 \
        --batch 4 [--skip-steps 5] [--json out.json] [--out rows.csv --key k]

Pure stdlib.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics as st
import sys
from pathlib import Path

KV_DIM = 131072  # only used for reporting


def dims(shape: str) -> list[list[int]]:
    """'"8192,3584;64;1"' -> [[8192, 3584], [64], [1]] (quote/format agnostic)."""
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


def detect(rows):
    """从 Embedding 的第一组推断 vocab 分片与两个 hidden 维（大 = target，小 = draft）。"""
    hid = {}
    vocab = {}
    for _i, _ts, _dur, name, shape in rows:
        if "Embedding" not in name:
            continue
        d = dims(shape)
        if len(d) >= 2 and len(d[0]) == 2:
            vocab[d[0][0]] = vocab.get(d[0][0], 0) + 1
            hid[d[0][1]] = hid.get(d[0][1], 0) + 1
    if not hid:
        return None, None, None
    vocab_shard = max(vocab, key=vocab.get)
    hs = sorted(hid, reverse=True)
    target_hidden = hs[0]
    draft_hidden = hs[1] if len(hs) > 1 else None
    return vocab_shard, target_hidden, draft_hidden


def make_anchor(vocab, th, dh, batch, num_spec, budget):
    vt = batch * (1 + num_spec)          # linear verify width
    vt_tree = batch * (1 + budget)       # tree verify width
    ct = batch * num_spec                # chain / markov width
    dt = batch                           # draft autoregressive step (1 token per request)

    def is_emb(sh, hid, tok):
        d = dims(sh)
        return len(d) >= 2 and d[0] == [vocab, hid] and d[1] in ([tok], [tok, 1])

    def is_lm(sh, tok, hid):
        d = dims(sh)
        return len(d) >= 2 and d[0] == [tok, hid] and d[1] == [vocab, hid]

    def anchor(name, shape):
        if name == "_combine_sampled_and_draft_tokens_kernel":
            return "COMBINE"
        if name == "_gather_block_tables_kernel":
            return "GATHER"
        if name.startswith("prune_tree_layout_kernel") or name.startswith("_build_tree_best_first_kernel"):
            return "PRUNE"
        if name == "Fill" or name.startswith("aclnnInplaceFillScalar"):
            return "FILL"
        if "Embedding" in name:
            if is_emb(shape, th, vt) or is_emb(shape, th, vt_tree):
                return "VERIFY_EMB"
            if is_emb(shape, th, ct):
                return "CHAIN_EMB"
            if dh is not None and is_emb(shape, dh, dt):
                return "DRAFT_EMB"
        if "MatMul" in name:
            if is_lm(shape, vt, th) or is_lm(shape, vt_tree, th):
                return "VERIFY_LM"
            if is_lm(shape, ct, th):
                return "CHAIN_LM"
            if dh is not None and is_lm(shape, dt, dh):
                return "DRAFT_LM"
        return None

    return anchor, {"verify_tokens": [vt, vt_tree], "chain_tokens": ct, "draft_tokens": dt}


PAIR_NAMES = {
    ("COMBINE", "GATHER"): "combine+gather",
    ("COMBINE", "VERIFY_EMB"): "verify 前准备",
    ("GATHER", "VERIFY_EMB"): "verify 前准备",
    ("VERIFY_EMB", "VERIFY_LM"): "verify 40 层前向",
    ("VERIFY_LM", "CHAIN_EMB"): "verify 收尾(拒绝采样)",
    ("VERIFY_LM", "PRUNE"): "verify 收尾(拒绝采样)",
    ("VERIFY_LM", "DRAFT_EMB"): "verify 收尾(拒绝采样)",
    ("CHAIN_EMB", "CHAIN_LM"): "链/markov 前向",
    ("CHAIN_LM", "DRAFT_EMB"): "链 lm_head→草稿",
    ("DRAFT_EMB", "DRAFT_LM"): "草稿自回归",
    ("DRAFT_LM", "COMBINE"): "尾部",
    ("PRUNE", "GATHER"): "建树+布局",
    ("GATHER", "FILL"): "树 mask",
    ("FILL", "VERIFY_EMB"): "verify 前准备",
    ("PRUNE", "FILL"): "建树+布局+mask",
}


def parse(csv_path, num_spec, budget, batch=1, skip_steps=0, vocab=None, th=None, dh=None):
    rows = []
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
        di = col.get("Duration(us)")
        for i, r in enumerate(rd):
            if len(r) <= max(ni, si, ti):
                continue
            try:
                ts = float(r[ti])
            except ValueError:
                continue
            dur = float(r[di]) if di is not None and r[di] else 0.0
            rows.append((i, ts, dur, r[ni], r[si]))

    dv, dth, ddh = detect(rows)
    vocab = vocab or dv
    th = th or dth
    dh = dh or ddh
    if vocab is None or th is None:
        print("  [parse] 无法从 Embedding 形状推断 vocab 分片 / hidden 维", file=sys.stderr)
        return None

    anchor, expect = make_anchor(vocab, th, dh, batch, num_spec, budget)
    anch = [(j, anchor(r[3], r[4]), r[1]) for j, r in enumerate(rows) if anchor(r[3], r[4])]
    counts = {}
    for _j, a, _ts in anch:
        counts[a] = counts.get(a, 0) + 1

    comb = [k for k, a in enumerate(anch) if a[1] == "COMBINE"]
    if len(comb) < 2:
        print(f"  [parse] combine 锚点不足（{len(comb)}），无法切分 cycle", file=sys.stderr)
        print(f"  [parse] anchor 命中数: {counts}", file=sys.stderr)
        print(f"  [parse] 推断: vocab_shard={vocab} target_hidden={th} draft_hidden={dh} "
              f"期望 token 维 {expect}", file=sys.stderr)
        return None

    # 白名单：只允许这些 anchor 参与阶段切分（FILL 在 linear 里只是噪声，只有 tree 才当边界）
    LINEAR_REQ = ("VERIFY_EMB", "VERIFY_LM", "CHAIN_EMB", "CHAIN_LM", "DRAFT_EMB", "DRAFT_LM")
    TREE_REQ = ("PRUNE", "GATHER", "VERIFY_EMB", "VERIFY_LM")
    LINEAR_WL = {"COMBINE", "VERIFY_EMB", "VERIFY_LM", "CHAIN_EMB", "CHAIN_LM", "DRAFT_EMB"}
    TREE_WL = {"COMBINE", "PRUNE", "GATHER", "FILL", "VERIFY_EMB", "VERIFY_LM", "DRAFT_EMB"}

    stage_vals: dict[str, list[float]] = {}
    order_seen: list[str] = []
    bad = 0
    for ci in range(len(comb) - 1):
        seg = anch[comb[ci]:comb[ci + 1] + 1]
        c0, c1 = seg[0][2], seg[-1][2]
        names_in = {a for _j, a, _ts in seg}
        is_tree = "PRUNE" in names_in
        req = TREE_REQ if is_tree else LINEAR_REQ
        wl = TREE_WL if is_tree else LINEAR_WL
        if not all(k in names_in for k in req):
            bad += 1          # 不完整 cycle（profile 首尾）→ 整段丢弃，不产生虚假 span
            continue

        firsts = {}
        for _j, a, ts in seg:
            if a in wl:
                firsts.setdefault(a, ts)
        drafts = [ts for _j, a, ts in seg if a == "DRAFT_LM"]
        bounds = [(a, ts) for a, ts in firsts.items()]
        if drafts:
            bounds.append(("DRAFT_LM_LAST", drafts[-1]))
        bounds.sort(key=lambda x: x[1])
        bounds.append(("COMBINE_END", c1))

        ok = True
        for k in range(len(bounds) - 1):
            a, t0 = bounds[k]
            b, t1 = bounds[k + 1]
            if t1 < t0:
                ok = False
                break
            if a == "DRAFT_LM_LAST" and b == "COMBINE_END":
                name = "尾部"
            elif a == "DRAFT_EMB" and b == "DRAFT_LM_LAST":
                name = "草稿自回归"
            elif a == "COMBINE" and b == "COMBINE_END":
                name = "合计"
            else:
                name = PAIR_NAMES.get((a, b), f"其它({a}→{b})")
            stage_vals.setdefault(name, []).append((t1 - t0) / 1000)
            if name not in order_seen:
                order_seen.append(name)
        if not ok:
            bad += 1
            continue
        stage_vals.setdefault("合计", []).append((c1 - c0) / 1000)

    if "合计" not in stage_vals or not stage_vals["合计"]:
        print("  [parse] 没有完整 cycle", file=sys.stderr)
        print(f"  [parse] anchor 命中数: {counts}", file=sys.stderr)
        return None

    if skip_steps > 0:
        keep = max(0, len(stage_vals["合计"]) - skip_steps)
        if keep == 0:
            print(f"  [parse] skip-steps={skip_steps} 之后没有剩余 cycle", file=sys.stderr)
            return None
        for k in list(stage_vals):
            stage_vals[k] = stage_vals[k][skip_steps:]
        # 只在前几个 cycle 出现的阶段被跳空 → 丢弃，避免空列表统计报错
        stage_vals = {k: v for k, v in stage_vals.items() if v}
        if "合计" not in stage_vals:
            print(f"  [parse] skip-steps={skip_steps} 之后没有剩余 cycle", file=sys.stderr)
            return None

    stats = {k: {"median": st.median(v), "p10": percentile(v, 0.10), "p90": percentile(v, 0.90), "n": len(v)}
             for k, v in stage_vals.items()}
    return {"cycles": len(stage_vals["合计"]), "bad": bad, "skipped": skip_steps, "batch": batch,
            "detected": {"vocab_shard": vocab, "target_hidden": th, "draft_hidden": dh, **expect},
            "counts": counts, "order": order_seen, "stage_stats": stats}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--num-spec", type=int, required=True)
    ap.add_argument("--budget", type=int, required=True)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--skip-steps", type=int, default=0)
    ap.add_argument("--vocab-shard", type=int, default=None)
    ap.add_argument("--target-hidden", type=int, default=None)
    ap.add_argument("--draft-hidden", type=int, default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--key", default="")
    args = ap.parse_args()

    if not Path(args.csv).exists():
        print(f"  [parse] CSV not found: {args.csv}", file=sys.stderr)
        sys.exit(1)

    r = parse(args.csv, args.num_spec, args.budget, args.batch, args.skip_steps,
              args.vocab_shard, args.target_hidden, args.draft_hidden)
    if r is None:
        sys.exit(2)

    d = r["detected"]
    print(f"  [parse] cycles={r['cycles']} bad={r['bad']} skipped={r['skipped']} batch={args.batch}")
    print(f"  [parse] 推断: vocab_shard={d['vocab_shard']} target_hidden={d['target_hidden']} "
          f"draft_hidden={d['draft_hidden']} | token 维 verify={d['verify_tokens']} "
          f"chain={d['chain_tokens']} draft={d['draft_tokens']}")
    print(f"  [parse] anchor 命中数: {r['counts']}")
    s = r["stage_stats"]
    tot = s["合计"]["median"]
    print(f"  {'阶段':<22s} {'median':>8s} {'p10':>8s} {'p90':>8s} {'占比':>7s}")
    for name in r["order"] + ["合计"]:
        if name not in s:
            continue
        v = s[name]
        print(f"  {name:<22s} {v['median']:8.2f} {v['p10']:8.2f} {v['p90']:8.2f} {v['median']/tot*100:6.1f}%")
    print(f"  ms/step(单请求等效) = 合计 / batch = {tot / args.batch:.2f} ms")

    if args.json:
        Path(args.json).write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  [parse] JSON -> {args.json}")
    if args.out:
        keys = r["order"] + ["合计"]
        new = not Path(args.out).exists()
        with open(args.out, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["key"] + keys)
            w.writerow([args.key] + [f"{s[k]['median']:.4f}" if k in s else "" for k in keys])
        print(f"  [parse] appended to {args.out}")


if __name__ == "__main__":
    main()
