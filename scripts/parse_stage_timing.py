#!/usr/bin/env python3
"""Parse a TreeSpark kernel_details.csv into 7-stage timing (median / p10 / p90, ms).

Pure stdlib (csv / statistics / bisect) — no third-party deps, for offline NPU servers.

Usage:
    python3 parse_stage_timing.py <kernel_details.csv> \
        --num-spec 15 --budget 16 [--batch 4] [--skip-steps 5] [--json out.json] [--out result.csv]

Anchors follow notes/阶段划分规则.md (7 stages for tree spec):
  1 draft-forward:   draft Embedding -> last AddRmsNormBias before draft lm_head
  2 build:           op after AddRmsNormBias -> (tree) op before first IndexPutImpl / (linear) combine
  3 layout:          that op -> _gather_block_tables_kernel           (tree only)
  4 mask:            gather_block_tables -> Fill after the mask TensorMove (tree only)
  5 pre-verify:      that Fill -> verify Embedding
  6 verify-forward:  verify Embedding -> last RmsNorm before verify lm_head
  7 post-verify:     op after RmsNorm -> next draft Embedding

Batch: every per-request token count is multiplied by --batch, i.e.
  draft  width = num_spec * batch
  verify width = (1 + budget) * batch   (tree)   or   (1 + num_spec) * batch  (linear)
Shapes are matched structurally (group dims), not by exact string, so quoting
differences and batch scaling both work. batch=1 reproduces the historical behaviour.

Exits non-zero when no complete step is found, printing the expected shapes and
the anchor counts actually observed — a silent "0 steps" used to look like a
successful run.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import json
import re
import statistics as st
import sys
from pathlib import Path

VOCAB, HIDDEN, KV_DIM = 32768, 3584, 131072   # 29B target model


def median(xs):
    return st.median(xs) if xs else float("nan")


def percentile(xs, q):
    """Linear-interpolated percentile (q in [0,1]); NaN for empty input."""
    if not xs:
        return float("nan")
    s = sorted(xs)
    if len(s) == 1:
        return s[0]
    pos = q * (len(s) - 1)
    lo, hi = int(pos // 1), min(int(pos // 1) + 1, len(s) - 1)
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def _dims(shape: str) -> list[list[int]]:
    """'"32768,3584;15;1"' -> [[32768, 3584], [15], [1]] (quotes/formatting agnostic)."""
    out = []
    for grp in (shape or "").strip().strip('"').split(";"):
        nums = [int(x) for x in re.findall(r"\d+", grp)]
        if nums:
            out.append(nums)
    return out


def _is_emb(shape: str, tokens: int) -> bool:
    # '"32768,3584;15;1"' → [[32768,3584],[15],[1]]：token 维是第 2 组
    d = _dims(shape)
    return len(d) >= 2 and d[0] == [VOCAB, HIDDEN] and d[1] in ([tokens], [tokens, 1])


def _is_lm(shape: str, tokens: int) -> bool:
    d = _dims(shape)
    return len(d) >= 2 and d[0] == [tokens, HIDDEN] and d[1] == [VOCAB, HIDDEN]


def _is_tensor_move(shape: str, tokens: int) -> bool:
    flat = [x for g in _dims(shape) for x in g]
    return KV_DIM in flat and tokens in flat


def parse(csv_path: str, num_spec: int, budget: int, batch: int = 1, skip_steps: int = 0):
    draft_tok = num_spec * batch
    verify_tree = (1 + budget) * batch
    verify_lin = (1 + num_spec) * batch

    # rn 从 1 开始；ts_list[i] = 第 (i+1) 个数据行的 Start Time(us)
    ts_list: list[float] = []
    anchor = {
        "draft_emb": [], "draft_lm": [], "prune": [], "gather": [],
        "tensor_move": [], "verify_emb": [], "verify_lm": [], "combine": [],
    }
    addnorm = []   # AddRmsNormBias
    rmsnorm = []   # RmsNorm (不含 AddRmsNormBias)
    fills = []     # Fill
    idxput = []    # IndexPutImpl
    seen_shapes: dict[str, set] = {"Embedding": set(), "MatMul": set(), "TensorMove": set()}

    with open(csv_path, newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration:
            print("  [parse] empty CSV", file=sys.stderr)
            return None
        col = {name: i for i, name in enumerate(header)}
        for key in ("Name", "Input Shapes", "Start Time(us)"):
            if key not in col:
                print(f"  [parse] missing column: {key}", file=sys.stderr)
                return None
        name_i, shape_i, ts_i = col["Name"], col["Input Shapes"], col["Start Time(us)"]

        rn = 1
        for row in reader:
            if len(row) <= max(name_i, shape_i, ts_i):
                rn += 1
                continue
            name = row[name_i]
            shape = row[shape_i]
            try:
                ts = float(row[ts_i].strip())
            except ValueError:
                rn += 1
                continue
            ts_list.append(ts)

            for kind in seen_shapes:
                if kind in name:
                    seen_shapes[kind].add(shape)

            if "Embedding" in name and _is_emb(shape, draft_tok):
                anchor["draft_emb"].append((rn, ts))
            elif "MatMul" in name and _is_lm(shape, draft_tok):
                anchor["draft_lm"].append((rn, ts))
            elif name.startswith("prune_tree_layout_kernel") or name.startswith("_build_tree_best_first_kernel"):
                anchor["prune"].append((rn, ts))
            elif name == "_combine_sampled_and_draft_tokens_kernel":
                anchor["combine"].append((rn, ts))
            elif name == "_gather_block_tables_kernel":
                anchor["gather"].append((rn, ts))
            elif "TensorMove" in name and (_is_tensor_move(shape, verify_tree) or _is_tensor_move(shape, verify_lin)):
                anchor["tensor_move"].append((rn, ts))
            elif "Embedding" in name and (_is_emb(shape, verify_tree) or _is_emb(shape, verify_lin)):
                anchor["verify_emb"].append((rn, ts))
            elif "MatMul" in name and (_is_lm(shape, verify_tree) or _is_lm(shape, verify_lin)):
                anchor["verify_lm"].append((rn, ts))

            if "AddRmsNormBias" in name:
                addnorm.append((rn, ts))
            if name == "RmsNorm" or ("RmsNorm" in name and "AddRmsNorm" not in name):
                rmsnorm.append((rn, ts))
            if "Fill" in name:
                fills.append((rn, ts))
            if "IndexPutImpl" in name:
                idxput.append((rn, ts))
            rn += 1

    counts = {k: len(v) for k, v in anchor.items()}

    def ts_of(rn):
        # rn 是 1 起数据行号；对应的 ts = ts_list[rn-1]
        return ts_list[rn - 1]

    addnorm_rn = [r[0] for r in addnorm]
    rmsnorm_rn = [r[0] for r in rmsnorm]
    fill_rn = [r[0] for r in fills]
    idxput_rn = [r[0] for r in idxput]

    draft_emb = anchor["draft_emb"]
    draft_lm = anchor["draft_lm"]
    prune = anchor["prune"]
    gather = anchor["gather"]
    tensor_move = anchor["tensor_move"]
    verify_emb = anchor["verify_emb"]
    verify_lm = anchor["verify_lm"]
    combine = anchor["combine"]

    # tree: 用 prune/gather/tensor_move 划分；linear: 用 combine 划分（无树）
    is_linear = not prune and bool(combine)
    if is_linear:
        n = min(len(draft_emb) - 1, len(draft_lm), len(combine), len(verify_emb), len(verify_lm))
    else:
        n = min(len(draft_emb) - 1, len(draft_lm), len(prune), len(tensor_move), len(verify_emb), len(verify_lm))
    if n <= 0:
        print("  [parse] no complete step found; anchors may be wrong", file=sys.stderr)
        print(f"  [parse] batch={batch} 期望形状: draft Embedding \"{VOCAB},{HIDDEN};{draft_tok};1\" / "
              f"draft lm \"{draft_tok},{HIDDEN};{VOCAB},{HIDDEN}\" / "
              f"verify Embedding \"{VOCAB},{HIDDEN};{verify_tree};1\"(tree) 或 \"{verify_tree and verify_lin};1\"(linear)",
              file=sys.stderr)
        print(f"  [parse] anchor 命中数: {counts}", file=sys.stderr)
        for kind, shapes in seen_shapes.items():
            if shapes:
                print(f"  [parse] 实际 {kind} 形状样例: {sorted(shapes)[:8]}", file=sys.stderr)
        return None

    stages = {
        "draft_forward": [], "build": [], "layout": [], "mask": [],
        "pre_verify": [], "verify_forward": [], "post_verify": [], "total": [],
    }
    bad = 0
    for i in range(n):
        lo, hi = draft_emb[i][0], draft_emb[i + 1][0]
        # 2 build start = op after the last AddRmsNormBias before draft lm_head
        j = bisect.bisect_left(addnorm_rn, draft_lm[i][0]) - 1
        s2s = ts_of(addnorm_rn[j] + 1)
        # 7 post-verify start = op after the last RmsNorm before verify lm_head
        j = bisect.bisect_left(rmsnorm_rn, verify_lm[i][0]) - 1
        s7s = ts_of(rmsnorm_rn[j] + 1)

        if is_linear:
            cbs = [ts for rn_, ts in combine if lo <= rn_ < hi]
            # batch=1 保持历史严格口径（必须恰好 1 个）；batch>1 允许 >=1 取第一个
            if (len(cbs) != 1) and not (batch > 1 and cbs):
                bad += 1
                continue
            s1 = (s2s - draft_emb[i][1]) / 1000
            s2 = (cbs[0] - s2s) / 1000          # markov 链 + 采样 + combine
            s3 = 0.0                             # 布局（linear 无）
            s4 = 0.0                             # mask（linear 无）
            s5 = (verify_emb[i][1] - cbs[0]) / 1000  # combine 后 → verify emb
            s6 = (s7s - verify_emb[i][1]) / 1000
            s7 = (draft_emb[i + 1][1] - s7s) / 1000
            tot = (draft_emb[i + 1][1] - draft_emb[i][1]) / 1000
        else:
            gts = [ts for rn_, ts in gather if lo <= rn_ < hi]
            if (len(gts) != 1) and not (batch > 1 and gts):
                bad += 1
                continue
            # 3 layout start = op before the first IndexPutImpl after prune_tree_layout
            j = bisect.bisect_right(idxput_rn, prune[i][0])
            s3s = ts_of(idxput_rn[j] - 1)
            # 5 pre-verify start = first Fill after the mask TensorMove
            j = bisect.bisect_right(fill_rn, tensor_move[i][0])
            s5s = ts_of(fill_rn[j])

            s1 = (s2s - draft_emb[i][1]) / 1000
            s2 = (s3s - s2s) / 1000
            s3 = (gts[0] - s3s) / 1000
            s4 = (s5s - gts[0]) / 1000
            s5 = (verify_emb[i][1] - s5s) / 1000
            s6 = (s7s - verify_emb[i][1]) / 1000
            s7 = (draft_emb[i + 1][1] - s7s) / 1000
            tot = (draft_emb[i + 1][1] - draft_emb[i][1]) / 1000

        stages["draft_forward"].append(s1)
        stages["build"].append(s2)
        stages["layout"].append(s3)
        stages["mask"].append(s4)
        stages["pre_verify"].append(s5)
        stages["verify_forward"].append(s6)
        stages["post_verify"].append(s7)
        stages["total"].append(tot)

    if not stages["total"]:
        print("  [parse] all steps bad; anchors may be wrong", file=sys.stderr)
        print(f"  [parse] anchor 命中数: {counts}", file=sys.stderr)
        return None

    # 丢掉前 skip_steps 步（prefill / 首步污染）
    skipped = 0
    if skip_steps > 0:
        keep = max(0, len(stages["total"]) - skip_steps)
        skipped = len(stages["total"]) - keep
        if keep == 0:
            print(f"  [parse] skip-steps={skip_steps} 之后没有剩余步数（总 {len(stages['total'])}）", file=sys.stderr)
            return None
        for k in stages:
            stages[k] = stages[k][skip_steps:]

    stats = {
        k: {"median": median(v), "p10": percentile(v, 0.10), "p90": percentile(v, 0.90), "n": len(v)}
        for k, v in stages.items()
    }
    return {"steps": len(stages["total"]), "bad": bad, "skipped": skipped, "batch": batch,
            "counts": counts, "stage_ms": {k: v["median"] for k, v in stats.items()},
            "stage_stats": stats, "raw": stages}


STAGE_LABELS = [
    ("draft_forward", "draft 前向"),
    ("build", "建树"),
    ("layout", "树布局"),
    ("mask", "树 mask"),
    ("pre_verify", "verify 前准备"),
    ("verify_forward", "40 层前向"),
    ("post_verify", "verify 收尾"),
    ("total", "合计"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--num-spec", type=int, required=True)
    ap.add_argument("--budget", type=int, required=True)
    ap.add_argument("--batch", type=int, default=1, help="profile 时的 batch（每请求 token 数要乘它）")
    ap.add_argument("--skip-steps", type=int, default=0, help="丢掉前 N 步（prefill/首步污染）")
    ap.add_argument("--json", default=None, help="把完整统计写成 JSON")
    ap.add_argument("--out", default=None, help="append a result CSV row")
    ap.add_argument("--key", default="", help="extra key (e.g. ns12_budget16_kg0)")
    args = ap.parse_args()

    if not Path(args.csv).exists():
        print(f"  [parse] CSV not found: {args.csv}", file=sys.stderr)
        sys.exit(1)

    r = parse(args.csv, args.num_spec, args.budget, args.batch, args.skip_steps)
    if r is None:
        sys.exit(2)

    st_ = r["stage_stats"]
    print(f"  [parse] steps={r['steps']} bad={r['bad']} skipped={r['skipped']} "
          f"(num_spec={args.num_spec}, budget={args.budget}, batch={args.batch})")
    for key, label in STAGE_LABELS:
        s = st_[key]
        print(f"    {label:<14s} median {s['median']:7.2f} ms   p10 {s['p10']:7.2f}   p90 {s['p90']:7.2f}   (n={s['n']})")
    tot = st_["total"]["median"]
    print(f"    ms/step(单请求等效) = 合计 / batch = {tot / args.batch:.2f} ms")

    if args.json:
        payload = {k: v for k, v in r.items() if k != "raw"}
        Path(args.json).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  [parse] JSON -> {args.json}")

    if args.out:
        row = [args.key] + [f"{st_[k]['median']:.4f}" for k, _ in STAGE_LABELS]
        new = not Path(args.out).exists()
        with open(args.out, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["key"] + [label for _, label in STAGE_LABELS])
            w.writerow(row)
        print(f"  [parse] appended to {args.out}")


if __name__ == "__main__":
    main()
