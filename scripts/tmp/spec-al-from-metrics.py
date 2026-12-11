#!/usr/bin/env python3
"""从两份 vLLM /metrics 快照算 AL 与 per-position 接受率（今天用的口径）。

用法：
    python3 scripts/tmp/spec-al-from-metrics.py <before.metrics> <after.metrics>

定义：
    AL            = 1 + Δ(spec_decode_num_accepted_tokens_total) / Δ(spec_decode_num_drafts_total)
    per-position  = Δ(spec_decode_num_accepted_tokens_per_pos{position="i"}) / Δdrafts
其中 drafts 是投机**步数**（不是 draft token 数），+1 是目标模型每步白送的那个 token。
"""
import re
import sys


def load(path):
    d = {}
    for line in open(path, errors="replace"):
        if not line or line[0] == "#":
            continue
        m = re.match(r"^(\S+?)(\{[^}]*\})?\s+([0-9.eE+-]+)\s*$", line.strip())
        if m:
            d[m.group(1) + (m.group(2) or "")] = float(m.group(3))
    return d


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    a, b = load(sys.argv[1]), load(sys.argv[2])

    def delta(suffix):
        return sum(v - a.get(k, 0.0) for k, v in b.items() if k.split("{")[0].endswith(suffix))

    acc, drafts = delta("spec_decode_num_accepted_tokens_total"), delta("spec_decode_num_drafts_total")
    if not drafts:
        print("没有 spec_decode 指标（服务没开投机，或这版 vllm 不暴露该指标）")
        return
    print(f"Δaccepted {acc:.0f}  Δdrafts {drafts:.0f}  →  AL = {1 + acc / drafts:.4f}")

    per = {}
    for k, v in b.items():
        if "per_pos" in k:
            m = re.search(r'position="(\d+)"', k)
            if m:
                per[int(m.group(1))] = per.get(int(m.group(1)), 0.0) + (v - a.get(k, 0.0))
    if per:
        print("per-position: " + "  ".join(f"{per[i] / drafts:.4f}" for i in sorted(per)))
        print(f"校验: 1 + Σper-position = {1 + sum(per.values()) / drafts:.4f}（应等于 AL）")


if __name__ == "__main__":
    main()
