#!/usr/bin/env python3
"""per-group 算子采集的固定负载发送器（对齐口径的核心）。

给 pgoff/pgon 两腿发**完全相同**的负载：同一条 79dw4 prompt × N 份并发、
temperature=0（贪心，两腿输出内容应逐字一致——四组一致性实验已证）、固定 max_tokens。
这样两腿的 decode step 数、batch、每步 token 都对齐，算子 trace 可逐 shape 直接比。

用法（由 profile-decode-pergroup-ab-20261225.sh 调用，也可单测）：
  python3 pergroup_prof_send.py --src <79dw4 流量文件> --index 0 --reqs 16 \
      --service http://<P-master>:8000 --max-tokens 512 --out send.log

输出标记（stdout + --out）：
  REQ i FIRST_TOKEN <ts>       第 i 条收到首个增量
  FIRST_TOKEN_ALL <ts>         全部 N 条都收到首 token（= prefill 全部完成，之后是纯 decode）
  ALL_DONE <ts> ...            全部结束 + 每条 md5/块数摘要（两腿对照应完全一致）
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import threading
import time
import urllib.request


def load_payload(src: str, index: int) -> dict:
    """从 TA 流量文件取第 index 条（0 起）含 messages 的 payload。"""
    n = 0
    for line in open(src, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
            p = json.loads(r["payload"]) if "payload" in r else r
        except Exception:
            continue
        if "messages" not in p:
            continue
        if n == index:
            return p
        n += 1
    sys.exit(f"[err] {src} 里第 {index} 条含 messages 的 payload 不存在（只找到 {n} 条）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--reqs", type=int, default=16)
    ap.add_argument("--service", required=True)
    ap.add_argument("--model", default="TeleChat3-285B")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--prefix-text", default="", help="prepend this unique nonce to messages[0].content to force a genuine cache miss")
    ap.add_argument("--out", default=None)
    ap.add_argument("--timeout", type=float, default=1800)
    args = ap.parse_args()

    log = open(args.out, "a", encoding="utf-8") if args.out else sys.stdout

    def say(msg):
        print(msg, flush=True)
        if log is not sys.stdout:
            print(msg, file=log, flush=True)

    p = load_payload(args.src, args.index)
    say(f"[send] src={args.src} index={args.index} reqs={args.reqs} max_tokens={args.max_tokens} temp={args.temp} "
        f"prefix_template={args.prefix_text!r} msg_chars={len(json.dumps(p['messages']))}")

    # 该服务器 shell 里 export 了 http_proxy，必须显式绕开
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    url = args.service.rstrip("/") + "/v1/chat/completions"

    results = [None] * args.reqs
    first_cnt = [0]
    lock = threading.Lock()

    def worker(i):
        msgs = p["messages"]
        if args.prefix_text:
            msgs = copy.deepcopy(p["messages"])
            pfx = args.prefix_text.replace("{i}", str(i))
            c = msgs[0].get("content")
            if isinstance(c, str):
                msgs[0]["content"] = pfx + c
            elif isinstance(c, list):
                msgs[0]["content"] = [{"type": "text", "text": pfx}] + c
        q = {
            "model": args.model,
            "messages": msgs,
            "temperature": args.temp,
            "max_tokens": args.max_tokens,
            "seed": 1024,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        rec = {"i": i, "ok": False, "err": None, "first": None, "done": None,
               "chunks": 0, "md5": None, "finish": None,
               "prompt_tokens": None, "cached_tokens": None, "completion_tokens": None}
        buf = []
        try:
            req = urllib.request.Request(
                url, data=json.dumps(q, ensure_ascii=False).encode("utf-8"),
                headers={"Content-Type": "application/json"})
            resp = opener.open(req, timeout=args.timeout)
            t0 = time.time()
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    j = json.loads(data)
                except Exception:
                    continue
                usage = j.get("usage") or {}
                if usage:
                    rec["prompt_tokens"] = usage.get("prompt_tokens")
                    rec["completion_tokens"] = usage.get("completion_tokens")
                    ptd = usage.get("prompt_tokens_details") or {}
                    rec["cached_tokens"] = ptd.get("cached_tokens")
                ch = (j.get("choices") or [{}])[0]
                delta = ch.get("delta") or {}
                content = delta.get("content")
                reasoning = delta.get("reasoning_content")
                tools = delta.get("tool_calls")
                # 首个「有效增量」就记 first token（content / reasoning / tool_calls 都算）
                if content or reasoning or tools:
                    if rec["first"] is None:
                        rec["first"] = time.time()
                        with lock:
                            first_cnt[0] += 1
                            say(f"REQ {i} FIRST_TOKEN {rec['first']:.3f}")
                            if first_cnt[0] == args.reqs:
                                say(f"FIRST_TOKEN_ALL {time.time():.3f}")
                    if content:
                        buf.append(content)
                    if reasoning:
                        buf.append("[R]" + reasoning)
                    if tools:
                        buf.append("[T]" + json.dumps(tools, ensure_ascii=False))
                    rec["chunks"] += 1
                if ch.get("finish_reason"):
                    rec["finish"] = ch["finish_reason"]
            rec["ok"] = True
            rec["done"] = time.time()
            text = "".join(buf)
            rec["md5"] = hashlib.md5(text.encode("utf-8")).hexdigest()[:10]
            rec["chars"] = len(text)
        except Exception as e:
            rec["err"] = f"{type(e).__name__}: {e}"
            rec["done"] = time.time()
        results[i] = rec

    t_start = time.time()
    say(f"SEND_ALL {t_start:.3f}")
    ths = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(args.reqs)]
    for t in ths:
        t.start()
        time.sleep(0.05)   # 稍错开建连，避免同时打满 proxy
    for t in ths:
        t.join(args.timeout)
    ok = sum(1 for r in results if r and r["ok"])
    say(f"ALL_DONE {time.time():.3f} ok={ok}/{args.reqs} wall={time.time()-t_start:.1f}s")
    for r in results:
        if not r:
            say(f"REQ ? no-result")
            continue
        if r["ok"]:
            tpot = None
            if (r.get("completion_tokens") is not None and r["completion_tokens"] > 1
                    and r.get("first") and r.get("done")):
                tpot = (r["done"] - r["first"]) / (r["completion_tokens"] - 1)
            say(f"REQ {r['i']} OK finish={r['finish']} chunks={r['chunks']} "
                f"chars={r.get('chars')} md5={r['md5']} "
                f"first={r['first']-t_start:.1f}s done={r['done']-t_start:.1f}s "
                f"prompt_tokens={r.get('prompt_tokens')} cached_tokens={r.get('cached_tokens')} "
                f"completion_tokens={r.get('completion_tokens')} tpot_s={tpot if tpot is None else round(tpot, 4)}")
        else:
            say(f"REQ {r['i']} ERR {r['err']}")
    md5s = {r["md5"] for r in results if r and r["ok"]}
    say(f"MD5_UNIQ {len(md5s)} " + " ".join(sorted(md5s)))
    sys.exit(0 if ok == args.reqs else 1)


if __name__ == "__main__":
    main()
