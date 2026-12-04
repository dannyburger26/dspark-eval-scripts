#!/usr/bin/env python3
"""离线 vs 在线：token 序列对比。

固定设定：en 数据集前 NUM 条、think=true、预热用 en 前 WARMUP_N 条、各跑 REPEAT 遍。
记录每条 prompt 的 input_ids + output_text + output_ids。

三个模式：
  MODE=offline  用 vllm.LLM（dspark 投机）跑，输出 ${OUT_PREFIX}_offline_r<r>.json
  MODE=online   用 HTTP 请求 serve 跑，输出 ${OUT_PREFIX}_online_r<r>.json
  MODE=compare  对比这 4 个文件，找分叉

用法示例：
  # ① 离线（先停 serve，避免抢卡）
  MODE=offline OUT_PREFIX=/tmp/toklog REPEAT=2 NUM=10 WARMUP_N=3 \
    MODEL_PATH='/path/to/target-model-29b' \
    DRAFT_PATH='/path/to/drafts/swa' \
    python3 scripts/tmp/dump_token_seq.py

  # ② 在线（serve 已启动）
  MODE=online OUT_PREFIX=/tmp/toklog REPEAT=2 NUM=10 WARMUP_N=3 \
    MODEL_PATH='...29b...final_hf' TARGET=http://127.0.0.1:8010/v1 \
    python3 scripts/tmp/dump_token_seq.py

  # ③ 对比
  MODE=compare OUT_PREFIX=/tmp/toklog python3 scripts/tmp/dump_token_seq.py
"""
import json
import os
import sys

MODE = os.environ.get("MODE", "offline")
OUT_PREFIX = os.environ.get("OUT_PREFIX", "/tmp/toklog")
DATASET_PATH = os.environ.get("DATASET_PATH", "/path/to/work/datasets/agent_telechat_en.jsonl")
NUM = int(os.environ.get("NUM", "10"))
WARMUP_N = int(os.environ.get("WARMUP_N", "3"))
REPEAT = int(os.environ.get("REPEAT", "2"))
ENABLE_THINKING = os.environ.get("ENABLE_THINKING", "true").lower() in ("1", "true")
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "2048"))
MODEL_PATH = os.environ.get("MODEL_PATH", "")
DRAFT_PATH = os.environ.get("DRAFT_PATH", "")
TARGET = os.environ.get("TARGET", "http://127.0.0.1:8010/v1")
TENSOR_PARALLEL_SIZE = int(os.environ.get("TENSOR_PARALLEL_SIZE", "16"))
SERVED_NAME = os.environ.get("SERVED_NAME", "xing4_0")
# prefix caching：1=开（与正式评测一致）；0=关，用于验证「同实例第二遍漂移」根因
ENABLE_PREFIX_CACHING = os.environ.get("ENABLE_PREFIX_CACHING", "1") == "1"

# ---- 环境变量清理 + 设置（与 offline_tree_bench.py 保持一致）----
for _k in ("LOCAL_RANK", "RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
    os.environ.pop(_k, None)
os.environ["ASCEND_RT_VISIBLE_DEVICES"] = os.environ.get(
    "ASCEND_RT_VISIBLE_DEVICES", ",".join(str(i) for i in range(TENSOR_PARALLEL_SIZE))
)
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
os.environ["VLLM_USE_V1"] = "1"
os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"
os.environ["HCCL_INTRA_PCIE_ENABLE"] = "1"
os.environ["HCCL_INTRA_ROCE_ENABLE"] = "0"
os.environ["HCCL_OP_EXPANSION_MODE"] = "AIV"
os.environ["HCCL_BUFFSIZE"] = "1024"
os.environ["VLLM_ASCEND_ENABLE_MLA_HOIST_PROJ"] = "1"
os.environ["VLLM_ASCEND_TREE_KV_COMPACT_GRAPH"] = "1"
os.environ["VLLM_ASCEND_TREE_DEBUG"] = "0"
os.environ["VLLM_ASCEND_TREE_MASK_MODE"] = os.environ.get("VLLM_ASCEND_TREE_MASK_MODE", "0")
os.environ["CPU_AFFINITY_CONF"] = "0"
os.environ["OMP_PROC_BIND"] = "false"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["TASK_QUEUE_ENABLE"] = "0"
os.environ["PYTORCH_NPU_ALLOC_CONF"] = "expandable_segments:True"
os.environ["HCCL_DETERMINISTIC"] = "true"
os.environ["LCCL_DETERMINISTIC"] = "1"
os.environ["ATB_MATMUL_SHUFFLE_K_ENABLE"] = "0"
os.environ["CLOSE_MATMUL_K_SHIFT"] = "1"


def load_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)


def extract_prompt(row):
    for key in ("prompt", "question", "problem", "instruction", "input", "text"):
        if key in row and row[key]:
            v = row[key]
            if isinstance(v, list):
                return json.dumps(v, ensure_ascii=False)
            return str(v)
    return json.dumps(row, ensure_ascii=False)


def read_prompts():
    rows = [json.loads(l) for l in open(DATASET_PATH, encoding="utf-8") if l.strip()][:NUM]
    return [extract_prompt(r) for r in rows]


def apply_template(tok, q):
    messages = [{"role": "user", "content": q}]
    s = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=ENABLE_THINKING)
    ids = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=ENABLE_THINKING)
    if hasattr(ids, "input_ids"):
        ids = list(ids["input_ids"])
    else:
        ids = list(ids)
    return messages, s, ids


def dump(mode, repeat, records):
    path = f"{OUT_PREFIX}_{mode}_r{repeat}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"mode": mode, "repeat": repeat, "records": records}, f, ensure_ascii=False, indent=2)
    print(f"[{mode} r{repeat}] -> {path}  ({len(records)} 条)")


def run_offline():
    from vllm import LLM, SamplingParams
    tok = load_tokenizer()
    prompts = read_prompts()
    templated = [apply_template(tok, q) for q in prompts]  # (messages, s, ids)

    llm = LLM(
        model=MODEL_PATH,
        data_parallel_size=1,
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        max_num_seqs=1,
        max_model_len=int(os.environ.get("MAX_MODEL_LEN", "262144")),
        max_num_batched_tokens=8192,
        gpu_memory_utilization=0.85,
        trust_remote_code=True,
        enable_prefix_caching=ENABLE_PREFIX_CACHING,
        enforce_eager=False,
        speculative_config={"num_speculative_tokens": 7, "method": "dspark", "model": DRAFT_PATH},
        additional_config={"tree_spec_config": {"enabled": False}, "enable_cpu_binding": True},
        compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [7, 8, 12, 13, 15, 16]},
    )
    sampling = SamplingParams(temperature=0.0, top_p=1.0, top_k=0, max_tokens=MAX_TOKENS)

    # 预热：en 前 WARMUP_N 条
    print(f"[offline] warmup 前{WARMUP_N}条 ...")
    llm.generate([t[1] for t in templated[:WARMUP_N]], sampling)

    for r in range(1, REPEAT + 1):
        records = []
        for i, (messages, s, ids) in enumerate(templated):
            out = llm.generate([s], sampling)[0]
            text = out.outputs[0].text
            out_ids = list(out.outputs[0].token_ids)
            records.append({
                "idx": i,
                "input_ids": ids,
                "output_text": text,
                "output_ids": out_ids,
                # vLLM 真实生成的 token id（含 <think> 等特殊 token）
                "output_ids_source": "vllm_token_ids",
            })
            print(f"  r{r}  req{i}  output_n={len(out_ids)}")
        dump("offline", r, records)


def run_online():
    import requests
    tok = load_tokenizer()
    prompts = read_prompts()
    templated = [apply_template(tok, q) for q in prompts]

    def _post(q):
        """返回 (content 文本, 逐 token 字符串列表或 None, 逐 token logprob 列表或 None)。"""
        r = requests.post(
            f"{TARGET}/chat/completions",
            json={
                "model": SERVED_NAME,
                "messages": [{"role": "user", "content": q}],
                "max_tokens": MAX_TOKENS,
                "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": ENABLE_THINKING},
                "logprobs": True,
            },
            timeout=3600,
        )
        r.raise_for_status()
        choice = r.json()["choices"][0]
        text = choice["message"]["content"]
        lp = (choice.get("logprobs") or {}).get("content") or []
        tok_strs = [e.get("token") for e in lp] if lp else None
        tok_lps = [e.get("logprob") for e in lp] if lp else None
        return text, tok_strs, tok_lps

    # 预热：en 前 WARMUP_N 条
    print(f"[online] warmup 前{WARMUP_N}条 ...")
    for q in prompts[:WARMUP_N]:
        _post(q)

    for r in range(1, REPEAT + 1):
        records = []
        for i, (messages, s, ids) in enumerate(templated):
            text, tok_strs, tok_lps = _post(prompts[i])
            # ⚠️ 服务端只回文本，不回真实 token id；这里的 ids 是把文本重新 tokenize 得到的，
            #    与离线 vllm 的 output_ids **不可比**（特殊 token 切分/丢弃不同）。
            out_ids = list(tok.encode(text, add_special_tokens=False))
            records.append({
                "idx": i,
                "input_ids": ids,
                "output_text": text,
                "output_ids": out_ids,
                "output_ids_source": "reencode_from_text",
                # 服务端 logprobs 里逐 token 的字符串与 logprob（同模式内可用来定位分叉）
                "output_token_strs": tok_strs,
                "output_token_logprobs": tok_lps,
            })
            print(f"  r{r}  req{i}  output_n={len(out_ids)}  logprobs={'有' if tok_strs else '无'}")
        dump("online", r, records)


def _first_diff(a, b):
    for j in range(min(len(a), len(b))):
        if a[j] != b[j]:
            return j
    if len(a) != len(b):
        return min(len(a), len(b))
    return None


def _text_diff(a, b):
    """返回 (pos, snippetA, snippetB)；文本完全一致返回 None。"""
    ta, tb = a.get("output_text") or "", b.get("output_text") or ""
    n = min(len(ta), len(tb))
    for j in range(n):
        if ta[j] != tb[j]:
            lo, hi = max(0, j - 30), j + 30
            return j, ta[lo:hi], tb[lo:hi]
    if len(ta) != len(tb):
        lo, hi = max(0, n - 30), n + 30
        return n, ta[lo:hi], tb[lo:hi]
    return None


def _report(a, b, name_a="A", name_b="B"):
    """同来源才比 token id；文本始终比。"""
    src_a = a.get("output_ids_source", "unknown")
    src_b = b.get("output_ids_source", "unknown")
    ida, idb = a.get("output_ids") or [], b.get("output_ids") or []
    same_src = src_a == src_b

    d = _first_diff(ida, idb) if same_src else None
    if not same_src:
        tok_flag = f"不可比(来源 {src_a} vs {src_b})"
    else:
        tok_flag = "一致" if d is None else f"first_diff@{d}"

    td = _text_diff(a, b)
    text_flag = "一致" if td is None else f"diff@char{td[0]}"
    print(f"  req{a['idx']}: token={tok_flag}  (n={len(ida)} vs {len(idb)})"
          f"  text={text_flag}  (len={len(a.get('output_text') or '')} vs {len(b.get('output_text') or '')})")

    if d is not None:
        lo, hi = max(0, d - 3), d + 4
        print(f"    {name_a}[{lo}:{hi}] = {ida[lo:hi]}")
        print(f"    {name_b}[{lo}:{hi}] = {idb[lo:hi]}")
    if td is not None:
        print(f"    {name_a} text ...{td[1]!r}")
        print(f"    {name_b} text ...{td[2]!r}")


def run_compare():
    def load(mode, r):
        return json.load(open(f"{OUT_PREFIX}_{mode}_r{r}.json", encoding="utf-8"))["records"]

    off1, off2 = load("offline", 1), load("offline", 2)
    on1, on2 = load("online", 1), load("online", 2)

    print("=" * 60)
    print(f"① 离线 r1 vs r2 复现性（{len(off1)} 条）")
    for a, b in zip(off1, off2):
        _report(a, b, "off_r1", "off_r2")

    print("=" * 60)
    print(f"② 在线 r1 vs r2 复现性（{len(on1)} 条）")
    for a, b in zip(on1, on2):
        _report(a, b, "on_r1", "on_r2")

    print("=" * 60)
    print("③ 离线 r1 vs 在线 r1（跨模式：token id 来源不同，只看 text）")
    for a, b in zip(off1, on1):
        _report(a, b, "offline", "online")


def run_compare2():
    fa, fb = os.environ["FILE_A"], os.environ["FILE_B"]
    a = json.load(open(fa, encoding="utf-8"))["records"]
    b = json.load(open(fb, encoding="utf-8"))["records"]
    print(f"对比: {fa}  vs  {fb}")
    for x, y in zip(a, b):
        _report(x, y, "A", "B")


if __name__ == "__main__":
    if MODE == "offline":
        run_offline()
    elif MODE == "online":
        run_online()
    elif MODE == "compare":
        run_compare()
    elif MODE == "compare2":
        run_compare2()
    else:
        print(f"未知 MODE: {MODE}")
        sys.exit(1)