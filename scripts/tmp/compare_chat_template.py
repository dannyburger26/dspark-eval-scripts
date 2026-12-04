#!/usr/bin/env python3
"""对比「离线」与「在线」两条路径的 chat template token ids 是否一致。

背景：
  离线 offline_tree_bench.py：
    s = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=T)
    llm.generate([s])   # vllm 拿到字符串，直接用 tokenizer 编码
  在线 vllm serve：
    server 端 apply_chat_template(messages, add_generation_prompt=True, chat_template_kwargs={"enable_thinking": T})
    -> 等价 tokenizer.apply_chat_template(messages, tokenize=True, enable_thinking=T)

用法：
  MODEL_PATH=... DATASET_PATH=... NUM=3 ENABLE_THINKING=true python3 scripts/tmp/compare_chat_template.py
"""
import json
import os

MODEL_PATH = os.environ.get(
    "MODEL_PATH",
    "/path/to/target-model-29b",
)
DATASET_PATH = os.environ.get("DATASET_PATH", "/path/to/work/datasets/agent_telechat_en.jsonl")
NUM = int(os.environ.get("NUM", "3"))
ENABLE_THINKING = os.environ.get("ENABLE_THINKING", "true").lower() in ("1", "true")

from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)


def extract_prompt(row):
    for key in ("prompt", "question", "problem", "instruction", "input", "text"):
        if key in row and row[key]:
            v = row[key]
            if isinstance(v, list):
                return json.dumps(v, ensure_ascii=False)
            return str(v)
    return json.dumps(row, ensure_ascii=False)


rows = [json.loads(l) for l in open(DATASET_PATH, encoding="utf-8") if l.strip()][:NUM]

print(f"model: {os.path.basename(MODEL_PATH)}")
print(f"dataset: {DATASET_PATH}  n={len(rows)}  enable_thinking={ENABLE_THINKING}\n")

for i, row in enumerate(rows):
    q = extract_prompt(row)

    # 离线路径：tokenize=False 拿字符串，再分别用两种 add_special_tokens 编码
    s_offline = tok.apply_chat_template(
        [{"role": "user", "content": q}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=ENABLE_THINKING,
    )
    ids_offline_nospecial = tok.encode(s_offline, add_special_tokens=False)
    ids_offline_special = tok.encode(s_offline, add_special_tokens=True)

    # 在线路径：tokenize=True（等价 server 端 chat_template_kwargs）
    ids_online = tok.apply_chat_template(
        [{"role": "user", "content": q}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=ENABLE_THINKING,
    )
    # 有些版本返回 BatchEncoding(dict)，有些返回 list，统一取 input_ids
    if hasattr(ids_online, "input_ids"):
        ids_online = list(ids_online["input_ids"])
    else:
        ids_online = list(ids_online)

    print(f"===== req{i} =====")
    print(f"  prompt: {q[:80]!r}")

    ok_ns = list(ids_offline_nospecial) == list(ids_online)
    ok_s = list(ids_offline_special) == list(ids_online)
    print(f"  离线(string, no special, n={len(ids_offline_nospecial)}) == 在线(n={len(ids_online)}): {ok_ns}")
    print(f"  离线(string, +special,   n={len(ids_offline_special)}) == 在线(n={len(ids_online)}): {ok_s}")

    if not (ok_ns and ok_s):
        for label, ids in (("no_special", ids_offline_nospecial), ("+special", ids_offline_special)):
            if list(ids) != list(ids_online):
                diff = next((j for j, (a, b) in enumerate(zip(ids, ids_online)) if a != b), None)
                print(f"    [{label}] 第一个不同位置: {diff}")
                if diff is not None:
                    print(f"      离线[{diff}:{diff+6}] = {list(ids)[diff:diff+6]}")
                    print(f"      在线[{diff}:{diff+6}] = {list(ids_online)[diff:diff+6]}")
    # 打印模板字符串前 200 字符，便于人眼看 thinking 标签
    print(f"  模板字符串前200: {s_offline[:200]!r}")
    print()