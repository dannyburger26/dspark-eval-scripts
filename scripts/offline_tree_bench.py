#!/usr/bin/env python3
"""离线 tree 投机评测：直接 LLM() 加载 + generate + math-verify 判分 + 读内置 metrics。

参考 start_treedspark.sh 的 tree 配置 + vllm-tools/offline_test.py 的离线评测框架。

和 bench.sh 的区别：
  - 离线（不起 API server、不用 curl、不用 evalscope）
  - math-verify 数学判分（能拿 gsm8k 正确率，之前 general_qa 拿不到）
  - AL / per-position 从 vllm 内置 metrics 读（不用 grep 日志）

用法:
    python3 offline_tree_bench.py                       # 默认 gsm8k 300 题 budget16 topk4
    BUDGET=16 TOPK=4 NUM_PROMPTS=300 python3 offline_tree_bench.py
"""
import os

# ---- env（必须在 import vllm 之前，对应 start_treedspark.sh）----
# 清除被之前 TP 任务污染的 dist-env（LOCAL_RANK/RANK/... 可能是 "0,1,...,15" 多值串，
# 会让 vllm int() 解析崩溃；start_treedspark.sh 用 `env -u` 清，这里用 pop 等价处理）
for _k in ("LOCAL_RANK", "RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
    os.environ.pop(_k, None)

TENSOR_PARALLEL_SIZE = int(os.environ.get("TENSOR_PARALLEL_SIZE", "4"))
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
# 树 verify mask 模式：0=defaultMask(矩形 [B,Q,KV]，现状)；9=CANN treeMask(方阵 [B,Q,Q]，实验)。
os.environ["VLLM_ASCEND_TREE_MASK_MODE"] = os.environ.get("VLLM_ASCEND_TREE_MASK_MODE", "0")
os.environ["CPU_AFFINITY_CONF"] = "0"   # 0=不绑定 CPU 亲和（原 "2" 在部分机器上 NUMA 不匹配会拖慢/报错）
os.environ["OMP_PROC_BIND"] = "false"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["TASK_QUEUE_ENABLE"] = "0"
os.environ["PYTORCH_NPU_ALLOC_CONF"] = "expandable_segments:True"

# bench 模式锁确定性（AL 可复现）。口径由 DETERMINISM 决定：
#   strict4（默认）= HCCL + LCCL + 关掉 matmul K shuffle/shift（4 个变量，2026-12-04 起的统一口径）
#   legacy         = 仅 HCCL_DETERMINISTIC=strict（历史基线口径，如 gsm8k MageTree AL=8.102）
# 两者数值不同（gsm8k 500 题：8.291 vs 8.102），跨口径不可直接比，报告里必须注明。
# profile 模式不锁：要测真实算子时延（锁确定性有几个 % 的通信/计算性能损失）。
DETERMINISM = os.environ.get("DETERMINISM", "strict4").strip().lower()
if os.environ.get("MODE", "bench") == "bench":
    if DETERMINISM == "legacy":
        os.environ["HCCL_DETERMINISTIC"] = "strict"
        for _k in ("LCCL_DETERMINISTIC", "ATB_MATMUL_SHUFFLE_K_ENABLE", "CLOSE_MATMUL_K_SHIFT"):
            os.environ.pop(_k, None)   # 清掉继承来的值，确保是纯 legacy 口径
    else:
        os.environ["HCCL_DETERMINISTIC"] = "true"
        os.environ["LCCL_DETERMINISTIC"] = "1"
        os.environ["ATB_MATMUL_SHUFFLE_K_ENABLE"] = "0"
        os.environ["CLOSE_MATMUL_K_SHIFT"] = "1"

import json
import hashlib
import math
import re
import sys
import time

# math-verify 离线安装（site-packages 只读，wheel 手动解压到 /path/to/work/math_verify_pkg）
sys.path.insert(0, "/path/to/work/math_verify_pkg")

from vllm import LLM, SamplingParams
from vllm.sampling_params import RequestOutputKind
from vllm.tokenizers import get_tokenizer
from vllm.v1.metrics.reader import Counter, Vector

# =====================================================================
# 配置（对应 start_treedspark.sh）
# =====================================================================
MODEL_PATH = os.environ.get(
    "MODEL_PATH",
    "/path/to/target-model-29b",
)
SPEC_MODE = os.environ.get("SPEC_MODE", "tree")  # tree = beam 树, linear = 纯链式 dspark（无树）
# b15 = 树专用草稿（默认）；0916_8_8 = 树/线性通用草稿
# 注意：树和线性现在统一用 b15（如需线性用 0916，用 DRAFT_PATH 环境变量覆盖）
DRAFT_0916 = "/path/to/drafts/0916"
DRAFT_B15 = "/path/to/drafts/b15"
DRAFT_PATH = os.environ.get("DRAFT_PATH", DRAFT_B15)

NUM_SPEC = int(os.environ.get("NUM_SPEC", "15"))       # draft depth（b15 草稿 = 15）
BUDGET = int(os.environ.get("BUDGET", "16"))
TOPK = int(os.environ.get("TOPK", "4"))
METHOD = os.environ.get("METHOD", "best_first")   # best_first = MegaTree 全局 best-first（默认）；beam = 逐层 beam
# 默认开 thinking（对齐 11-27 记录口径）；要关则 ENABLE_THINKING=false
ENABLE_THINKING = os.environ.get("ENABLE_THINKING", "true").lower() in ("1", "true")

DATASET_DIR = os.environ.get("DATASET_DIR", "/path/to/work/vllm-tools/datasets")
DATASET_NAME = os.environ.get("DATASET_NAME", "gsm8k")
DATASET_PATH = os.path.join(DATASET_DIR, f"{DATASET_NAME}.jsonl")
NUM_PROMPTS = int(os.environ.get("NUM_PROMPTS", "300"))
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "2048"))   # bench 生成上限；对齐在线时按需调大（如 4096）
MAX_MODEL_LEN = int(os.environ.get("MAX_MODEL_LEN", "131072"))   # 上下文上限；256k 模型设 262144
RESULTS_DIR = os.environ.get("RESULTS_DIR", "./offline_results")
# prefix caching：0=关(默认，保证可复现)；1=开。缓存命中会走不同的注意力计算路径，
# 是「同实例第二遍漂移」的主要来源，评测口径上统一关掉。
ENABLE_PREFIX_CACHING = os.environ.get("ENABLE_PREFIX_CACHING", "0") == "1"

# ---- batch（并发）口径 ----
# MAX_NUM_SEQS = 调度器同时在跑的请求数上限，也就是 batch 大小。
#   1（默认）= 单请求串行，bit 级可复现，是 AL 的权威口径；
#   >1       = 饱和连续批处理（离线一次性提交全部 prompt，队列常满），
#              AL 会低于 batch=1、且不再 bit 级可复现 → 属新口径，不能与 batch=1 的数混比。
MAX_NUM_SEQS = int(os.environ.get("MAX_NUM_SEQS", "1"))
MAX_NUM_BATCHED_TOKENS = int(os.environ.get("MAX_NUM_BATCHED_TOKENS", "8192"))
# BATCH_SUBMIT=1：每批 MAX_NUM_SEQS 条提交、跑完再提交下一批（等价于在线「客户端并发 = batch」）。
#   好处：单请求延迟不含排队、跨批 prefill 不交错（更接近"纯 batch=N"）；代价：批间有空转，吞吐偏低。
#   0（默认）= 一次性提交全部 prompt（饱和吞吐）。
BATCH_SUBMIT = os.environ.get("BATCH_SUBMIT", "0") == "1"
# 显式覆盖 cudagraph 捕获尺寸，如 "7,8,12,13,15,16,32,64"；留空=按 SPEC_MODE 自动推导。
CUDAGRAPH_SIZES_OVERRIDE = os.environ.get("CUDAGRAPH_SIZES_OVERRIDE", "").strip()

# 两个独立功能（参考 scripts/bench.sh 的 bench / profile 分离）：
#   MODE=bench    默认：跑 AL + 正确率（不 profile）
#   MODE=profile  单独：warmup 后 profile 单请求（固定 prompt + max_tokens），拿 kernel_details.csv
MODE = os.environ.get("MODE", "bench")
PROFILER_DIR = os.environ.get("PROFILER_DIR", "./offline_profiler")
PROFILE_PROMPT = os.environ.get(
    "PROFILE_PROMPT",
    "Please write a detailed paragraph of about 200 words on the history of "
    "artificial intelligence.",
)
PROFILE_MAX_TOKENS = int(os.environ.get("PROFILE_MAX_TOKENS", "256"))  # ~47 decode 步，阶段 median 够稳
# profile 的 batch 与形状控制。形状固定三要素：
#   ① PROFILE_BATCH 条相同 prompt（输入等长）
#   ② PROFILE_EQUAL_LEN=1 → ignore_eos + min_tokens=max_tokens（输出等长，N 条同时结束）
#   ③ MAX_NUM_SEQS >= PROFILE_BATCH（真 batch=N，下面会自动抬到 PROFILE_BATCH）
# batch>1 时 ② 默认自动打开；否则 4 条陆续结束 → 形状不固定，阶段 median 失真。
PROFILE_BATCH = int(os.environ.get("PROFILE_BATCH", "1"))
PROFILE_EQUAL_LEN = os.environ.get(
    "PROFILE_EQUAL_LEN", "1" if PROFILE_BATCH > 1 else "0"
) == "1"
PROFILE_REPEAT = int(os.environ.get("PROFILE_REPEAT", "1"))   # 同一次启动内 profile 多遍（省掉重复起服务）
if MODE == "profile" and PROFILE_BATCH > MAX_NUM_SEQS:
    print(f"[profile] MAX_NUM_SEQS {MAX_NUM_SEQS} → {PROFILE_BATCH}（profile 需要真 batch={PROFILE_BATCH}）")
    MAX_NUM_SEQS = PROFILE_BATCH

def _cudagraph_sizes(spec_mode: str, num_spec: int, budget: int, max_num_seqs: int, override: str) -> list[int]:
    """cudagraph 捕获尺寸（每步 token 数）：tree 用大列表、linear 用小列表（对应 start_treedspark.sh）。

    max_num_seqs<=1 时原样返回历史列表（保证既有基线口径完全不变）；
    max_num_seqs>1 时补上 k*(每请求每步 token 数) 的 decode 形状 —— 否则 batch>1 的步子不在
    捕获列表里会退回 eager（吞吐偏低，AL 不受影响）。override 非空则直接用它。
    """
    if override:
        return sorted({int(x) for x in override.replace(",", " ").split() if x.strip()})
    if spec_mode == "linear":
        # draft=num_spec, verify=1+num_spec；后缀 12/13/15/16 覆盖 prefill capture
        base = [num_spec, num_spec + 1, 12, 13, 15, 16]
        per_req = num_spec + 1
    else:
        base = [7, 8, 11, 12, 13, 15, 16, 17, 19, 21, 23, 25, 27, 29, 31, 33,
                66, 99, 132, 165, 198, 264, 396, 462, 528]
        per_req = budget + 1
    if max_num_seqs <= 1:
        return list(base)
    return sorted(set(base) | {k * per_req for k in range(2, max_num_seqs + 1)})


CUDAGRAPH_SIZES = _cudagraph_sizes(SPEC_MODE, NUM_SPEC, BUDGET, MAX_NUM_SEQS, CUDAGRAPH_SIZES_OVERRIDE)

_BOXED_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."


# =====================================================================
# 通用 prompt 提取（支持多种数据集字段）
# =====================================================================
PROMPT_FIELD = os.environ.get("PROMPT_FIELD", "").strip()   # 显式指定取哪个字段；turns 会按轮次解析
PROMPT_TURNS_MODE = os.environ.get("PROMPT_TURNS_MODE", "first").strip().lower()  # first | join | json


def _turn_text(t) -> str:
    if isinstance(t, dict):
        return str(t.get("content") or t.get("text") or json.dumps(t, ensure_ascii=False))
    return str(t)


def _render_turns(v) -> str:
    """turns 字段 → prompt 文本。bench 每行只做一次 generate，所以多轮默认只取首轮。"""
    if not isinstance(v, list) or not v:
        return json.dumps(v, ensure_ascii=False) if isinstance(v, list) else str(v)
    if PROMPT_TURNS_MODE == "json":
        return json.dumps(v, ensure_ascii=False)
    parts = [_turn_text(t) for t in v]
    if PROMPT_TURNS_MODE == "join" or len(parts) == 1:
        return "\n".join(parts)
    return parts[0]          # first：多轮只取首轮


_KNOWN_KEYS = ("prompt", "question", "problem", "instruction", "input", "text", "turns")


def _prompt_source(row: dict) -> str:
    """这一行的 prompt 取自哪个字段（用于打印来源分布 / 告警）。"""
    if PROMPT_FIELD == "json_row":
        return "json_row"
    if PROMPT_FIELD:
        return PROMPT_FIELD if PROMPT_FIELD in row else "missing"
    for key in _KNOWN_KEYS:
        if key in row and row[key]:
            return key
    return "json_row"


def _extract_prompt(row: dict) -> str:
    if PROMPT_FIELD == "json_row":          # 复现历史口径：整行 JSON
        return json.dumps(row, ensure_ascii=False)
    if PROMPT_FIELD:
        if PROMPT_FIELD not in row:
            raise SystemExit(f"PROMPT_FIELD={PROMPT_FIELD} 但该行没有这个字段: {list(row)}")
        v = row[PROMPT_FIELD]
        return _render_turns(v) if PROMPT_FIELD == "turns" else (
            json.dumps(v, ensure_ascii=False) if isinstance(v, list) else str(v))
    for key in _KNOWN_KEYS:
        if key in row and row[key]:
            v = row[key]
            if key == "turns":
                return _render_turns(v)
            if isinstance(v, list):  # mt-bench 等
                return json.dumps(v, ensure_ascii=False)
            return str(v)
    # 没有任何可用字段 → 整行 JSON（会在日志里告警）
    return json.dumps(row, ensure_ascii=False)


# =====================================================================
# math-verify 判分（gsm8k，从 offline_test.py 简化）
# =====================================================================
def gsm8k_gold(row: dict) -> str:
    return str(row["answer"]).rsplit("####", 1)[-1].strip()


def _require_math_verify():
    from importlib.metadata import PackageNotFoundError, version
    try:
        if version("math-verify") == "0.9.0":
            import math_verify
            return math_verify
    except (ImportError, PackageNotFoundError):
        pass
    raise RuntimeError(
        "gsm8k 判分需要 math-verify 0.9.0：pip install 'math-verify[antlr4_13_2]==0.9.0'"
    )


_DIGIT_GROUP_SPACING = re.compile(r"(?<=\d)\\[,;: ](?=\d{3}\b)")
_CURRENCY = r"(?:[₹€£¥]|\bRs\.?|\bINR)"
_CURRENCY_PREFIX = re.compile(rf"(?:\\text\{{\s*{_CURRENCY}\s*\}}|{_CURRENCY})\s?(?=\d)")
_SCIENTIFIC_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)[eE][+-]?[0-9]+")


def _parse_math(text: str, *, fragment: bool) -> tuple[list, str]:
    math_verify = _require_math_verify()
    text = text.strip()
    if not text:
        return [], ""
    text = _CURRENCY_PREFIX.sub("", _DIGIT_GROUP_SPACING.sub("", text))

    original = text
    scientific_literal = _SCIENTIFIC_NUMBER.fullmatch(text)
    if scientific_literal:
        text = "$" + text.replace("e", "E") + "$"
    if fragment and not text.startswith(("$", r"\(", r"\[", r"\boxed", r"\fbox")):
        text = "$" + text + "$"

    result = math_verify.parse(
        text,
        extraction_config=[
            math_verify.LatexExtractionConfig(boxed_match_priority=0),
            math_verify.ExprExtractionConfig(),
        ],
        fallback_mode="first_match",
        extraction_mode="first_match",
    )
    objects = [item for item in result if not isinstance(item, str)]
    display = next((item for item in result if isinstance(item, str)), "")
    if objects and "e" in display and _SCIENTIFIC_NUMBER.fullmatch(display):
        canonical = math_verify.parse(
            "$" + display.replace("e", "E") + "$",
            extraction_config=[math_verify.LatexExtractionConfig()],
            fallback_mode="first_match",
            extraction_mode="first_match",
        )
        objects = [item for item in canonical if not isinstance(item, str)]
    if scientific_literal:
        display = original

    if len(objects) == 1 and "%" not in display:
        from math_verify.grader import get_pct_val
        if get_pct_val(objects[0]) is not None:
            display += "%"
    return objects, display


def extract_math_answer(text: str) -> str:
    return _parse_math(text, fragment=False)[1]


def _match_math(pred, gold) -> bool:
    references, _ = _parse_math(str(gold), fragment=True)
    if not references:
        raise ValueError(f"Invalid mathematical reference: {gold!r}")
    predictions, _ = _parse_math(pred or "", fragment=True)
    if not predictions:
        return False
    return _require_math_verify().verify(
        references,
        predictions,
        strict=True,
        float_rounding=6,
        numeric_precision=15,
        allow_set_relation_comp=False,
    )


# =====================================================================
# metrics 读取（AL / per-position，从 vllm 内置 metrics）
# =====================================================================
def collect_spec_counts(metrics, num_spec: int) -> dict:
    """读累计 count（num_drafts / num_accepted / per_pos 接受次数），不分母。"""
    num_drafts = 0
    num_accepted = 0
    acceptance = [0] * num_spec
    for m in metrics:
        if m.name == "vllm:spec_decode_num_drafts" and isinstance(m, Counter):
            num_drafts += m.value
        elif m.name == "vllm:spec_decode_num_accepted_tokens" and isinstance(m, Counter):
            num_accepted += m.value
        elif m.name == "vllm:spec_decode_num_accepted_tokens_per_pos" and isinstance(m, Vector):
            for i, v in enumerate(m.values):
                if i < len(acceptance):
                    acceptance[i] += v
    return {"num_drafts": num_drafts, "num_accepted": num_accepted, "acceptance": acceptance}


def subtract_counts(after: dict, before: dict) -> dict:
    """减掉 warmup 阶段的累计 count。"""
    return {
        "num_drafts": after["num_drafts"] - before["num_drafts"],
        "num_accepted": after["num_accepted"] - before["num_accepted"],
        "acceptance": [a - b for a, b in zip(after["acceptance"], before["acceptance"])],
    }


def compute_spec(c: dict) -> dict | None:
    if c["num_drafts"] <= 0:
        return None
    return {
        "num_drafts": c["num_drafts"],
        "num_accepted": c["num_accepted"],
        "acceptance_length": 1.0 + c["num_accepted"] / c["num_drafts"],
        "per_pos": [round(a / c["num_drafts"], 3) for a in c["acceptance"]],
    }


def find_kernel_details(profiler_dir: str) -> str | None:
    """在 profiler_dir 下递归找最新的 kernel_details.csv（Ascend 算子级 trace）。"""
    import glob
    matches = sorted(
        glob.glob(os.path.join(profiler_dir, "**", "kernel_details.csv"), recursive=True),
        key=os.path.getmtime,
        reverse=True,
    )
    return matches[0] if matches else None


def _run_profile(llm) -> int:
    """profile 模式：warmup 后 profile **固定形状**的 decode 稳态，供 parse_stage_timing.py 取各阶段 median。

    与 bench（AL/正确率）完全独立，不共用数据集；只用固定 prompt + 固定 max_tokens。
    形状固定靠：N 条相同 prompt + ignore_eos/min_tokens（等长输出）+ MAX_NUM_SEQS>=N。
    同一次启动内可 profile 多遍（PROFILE_REPEAT），省掉重复起服务。

    关键：离线 LLM() 的 torch profiler 需手动 start_profile/stop_profile 触发，
    且 kernel_details.csv 要 analyse() 从 *_ascend_pt 原始 trace 生成。
    """
    import glob
    import shutil

    batch = PROFILE_BATCH
    prompts = [PROFILE_PROMPT] * batch

    warmup_sampling = SamplingParams(
        output_kind=RequestOutputKind.FINAL_ONLY,
        temperature=0.0,
        top_p=1.0,
        top_k=0,
        max_tokens=128,
    )
    print(f"WARMUP (profile, 5x batch={batch} fixed prompt) ...")
    for _ in range(5):
        llm.generate(prompts, warmup_sampling)
    print("WARMUP DONE")

    extra = {"ignore_eos": True, "min_tokens": PROFILE_MAX_TOKENS} if PROFILE_EQUAL_LEN else {}
    sampling = SamplingParams(
        output_kind=RequestOutputKind.FINAL_ONLY,
        temperature=0.0,
        top_p=1.0,
        top_k=0,
        max_tokens=PROFILE_MAX_TOKENS,
        **extra,
    )

    # 采集前清空旧数据，避免匹配到上一组的 kernel_details.csv
    if os.path.isdir(PROFILER_DIR):
        for name in os.listdir(PROFILER_DIR):
            p = os.path.join(PROFILER_DIR, name)
            if os.path.isdir(p):
                shutil.rmtree(p, ignore_errors=True)

    per_req = (BUDGET + 1) if SPEC_MODE == "tree" else (NUM_SPEC + 1)
    print(f"PROFILE start -> batch={batch} max_tokens={PROFILE_MAX_TOKENS} "
          f"equal_len={int(PROFILE_EQUAL_LEN)} repeat={PROFILE_REPEAT}；"
          f"每步 token 数={batch}×{per_req}={batch * per_req}（cudagraph sizes={CUDAGRAPH_SIZES}）")

    csv_paths: list[str] = []
    seen: set[str] = set()
    for r in range(1, PROFILE_REPEAT + 1):
        llm.start_profile()
        llm.generate(prompts, sampling)
        llm.stop_profile()
        print(f"PROFILE stop (pass {r}/{PROFILE_REPEAT})，等待 flush ...")
        time.sleep(3)
        rank0 = None
        for _ in range(20):
            dirs = [d for d in sorted(glob.glob(os.path.join(PROFILER_DIR, "*_ascend_pt")),
                                      key=os.path.getmtime, reverse=True) if d not in seen]
            if dirs:
                rank0 = next((d for d in dirs if "_rank0_" in os.path.basename(d)), dirs[0])
                break
            time.sleep(2)
        if rank0 is None:
            print(f"[WARN] pass {r}: 未找到新的 *_ascend_pt 目录（profiler_dir={PROFILER_DIR}）")
            continue
        seen.add(rank0)
        print(f"pass {r} rank0 目录: {rank0}")
        print("analyse（生成 kernel_details.csv，约 40s）...")
        try:
            from torch_npu.profiler.profiler import analyse
            analyse(rank0)
        except Exception as e:
            print(f"[WARN] pass {r}: analyse 失败: {e}")
            continue
        csv_path = os.path.join(rank0, "ASCEND_PROFILER_OUTPUT", "kernel_details.csv")
        if not os.path.exists(csv_path):
            csv_path = find_kernel_details(rank0) or find_kernel_details(PROFILER_DIR)
        if csv_path and os.path.exists(csv_path):
            csv_paths.append(csv_path)
            print(f"pass {r} kernel_details.csv: {csv_path}")
        else:
            print(f"[WARN] pass {r}: 未找到 kernel_details.csv")

    print("\n========== Profiling ==========")
    if not csv_paths:
        print(f"[WARN] 没有任何 kernel_details.csv（profiler_dir={PROFILER_DIR}）")
        return 1
    manifest = os.path.join(PROFILER_DIR, "csv_list.txt")
    with open(manifest, "w", encoding="utf-8") as f:
        f.write("\n".join(csv_paths) + "\n")
    print(f"CSV 清单: {manifest}（{len(csv_paths)} 遍）")
    print(f"解析阶段时延: python3 scripts/parse_stage_timing.py <csv> "
          f"--num-spec {NUM_SPEC} --budget {BUDGET} --batch {batch} --skip-steps 5")
    print("口径: ms/step(batch=N) = 阶段合计；ms/step(单请求等效) = 合计 / N；ms/token = 单请求等效 / AL")
    return 0


def _percentile(vals: list[float], q: float) -> float | None:
    """线性插值分位数（q ∈ [0,1]）；空列表返回 None。"""
    if not vals:
        return None
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    pos = q * (len(s) - 1)
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


# ---- 单请求延迟：多来源 + 自诊断 ----
# 来源优先级：① RequestOutput.metrics（逐请求，最准）② llm.get_metrics() 的延迟直方图
#            ③ 聚合推导（ms/token 与等效 TPOT，永远可得）
# LATENCY_DEBUG=1 会打印 metrics 的真实类型/字段名与直方图结构，用来适配不同 vllm 版本。
_LAT_DEBUG = os.environ.get("LATENCY_DEBUG", "0") == "1"
# 实测（v0.26.0 / RequestStateStats）字段名是 *_ts，不是 *_time；两种都兼容。
# ⚠️ 时基不同：arrival_time 是 epoch 秒，而 queued_ts / scheduled_ts / first_token_ts /
#    last_token_ts 是单调时钟 → 绝不能把 arrival_time 和 *_ts 相减（会得到 -1.78e9 这种垃圾值）。
#    所以 TTFT 优先用 vLLM 自己算好的 first_token_latency，退而用 first_token_ts - queued_ts；
#    E2E = TTFT + (last_token_ts - first_token_ts) 重构，不直接用 arrival_time。
_LAT_FIELDS = {
    "arrival": ("arrival_time",),
    "queued": ("queued_ts",),
    "scheduled": ("scheduled_ts", "first_scheduled_time"),
    "first": ("first_token_ts", "first_token_time"),
    "last": ("last_token_ts", "last_token_time", "finished_time"),
    "ntok": ("num_generation_tokens",),
    "corrupted": ("is_corrupted",),
}
_SANITY_MAX_S = 86400.0   # 超过一天就说明两个时间戳不在同一时基，丢弃


def _sane(v) -> bool:
    return v is not None and -1e-6 <= v <= _SANITY_MAX_S
_HIST_PATTERNS = {
    "ttft": ("time_to_first_token",),
    "tpot": ("time_per_output_token",),
    "e2e": ("e2e_request_latency",),
}


def _mfield(m, names):
    """从 metrics（对象或 dict）取字段，兼容不同 vllm 版本的字段名。"""
    for n in names:
        v = m.get(n) if isinstance(m, dict) else getattr(m, n, None)
        if v is not None:
            return v
    return None


def _latency_stats(outputs) -> dict | None:
    """从 RequestOutput.metrics 汇总单请求延迟（秒）；拿不到返回 None。

    TTFT = first_token_time - arrival_time（BATCH_SUBMIT=0 时含排队等待）
    TPOT = (last_token_time - first_token_time) / (num_generation_tokens - 1)
    E2E  = last_token_time - arrival_time
    """
    ttft: list[float] = []          # 含排队：first_token_latency，或 first_token_ts - queued_ts
    ttft_sched: list[float] = []    # 调度后纯服务：first_token_ts - scheduled_ts
    queue_wait: list[float] = []    # 排队等待：scheduled_ts - queued_ts
    tpot: list[float] = []
    e2e: list[float] = []           # TTFT + (last_token_ts - first_token_ts)
    debug_done = False
    n_with_metrics = 0
    n_corrupted = 0
    for o in outputs:
        m = getattr(o, "metrics", None)
        if m is None:
            continue
        n_with_metrics += 1
        vals = {k: _mfield(m, names) for k, names in _LAT_FIELDS.items()}
        if _LAT_DEBUG and not debug_done:
            debug_done = True
            if isinstance(m, dict):
                fields = list(m.keys())
            elif hasattr(m, "__dict__"):
                fields = list(vars(m).keys())
            else:
                fields = [k for k in dir(m) if not k.startswith("_")]
            print(f"[lat-debug] metrics type={type(m).__name__} fields={fields} "
                  f"取到={ {k: (v is not None) for k, v in vals.items()} }", flush=True)
        if vals["corrupted"] is True:
            n_corrupted += 1
            continue
        first, last, ntok = vals["first"], vals["last"], vals["ntok"]
        sched, queued = vals["scheduled"], vals["queued"]
        if first is None or last is None or last < first:
            continue
        if _LAT_DEBUG and not debug_done:
            print(f"[lat-debug] 样例时基: arrival_time={vals['arrival']} queued_ts={queued} "
                  f"scheduled_ts={sched} first_token_ts={first} last_token_ts={last} "
                  f"first_token_latency={_mfield(m, ('first_token_latency',))}", flush=True)

        # TTFT（含排队）：优先 vLLM 算好的 first_token_latency；否则 first - queued（同为单调时钟）
        ttft_v = _mfield(m, ("first_token_latency",))
        if not _sane(ttft_v):
            ttft_v = (first - queued) if (queued is not None and _sane(first - queued)) else None
        if ttft_v is not None:
            ttft.append(ttft_v)
        if sched is not None and _sane(first - sched):
            ttft_sched.append(first - sched)
        if sched is not None and queued is not None and _sane(sched - queued):
            queue_wait.append(sched - queued)
        decode = last - first
        if ttft_v is not None and _sane(ttft_v + decode):
            e2e.append(ttft_v + decode)
        if ntok and ntok > 1 and _sane(decode / (ntok - 1)):
            tpot.append(decode / (ntok - 1))
    if _LAT_DEBUG:
        print(f"[lat-debug] outputs={len(outputs)} 带 metrics={n_with_metrics} "
              f"corrupted={n_corrupted} 有效延迟={len(ttft)}", flush=True)
    if not (ttft or tpot):
        return None
    return {"n": max(len(ttft), len(tpot)), "ttft": ttft, "ttft_sched": ttft_sched,
            "queue_wait": queue_wait, "tpot": tpot, "e2e": e2e}


def _latency_summary_ms(vals: list[float]) -> dict | None:
    if not vals:
        return None
    return {f"p{q}": round(_percentile(vals, q / 100) * 1000, 2) for q in (50, 90, 99)}


def _hist_raw(metrics, patterns):
    """从 get_metrics() 找延迟直方图，返回 (name, kind, data)；kind ∈ {values, buckets}。"""
    for m in metrics or []:
        name = getattr(m, "name", "") or ""
        if not any(pat in name for pat in patterns):
            continue
        for attr in ("values", "_values", "observations", "samples"):
            v = getattr(m, attr, None)
            if isinstance(v, (list, tuple)) and v and all(isinstance(x, (int, float)) for x in v):
                return name, "values", [float(x) for x in v]
        b = getattr(m, "buckets", None)
        if isinstance(b, (list, tuple)) and b and isinstance(b[0], (tuple, list)) and len(b[0]) >= 2:
            return name, "buckets", [(float(le), float(c)) for le, c in b]
        return name, "unknown", [a for a in dir(m) if not a.startswith("_")][:12]
    return None


def _hist_snapshot(metrics) -> dict:
    """正式跑之前先存一份直方图快照，用来把 warmup/precheck 的样本减掉。"""
    return {k: _hist_raw(metrics, pat) for k, pat in _HIST_PATTERNS.items()}


def _pct_from_buckets(buckets, qs=(50, 90, 99)):
    total = buckets[-1][1]
    if not total:
        return None, 0
    out = {}
    for q in qs:
        target = q / 100 * total
        prev_le, prev_c = 0.0, 0.0
        for le, c in buckets:
            if c >= target:
                span = c - prev_c
                out[f"p{q}"] = prev_le + (le - prev_le) * ((target - prev_c) / span if span else 0.0)
                break
            prev_le, prev_c = le, c
        else:
            out[f"p{q}"] = buckets[-1][0]
    return out, int(total)


def _latency_from_metrics(before: dict, after_metrics) -> dict | None:
    """用 get_metrics() 的直方图算分位数（秒）；能减掉 warmup/precheck 就减。"""
    got = {}
    for key, pat in _HIST_PATTERNS.items():
        raw = _hist_raw(after_metrics, pat)
        if raw is None:
            got[key] = (None, 0, "无匹配指标")
            continue
        name, kind, data = raw
        if kind == "values":
            got[key] = ({f"p{q}": _percentile(data, q / 100) for q in (50, 90, 99)}, len(data),
                        f"{name}.values(含 warmup/precheck)")
        elif kind == "buckets":
            b = before.get(key)
            if b and b[1] == "buckets" and len(b[2]) == len(data):
                delta = [(le, max(0.0, c - bc)) for (le, c), (_, bc) in zip(data, b[2])]
                pct, n = _pct_from_buckets(delta)
                got[key] = (pct, n, f"{name}.buckets(已减 warmup/precheck)")
            else:
                pct, n = _pct_from_buckets(data)
                got[key] = (pct, n, f"{name}.buckets(含 warmup/precheck)")
        else:
            got[key] = (None, 0, f"{name}(未知结构: {data})")
    if not any(v[0] for v in got.values()):
        if _LAT_DEBUG:
            names = [getattr(m, "name", "?") for m in (after_metrics or [])]
            print(f"[lat-debug] get_metrics() 无可用延迟直方图；指标名={names[:40]}", flush=True)
        return None
    return got


def _print_latency(stats: dict | None, hist: dict | None, ms_per_token: float, batch: int) -> str:
    """打印延迟行，返回来源标识（per_request / histogram / aggregate）。"""
    def fmt(vals):
        if not vals:
            return "n/a"
        return " ".join(f"p{q}={_percentile(vals, q / 100) * 1000:.1f}ms" for q in (50, 90, 99))

    if stats:
        sched = f" | TTFT(调度后) {fmt(stats['ttft_sched'])}" if stats.get("ttft_sched") else ""
        queue = f" | 排队 {fmt(stats['queue_wait'])}" if stats.get("queue_wait") else ""
        print(f"延迟: TTFT {fmt(stats['ttft'])}{sched}{queue} | TPOT {fmt(stats['tpot'])} | E2E {fmt(stats['e2e'])}  "
              f"(n={stats['n']}, 来源=RequestOutput.metrics)")
        return "per_request"
    if hist:
        parts = []
        for k, label in (("ttft", "TTFT"), ("tpot", "TPOT"), ("e2e", "E2E")):
            pct, _n, _src = hist[k]
            parts.append(f"{label} " + (" ".join(f"p{q}={pct[f'p{q}'] * 1000:.1f}ms" for q in (50, 90, 99)) if pct else "n/a"))
        srcs = ",".join(sorted({hist[k][2] for k in hist if hist[k][0]}))
        print("延迟: " + " | ".join(parts) + f"  (来源=get_metrics 直方图: {srcs})")
        return "histogram"
    print(f"延迟: (单请求 metrics 与直方图均不可用) 聚合推导: ms/token={ms_per_token:.3f}ms  "
          f"等效TPOT(假设跑满 batch={batch})={ms_per_token * batch:.2f}ms")
    return "aggregate"


def _run_bench(llm) -> int:
    """bench 模式：AL + 正确率（不 profile）。"""
    # 数据
    with open(DATASET_PATH, encoding="utf-8") as f:
        lines = [json.loads(l) for l in f if l.strip()]
    lines = lines[:NUM_PROMPTS]
    questions = [_extract_prompt(row) for row in lines]

    # prompt（chat template，不加 boxed 后缀）
    tokenizer = get_tokenizer(MODEL_PATH, trust_remote_code=True)
    prompts = []
    for q in questions:
        p = tokenizer.apply_chat_template(
            [{"role": "user", "content": q}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=ENABLE_THINKING,
        )
        prompts.append(p)

    print(f"数据集: {DATASET_PATH} ({len(prompts)} 题)")
    srcs = {}
    for row in lines:
        k = _prompt_source(row)
        srcs[k] = srcs.get(k, 0) + 1
    print(f"prompt 来源分布: {srcs}" + (f"  turns 模式={PROMPT_TURNS_MODE}" if "turns" in srcs else ""))
    print(f"首条 prompt 前 120 字符: {questions[0][:120]!r}")
    if srcs.get("json_row"):
        print(f"[warn] {srcs['json_row']}/{len(lines)} 行用了整行 JSON（PROMPT_FIELD=json_row 或该行没有可用字段）")
    if "turns" in srcs:
        multi = sum(1 for row in lines if isinstance(row.get("turns"), list) and len(row["turns"]) > 1)
        if multi:
            print(f"[warn] {multi}/{len(lines)} 行是多轮 turns（>1），PROMPT_TURNS_MODE={PROMPT_TURNS_MODE}")
    # KV 需求：batch × (最长输入 + max_tokens)，用来和日志里的 GPU KV cache size 对比
    try:
        enc = tokenizer(prompts, add_special_tokens=False)
        max_in = max(len(ids) for ids in enc["input_ids"])
    except Exception as _e:
        max_in = -1
        if _LAT_DEBUG:
            print(f"[lat-debug] 统计最长输入失败: {_e!r}")
    kv_need = MAX_NUM_SEQS * (max_in + MAX_TOKENS) if max_in >= 0 else -1
    print(f"最长输入: {max_in} tokens")
    print(f"KV需求: batch={MAX_NUM_SEQS} × (最长输入 {max_in} + max_tokens {MAX_TOKENS}) = {kv_need} tokens")

    sampling = SamplingParams(
        output_kind=RequestOutputKind.FINAL_ONLY,
        temperature=0.0,
        top_p=1.0,
        top_k=0,
        max_tokens=MAX_TOKENS,
    )

    # warmup：预热 cudagraph / KV cache，排除前几个 step 对 AL/吞吐的污染
    num_warmup = min(int(os.environ.get("NUM_WARMUP", "16")), len(prompts))
    baseline = None
    if num_warmup > 0:
        print(f"WARMUP  n={num_warmup}")
        llm.generate(prompts[:num_warmup], sampling)
        baseline = collect_spec_counts(llm.get_metrics(), NUM_SPEC)
        print("WARMUP DONE")

    # precheck：warmup 后同一次启动内先跑一小批，校验 per-position 形态（p2/p1），
    # 正常才继续全量；异常返回退出码 3（外层 bench_all 据此重试）。
    precheck_enable = os.environ.get("PRECHECK_ENABLE", "1") == "1"
    precheck_num = int(os.environ.get("PRECHECK_NUM", "10"))
    precheck_ratio = float(os.environ.get("PRECHECK_RATIO", "0.5"))
    if precheck_enable and precheck_num > 0 and len(prompts) > num_warmup + precheck_num:
        print(f"PRECHECK n={precheck_num}")
        llm.generate(prompts[num_warmup:num_warmup + precheck_num], sampling)
        pc_counts = collect_spec_counts(llm.get_metrics(), NUM_SPEC)
        if baseline is not None:
            pc_counts = subtract_counts(pc_counts, baseline)
        pc_spec = compute_spec(pc_counts)
        if pc_spec and len(pc_spec["per_pos"]) >= 2:
            p1 = pc_spec["per_pos"][0]
            p2 = pc_spec["per_pos"][1]
            r = p2 / p1 if p1 > 0 else 0.0
            if r >= precheck_ratio:
                print(f"PRECHECK OK p1={p1:.3f} p2={p2:.3f} p2/p1={r:.3f} >= {precheck_ratio}")
            else:
                print(f"PRECHECK FAIL p1={p1:.3f} p2={p2:.3f} p2/p1={r:.3f} < {precheck_ratio}")
                return 3
        # 更新 baseline 为 warmup+precheck 之后的累计（正式跑要减掉它）
        baseline = collect_spec_counts(llm.get_metrics(), NUM_SPEC)

    hist_before = _hist_snapshot(llm.get_metrics())
    t0 = time.perf_counter()
    wave_e2e_ms: list[float] = []      # BATCH_SUBMIT=1 时逐批墙钟（ms）
    wave_mspt: list[float] = []        # 逐批 ms/token
    if BATCH_SUBMIT and MAX_NUM_SEQS > 1:
        # 每批 MAX_NUM_SEQS 条提交：等价于在线「客户端并发 = batch」→ 延迟不含排队、跨批不交错
        outputs = []
        for i in range(0, len(prompts), MAX_NUM_SEQS):
            w0 = time.perf_counter()
            outs = llm.generate(prompts[i:i + MAX_NUM_SEQS], sampling)
            w1 = time.perf_counter()
            outputs.extend(outs)
            ntok = sum(len(o.outputs[0].token_ids) for o in outs if o.outputs)
            wave_e2e_ms.append((w1 - w0) * 1000)
            if ntok:
                wave_mspt.append((w1 - w0) * 1000 / ntok)
    else:
        # 一次性提交全部：队列常满 → 饱和 batch=MAX_NUM_SEQS（测吞吐用这个）
        outputs = llm.generate(prompts, sampling)
    wall = time.perf_counter() - t0

    # 吞吐 + 投机指标（减掉 warmup / precheck 的累计 count）
    out_tokens = sum(len(o.outputs[0].token_ids) for o in outputs if o.outputs)
    # 完整 token 流的 md5（对比 tree vs linear 是否生成一致内容）
    all_tok = "|".join(
        ",".join(map(str, o.outputs[0].token_ids)) for o in outputs if o.outputs
    )
    print(f"token_hash={hashlib.md5(all_tok.encode()).hexdigest()}  总token数={out_tokens}")
    spec_counts = collect_spec_counts(llm.get_metrics(), NUM_SPEC)
    if baseline is not None:
        spec_counts = subtract_counts(spec_counts, baseline)
    spec = compute_spec(spec_counts)

    print("\n========== 结果 ==========")
    print(f"batch: max_num_seqs={MAX_NUM_SEQS} batch_submit={int(BATCH_SUBMIT)} max_num_batched_tokens={MAX_NUM_BATCHED_TOKENS}")
    print(f"输出吞吐: {out_tokens / wall:.1f} tok/s  (wall {wall:.1f}s)")
    ms_per_token = (1000.0 * wall / out_tokens) if out_tokens else float("nan")
    lat = _latency_stats(outputs)
    hist = None if lat else _latency_from_metrics(hist_before, llm.get_metrics())
    lat_src = _print_latency(lat, hist, ms_per_token, MAX_NUM_SEQS)
    if wave_e2e_ms:
        # 批级时延：只依赖我们自己的计时，不依赖 vLLM 内部 metrics，batch=N 时最干净的口径
        e50, e90 = _percentile(wave_e2e_ms, 0.5), _percentile(wave_e2e_ms, 0.9)
        m50 = _percentile(wave_mspt, 0.5) if wave_mspt else None
        print(f"批时延: 每批E2E p50={e50:.1f}ms p90={e90:.1f}ms | 每批ms/token p50="
              f"{(m50 if m50 is not None else float('nan')):.3f}ms  (批数={len(wave_e2e_ms)}, batch={MAX_NUM_SEQS})")
    if spec:
        print(f"AL: {spec['acceptance_length']:.3f}")
        print(f"per-position: " + " ".join(f"p{i+1}={r:.3f}" for i, r in enumerate(spec['per_pos'][:15])))

    os.makedirs(RESULTS_DIR, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_json = os.path.join(RESULTS_DIR, f"tree_bench_{stamp}.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({
            "config": {
                "num_spec": NUM_SPEC, "budget": BUDGET, "topk": TOPK, "method": METHOD,
                "max_num_seqs": MAX_NUM_SEQS, "max_num_batched_tokens": MAX_NUM_BATCHED_TOKENS,
                "batch_submit": BATCH_SUBMIT, "prefix_caching": ENABLE_PREFIX_CACHING,
                "determinism": DETERMINISM,
            },
            "n": len(outputs),
            "output_throughput": out_tokens / wall,
            "spec": spec,
            "latency_source": lat_src,
            "wave_latency": (None if not wave_e2e_ms else {
                "waves": len(wave_e2e_ms),
                "e2e_ms": {"p50": round(_percentile(wave_e2e_ms, 0.5), 2),
                           "p90": round(_percentile(wave_e2e_ms, 0.9), 2)},
                "ms_per_token_p50": (round(_percentile(wave_mspt, 0.5), 4) if wave_mspt else None),
            }),
            "ms_per_token": ms_per_token,
            "latency": (None if not lat else {
                "n": lat["n"],
                "ttft_ms": _latency_summary_ms(lat["ttft"]),
                "ttft_sched_ms": _latency_summary_ms(lat.get("ttft_sched") or []),
                "queue_wait_ms": _latency_summary_ms(lat.get("queue_wait") or []),
                "tpot_ms": _latency_summary_ms(lat["tpot"]),
                "e2e_ms": _latency_summary_ms(lat["e2e"]),
            }),
            "latency_hist_ms": (None if not hist else {
                k: (None if not hist[k][0] else {
                    **{f"p{q}_ms": round(hist[k][0][f"p{q}"] * 1000, 2) for q in (50, 90, 99)},
                    "n": hist[k][1], "src": hist[k][2],
                })
                for k in ("ttft", "tpot", "e2e")
            }),
        }, f, ensure_ascii=False, indent=2)
    print(f"\n结果已存: {out_json}")
    return 0


def main() -> int:
    print(f"加载模型: {MODEL_PATH}")
    print(f"草稿: {DRAFT_PATH}")
    print(f"spec_mode: {SPEC_MODE} num_spec={NUM_SPEC}" + (f" method={METHOD} budget={BUDGET} topk={TOPK}" if SPEC_MODE == "tree" else " (linear, 无树)"))
    print(f"MODE: {MODE}")
    print(f"determinism: {DETERMINISM}" + ("（仅 HCCL_DETERMINISTIC=strict，历史基线口径）" if DETERMINISM == "legacy" else "（HCCL+LCCL+matmul K shuffle/shift，默认）"))
    print(f"batch: max_num_seqs={MAX_NUM_SEQS} batch_submit={int(BATCH_SUBMIT)} max_num_batched_tokens={MAX_NUM_BATCHED_TOKENS}")
    print(f"cudagraph: sizes={CUDAGRAPH_SIZES}")
    # 设备可见性自检（确认 ASCEND_RT_VISIBLE_DEVICES 是否生效）
    import torch
    print(f"[device-check] ASCEND_RT_VISIBLE_DEVICES={os.environ.get('ASCEND_RT_VISIBLE_DEVICES')}  torch.npu.device_count()={torch.npu.device_count()}", flush=True)

    llm = LLM(
        model=MODEL_PATH,
        data_parallel_size=1,
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        max_num_seqs=MAX_NUM_SEQS,
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=MAX_NUM_BATCHED_TOKENS,
        gpu_memory_utilization=0.85,
        trust_remote_code=True,
        enable_prefix_caching=ENABLE_PREFIX_CACHING,
        speculative_config={
            "num_speculative_tokens": NUM_SPEC,
            "method": "dspark",
            "model": DRAFT_PATH,
        },
        additional_config={
            "tree_spec_config": {
                "enabled": SPEC_MODE == "tree",
                "method": METHOD,
                "budget": BUDGET,
                "topk": TOPK,
                # tree 热路径 Triton 开关（默认 1=开，0=回退 torch）
                "enable_triton": os.environ.get("VLLM_ASCEND_TREE_ENABLE_TRITON", "1") == "1",
            },
            "enable_cpu_binding": True,
        },
        compilation_config={
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": CUDAGRAPH_SIZES,
        },
        enforce_eager=False,   # tree 需要 cudagraph
        profiler_config=(
            {
                "profiler": "torch",
                "torch_profiler_dir": PROFILER_DIR,
                "torch_profiler_with_stack": False,
                "max_iterations": PROFILE_MAX_TOKENS,
            }
            if MODE == "profile"
            else None
        ),
        disable_log_stats=False,
        seed=42,
    )

    if MODE == "profile":
        return _run_profile(llm)
    return _run_bench(llm)


if __name__ == "__main__":
    import multiprocessing as mp
    mp.freeze_support()
    raise SystemExit(main())