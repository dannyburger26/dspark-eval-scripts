#!/usr/bin/env python3
# 上游 vllm-tools/offline_test.py 的副本 —— 只做「能跑起来」的最小改动，不与我们的口径对齐。
#
# 上游来源：vllm-tools/offline_test.py（chenaoxuan/vllm-tools，私有仓库）
# 改动只有 main() 之前那一段（模型/草稿/method/TP/数据路径/prompt 字段/关判分/结果目录），
# 其余（think=False、不预热、strict4、prefix caching 关、max_num_seqs=16、max_model_len=2048、
#       enforce_eager、in-flight=16、num_prompts=100、p_i 两位小数）全部保持上游原样。
#
# 用法：
#   python3 scripts/tmp/vllm-tools-offline-test-29b-20261210.py
#
# 预期与我们的离线结果（run 0030：AL 7.470 / p1 0.885）不同，主要来自上游默认口径：
#   think=False、strict4（我们 legacy）、不预热不减 baseline、max_model_len=2048 会截断输出

import os

os.environ["ASCEND_RT_VISIBLE_DEVICES"] = "0,1,2,3,4,5,6,7"
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"
os.environ["HCCL_BUFFSIZE"] = "1024"
# Deterministic matmul and collectives. Set before importing vLLM.
enable_deterministic = True
if enable_deterministic:
    os.environ["LCCL_DETERMINISTIC"] = "1"
    os.environ["HCCL_DETERMINISTIC"] = "true"
    os.environ["ATB_MATMUL_SHUFFLE_K_ENABLE"] = "0"
    os.environ["CLOSE_MATMUL_K_SHIFT"] = "1"

import ast
import collections
import hashlib
import json
import math
import re
import subprocess
import sys
import textwrap
import time
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from importlib.metadata import PackageNotFoundError, version

from tqdm import tqdm
from vllm import LLM, SamplingParams
from vllm.sampling_params import RequestOutputKind
from vllm.tokenizers import get_tokenizer
from vllm.v1.metrics.reader import Counter, Histogram, Vector

INVALID = -9999999

#------------------------------------------Config-Start------------------------------------------
# dataset_name: ["gsm8k", "math500", "humaneval", "mbpp", "mtbench", "mmlu", "gpqa"]
# score_accuracy=False measures performance only.
dataset_name = "gsm8k"
# <dataset_name>.jsonl in this directory.
dataset_path = "/home/datasets"
score_accuracy = True
results_dir = "/home/results"
num_prompts = 100

model_name = "/home/data/Qwen3-8B"
draft_name = "/home/data/Qwen3-8B-DFlash-b16"
# draft_name = "/home/data/dspark_qwen3_8b_block7"
# model_name = "/home/data/DeepSeek-V4-Flash-DSpark-w4a8-test"
# draft_name = "/home/data/DeepSeek-V4-Flash-DSpark-w4a8-test"
# model_name = "/home/data/Qwen3.5-9B/"
# draft_name = "/home/data/Qwen3.5-9B-DFlash/"

# Passed to LLM(). profiler_config is filled in main with this run's output dir.
llm_kwargs = dict(
    # -------------------- Model --------------------
    model=model_name,
    # -------------------- Parallel: dp / ep / tp --------------------
    data_parallel_size=1,
    enable_expert_parallel=False,
    tensor_parallel_size=1,
    # -------------------- Batch: seqs / model_len / batched_tokens --------------------
    max_num_seqs=16,
    max_model_len=2048,
    max_num_batched_tokens=16 * 1024,
    # -------------------- Speculation (None disables) --------------------
    speculative_config={
        "method": "dflash",
        "model": draft_name,
        "num_speculative_tokens": 15,
    },
    additional_config={},
    # -------------------- Graph --------------------
    enforce_eager=True,
    compilation_config={
        # PIECEWISE / FULL_DECODE_ONLY
        "cudagraph_mode": "FULL_DECODE_ONLY",
        "cudagraph_capture_sizes": [16],
    },
    # -------------------- Runtime --------------------
    gpu_memory_utilization=0.95,
    enable_prefix_caching=False,
    trust_remote_code=True,
    disable_log_stats=False,
    async_scheduling=False,
    seed=42,
)
generation_config = {
    "sampling": {
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 0,
        "max_tokens": 2048,
    },
    "chat_template": {
        "enable_thinking": False,
    },
}

enable_profiling = False
profiler_dir = os.path.join(results_dir, "profile")
max_profile_iterations = 8
num_warmup_prompts = llm_kwargs["max_num_seqs"]
profile_python_stack = True
profiler_dump_wait_s = 10
# enable_profiling: trace the timed generate only. False skips warmup, capture, and analysis.
# profiler_dir: parent dir. Each run writes profile_<timestamp>/.
# max_profile_iterations: execute_model steps after start_profile. Prefill and decode both count; one batch step is 1. 0 = no cap.
# num_warmup_prompts: prompts run before start_profile. Clamped to loaded prompts. Profiling only.
# profile_python_stack: keep Python frames in the torch trace.
# profiler_dump_wait_s: wait after stop_profile so workers flush traces. 0 = no wait.
#------------------------------------------Config-End------------------------------------------




def json_safe(x):
    """Best-effort conversion to JSON-serializable types."""
    if x is None or isinstance(x, (str, int, float, bool)):
        return x
    if isinstance(x, dict):
        return {str(k): json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_safe(v) for v in x]
    if hasattr(x, "__dict__"):
        return json_safe(vars(x))
    return str(x)


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    rank = (len(ordered) - 1) * (p / 100.0)
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def request_prefill_s(metrics) -> float | None:
    """scheduled -> first token; excludes queue wait."""
    if metrics is None:
        return None
    scheduled = getattr(metrics, "scheduled_ts", 0.0) or 0.0
    first = getattr(metrics, "first_token_ts", 0.0) or 0.0
    if scheduled > 0.0 and first > scheduled:
        return first - scheduled
    return None


def request_ttft_s(metrics) -> float | None:
    """arrival -> first token; includes queue wait."""
    if metrics is None:
        return None
    ttft = getattr(metrics, "first_token_latency", 0.0) or 0.0
    if ttft > 0.0:
        return ttft
    return None


def request_tpot_s(metrics) -> float | None:
    """decode_time / (num_generation_tokens - 1); per output token."""
    if metrics is None:
        return None
    first = getattr(metrics, "first_token_ts", 0.0) or 0.0
    last = getattr(metrics, "last_token_ts", 0.0) or 0.0
    n_gen = getattr(metrics, "num_generation_tokens", 0) or 0
    if first > 0.0 and last > first and n_gen > 1:
        return (last - first) / (n_gen - 1)
    return None


def ms_distribution(values_s: list[float]) -> dict | None:
    if not values_s:
        return None
    return {
        "mean_ms": sum(values_s) / len(values_s) * 1000.0,
        "min_ms": min(values_s) * 1000.0,
        "p50_ms": percentile(values_s, 50) * 1000.0,
        "p90_ms": percentile(values_s, 90) * 1000.0,
        "p99_ms": percentile(values_s, 99) * 1000.0,
        "max_ms": max(values_s) * 1000.0,
        "n": len(values_s),
    }


def print_table(title: str, headers: list[str], rows: list[list[str]]) -> None:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def fmt_row(cells: list[str]) -> str:
        parts = []
        for i, cell in enumerate(cells):
            parts.append(cell.ljust(widths[i]) if i == 0 else cell.rjust(widths[i]))
        return "  ".join(parts)

    print()
    print(title)
    print(fmt_row(headers))
    print("  ".join("-" * w for w in widths))
    for row in rows:
        print(fmt_row(row))


def _fmt_ms(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.2f}"


def _latency_row(name: str, stats: dict | None, mean_ms: float | None = None) -> list[str]:
    if stats is not None:
        return [
            name,
            _fmt_ms(stats["mean_ms"]),
            _fmt_ms(stats["min_ms"]),
            _fmt_ms(stats["p50_ms"]),
            _fmt_ms(stats["p90_ms"]),
            _fmt_ms(stats["p99_ms"]),
            _fmt_ms(stats["max_ms"]),
            str(stats["n"]),
        ]
    return [name, _fmt_ms(mean_ms), "-", "-", "-", "-", "-", "-"]


def result_paths(stamp: str) -> tuple[str, str]:
    return (
        os.path.join(results_dir, f"answer_{dataset_name}_{stamp}.jsonl"),
        os.path.join(results_dir, f"metrics_{dataset_name}_{stamp}.json"),
    )


def resolved_spec_config(llm):
    return getattr(
        getattr(llm.llm_engine, "vllm_config", None),
        "speculative_config",
        None,
    )


def spec_decode_enabled(llm) -> bool:
    if resolved_spec_config(llm) is not None:
        return True
    return llm_kwargs["speculative_config"] is not None


def draft_model_name() -> str | None:
    spec_cfg = llm_kwargs["speculative_config"]
    if spec_cfg is None:
        return None
    return spec_cfg.get("model")


def num_speculative_tokens_from_llm(llm) -> int:
    spec_cfg = resolved_spec_config(llm)
    if spec_cfg is not None:
        return int(getattr(spec_cfg, "num_speculative_tokens", 0) or 0)
    spec_cfg = llm_kwargs["speculative_config"]
    if spec_cfg is None:
        return 0
    return int(spec_cfg.get("num_speculative_tokens", 0) or 0)


def _record_values(records: list[dict], key: str) -> list[float]:
    return [row[key] for row in records if row.get(key) is not None]


def _outcome(ok: bool, finish_reason) -> str:
    if ok:
        return "correct"
    if finish_reason == "length":
        return "length_error"
    return "answer_error"


def collect_request_records(
    outputs, questions, labels: list | None, scoring: dict | None
) -> list[dict]:
    records = []
    for i, out in enumerate(outputs):
        text = out.outputs[0].text if out.outputs else ""
        finish_reason = out.outputs[0].finish_reason if out.outputs else None
        if labels is None or scoring is None:
            pred = None
            outcome = None
        else:
            pred = scoring["predict"](text)
            outcome = _outcome(scoring["match"](pred, labels[i]), finish_reason)
        prompt_token_ids = getattr(out, "prompt_token_ids", None)
        req_metrics = getattr(out, "metrics", None)
        records.append(
            {
                "idx": i,
                "question": questions[i],
                "label": None if labels is None else labels[i],
                "pred": pred,
                "text": text,
                "finish_reason": finish_reason,
                "outcome": outcome,
                "num_input_tokens": len(prompt_token_ids) if prompt_token_ids is not None else 0,
                "num_output_tokens": len(out.outputs[0].token_ids) if out.outputs is not None else 0,
                "prefill_s": request_prefill_s(req_metrics),
                "ttft_s": request_ttft_s(req_metrics),
                "tpot_s": request_tpot_s(req_metrics),
                "meta_info": req_metrics,
            }
        )
    return records


def compute_accuracy_metrics(records: list[dict]) -> dict:
    n = max(len(records), 1)
    finish_reason_counts: dict[str, int] = {}
    correct = 0
    answer_error = 0
    length_error = 0
    for row in records:
        finish_key = row["finish_reason"] if row["finish_reason"] is not None else "unknown"
        finish_reason_counts[finish_key] = finish_reason_counts.get(finish_key, 0) + 1
        if row["outcome"] == "correct":
            correct += 1
        elif row["outcome"] == "length_error":
            length_error += 1
        else:
            answer_error += 1
    return {
        "n": len(records),
        "correct": correct,
        "answer_error": answer_error,
        "length_error": length_error,
        "accuracy": correct / n,
        "answer_error_rate": answer_error / n,
        "length_error_rate": length_error / n,
        "finish_reason_counts": finish_reason_counts,
    }


def compute_throughput_metrics(records: list[dict], wall_time: float) -> dict:
    n = len(records)
    input_tokens = sum(row["num_input_tokens"] for row in records)
    output_tokens = sum(row["num_output_tokens"] for row in records)
    elapsed = max(wall_time, 1e-9)
    return {
        "wall_time_s": wall_time,
        "n": n,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "requests_per_second": n / elapsed,
        "input_throughput": input_tokens / elapsed,
        "output_throughput": output_tokens / elapsed,
        "total_token_throughput": (input_tokens + output_tokens) / elapsed,
    }


# Each entry gives the vLLM name, mean field, count field, and unit scale.
_ENGINE_LATENCY_HISTOGRAMS = {
    "tpot": ("vllm:request_time_per_output_token_seconds", "tpot_hist_mean_ms", "tpot_hist_n", 1000.0),
    "itl": ("vllm:inter_token_latency_seconds", "itl_mean_ms", "itl_n", 1000.0),
    "ttft": ("vllm:time_to_first_token_seconds", "ttft_hist_mean_ms", "ttft_hist_n", 1000.0),
    "prefill": ("vllm:request_prefill_time_seconds", "prefill_hist_mean_ms", "prefill_hist_n", 1000.0),
    "decode": ("vllm:request_decode_time_seconds", "decode_mean_s", "decode_n", 1.0),
}


def collect_engine_metrics(metrics, num_speculative_tokens: int) -> dict:
    num_drafts = 0
    num_draft_tokens = 0
    num_accepted_tokens = 0
    acceptance_counts = [0] * max(num_speculative_tokens, 1)
    histogram_sums = {
        name: 0.0 for name, _, _, _ in _ENGINE_LATENCY_HISTOGRAMS.values()
    }
    histogram_counts = dict.fromkeys(histogram_sums, 0)

    for metric in metrics:
        if metric.name == "vllm:spec_decode_num_drafts":
            assert isinstance(metric, Counter)
            num_drafts += metric.value
        elif metric.name == "vllm:spec_decode_num_draft_tokens":
            assert isinstance(metric, Counter)
            num_draft_tokens += metric.value
        elif metric.name == "vllm:spec_decode_num_accepted_tokens":
            assert isinstance(metric, Counter)
            num_accepted_tokens += metric.value
        elif metric.name == "vllm:spec_decode_num_accepted_tokens_per_pos":
            assert isinstance(metric, Vector)
            if len(metric.values) > len(acceptance_counts):
                acceptance_counts.extend([0] * (len(metric.values) - len(acceptance_counts)))
            for pos in range(len(metric.values)):
                acceptance_counts[pos] += metric.values[pos]
        elif metric.name in histogram_sums:
            assert isinstance(metric, Histogram)
            histogram_sums[metric.name] += metric.sum
            histogram_counts[metric.name] += metric.count

    snapshot = {
        "num_drafts": num_drafts,
        "num_draft_tokens": num_draft_tokens,
        "num_accepted_tokens": num_accepted_tokens,
        "acceptance_counts": acceptance_counts,
    }
    for name, mean_key, count_key, scale in _ENGINE_LATENCY_HISTOGRAMS.values():
        count = histogram_counts[name]
        mean = histogram_sums[name] / count if count > 0 else None
        snapshot[mean_key] = mean * scale if mean is not None and scale != 1.0 else mean
        snapshot[count_key] = count
    return snapshot


def _mean_n_delta(after_mean, after_n, before_mean, before_n):
    after_n = after_n or 0
    before_n = before_n or 0
    n = after_n - before_n
    if n <= 0:
        return None, 0
    after_sum = 0.0 if after_mean is None else after_mean * after_n
    before_sum = 0.0 if before_mean is None else before_mean * before_n
    return (after_sum - before_sum) / n, n


def subtract_engine_metrics(after: dict, before: dict) -> dict:
    """Drop warmup (or any prior generate) from cumulative Prometheus snapshots."""
    histogram_deltas = {}
    for _, mean_key, count_key, _ in _ENGINE_LATENCY_HISTOGRAMS.values():
        histogram_deltas[mean_key], histogram_deltas[count_key] = _mean_n_delta(
            after[mean_key], after[count_key], before[mean_key], before[count_key],
        )
    after_counts = list(after["acceptance_counts"])
    before_counts = list(before["acceptance_counts"])
    n_pos = max(len(after_counts), len(before_counts))
    after_counts.extend([0] * (n_pos - len(after_counts)))
    before_counts.extend([0] * (n_pos - len(before_counts)))
    return {
        "num_drafts": after["num_drafts"] - before["num_drafts"],
        "num_draft_tokens": after["num_draft_tokens"] - before["num_draft_tokens"],
        "num_accepted_tokens": after["num_accepted_tokens"] - before["num_accepted_tokens"],
        "acceptance_counts": [a - b for a, b in zip(after_counts, before_counts)],
        **histogram_deltas,
    }


def compute_latency_metrics(records: list[dict], engine: dict) -> dict:
    latency = {
        "tpot": ms_distribution(_record_values(records, "tpot_s")),
        "ttft": ms_distribution(_record_values(records, "ttft_s")),
        "prefill": ms_distribution(_record_values(records, "prefill_s")),
    }
    for kind in ("tpot", "ttft", "prefill", "itl", "decode"):
        _, mean_key, count_key, _ = _ENGINE_LATENCY_HISTOGRAMS[kind]
        latency[mean_key] = engine[mean_key]
        latency[count_key] = engine[count_key]
    return latency


def compute_spec_decode_metrics(
    engine: dict,
    num_speculative_tokens: int,
    enabled: bool,
) -> dict | None:
    if not enabled:
        return None
    num_drafts = engine["num_drafts"]
    num_draft_tokens = engine["num_draft_tokens"]
    num_accepted_tokens = engine["num_accepted_tokens"]
    acceptance_counts = list(engine["acceptance_counts"])
    n_pos = num_speculative_tokens if num_speculative_tokens > 0 else len(acceptance_counts)
    if len(acceptance_counts) < n_pos:
        acceptance_counts.extend([0] * (n_pos - len(acceptance_counts)))
    acceptance_by_pos = []
    for i in range(n_pos):
        rate = acceptance_counts[i] / num_drafts if num_drafts > 0 else 0.0
        acceptance_by_pos.append(round(rate, 2))
    return {
        "num_speculative_tokens": num_speculative_tokens,
        "num_drafts": num_drafts,
        "num_draft_tokens": num_draft_tokens,
        "num_accepted_tokens": num_accepted_tokens,
        "acceptance_length": (
            1.0 + num_accepted_tokens / num_drafts if num_drafts > 0 else 1.0
        ),
        "draft_token_acceptance_rate": (
            num_accepted_tokens / num_draft_tokens if num_draft_tokens > 0 else 0.0
        ),
        "acceptance_by_pos": acceptance_by_pos,
    }


def write_answer_jsonl(path: str, records: list[dict]) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in records:
            f.write(
                json.dumps(
                    {
                        "idx": row["idx"],
                        "dataset": dataset_name,
                        "question": row["question"],
                        "label": row["label"],
                        "pred": row["pred"],
                        "text": row["text"],
                        "model": model_name,
                        "draft_model": draft_model_name(),
                        "num_input_tokens": row["num_input_tokens"],
                        "num_output_tokens": row["num_output_tokens"],
                        "finish_reason": row["finish_reason"],
                        "prefill_time_s": row["prefill_s"],
                        "ttft_s": row["ttft_s"],
                        "tpot_s": row["tpot_s"],
                        "meta_info": json_safe(row["meta_info"]),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def collect_run_config(
    llm,
    llm_kwargs: dict,
    sampling_params,
    profile_out: str | None = None,
    *,
    dataset_config: dict,
    scoring: dict | None,
    sampling_kwargs: dict,
    enable_thinking: bool,
) -> dict:
    vllm_config = getattr(llm.llm_engine, "vllm_config", None)
    spec_cfg = getattr(vllm_config, "speculative_config", None) if vllm_config is not None else None
    compilation = getattr(vllm_config, "compilation_config", None) if vllm_config is not None else None
    model_cfg = getattr(vllm_config, "model_config", None) if vllm_config is not None else None
    return {
        "llm": dict(llm_kwargs),
        "sampling_requested": dict(sampling_kwargs),
        "sampling": {
            "temperature": sampling_params.temperature,
            "top_p": sampling_params.top_p,
            "top_k": sampling_params.top_k,
            "max_tokens": sampling_params.max_tokens,
        },
        "env": {
            "ASCEND_RT_VISIBLE_DEVICES": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
            "VLLM_WORKER_MULTIPROC_METHOD": os.environ.get("VLLM_WORKER_MULTIPROC_METHOD"),
            "VLLM_USE_V2_MODEL_RUNNER": os.environ.get("VLLM_USE_V2_MODEL_RUNNER"),
            "HCCL_BUFFSIZE": os.environ.get("HCCL_BUFFSIZE"),
            "LCCL_DETERMINISTIC": os.environ.get("LCCL_DETERMINISTIC"),
            "HCCL_DETERMINISTIC": os.environ.get("HCCL_DETERMINISTIC"),
            "ATB_MATMUL_SHUFFLE_K_ENABLE": os.environ.get("ATB_MATMUL_SHUFFLE_K_ENABLE"),
            "CLOSE_MATMUL_K_SHIFT": os.environ.get("CLOSE_MATMUL_K_SHIFT"),
        },
        "eval": {
            "dataset_name": dataset_name,
            "dataset_path": dataset_config["path"],
            "score_accuracy": scoring is not None,
            "accuracy_workers": accuracy_workers,
            "accuracy_timeout_s": scoring.get("timeout_s") if scoring is not None else None,
            "num_prompts": num_prompts,
            "max_in_flight": max_in_flight,
            "resolved_max_in_flight": resolved_max_in_flight(num_prompts),
            "enable_thinking": enable_thinking,
        },
        "profiling": {
            "enable_profiling": enable_profiling,
            "profiler_dir": profile_out,
            "max_profile_iterations": max_profile_iterations,
            "num_warmup_prompts": num_warmup_prompts,
            "profile_python_stack": profile_python_stack,
            "profiler_dump_wait_s": profiler_dump_wait_s,
        },
        "resolved": {
            "enforce_eager": getattr(model_cfg, "enforce_eager", None),
            "cudagraph_mode": str(getattr(compilation, "cudagraph_mode", None)),
            "num_speculative_tokens": getattr(spec_cfg, "num_speculative_tokens", None),
        },
    }


def write_metrics_json(
    path: str,
    acc: dict | None,
    tp: dict,
    lat: dict,
    spec: dict | None,
    run_config: dict,
) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            json_safe(
                {
                    "run_config": run_config,
                    "accuracy": acc,
                    "throughput": tp,
                    "latency": lat,
                    "speculative_decoding": spec,
                }
            ),
            f,
            ensure_ascii=False,
            indent=2,
        )
        f.write("\n")


def print_accuracy_metrics(acc: dict) -> None:
    n = acc["n"]
    subject_counts = acc.get("subject_counts")
    title = f"ACCURACY  MMLU subjects={len(subject_counts)}" if subject_counts else "ACCURACY"
    finish_reason_str = ", ".join(
        f"{k}={v}" for k, v in sorted(acc["finish_reason_counts"].items(), key=lambda kv: kv[0])
    )
    print_table(
        title,
        ["Metric", "Value"],
        [
            ["n", str(n)],
            ["Accuracy", f"{acc['accuracy']:.2f} ({acc['correct']}/{n})"],
            ["Answer error", f"{acc['answer_error_rate']:.2f} ({acc['answer_error']}/{n})"],
            ["Length error", f"{acc['length_error_rate']:.2f} ({acc['length_error']}/{n})"],
            ["Finish reason", finish_reason_str or "unavailable"],
        ],
    )


def print_throughput_metrics(tp: dict) -> None:
    print_table(
        "THROUGHPUT",
        ["Metric", "Value"],
        [
            ["Wall time", f"{tp['wall_time_s']:.2f} s"],
            ["Requests/s", f"{tp['requests_per_second']:.2f}"],
            ["Input tokens", str(tp["input_tokens"])],
            ["Output tokens", str(tp["output_tokens"])],
            ["Input throughput", f"{tp['input_throughput']:.2f} tok/s"],
            ["Output throughput", f"{tp['output_throughput']:.2f} tok/s"],
            ["Total token throughput", f"{tp['total_token_throughput']:.2f} tok/s"],
        ],
    )


def print_latency_metrics(lat: dict) -> None:
    decode_mean_ms = (
        lat["decode_mean_s"] * 1000.0 if lat["decode_mean_s"] is not None else None
    )
    print_table(
        "LATENCY (ms)",
        ["Metric", "mean", "min", "p50", "p90", "p99", "max", "n"],
        [
            _latency_row("TPOT", lat["tpot"]),
            _latency_row("ITL", None, lat["itl_mean_ms"]),
            _latency_row("TTFT", lat["ttft"]),
            _latency_row("Prefill", lat["prefill"]),
            _latency_row("Decode", None, decode_mean_ms),
        ],
    )


def print_spec_decode_metrics(spec: dict | None) -> None:
    if spec is None:
        return
    print_table(
        "SPECULATIVE DECODING",
        ["Metric", "Value"],
        [
            ["num_speculative_tokens", str(spec["num_speculative_tokens"])],
            ["Drafts", str(spec["num_drafts"])],
            ["Draft tokens", str(spec["num_draft_tokens"])],
            ["Accepted tokens", str(spec["num_accepted_tokens"])],
            ["Acceptance length", f"{spec['acceptance_length']:.2f}"],
            ["Average acceptance rate", f"{spec['draft_token_acceptance_rate']:.2f}"],
        ],
    )
    print_table(
        "ACCEPTANCE BY POSITION",
        ["Pos", "Rate"],
        [[str(i), f"{rate:.2f}"] for i, rate in enumerate(spec["acceptance_by_pos"])],
    )
    print("[" + ", ".join(f"{rate:.2f}" for rate in spec["acceptance_by_pos"]) + "]")


def find_ascend_pt_dirs(profile_out: str) -> list[str]:
    found = []
    for root, dirs, _files in os.walk(profile_out):
        for name in dirs:
            if name.endswith("_ascend_pt"):
                found.append(os.path.join(root, name))
    found.sort()
    return found


def analyse_profiler_traces(profile_out: str) -> None:
    from torch_npu.profiler.profiler import analyse

    traces = find_ascend_pt_dirs(profile_out)
    if not traces:
        print(f"No *_ascend_pt under {profile_out}")
        return
    for path in traces:
        print(f"ANALYSE PROFILE  {path}")
        analyse(path)


def print_benchmark_results(acc: dict | None, tp: dict, lat: dict, spec: dict | None) -> None:
    print()
    print("BENCHMARK RESULTS")
    if acc is None:
        print(f"ACCURACY  skipped ({dataset_name}, throughput only)")
    else:
        print_accuracy_metrics(acc)
    print_throughput_metrics(tp)
    print_latency_metrics(lat)
    print_spec_decode_metrics(spec)


# In-flight window (running + queued). Refill one when one finishes.
# max_num_seqs matches the scheduler. 1 keeps a single request.
# N > max_num_seqs leaves the extra in the engine waiting queue.
# 0 or >= prompt count submits all at once.
max_in_flight = llm_kwargs["max_num_seqs"]


def resolved_max_in_flight(n_prompts: int) -> int:
    """Effective client window. 0 = submit all prompts in one generate()."""
    if max_in_flight <= 0 or max_in_flight >= n_prompts:
        return 0
    return max_in_flight


def generate_with_in_flight(llm, inputs, sampling_params):
    """Keep up to resolved_max_in_flight requests in the engine at all times.

    0 means submit the whole list at once. Otherwise add_request as soon as
    one finishes, so running+waiting stays at the window size until drain.
    """
    n = len(inputs)
    in_flight = resolved_max_in_flight(n)
    if in_flight <= 0:
        return llm.generate(inputs, sampling_params)

    engine = llm.llm_engine
    outputs = [None] * n
    pending: dict[str, int] = {}
    next_idx = 0

    def submit(i: int) -> None:
        req_id = f"eval-{i}"
        engine.add_request(req_id, inputs[i], sampling_params)
        # RequestOutput carries the original request ID.
        pending[req_id] = i

    for _ in range(in_flight):
        submit(next_idx)
        next_idx += 1

    print(
        f"GENERATE  n={n}  in_flight={in_flight}  "
        "(refill on finish)"
    )
    with tqdm(total=n, desc="Processed prompts", dynamic_ncols=True) as progress:
        while engine.has_unfinished_requests():
            for out in engine.step():
                if not out.finished:
                    continue
                idx = pending.pop(out.request_id)
                outputs[idx] = out
                if next_idx < n:
                    submit(next_idx)
                    next_idx += 1
                progress.update(1)
    return outputs


def read_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def select_mmlu_indices(num_rows: int, count: int, seed: int) -> list[int]:
    if not 0 <= count <= num_rows:
        raise ValueError(f"Cannot select {count} MMLU rows from {num_rows} rows.")
    # Stable hash ordering is independent of the Python and model RNGs.
    return sorted(
        range(num_rows),
        key=lambda index: hashlib.sha256(f"{seed}:{index}".encode("ascii")).digest(),
    )[:count]



@cache
def _require_math_verify():
    try:
        if version("math-verify") == "0.9.0":
            import math_verify

            return math_verify
    except (ImportError, PackageNotFoundError):
        pass
    raise RuntimeError(
        "GSM8K and MATH500 accuracy scoring requires Math-Verify 0.9.0. "
        "Install it with: python -m pip install 'math-verify[antlr4_13_2]==0.9.0'"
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
        # Math-Verify interprets lowercase e in LaTeX as Euler's constant.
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

        # Keep percentages intact when the extracted display is parsed again for scoring.
        if get_pct_val(objects[0]) is not None:
            display += "%"
    return objects, display


def gsm8k_gold(row: dict) -> str:
    return row["answer"].rsplit("####", 1)[-1].strip()


def extract_math_answer(text: str) -> str:
    return _parse_math(text, fragment=False)[1]


_LETTERS = "ABCDEFGHIJ"


def _choice_pack(row: dict) -> tuple[list[str], int]:
    choices = row.get("choices") or row.get("options")
    if isinstance(choices, list) and choices:
        token = str(row.get("answer", row.get("label"))).strip()
        if len(token) == 1 and token.isalpha():
            return [str(item) for item in choices], ord(token.upper()) - ord("A")
        return [str(item) for item in choices], int(token)
    correct = row.get("Correct Answer") or row.get("correct_answer")
    incorrect = [
        str(row[key])
        for key in (
            "Incorrect Answer 1",
            "Incorrect Answer 2",
            "Incorrect Answer 3",
            "incorrect_answer_1",
            "incorrect_answer_2",
            "incorrect_answer_3",
        )
        if row.get(key)
    ]
    texts = [str(correct), *incorrect]
    question = row.get("Question") or row.get("question") or ""
    shift = sum(question.encode()) % len(texts)
    return texts[shift:] + texts[:shift], (-shift) % len(texts)


def choice_prompt(row: dict) -> str:
    # EvalScope MultipleChoiceTemplate.SINGLE_ANSWER_COT.
    choices, _idx = _choice_pack(row)
    question = str(row.get("question") or row.get("Question") or row.get("problem") or "")
    letters = ",".join(_LETTERS[i] for i in range(len(choices)))
    options = "\n".join(f"{_LETTERS[i]}) {text}" for i, text in enumerate(choices))
    return (
        "Answer the following multiple choice question. The last line of your response "
        "should be of the following format: 'ANSWER: [LETTER]' (without quotes) where "
        f"[LETTER] is one of {letters}. Think step by step before answering.\n\n"
        f"{question}\n\n"
        f"{options}"
    )


def choice_gold(row: dict) -> str:
    _choices, idx = _choice_pack(row)
    return _LETTERS[idx]


_MCQ_MARKER = re.compile(r"\banswer[ \t]*\**[ \t]*:[ \t]*", re.IGNORECASE)
_MCQ_OPTION = re.compile(
    r"(?:(?:[*$]|\\\(|\\(?:boxed|fbox|text|textbf|mathbf|mathrm)\s*\{|[\[(（【])\s*)*"
    r"([A-J])"
    r"(?:\s*(?:\\\)|[*$\])}）】]))*[.!]?",
    re.IGNORECASE,
)
_MCQ_REJECTED_OPTION = re.compile(r"[,，]\s*not\s+([A-J])\s*[.!]?$", re.IGNORECASE)


def extract_mcq(text: str) -> str | None:
    markers = list(_MCQ_MARKER.finditer(text))
    rejected_option = None
    if markers:
        answer = text[markers[-1].end():].split("\n", 1)[0]
        # Accept an explicit choice followed by a rejected alternative.
        rejected_option = _MCQ_REJECTED_OPTION.search(answer)
        if rejected_option:
            answer = answer[:rejected_option.start()]
    else:
        answer = text
    match = _MCQ_OPTION.fullmatch(answer.strip())
    if not match:
        return None
    option = match[1].upper()
    return None if rejected_option and option == rejected_option[1].upper() else option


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


def extract_code(text: str, *, allow_unclosed: bool = False) -> str:
    closing_fence = r"```|\Z" if allow_unclosed else "```"
    block = re.search(rf"```[^\n]*\n(.*?)(?:{closing_fence})", text, flags=re.DOTALL)
    code = block.group(1) if block else text
    return textwrap.dedent(code).strip("\r\n")


def _top_level_functions(code: str) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    try:
        tree = ast.parse(code)
        # A function body with a return can parse as a module but cannot compile.
        compile(tree, "<evaluation code>", "exec")
    except SyntaxError:
        return []
    return [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]


def align_function_name(
    code: str, name: str | None, functions: list[ast.FunctionDef | ast.AsyncFunctionDef]
) -> str:
    if name is None or not functions or any(function.name == name for function in functions):
        return code
    # Keep the original binding so recursive calls still resolve.
    return f"{code}\n{name} = {functions[0].name}"


def _first_text(value) -> str:
    if isinstance(value, (list, tuple)):
        value = value[0] if value else ""
    if isinstance(value, str) and value:
        return value
    return ""


def _row_text(row: dict, source, join: str | None = None, first: bool = False) -> str:
    keys = (source,) if isinstance(source, str) else tuple(source)
    if join is not None:
        parts = []
        for key in keys:
            value = row.get(key)
            if value:
                parts.append(value)
        return join.join(parts)
    if first:
        for key in keys:
            text = _first_text(row.get(key))
            if text:
                return text
        return ""
    for key in keys[:-1]:
        value = row.get(key)
        if value:
            return value
    return row[keys[-1]]


def _assert_name(row: dict) -> str | None:
    tests = row.get("test_list") or []
    if not tests:
        return None
    reference = row.get("code")
    if isinstance(reference, str):
        names = {function.name for function in _top_level_functions(reference)}
        try:
            test = ast.parse(tests[0])
        except SyntaxError:
            pass
        else:
            for node in ast.walk(test):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    if node.func.id in names:
                        return node.func.id
    match = re.search(r"assert\s*\(?\s*([A-Za-z_]\w*)\s*\(", tests[0])
    return match.group(1) if match else None


def _program_humaneval(row: dict, generation: str, name: str) -> str:
    code = extract_code(generation)
    functions = _top_level_functions(code)
    prompt = row["prompt"]
    if functions:
        def_at = prompt.find(f"def {name}")
        header = prompt[:def_at] if def_at >= 0 else ""
        code = header + code
    else:
        code = prompt + "\n" + textwrap.indent(code, "    ")
    return code + "\n" + row["test"] + f"\ncheck({name})\n"


def _program_mbpp(row: dict, generation: str, name: str | None) -> str:
    code = extract_code(generation.partition("[DONE]")[0], allow_unclosed=True)
    code = re.split(r'\n(?:assert\b|"""|if __name__\s*==|# Example usage\b)', code, maxsplit=1)[0]
    code = align_function_name(code, name, _top_level_functions(code))
    setup = row.get("test_setup_code") or ""
    tests = "\n".join(row.get("test_list") or [])
    return setup + "\n" + code + "\n" + tests + "\n"


# source: prompt fields; first non-empty wins. join concatenates them.
# first: use item 0 of a list. suffix is appended to the prompt.
_BOXED_SUFFIX = (
    "\nPlease reason step by step, and put your final answer within \\boxed{}."
)
_MATH_SCORE = {"predict": extract_math_answer, "match": _match_math}
_CHOICE_SCORE = {
    "gold": choice_gold,
    "predict": extract_mcq,
    "match": lambda pred, gold: pred == gold,
}
DATASETS = {
    "gsm8k": {
        "source": ("question",),
        "suffix": _BOXED_SUFFIX,
        "score": {**_MATH_SCORE, "gold": gsm8k_gold},
    },
    "math500": {
        "source": ("problem", "question"),
        "suffix": _BOXED_SUFFIX,
        "score": {**_MATH_SCORE, "gold": lambda row: row["answer"]},
    },
    "humaneval": {
        "source": ("prompt",),
        "score": {
            "entry": lambda row: row["entry_point"],
            "program": _program_humaneval,
            "timeout_s": 4.0,
        },
    },
    "mbpp": {
        "source": ("text", "prompt"),
        "score": {
            "entry": _assert_name,
            "program": _program_mbpp,
            "timeout_s": 20.0,
        },
    },
    "mtbench": {
        "source": ("turns", "prompt"),
        "first": True,
    },
    "mmlu": {
        "source": ("question",),
        "choice": "mmlu",
        "sample_seed": 1,
        "score": _CHOICE_SCORE,
    },
    "gpqa": {
        "source": ("Question", "question"),
        "choice": "gpqa",
        "score": _CHOICE_SCORE,
    },
}


def dataset_spec() -> dict:
    spec = DATASETS.get(dataset_name)
    if spec is None:
        known = ", ".join(DATASETS)
        raise RuntimeError(
            f"Unknown dataset_name={dataset_name!r}. Known datasets: {known}."
        )
    return {**spec, "path": os.path.join(dataset_path, f"{dataset_name}.jsonl")}


def source_text(row: dict, dataset_config: dict) -> str:
    if dataset_config.get("choice"):
        return choice_prompt(row)
    return _row_text(
        row, dataset_config["source"], dataset_config.get("join"), bool(dataset_config.get("first"))
    )


# HumanEval/MBPP only.
accuracy_workers = 8


def _run_code_program(program: str, timeout_s: float) -> bool:
    try:
        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys\n"
                "exec(compile(sys.stdin.read(), '<evaluation code>', 'exec', optimize=0), {})\n",
            ],
            input=program.encode(),
            timeout=timeout_s,
            capture_output=True,
        )
    except subprocess.TimeoutExpired:
        return False
    return completed.returncode == 0


def score_code_records(rows: list[dict], records: list[dict], scoring: dict) -> None:
    entries = []
    programs = []
    for row, record in zip(rows, records):
        entry = scoring["entry"](row)
        entries.append(entry)
        programs.append(scoring["program"](row, record["text"], entry))
    workers = max(accuracy_workers, 1)
    timeout_s = scoring["timeout_s"]
    print(
        f"START CODE EVAL  n={len(programs)}  workers={workers}  "
        f"timeout_s={timeout_s}"
    )
    with ThreadPoolExecutor(max_workers=workers) as pool:
        passed = list(pool.map(lambda program: _run_code_program(program, timeout_s), programs))
    for record, entry, ok in zip(records, entries, passed):
        record["label"] = entry
        record["pred"] = ok
        record["outcome"] = _outcome(ok, record["finish_reason"])
    print("CODE EVAL DONE")


@cache
def is_deepseek_v4_model(name: str) -> bool:
    config_path = os.path.join(name, "config.json")
    if os.path.isfile(config_path):
        with open(config_path, encoding="utf-8") as file:
            config = json.load(file)
        model_type = config.get("model_type")
        architectures = config.get("architectures") or ()
        if model_type or architectures:
            return model_type == "deepseek_v4" or any(
                arch in ("DeepseekV4ForCausalLM", "DeepseekV4ForConditionalGeneration")
                for arch in architectures
            )
    model_id = os.path.basename(name.rstrip("/")).lower().replace("_", "-")
    return re.match(r"deepseek-v4(?=$|-)", model_id) is not None


def _encode_deepseek_v4_simple(
        messages: list[dict[str, str]],
        enable_thinking: bool,
) -> str:
    """Single-turn fallback matching encoding_dsv4.encode_messages."""
    bos = "<｜begin▁of▁sentence｜>"
    user_tok = "<｜User｜>"
    asst_tok = "<｜Assistant｜>"
    eos = "<｜end▁of▁sentence｜>"
    think_open = "<think>"
    think_close = "</think>"
    prompt = bos
    for msg in messages:
        role = msg["role"]
        content = msg.get("content") or ""
        if role == "system":
            prompt += content
        elif role == "user":
            prompt += user_tok + content
        elif role == "assistant":
            reasoning = msg.get("reasoning_content") or ""
            prompt += asst_tok
            if enable_thinking:
                prompt += think_open + reasoning + think_close
            else:
                prompt += think_close
            prompt += content + eos
    if messages and messages[-1]["role"] in ("user", "developer"):
        prompt += asst_tok + (think_open if enable_thinking else think_close)
    return prompt


def encode_deepseek_v4_prompt(
        messages: list[dict[str, str]],
        enable_thinking: bool = False,
) -> str:
    thinking_mode = "thinking" if enable_thinking else "chat"
    try:
        from vllm.tokenizers.deepseek_v4_encoding import encode_messages
        return encode_messages(messages, thinking_mode=thinking_mode)
    except ImportError:
        pass
    encoding_file = os.path.join(model_name, "encoding", "encoding_dsv4.py")
    if os.path.isfile(encoding_file):
        import importlib.util
        spec = importlib.util.spec_from_file_location("encoding_dsv4", encoding_file)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.encode_messages(messages, thinking_mode=thinking_mode)
    return _encode_deepseek_v4_simple(messages, enable_thinking)


def apply_model_chat_template(
        tokenizer,
        messages: list[dict[str, str]],
        enable_thinking: bool = False,
) -> str:
    # DeepSeek-V4 has no Jinja template; use encoding/encoding_dsv4.py.
    if is_deepseek_v4_model(model_name):
        return encode_deepseek_v4_prompt(messages, enable_thinking)
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )


def main():
    dataset_config = dataset_spec()
    scoring = dataset_config.get("score") if score_accuracy else None
    code_scoring = scoring is not None and "program" in scoring
    lines = list(read_jsonl(dataset_config["path"]))

    if num_prompts > len(lines):
        raise RuntimeError(
            f"Requested num_prompts={num_prompts}, "
            f"but {dataset_name} has {len(lines)} lines."
        )
    mmlu_indices = None
    if dataset_name == "mmlu":
        mmlu_indices = select_mmlu_indices(len(lines), num_prompts, dataset_config["sample_seed"])
        lines = [lines[index] for index in mmlu_indices]
    else:
        lines = lines[:num_prompts]
    if scoring is not None and dataset_name in {"gsm8k", "math500"}:
        _require_math_verify()
    questions = [source_text(row, dataset_config) for row in lines]
    labels = None
    if scoring is not None and not code_scoring:
        labels = [scoring["gold"](row) for row in lines]

    tokenizer = get_tokenizer(model_name, trust_remote_code=True)
    sampling_kwargs = generation_config["sampling"]
    enable_thinking = generation_config["chat_template"]["enable_thinking"]
    prompt_prefix = dataset_config.get("prefix") or ""
    prompt_suffix = dataset_config.get("suffix") or ""

    prompts = []
    for q in questions:
        prompt = apply_model_chat_template(
            tokenizer,
            [{"role": "user", "content": prompt_prefix + q + prompt_suffix}],
            enable_thinking=enable_thinking,
        )
        prompts.append(prompt)
    inputs = prompts

    stamp = time.strftime("%Y%m%d_%H%M%S")
    profile_out = None
    run_kwargs = dict(llm_kwargs)
    if enable_profiling:
        profile_out = os.path.abspath(
            os.path.join(profiler_dir, f"profile_{stamp}")
        )
        os.makedirs(profile_out, exist_ok=True)
        run_kwargs["profiler_config"] = {
            "profiler": "torch",
            "torch_profiler_dir": profile_out,
            "torch_profiler_with_stack": profile_python_stack,
            "max_iterations": max_profile_iterations,
        }
    llm = LLM(**run_kwargs)
    spec_enabled = spec_decode_enabled(llm)
    num_speculative_tokens = num_speculative_tokens_from_llm(llm)

    sampling_params = SamplingParams(
        output_kind=RequestOutputKind.FINAL_ONLY, **sampling_kwargs
    )

    warmup_baseline = None
    n_warmup = min(num_warmup_prompts, len(inputs)) if enable_profiling else 0
    if n_warmup > 0:
        print(f"START WARMUP  n={n_warmup}")
        llm.generate(inputs[:n_warmup], sampling_params)
        warmup_baseline = collect_engine_metrics(
            llm.get_metrics(), num_speculative_tokens
        )
        print("WARMUP DONE")

    in_flight = resolved_max_in_flight(len(inputs))
    print(
        f"START GENERATION  dataset={dataset_name}  n={len(inputs)}  "
        f"max_in_flight={max_in_flight}  "
        f"resolved={'all' if in_flight <= 0 else in_flight}"
    )
    if enable_profiling:
        print(
            f"START PROFILE  dir={profile_out}  "
            f"max_iterations={max_profile_iterations}"
        )
        llm.start_profile()

    t0 = time.perf_counter()
    outputs = generate_with_in_flight(llm, inputs, sampling_params)
    wall_time = time.perf_counter() - t0

    if enable_profiling:
        llm.stop_profile()
        print("STOP PROFILE")
        if profiler_dump_wait_s > 0:
            time.sleep(profiler_dump_wait_s)
        analyse_profiler_traces(profile_out)

    records = collect_request_records(outputs, questions, labels, scoring)
    if code_scoring:
        score_code_records(lines, records, scoring)
    answer_file, metrics_file = result_paths(stamp)
    write_answer_jsonl(answer_file, records)
    engine = collect_engine_metrics(llm.get_metrics(), num_speculative_tokens)
    if warmup_baseline is not None:
        engine = subtract_engine_metrics(engine, warmup_baseline)
    acc = compute_accuracy_metrics(records) if scoring is not None else None
    if acc is not None and dataset_name == "mmlu":
        acc["subject_counts"] = dict(
            collections.Counter(row.get("subject") or "unknown" for row in lines)
        )
    tp = compute_throughput_metrics(records, wall_time)
    lat = compute_latency_metrics(records, engine)
    spec = compute_spec_decode_metrics(engine, num_speculative_tokens, spec_enabled)
    run_config = collect_run_config(
        llm,
        run_kwargs,
        sampling_params,
        profile_out,
        dataset_config=dataset_config,
        scoring=scoring,
        sampling_kwargs=sampling_kwargs,
        enable_thinking=enable_thinking,
    )
    if mmlu_indices is not None:
        run_config["eval"].update(
            mmlu_sample_seed=dataset_config["sample_seed"],
            mmlu_sample_indices=mmlu_indices,
        )
    write_metrics_json(metrics_file, acc, tp, lat, spec, run_config)
    print_benchmark_results(acc, tp, lat, spec)
    print(f"Wrote: {answer_file}")
    print(f"Wrote: {metrics_file}")
    if profile_out is not None:
        print(f"Profiler traces: {profile_out}")



# =====================================================================
# 最小可运行改动（不做任何口径对齐，其余全部保持上游默认）
# =====================================================================
# ---- 必须改：否则直接报错 / 跑不动 ----
model_name = "/hpfs/huawei/lzx/weights/xingchen4/29b_12.05T_wodsa_id20_s3_256k_8_260903_1000_final_hf"
draft_name = "/hpfs/huawei-2607/shangxt/Telecom-29B/open_perfect_80w_no_thinking_full_vocab_1014_32_96_b15/checkpoints/checkpoint_best"
# 上游默认 method="dflash"（配 Qwen3-8B-DFlash）；我们的草稿是 dspark
llm_kwargs["speculative_config"] = {
    "method": "dspark",
    "model": draft_name,
    "num_speculative_tokens": 15,     # 与上游一致
}
# 上游默认 tensor_parallel_size=1（Qwen3-8B）；29B 单卡放不下，硬件必需改成 4
llm_kwargs["tensor_parallel_size"] = 4

dataset_path = "/hpfs/huawei-2607/shangxt/evaldata"     # 上游默认 /home/datasets
results_dir = "/hpfs/yfb/runs/tmp/vllm-tools-29b"       # 上游默认 /home/results（不可写）
score_accuracy = False     # 我们的行没有 answer 字段，gsm8k_gold() 会 KeyError

# 我们的 gsm8k.jsonl 只有 turns 字段（上游默认 source=("question",) → row["question"] KeyError）；
# 且 boxed 后缀已经内置在 turns 文本里，所以去掉 suffix（否则会追加两遍）
DATASETS["gsm8k"]["source"] = ("turns",)
DATASETS["gsm8k"].pop("suffix", None)

# ---- 以下全部保持上游默认，仅列出来说明 ----
#   dataset_name = "gsm8k"        num_prompts = 100
#   max_num_seqs = 16             max_model_len = 2048      max_num_batched_tokens = 16*1024
#   gpu_memory_utilization = 0.95 enable_prefix_caching = False
#   enforce_eager = True          cudagraph_capture_sizes = [16]
#   seed = 42                     enable_deterministic = True（strict4，4 个变量）
#   generation_config.chat_template.enable_thinking = False
#   max_in_flight = 16            num_warmup_prompts = 16（仅 enable_profiling 时生效，普通评测不预热）
#   sampling: temperature=0, top_p=1, top_k=0, max_tokens=2048
#   p_i 精度 round(rate, 2)

if __name__ == "__main__":
    import multiprocessing as mp
    mp.freeze_support()
    main()
