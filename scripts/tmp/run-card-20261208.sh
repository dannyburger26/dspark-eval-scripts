#!/usr/bin/env bash
# 打印可直接贴进本地笔记的 run 卡片：启动命令 / PID / 日志路径 / tail 命令 / 状态。
# 解决「本地想 tail 看日志，却要手抄 PID 和路径」的问题。
#
# 用法：
#   bash scripts/tmp/run-card-20261208.sh              # 全部 run（按时间倒序）
#   bash scripts/tmp/run-card-20261208.sh exp/0010     # 指定一个
#   bash scripts/tmp/run-card-20261208.sh 0010         # 只给编号也行（会匹配所有 kind）
#
# 启动命令按 env.txt 里的实际环境变量重建（只挑影响口径的那些），不是猜的。
set -euo pipefail

RUN_ROOT="${RUN_ROOT:-${WORK_ROOT:-/hpfs/yfb}/runs}"
[[ -d "$RUN_ROOT" ]] || { echo "[err] RUN_ROOT 不存在: $RUN_ROOT" >&2; exit 1; }

python3 - "$RUN_ROOT" "${1:-}" <<'PY'
import csv, glob, os, re, subprocess, sys

root, want = sys.argv[1], sys.argv[2].strip()

# 重建启动命令时保留的变量（其余如 PATH/LANG 不影响口径）
EXACT = {
    "DSH_ENV", "DATASET_DIR", "MLPERF_DIR", "TELECHAT_DIR", "DRAFT_TAG", "DRAFT_PATH",
    "MODEL_PATH", "NUM_SPEC", "REPEAT", "FORCE", "PER_TASK_RESTART", "MAX_NUM_SEQS",
    "MAX_CONCURRENCY", "WARMUP_MODE", "WARMUP_DATASET", "WARMUP_N", "MAX_TOKENS",
    "MAX_MODEL_LEN", "TP", "TREE_SPEC", "ENABLE_PREFIX_CACHING", "ENABLE_THINKING",
    "RESULTS_ROOT",
}
PREFIX = ("D35W", "DSWA", "D285", "D1014")


def read_kv(path):
    kv = {}
    try:
        for line in open(path, encoding="utf-8", errors="replace"):
            line = line.rstrip("\n")
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            kv[k.strip()] = v.strip()
    except OSError:
        pass
    return kv


def tail_text(path, nbytes=65536):
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - nbytes))
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


def newest(paths):
    paths = [p for p in paths if os.path.isfile(p)]
    return max(paths, key=os.path.getmtime) if paths else ""


def results_of(d):
    files = sorted(glob.glob(os.path.join(d, "results", "*summary.csv")))
    if not files:
        files = sorted(glob.glob(os.path.join(d, "results", "*", "*.csv")))
    n = fails = 0
    als = []
    for c in files:
        try:
            with open(c, newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    if not r or not any(k in r for k in ("AL", "acceptance_length", "al", "status")):
                        continue
                    n += 1
                    if (r.get("status") or "OK").upper() != "OK":
                        fails += 1
                    for k in ("AL", "acceptance_length", "al"):
                        try:
                            als.append(float(r[k]))
                            break
                        except (KeyError, TypeError, ValueError):
                            continue
        except (OSError, csv.Error):
            pass
    return n, fails, als


def pid_alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError):
        return False


cards = []
for meta in glob.glob(os.path.join(root, "*", "*", "meta.env")):
    d = os.path.dirname(meta)
    kind = os.path.basename(os.path.dirname(d))
    base = os.path.basename(d)
    kv = read_kv(meta)
    rid = kv.get("RUN_ID") or base.split("_", 1)[0]
    name = kv.get("RUN_NAME") or base.split("_", 1)[-1]
    label = f"{kind}/{rid}"
    if want and want not in (label, rid, base, name):
        continue

    ts = kv.get("RUN_TS", "")
    ts_h = f"{ts[0:4]}-{ts[4:6]}-{ts[6:8]} {ts[9:11]}:{ts[11:13]}" if len(ts) == 15 and ts[8] == "_" else ts
    env_kv = read_kv(os.path.join(d, "env.txt"))
    script = kv.get("SCRIPT", "")

    # 启动命令：脚本 + env.txt 里实际生效的口径变量
    parts = []
    for k in sorted(env_kv):
        if (k in EXACT or k.startswith(PREFIX)) and env_kv[k] != "":
            parts.append(f"{k}='{env_kv[k]}'")
    launch = (" ".join(parts + [f"bash {script}", "bg"])).strip()

    bg_log = newest(glob.glob(os.path.join(d, "log", "*.log")))
    vllm_log = newest(glob.glob(os.path.join(d, "log", "vllm", "*")))
    n, fails, als = results_of(d)
    done = any("ALL DONE" in tail_text(p) for p in glob.glob(os.path.join(d, "log", "*.log")))
    pid = kv.get("BG_PID", "")

    if done and n:
        status = "完成" if not fails else f"完成（失败 {fails}）"
    elif done:
        status = "完成（无汇总）"
    elif pid and pid_alive(pid):
        status = "运行中"
    elif n:
        status = f"部分完成（{n}）"
    else:
        status = "无结果"

    al = f"{min(als):.2f}~{max(als):.2f}（均值 {sum(als)/len(als):.2f}）" if als else "-"
    cards.append((ts or base, label, name, ts_h, status, n, al, launch, pid, bg_log, vllm_log, d))

cards.sort(key=lambda c: c[0], reverse=True)

if not cards:
    print(f"[err] 没找到匹配的 run（want={want!r}，根目录 {root}）", file=sys.stderr)
    sys.exit(1)

for _, label, name, ts_h, status, n, al, launch, pid, bg_log, vllm_log, d in cards:
    print(f"### {label} · {name} · {ts_h} · {status}")
    print()
    print("启动命令：")
    print("```shell")
    print(launch)
    print("```")
    print(f"- PID: {pid or '（未记录，老 run 没有 BG_PID）'}")
    print(f"- run 目录: `{d}`")
    if bg_log:
        print(f"- 日志: `{bg_log}`")
        print(f"- 进度: `tail -f {bg_log}`")
    if vllm_log:
        print(f"- vllm 日志: `{vllm_log}`")
    print(f"- 任务数: {n or '-'}；AL: {al}")
    print()
PY
