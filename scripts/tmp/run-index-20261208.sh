#!/usr/bin/env bash
# 生成 run 索引：扫 $RUN_ROOT/{exp,tmp,misc}/<编号>_<脚本>/ 下的 meta.env 与 results 里的汇总 CSV，
# 写 $RUN_ROOT/INDEX.md 并打印到 stdout。零手写，用来替代手抄的「进程池」。
#
# 用法：
#   bash scripts/tmp/run-index-20261208.sh              # 默认 $WORK_ROOT/runs
#   RUN_ROOT=/hpfs/yfb/runs bash scripts/tmp/run-index-20261208.sh
#
# 注意：只覆盖 paths.sh 之后的新 run（带 meta.env 的编号目录）；
#       更早的日志在 $WORK_ROOT/logs/treedspark/ 下，不在索引里。
set -euo pipefail

RUN_ROOT="${RUN_ROOT:-${WORK_ROOT:-/hpfs/yfb}/runs}"
[[ -d "$RUN_ROOT" ]] || { echo "[err] RUN_ROOT 不存在: $RUN_ROOT" >&2; exit 1; }

python3 - "$RUN_ROOT" <<'PY'
import csv, glob, os, re, subprocess, sys

root = sys.argv[1]


def tail_text(path, nbytes=65536):
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - nbytes))
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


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


def script_running(script_path, name):
    """只认「正在执行这个脚本」的进程：命令行里出现 脚本路径 或 'bash <name>.sh'。
    不能用宽泛的 pgrep -f <name>——终端里 tail -f <run 目录>/log/... 也会命中。"""
    pats = []
    if script_path and script_path != "n/a":
        pats.append(re.escape(script_path))
    pats.append(r"bash[ ]+[^ ]*" + re.escape(name) + r"\.sh")
    for p in pats:
        try:
            r = subprocess.run(["pgrep", "-f", p], capture_output=True)
        except OSError:
            return False
        if r.returncode == 0:
            return True
    return False


def dir_referenced(run_dir):
    """有进程的 cmdline 引用了这个 run 目录（evaluate.py --output-dir / tail -f 等）。
    用来区分「同名脚本在跑」时到底是哪个 run 在跑。"""
    try:
        return subprocess.run(["pgrep", "-f", re.escape(run_dir)],
                              capture_output=True).returncode == 0
    except OSError:
        return False


def collect_results(d):
    """优先用 results/*summary.csv（顶层汇总）；没有才回落 results/*/*.csv。
    不能两者都算——每个任务目录下还有 guidellm 的 acceptance.csv，会重复计数。"""
    n_tasks = n_fail = 0
    als = []
    files = sorted(glob.glob(os.path.join(d, "results", "*summary.csv")))
    if not files:
        files = sorted(glob.glob(os.path.join(d, "results", "*", "*.csv")))
    for c in files:
        try:
            with open(c, newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    if not r:
                        continue
                    has_al = any(k in r for k in ("AL", "acceptance_length", "al"))
                    has_status = "status" in r
                    if not (has_al or has_status):
                        continue
                    n_tasks += 1
                    if has_status and (r.get("status") or "").upper() != "OK":
                        n_fail += 1
                    for k in ("AL", "acceptance_length", "al"):
                        try:
                            als.append(float(r[k]))
                            break
                        except (KeyError, TypeError, ValueError):
                            continue
        except (OSError, csv.Error):
            pass
    return n_tasks, n_fail, als


rows = []
for meta in glob.glob(os.path.join(root, "*", "*", "meta.env")):
    d = os.path.dirname(meta)
    kind = os.path.basename(os.path.dirname(d))
    base = os.path.basename(d)
    kv = read_kv(meta)

    rid = kv.get("RUN_ID") or base.split("_", 1)[0]
    name = kv.get("RUN_NAME") or base.split("_", 1)[-1]
    ts = kv.get("RUN_TS", "")
    if len(ts) == 15 and ts[8] == "_":            # 20261208_143634
        ts_h = f"{ts[0:4]}-{ts[4:6]}-{ts[6:8]} {ts[9:11]}:{ts[11:13]}"
    else:
        ts_h = ts
    host = kv.get("HOST", "")
    env_kv = read_kv(os.path.join(d, "env.txt"))
    if host in ("", "n/a"):
        host = env_kv.get("HOSTNAME", "") or "n/a"
    host = host.split(".")[0]
    if len(host) > 22:
        host = host[:21] + "…"
    commit = kv.get("GIT_COMMIT", "")
    if kv.get("GIT_DIRTY_FILES", "0") not in ("", "0"):
        commit += "*"

    n_tasks, n_fail, als = collect_results(d)
    done = any("ALL DONE" in tail_text(p) for p in glob.glob(os.path.join(d, "log", "*.log")))
    has_log = bool(glob.glob(os.path.join(d, "log", "*")))
    active = dir_referenced(d)
    dry = env_kv.get("DRY_RUN", "") == "1" or (
        not n_tasks and not done and not active and not has_log)

    # 状态优先级：空跑 > 已完成 > 运行中 > 部分完成 > 无结果
    if dry:
        status = "空跑"
    elif done and n_tasks:
        status = "完成" if not n_fail else f"完成（失败 {n_fail}）"
    elif done:
        status = "完成（无汇总）"
    elif script_running(kv.get("SCRIPT", ""), name) and active:
        status = "运行中"
    elif n_tasks:
        status = f"部分完成（{n_tasks}）"
    else:
        status = "无结果"

    al = f"{min(als):.2f}~{max(als):.2f}（均值 {sum(als)/len(als):.2f}）" if als else "-"
    rows.append((ts or base, f"{kind}/{rid}", ts_h, name, host, commit,
                 n_tasks or "-", status, al))

rows.sort(key=lambda r: r[0], reverse=True)      # 按时间倒序（新的在上）

out = os.path.join(root, "INDEX.md")
lines = [
    "# run 索引",
    "",
    "> 由 `scripts/tmp/run-index-20261208.sh` 生成，勿手改；重新运行即可刷新。",
    f"> 根目录：`{root}`（commit 带 `*` 表示当时工作区有未提交改动）",
    "> 编号按 exp / tmp / misc 各自计数，所以必须带 kind 看；状态以日志里的 `ALL DONE` 为准。",
    "",
    "| run | 时间 | 脚本 | 主机 | commit | 任务 | 状态 | AL |",
    "|---|---|---|---|---|---:|---|---|",
]
for r in rows:
    lines.append("| " + " | ".join(str(x) for x in r[1:]) + " |")
lines += ["", f"共 {len(rows)} 个 run。", ""]

text = "\n".join(lines)
with open(out, "w", encoding="utf-8") as f:
    f.write(text)
print(text)
print(f"[ok] 已写 {out}", file=sys.stderr)
PY
