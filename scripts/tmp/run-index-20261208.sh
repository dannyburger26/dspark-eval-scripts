#!/usr/bin/env bash
# 生成 run 索引：扫 $RUN_ROOT/{exp,tmp,misc}/<编号>_<脚本>/ 下的 meta.env 与 results/*summary.csv，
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
import csv, glob, os, subprocess, sys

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


def is_running(name):
    try:
        return subprocess.run(["pgrep", "-f", name], capture_output=True).returncode == 0
    except OSError:
        return False


rows = []
for meta in sorted(glob.glob(os.path.join(root, "*", "*", "meta.env")), reverse=True):
    d = os.path.dirname(meta)
    kv = {}
    for line in open(meta, encoding="utf-8", errors="replace"):
        line = line.rstrip("\n")
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        kv[k.strip()] = v.strip()

    base = os.path.basename(d)
    rid = kv.get("RUN_ID") or base.split("_", 1)[0]
    name = kv.get("RUN_NAME") or base.split("_", 1)[-1]
    ts = kv.get("RUN_TS", "")
    if len(ts) == 15 and ts[8] == "_":            # 20261208_143634
        ts = f"{ts[0:4]}-{ts[4:6]}-{ts[6:8]} {ts[9:11]}:{ts[11:13]}"
    host = (kv.get("HOST") or "").split(".")[0]
    commit = kv.get("GIT_COMMIT", "")
    if kv.get("GIT_DIRTY_FILES", "0") not in ("", "0"):
        commit += "*"

    n_tasks = n_fail = 0
    als = []
    for c in glob.glob(os.path.join(d, "results", "*summary.csv")):
        try:
            with open(c, newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    n_tasks += 1
                    if (r.get("status") or "").upper() != "OK":
                        n_fail += 1
                    try:
                        als.append(float(r["AL"]))
                    except (KeyError, TypeError, ValueError):
                        pass
        except OSError:
            pass

    done = any("ALL DONE" in tail_text(p) for p in glob.glob(os.path.join(d, "log", "*.log")))
    if is_running(name):
        status = "运行中"
    elif n_tasks and done:
        status = "完成" if not n_fail else f"完成（失败 {n_fail}）"
    elif n_tasks:
        status = f"部分完成（{n_tasks}）"
    else:
        status = "无结果"

    al = f"{min(als):.2f}~{max(als):.2f}（均值 {sum(als)/len(als):.2f}）" if als else "-"
    rows.append((rid, ts, name, host, commit, n_tasks or "-", status, al))

out = os.path.join(root, "INDEX.md")
lines = [
    "# run 索引",
    "",
    "> 由 `scripts/tmp/run-index-20261208.sh` 生成，勿手改；重新运行即可刷新。",
    f"> 根目录：`{root}`（commit 带 `*` 表示当时工作区有未提交改动）",
    "",
    "| run | 时间 | 脚本 | 主机 | commit | 任务 | 状态 | AL |",
    "|---|---|---|---|---|---:|---|---|",
]
for r in rows:
    lines.append("| " + " | ".join(str(x) for x in r) + " |")
lines += ["", f"共 {len(rows)} 个 run。", ""]

text = "\n".join(lines)
with open(out, "w", encoding="utf-8") as f:
    f.write(text)
print(text)
print(f"[ok] 已写 {out}", file=sys.stderr)
PY
