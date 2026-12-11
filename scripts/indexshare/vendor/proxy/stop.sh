#!/usr/bin/env bash
# 停 proxy（在 P master pod 内运行）
set -uo pipefail
PAT='load_balance_proxy_server_example.py'
mapfile -t pids < <(ps -ef | grep "$PAT" | grep -v grep | awk '{print $2}')
if [[ ${#pids[@]} -eq 0 ]]; then echo "[proxy] 没有在跑的 proxy"; exit 0; fi
for p in "${pids[@]}"; do
  mapfile -t subs < <(ps -ef | grep -- "--parent=$p" | grep -v grep | awk '{print $2}')
  for s in "${subs[@]}"; do kill -9 "$s" 2>/dev/null || true; done
  kill -9 "$p" 2>/dev/null || true
  echo "[proxy] killed $p (+${#subs[@]} 子进程)"
done
