#!/usr/bin/env bash
# 自动串行跑 PD 2300：优先复用当前已就绪的服务；hybrid -> base（或当前是 base 则 base -> hybrid），
# 跑完自动解析 replay 日志并打印/落盘对比表。
#
# 用法（root）：
#   sudo bash scripts/tmp/pd_auto_2300_summary.sh
# 可选环境变量：
#   MAIN=/hpfs/.../pd_start_mtp1_dspark6_2300.sh
#   OUT_ROOT=/hpfs/huawei/yfb/mtp1-dspark6-285b/pd
#   LIMIT=2300
set -uo pipefail

if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then
  echo "[ERR] run as root: sudo bash $0" >&2
  exit 1
fi

NS="${NS:-lql}"
MAIN="${MAIN:-/hpfs/huawei/yfb/dspark-eval-scripts/scripts/tmp/pd_start_mtp1_dspark6_2300.sh}"
OUT_ROOT="${OUT_ROOT:-/hpfs/huawei/yfb/mtp1-dspark6-285b/pd}"
LIMIT="${LIMIT:-2300}"
POD_TAG="${POD_TAG:-mtp-nocache}"
PNODE_MASTER="${PNODE_MASTER:-tele-4nodes-1m-pnode-yfb-${POD_TAG}-master-0}"
PNODE_WORKER="${PNODE_WORKER:-tele-4nodes-1m-pnode-yfb-${POD_TAG}-worker-0}"
DNODE_MASTER="${DNODE_MASTER:-tele-4nodes-1m-dnode-yfb-${POD_TAG}-master-0}"
DNODE_WORKER="${DNODE_WORKER:-tele-4nodes-1m-dnode-yfb-${POD_TAG}-worker-0}"
PODS=("$PNODE_MASTER" "$PNODE_WORKER" "$DNODE_MASTER" "$DNODE_WORKER")

mkdir -p "$OUT_ROOT/logs" "$OUT_ROOT/runs"
LOG="$OUT_ROOT/logs/auto_2300_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
log() { echo "[$(date '+%F %T')] $*"; }
pod_ip() { sudo kubectl get pod -n "$NS" "$1" -o jsonpath='{.status.podIP}' 2>/dev/null; }

current_arm() {
  local pod="$PNODE_MASTER"
  sudo kubectl exec -n "$NS" "$pod" -- bash -lc 'if [ -f /vllm-workspace/vllm-ascend/vllm_ascend/worker/v2/spec_decode/mtp1_dspark6.py ]; then echo hybrid; else echo base; fi' 2>/dev/null | tr -d '\r\n'
}

service_ready() {
  local pod ip ok=0
  for pod in "${PODS[@]}"; do
    ip="$(pod_ip "$pod")"
    [[ -n "$ip" && "$(curl -s --noproxy '*' -m 3 -o /dev/null -w '%{http_code}' "http://$ip:7100/v1/models" 2>/dev/null)" == "200" ]] && ok=$((ok+1))
  done
  [[ "$ok" -eq 4 ]] || return 1
  ip="$(pod_ip "$PNODE_MASTER")"
  [[ "$(curl -s --noproxy '*' -m 5 -o /dev/null -w '%{http_code}' "http://$ip:8000/healthcheck" 2>/dev/null)" == "200" ]]
}

run_arm() {
  local arm="$1" rc=0
  if service_ready && [[ "$(current_arm)" == "$arm" ]]; then
    log "===== $arm 已就绪，直接 test${LIMIT}（不重启） ====="
    bash "$MAIN" "test${LIMIT}" "$arm"
    rc=$?
  else
    log "===== $arm 未就绪/不是当前臂，all${LIMIT}（自动切换） ====="
    bash "$MAIN" "all${LIMIT}" "$arm"
    rc=$?
  fi
  if [[ "$rc" -ne 0 ]]; then
    log "[ERR] $arm ${LIMIT} 返回非 0 (rc=$rc)"
  else
    log "[ok] $arm ${LIMIT} 完成"
  fi
  return "$rc"
}

arm_now="$(current_arm)"
if [[ -z "$arm_now" ]]; then
  log "[ERR] 无法判断当前 pod 代码臂"; exit 1
fi
if service_ready && [[ "$arm_now" == base ]]; then
  ORDER=(base hybrid)
else
  ORDER=(hybrid base)
fi
log "当前臂=$arm_now service_ready=$(service_ready && echo yes || echo no); 顺序=${ORDER[*]}"

rc_total=0
for arm in "${ORDER[@]}"; do
  run_arm "$arm" || rc_total=1
done

SUMMARY="$OUT_ROOT/runs/pd_compare_summary.md"
python3 - "$OUT_ROOT" "$LIMIT" "$SUMMARY" <<'PY'
import os
import re
import sys

out_root, limit, summary_path = sys.argv[1:4]
rows = []
for arm in ("base", "hybrid"):
    for n in (100, limit):
        path = os.path.join(out_root, "logs", f"replay_{arm}_pd_{n}_1221.log")
        if not os.path.isfile(path):
            continue
        text = open(path, encoding="utf-8", errors="replace").read()
        m = re.search(r"Δaccepted\s+(\d+)\s+Δdrafts\s+(\d+)\s+.*?AL\s*=\s*([0-9.]+)", text)
        if not m:
            continue
        acc, drafts, al = int(m.group(1)), int(m.group(2)), float(m.group(3))
        pm = re.search(r"per-position:\s*([^\n]+)", text)
        pos = []
        if pm:
            for x in pm.group(1).split():
                try:
                    pos.append(float(x) - 1.0)
                except ValueError:
                    pass
        failures = []
        for label in ("请求超时", "HTTP 500", "HTTP 400", "HTTP 502", "HTTP 503"):
            fm = re.search(re.escape(label) + r":\s*(\d+)次", text)
            if fm and int(fm.group(1)) > 0:
                failures.append(f"{label} {fm.group(1)}")
        ch = re.search(r"缓存命中率:\s*([0-9.]+)%", text)
        rows.append({
            "arm": arm, "n": n, "al": al, "pos": pos,
            "fail": "; ".join(failures) if failures else "0",
            "cache": (ch.group(1) + "%") if ch else "-",
        })

lines = ["# PD 2P1D 对比结果", "", f"- 数据集：79dw4_full，草稿：xuxun-1221，CONCURRENT=100，TEMPERATURE=0.8", ""]
lines.append("| 臂 | 题数 | AL | 真实 per-position（位1~位7） | 失败 | 缓存命中率 |")
lines.append("|---|---:|---:|---|---|---|")
for r in rows:
    pos = " ".join(f"{x:.4f}" for x in r["pos"]) if r["pos"] else "-"
    lines.append(f"| {r['arm']} | {r['n']} | {r['al']:.4f} | {pos} | {r['fail']} | {r['cache']} |")

def get(arm, n):
    for r in rows:
        if r["arm"] == arm and r["n"] == n:
            return r
    return None

lines.append("")
lines.append("## 差值（hybrid - base）")
lines.append("")
for n in (100, limit):
    b, h = get("base", n), get("hybrid", n)
    if not b or not h:
        continue
    da = h["al"] - b["al"]
    pct = (da / b["al"] * 100.0) if b["al"] else 0.0
    lines.append(f"- **{n} 题**：AL {b['al']:.4f} -> {h['al']:.4f}，**{da:+.4f}（{pct:+.2f}%）**")
    if len(b["pos"]) == len(h["pos"]) and b["pos"]:
        ds = [x - y for x, y in zip(h["pos"], b["pos"])]
        lines.append("  - per-position 差值：" + " ".join(f"{x:+.4f}" for x in ds))
text = "\n".join(lines) + "\n"
open(summary_path, "w", encoding="utf-8").write(text)
print(text)
print(f"[summary] {summary_path}")
PY

log "===== 汇总文件：$SUMMARY ====="
exit "$rc_total"
