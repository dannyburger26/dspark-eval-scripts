#!/usr/bin/env bash
# 4 机 PD 分离起服务：pergroup-ttft 4 pod + 草稿 128k-1221/ckpt3 + 代码 = 容器出厂 + sfa-dcp。
# 给宿主机上的 eval-bench-think.sh（--target http://localhost:9000/v1）准备服务。
#
# 集群：tele-4nodes-1m-{p,d}node-yfb-pergroup-ttft-{master,worker}-0（2P2D，每 pod 一个引擎，API 7100）
# 工程：/hpfs/huawei/yfb/indexshare_TeleChat4-285B-4node-2P1D-1M-cmp-pergroup-ttft（缺内容时自动从 cmp-dspark 复制）
# 代码：vllm-ascend sfa-dcp-only(385732477) + vllm 出厂(0d296ae037)；vllm.sh 删 VLLM_PER_GROUP_KV_POOLS（保留 FUSE_SFA_DCP）
# 草稿：/hpfs/huawei/xxd/train/weights/weights-285b-128k-gqa-swa-think-xuxun-1221/checkpoints/3
#
# 流程：检查 → 工程整备（pod 名 sed / per-group 删 / 草稿 sed）→ 4 pod 拉代码并校验 SHA →
#       优雅停机 → vllm.sh start → 等 7100×4 → 校验（日志落点/草稿生效/无 per-group）→
#       proxy.sh start → 冒烟（经 proxy 发 1 条 chat）→ 起 localhost:9000 路由 → 验证。
#   localhost:9000 路由（scripts/tmp/pd_port9000_router.py）：
#       GET /metrics → 合并两台 D 引擎（evaluate.py 的 AL = 全集群口径，必需，否则 evaluate.py 直接退出）
#       GET /v1/models、/health → P master 引擎 7100（guidellm 取模型名）
#       其它（chat/completions 等）→ proxy(P master pod 8000) 字节级透传（流式 SSE 兼容）
#
# 用法（宿主机 pm-1f3f0182，cd /hpfs/huawei/yfb/dspark-eval-scripts 后单行粘贴）：
#   DRY_RUN=1 bash scripts/exp/pd_start_128k3_ckpt3.sh      # 只看口径 + 工程当前状态（含主模型/草稿），不动任何东西
#   sudo bash scripts/exp/pd_start_128k3_ckpt3.sh bg         # 正式后台跑（约 30~40 分钟到就绪）
# 可覆盖：DRAFT= POD_TAG= W= W_SRC= VA= VL= OUT_ROOT=
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EVAL_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$EVAL_ROOT"

W="${W:-/hpfs/huawei/yfb/indexshare_TeleChat4-285B-4node-2P1D-1M-cmp-pergroup-ttft}"
W_SRC="${W_SRC:-/hpfs/huawei/yfb/indexshare_TeleChat4-285B-4node-2P1D-1M-cmp-dspark}"
POD_TAG="${POD_TAG:-pergroup-ttft}"
DRAFT="${DRAFT:-/hpfs/huawei/xxd/train/weights/weights-285b-128k-gqa-swa-think-xuxun-1221/checkpoints/3}"
VA="${VA:-385732477}"      # vllm-ascend sfa-dcp-only（容器出厂 + SFA/DCP）
VL="${VL:-0d296ae037}"     # vllm 出厂
NS=lql
GIT_PROXY='http://10.127.45.129:3128'
OUT_ROOT="${OUT_ROOT:-/hpfs/huawei/yfb/pd-start-128k3}"
DRY="${DRY_RUN:-0}"

log() { echo "[$(date '+%F %T')] $*"; }

pods() { sudo kubectl get pods -n "$NS" -o name | grep -- "-yfb-${POD_TAG}-" | cut -d/ -f2; }
all_ips() { sudo kubectl get pod -n "$NS" -o wide | grep -- "$POD_TAG" | awk '{print $6}'; }
d_ips() { sudo kubectl get pod -n "$NS" -o wide | grep -- "$POD_TAG" | grep dnode | awk '{print $6}'; }
p_master() { sudo kubectl get pod -n "$NS" -o wide | grep -- "$POD_TAG" | grep pnode | grep master | awk '{print $6}'; }

self_bg() {
  sudo mkdir -p "$OUT_ROOT" && sudo chmod 777 "$OUT_ROOT"
  BG_LOG="$OUT_ROOT/driver-$(date +%Y%m%d_%H%M%S).log"
  nohup bash "$0" > "$BG_LOG" 2>&1 &
  echo "后台运行: PID=$!"
  echo "run 目录: $OUT_ROOT"
  echo "日志    : $BG_LOG"
  echo "进度    : tail -f $BG_LOG"
  exit 0
}
[[ "${1:-}" == "bg" ]] && self_bg

echo "== 生效口径 =="
for v in W W_SRC POD_TAG DRAFT VA VL OUT_ROOT; do printf '  %-9s = %s\n' "$v" "${!v}"; done
printf '  %-9s = vllm-ascend %s(sfa-dcp) + vllm %s(出厂)  per-group=off\n' 代码 "$VA" "$VL"

# ---- 前置检查 ----
mapfile -t ALL_PODS < <(pods)
if [[ ${#ALL_PODS[@]} -ne 4 ]]; then
  echo "[ERR] ${POD_TAG} pods 只有 ${#ALL_PODS[@]} 个（应为 4），按 docs/285b-mtp-nocache-ops.md §1 重建容器"
  exit 1
fi
not_running=$(sudo kubectl get pods -n "$NS" | grep -- "$POD_TAG" | awk '$3 != "Running"' | wc -l)
if [[ "$not_running" != "0" ]]; then
  echo "[ERR] 有 $not_running 个 pod 非 Running（kubectl describe 看原因）"; exit 1
fi
log "[ok] 4 pods Running: ${ALL_PODS[*]}"

sudo test -d "$DRAFT" || { echo "[ERR] 草稿不存在: $DRAFT"; exit 1; }
sudo test -f "$DRAFT/config.json" || { echo "[ERR] 草稿没有 config.json: $DRAFT/config.json"; exit 1; }

# ---- 工程：缺内容就从原工程复制一份（原工程零接触）----
if [[ ! -f "$W/vllm.sh" ]]; then
  if [[ ! -f "$W_SRC/vllm.sh" ]]; then
    echo "[ERR] 原工程不可用：$W_SRC（没有 vllm.sh），用 W_SRC=<正确工程> 重跑"; exit 1
  fi
  if [[ "$DRY" == "1" ]]; then
    echo "[dry] 正式跑时将复制：$W_SRC → $W（排除 vllm_profile，并把副本 *.sh 内原工程路径改写为副本路径）"
  else
    log "复制原工程 → $W"
    if command -v rsync >/dev/null 2>&1; then
      sudo rsync -a --exclude 'vllm_profile' "$W_SRC/" "$W/"
    else
      sudo cp -a "$W_SRC" "$W" && sudo rm -rf "$W/pnode/vllm_profile" "$W/dnode/vllm_profile"
    fi
    sudo grep -rl "$W_SRC" "$W" --include='*.sh' 2>/dev/null | while IFS= read -r f; do
      [[ -n "$f" ]] && sudo sed -i "s#$W_SRC#$W#g" "$f"
    done || true
  fi
fi
if [[ ! -f "$W/vllm.sh" ]]; then
  [[ "$DRY" == "1" ]] && echo "[dry] $W 目前没有 vllm.sh（正式跑会复制）" || { echo "[ERR] $W 没准备好（无 vllm.sh）"; exit 1; }
fi
sudo test -f "$W/pnode/run_dp_template.sh" || { echo "[ERR] 缺 $W/pnode/run_dp_template.sh"; exit 1; }
sudo test -f "$W/dnode/run_dp_template.sh" || { echo "[ERR] 缺 $W/dnode/run_dp_template.sh"; exit 1; }

# ---- 草稿 block_size == 模板 num_speculative_tokens（跑之前必查）----
BS=$(sudo python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("block_size",""))' "$DRAFT/config.json" 2>/dev/null || true)
NSPEC=$(sudo grep -hoE '"num_speculative_tokens" *: *[0-9]+' "$W/pnode/run_dp_template.sh" "$W/dnode/run_dp_template.sh" 2>/dev/null \
        | grep -oE '[0-9]+' | sort -u | paste -sd' ' -)
echo "草稿 block_size=${BS:-<读不到>}   模板 num_speculative_tokens=${NSPEC:-<读不到>}"
if [[ -n "$BS" && -n "$NSPEC" && "$NSPEC" != "$BS" ]]; then
  echo "[ERR] 草稿 block_size($BS) != 模板 num_speculative_tokens($NSPEC)，先对齐再跑"; exit 1
fi

if [[ "$DRY" == "1" ]]; then
  echo "== 工程当前状态（正式跑会把草稿 sed 成上面 DRAFT，其余只改 pod 名 / 删 per-group）=="
  sudo grep -n '"model":' "$W/pnode/run_dp_template.sh" "$W/dnode/run_dp_template.sh" 2>/dev/null | sed 's/^/  /'
  echo "  -- 权重/模型相关行（主模型以此为准）--"
  sudo grep -nE '/hpfs/(nlp|huawei)/[a-zA-Z0-9_./-]+' "$W/pnode/run_dp_template.sh" 2>/dev/null | head -6 | sed 's/^/  /'
  echo "  -- per-group / sfa-dcp 环境变量 --"
  sudo grep -rn 'VLLM_PER_GROUP\|VLLM_ASCEND_FUSE_SFA_DCP' "$W" --include='*.sh' 2>/dev/null | head -6 | sed 's/^/  /'
  echo "  -- vllm.sh 里的 pod 名 --"
  sudo grep -rhoE 'tele-4nodes-1m-[a-z]+-yfb-[a-z0-9-]+' "$W" --include='*.sh' 2>/dev/null | sort -u | head -6 | sed 's/^/  /'
  echo "[dry] 只打印口径与检查，不跑"
  exit 0
fi

# 正式跑需要 root（kubectl/工程写盘都 sudo）
[[ "$(id -u)" = "0" ]] || { echo "[ERR] 正式跑请加 sudo（kubectl 提权 + /hpfs 写盘）"; exit 1; }

log "======== 1/6 工程整备 ========"
# ① pod 名改写（cmp-dspark 里烙的是 mtp-nocache，指向老集群会起错机器）
hits=$(sudo grep -rl 'mtp-nocache' "$W" --include='*.sh' 2>/dev/null || true)
if [[ -n "$hits" ]]; then
  echo "$hits" | while IFS= read -r f; do
    [[ -n "$f" ]] && sudo sed -i "s/mtp-nocache/$POD_TAG/g" "$f"
  done
  log "[ok] pod 名已改写 mtp-nocache → $POD_TAG"
fi
# ② 残留的原工程绝对路径改写（幂等）
hits=$(sudo grep -rl "$W_SRC" "$W" --include='*.sh' 2>/dev/null || true)
if [[ -n "$hits" ]]; then
  echo "$hits" | while IFS= read -r f; do
    [[ -n "$f" ]] && sudo sed -i "s#$W_SRC#$W#g" "$f"
  done
  log "[ok] 残留原工程路径已改写 → $W"
fi
# ③ per-group 关（出厂+sfa-dcp 组合：删 VLLM_PER_GROUP_KV_POOLS，保留 FUSE_SFA_DCP）
sudo grep -rl 'VLLM_PER_GROUP_KV_POOLS' "$W" --include='*.sh' 2>/dev/null | while IFS= read -r f; do
  [[ -n "$f" ]] && sudo sed -i '/VLLM_PER_GROUP_KV_POOLS/d' "$f"
done || true
nleft=$(sudo grep -rl 'VLLM_PER_GROUP_KV_POOLS' "$W" --include='*.sh' 2>/dev/null | wc -l)
log "[ok] per-group 环境变量已删（残留 $nleft 处，应为 0）；保留 FUSE_SFA_DCP=$(sudo grep -rh 'VLLM_ASCEND_FUSE_SFA_DCP' "$W" --include='*.sh' 2>/dev/null | head -1)"
# ④ 草稿 sed（沿用 replay_2300_3ckpt_2x.sh 的既有做法：改 pnode+dnode 模板的 "model": 字段）
sudo sed -i "s|\"model\": \"[^\"]*\"|\"model\": \"$DRAFT\"|" "$W/pnode/run_dp_template.sh" "$W/dnode/run_dp_template.sh"
log "[ok] 草稿已写入 pnode+dnode 模板 → $DRAFT"
sudo grep -n '"model":' "$W/pnode/run_dp_template.sh" "$W/dnode/run_dp_template.sh" | sed 's/^/  /'
# ⑤ 副本不得再引用本集群之外的 tele-4nodes-1m-*-yfb-* pod
bad=$(sudo grep -rhoE 'tele-4nodes-1m-[a-z]+-yfb-[a-z0-9-]+' "$W" --include='*.sh' 2>/dev/null \
      | grep -vE -- "-yfb-${POD_TAG}(\$|-)" | sort -u | head -3)
if [[ -n "$bad" ]]; then
  echo "[ERR] 工程里还引用了其它集群的 pod：$bad（确认 W= 指向正确工程后重跑）"; exit 1
fi

log "======== 2/6 拉代码（4 pod：vllm-ascend $VA + vllm $VL）========"
checkout_ok=1
for p in master-0 worker-0; do
  for j in pnode dnode; do
    pod="tele-4nodes-1m-${j}-yfb-${POD_TAG}-${p}"
    out=$(sudo kubectl exec -n "$NS" "$pod" -- bash -lc "export http_proxy=$GIT_PROXY https_proxy=$GIT_PROXY; cd /vllm-workspace/vllm-ascend && { git fetch https://github.com/dannyburger26/vllm-ascend.git sfa-dcp-only >/dev/null 2>&1 || true; }; git checkout -f $VA 2>&1 | tail -1; cd /vllm-workspace/vllm && { git fetch https://github.com/dannyburger26/vllm.git dspark-merged-20261222 >/dev/null 2>&1 || true; }; git checkout -f $VL 2>&1 | tail -1; echo VA_SHA=\$(cd /vllm-workspace/vllm-ascend && git rev-parse HEAD); echo VL_SHA=\$(cd /vllm-workspace/vllm && git rev-parse HEAD)" 2>&1)
    va=$(grep -o 'VA_SHA=[0-9a-f]*' <<<"$out" | cut -d= -f2)
    vl=$(grep -o 'VL_SHA=[0-9a-f]*' <<<"$out" | cut -d= -f2)
    log "-- $pod  ascend=${va:0:12} vllm=${vl:0:12}"
    if [[ -z "$va" || -z "$vl" || "$va" != "$VA"* || "$vl" != "$VL"* ]]; then
      echo "  [ERR] 代码版本不对：va=${va:-?} vl=${vl:-?}（fetch 失败/SHA 不存在）"; checkout_ok=0
    fi
  done
done
[[ "$checkout_ok" == "1" ]] || { echo "[ERR] 代码 checkout 失败，中止（看上面各 pod 输出）"; exit 1; }
log "[ok] 4 pod 代码 = vllm-ascend $VA（sfa-dcp）+ vllm $VL（出厂）"

log "======== 3/6 优雅停机（只杀本集群 4 pod 内的引擎进程，SIGTERM，绝不 pkill -9）========"
alive_before=0
for p in "${ALL_PODS[@]}"; do
  n=$(sudo kubectl exec "$p" -n "$NS" -- bash -c 'ps -eo pid,args | grep -E "VLLM::|EngineCore|DPCoordinator|vllm serve|multiproc" | grep -v grep | grep -v defunct | wc -l' 2>/dev/null)
  alive_before=$((alive_before + ${n:-0}))
  sudo kubectl exec "$p" -n "$NS" -- bash -c 'for pat in "vllm serve" "EngineCore" "DPCoordinator" multiproc "VLLM::"; do ps -eo pid,args | grep "$pat" | grep -v grep | awk "{print \$1}" | xargs -r kill 2>/dev/null; done' >/dev/null 2>&1
done
if [[ "$alive_before" -gt 0 ]]; then
  log "停机前发现 $alive_before 个引擎进程，等 90s 让 NPU 显存正确释放"
  sleep 90
else
  log "[ok] 4 pod 本来就没有引擎进程，跳过等待"
fi
clean=0
for r in 1 2 3 4 5; do
  ok=1
  for p in "${ALL_PODS[@]}"; do
    n=$(sudo kubectl exec "$p" -n "$NS" -- bash -c 'echo "$(ps -eo pid,args | grep -E "VLLM::|EngineCore|DPCoordinator|vllm serve|multiproc" | grep -v grep | grep -v defunct | wc -l) $(netstat -tulpn 2>/dev/null | grep -c ":7100")"' 2>/dev/null)
    set -- $n; [[ "${1:-0}" == "0" && "${2:-0}" == "0" ]] || ok=0
  done
  [[ "$ok" == "1" ]] && { clean=1; break; }
  sleep 20
done
[[ "$clean" == "1" ]] || echo "[warn] 5 轮后仍有进程/端口残留，继续但风险自负"

log "======== 4/6 起引擎（vllm.sh start）========"
sudo mkdir -p "$OUT_ROOT"
START_MARKER="$OUT_ROOT/engine_start.marker"
sudo touch "$START_MARKER"
(cd "$W" && yes y | sudo bash vllm.sh start) >> "$OUT_ROOT/vllm_start.log" 2>&1
log "vllm.sh start 已发出（等待 7100 就绪，最长 30 分钟）"
ready=0
for i in $(seq 1 60); do
  ok=0
  for ip in $(all_ips); do
    [ "$(curl -s -m 3 --noproxy '*' -o /dev/null -w '%{http_code}' "http://$ip:7100/v1/models" 2>/dev/null)" = "200" ] && ok=$((ok+1))
  done
  [[ "$ok" == "4" ]] && { log "[ok] 7100 就绪 4/4（第 $i 轮）"; ready=1; break; }
  [[ $((i % 4)) == 0 ]] && log "  [$i] 7100 就绪 $ok/4 ..."
  sleep 30
done
[[ "$ready" == "1" ]] || { echo "[ERR] 30 分钟未就绪：看 $OUT_ROOT/vllm_start.log 与 $W/{pnode,dnode}/*.log"; exit 1; }

log "======== 引擎配置校验 ========"
newest_p=$(ls -t "$W"/pnode/*.log 2>/dev/null | head -1)
newest_d=$(ls -t "$W"/dnode/*.log 2>/dev/null | head -1)
if [[ -z "$newest_p" || ! "$newest_p" -nt "$START_MARKER" ]]; then
  echo "[ERR] 新引擎日志没落在 $W/pnode（最新 ${newest_p:-无}）——pod 挂载钉在别的工程目录"
  echo "      处置：用本工程重建 pod（ACJOB_WORKING_DIR_* 指向 $W/{pnode,dnode}）后再跑"
  exit 1
fi
log "[ok] 引擎日志: $newest_p / $newest_d"
for f in "$newest_p" "$newest_d"; do
  sudo grep -aq "$DRAFT" "$f" 2>/dev/null || { echo "[ERR] $f 里没有草稿路径 $DRAFT —— 草稿没生效，中止"; exit 1; }
done
log "[ok] 草稿已生效（P/D 引擎日志均含 checkpoints/3 路径）"
pgline=$(sudo grep -ah 'Per-group KV pools enabled' "$newest_p" 2>/dev/null | tail -1 || true)
[[ -z "$pgline" ]] || { echo "[ERR] 引擎日志出现 per-group（$pgline）——环境变量没删干净或代码不对，中止"; exit 1; }
log "[ok] 无 per-group（符合 容器出厂+sfa-dcp 组合）"
echo "  -- 主模型/长度（记录用）--"
sudo grep -ahiE 'weights is|weights=' "$newest_p" 2>/dev/null | head -2 | sed 's/^/  /'
sudo grep -ahiE 'max_model_len|max model len' "$newest_p" 2>/dev/null | head -2 | sed 's/^/  /'

log "======== 5/6 起 proxy + 冒烟 ========"
(cd "$W" && yes y | sudo bash proxy.sh start) >> "$OUT_ROOT/proxy_start.log" 2>&1
sleep 5
PM=$(p_master)
D1=$(d_ips | head -1); D2=$(d_ips | tail -1)
log "P master=$PM   D1=$D1   D2=$D2"
MODEL_ID=$(curl -s --noproxy '*' -m 10 "http://$PM:7100/v1/models" | python3 -c 'import json,sys;print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null || true)
MODEL_ID="${MODEL_ID:-TeleChat3-285B}"
log "served model = $MODEL_ID；冒烟 1 条（首次要编译，可能数分钟）"
t0=$(date +%s)
smoke=$(curl -s --noproxy '*' -m 900 -X POST "http://$PM:8000/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$MODEL_ID\",\"messages\":[{\"role\":\"user\",\"content\":\"Say OK.\"}],\"max_tokens\":32,\"temperature\":0}")
dt=$(($(date +%s) - t0))
if [[ -z "$smoke" || ! "$smoke" =~ choices ]]; then
  echo "[ERR] 冒烟失败（${dt}s）：${smoke:0:300}"
  echo "      查 $OUT_ROOT/proxy_start.log 和 $W/{pnode,dnode}/*.log"
  exit 1
fi
log "[ok] 冒烟通过（${dt}s）：$(python3 -c 'import json,sys;d=json.load(sys.stdin);print(repr(d["choices"][0]["message"]["content"][:60]))' <<<"$smoke" 2>/dev/null || echo "(内容略)")"
for ip in $D1 $D2; do
  n=$(curl -s --noproxy '*' -m 10 "http://$ip:7100/metrics" | grep -c 'vllm:spec_decode' || true)
  log "  D 引擎 $ip 的 spec_decode 指标行数: $n"
done

log "======== 6/6 起 localhost:9000 路由（eval-bench-think.sh 直接用）========"
ROUTER="$EVAL_ROOT/scripts/tmp/pd_port9000_router.py"
ROUTER_SKIP=0
busy=$(ss -ltnp 2>/dev/null | grep -w ':9000' || true)
if [[ -n "$busy" ]]; then
  oldpid=$(grep -oP 'pid=\K[0-9]+' <<<"$busy" | head -1 || true)
  oldcmd=""; [[ -n "${oldpid:-}" ]] && oldcmd=$(ps -o args= -p "$oldpid" 2>/dev/null || true)
  if [[ "$oldcmd" == *pd_port9000_router.py* ]]; then
    log "9000 被旧 router（PID=$oldpid）占用，先停旧再起新"
    kill "$oldpid" 2>/dev/null || true; sleep 2
  else
    echo "[warn] 9000 被别的进程占用（$busy），不动它；router 不起，手动处理后自己起："
    echo "       nohup python3 $ROUTER --listen 127.0.0.1 --port 9000 --proxy http://$PM:8000 --engine http://$PM:7100 --metrics http://$D1:7100,http://$D2:7100 > $OUT_ROOT/router.log 2>&1 &"
    ROUTER_SKIP=1
  fi
fi
ROUTER_PID=""
if [[ "$ROUTER_SKIP" != "1" ]]; then
  nohup python3 "$ROUTER" --listen 127.0.0.1 --port 9000 \
    --proxy "http://$PM:8000" --engine "http://$PM:7100" \
    --metrics "http://$D1:7100,http://$D2:7100" > "$OUT_ROOT/router.log" 2>&1 &
  ROUTER_PID=$!
  log "router PID=$ROUTER_PID（日志 $OUT_ROOT/router.log）"
  sleep 3
  m9=$(curl -s --noproxy '*' -m 10 "http://127.0.0.1:9000/v1/models" | head -c 160)
  c9=$(curl -s --noproxy '*' -m 30 "http://127.0.0.1:9000/metrics" | grep -c 'vllm:spec_decode' || true)
  log "[ok] localhost:9000/v1/models → ${m9:0:120}..."
  log "[ok] localhost:9000/metrics 合并后 spec_decode 行数 = $c9"
  t0=$(date +%s)
  s9=$(curl -s --noproxy '*' -m 300 -X POST "http://127.0.0.1:9000/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"$MODEL_ID\",\"messages\":[{\"role\":\"user\",\"content\":\"Say OK once more.\"}],\"max_tokens\":16,\"temperature\":0}")
  if [[ -n "$s9" && "$s9" =~ choices ]]; then
    log "[ok] 经 localhost:9000 冒烟通过（$(($(date +%s) - t0))s）—— evaluate.py 的完整链路可用"
  else
    echo "[warn] 经 localhost:9000 冒烟失败（${s9:0:200}），看 $OUT_ROOT/router.log"
  fi
fi

log "======== 就绪汇总 ========"
echo "集群     : $POD_TAG 4 机 PD 分离（2P2D，引擎 API=podIP:7100，proxy=$PM:8000）"
echo "代码     : 容器出厂+sfa-dcp（vllm-ascend $VA / vllm $VL），per-group=off"
echo "草稿     : $DRAFT"
echo "直连口径 : http://$PM:8000/v1（proxy）；P/D 引擎 = <podIP>:7100"
echo "本机口径 : http://localhost:9000/v1（router PID=${ROUTER_PID:-未启动}，/metrics 合并两台 D 引擎 → AL=全集群）"
echo "评测命令 : cd ~/dspark && NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost bash eval-bench-think.sh"
echo "           （NO_PROXY 防 http_proxy 劫持 localhost 的 /metrics → 503；可选把 OUTPUT_DIR 改名区分本草稿）"
echo "停服务   : 按 docs/285b-mtp-nocache-ops.md §3 优雅停机；router: kill ${ROUTER_PID:-<router pid>}"
echo "产物     : $OUT_ROOT（driver/vllm_start/proxy_start/router 日志都在这）"
if [[ -n "$ROUTER_PID" ]]; then
  echo "pod 若重建 IP 会变：重启 router 单行 ="
  echo "  nohup python3 $ROUTER --listen 127.0.0.1 --port 9000 --proxy http://$(p_master):8000 --engine http://$(p_master):7100 --metrics http://$(d_ips | head -1):7100,http://$(d_ips | tail -1):7100 > $OUT_ROOT/router.log 2>&1 &"
fi
log "======== 全部完成 ========"
