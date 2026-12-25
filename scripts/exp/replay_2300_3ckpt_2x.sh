#!/usr/bin/env bash
# 2300 题（79dw4_full）PD 分离回放：3 个 dspark 草稿 checkpoint × 2 遍，顺序 3 个先各一遍、再各一遍。
#   128k-2 → 80k-5 → 80k-3 → 128k-2 → 80k-5 → 80k-3
# 每轮：改草稿(pnode+dnode run_dp_template.sh) → 停旧引擎 → 起 P/D(vllm.sh) → 等 7100 → 起 proxy → 回放 → 下一轮。
# 在宿主机（pm-1f3f0182）跑，依赖 sudo kubectl。
#
# 用法（先 DRY 看草稿切换，不带参数只打印不跑）：
#   DRY=1 bash scripts/exp/replay_2300_3ckpt_2x.sh
#   bash scripts/exp/replay_2300_3ckpt_2x.sh          # 正式跑 6 轮
set -u

WORK=/hpfs/huawei/yfb/indexshare_TeleChat4-285B-4node-2P1D-1M-cmp-dspark
PNODE="$WORK/pnode/run_dp_template.sh"
DNODE="$WORK/dnode/run_dp_template.sh"
EVAL=/hpfs/huawei/yfb/dspark-eval-scripts
NS=lql

D128K=/hpfs/huawei/xxd/train/weights/weights-285b-128k-gqa-swa-think-xuxun-1221/checkpoints/2
D80K5=/hpfs/huawei/xxd/train/weights/weights-285b-80k-gqa-swa-think-xuxun-1221/checkpoints/5
D80K3=/hpfs/huawei/xxd/train/weights/weights-285b-80k-gqa-swa-think-xuxun-1221/checkpoints/3

# 轮次可用环境变量覆盖（空格分隔的 tag），用于断点续跑：
#   ROUNDS="80k5 80k3 128k2 80k5 80k3" bash scripts/exp/replay_2300_3ckpt_2x.sh
if [[ -n "${ROUNDS:-}" ]]; then
  read -ra ROUNDS <<< "$ROUNDS"
else
  ROUNDS=(128k2 80k5 80k3 128k2 80k5 80k3)
fi
declare -A DRAFT=([128k2]="$D128K" [80k5]="$D80K5" [80k3]="$D80K3")

# 草稿也可用环境变量 DRAFTS 覆盖/新增（空格分隔的 tag=path 对），例：
#   DRAFTS="128k3=/hpfs/.../128k.../checkpoints/3 80k8=/hpfs/.../80k.../checkpoints/8" \
#   ROUNDS="128k3 80k8" bash scripts/exp/replay_2300_3ckpt_2x.sh
if [[ -n "${DRAFTS:-}" ]]; then
  for _pair in $DRAFTS; do
    _tag="${_pair%%=*}"; _path="${_pair#*=}"
    [[ -n "$_tag" && "$_tag" != "$_path" ]] || { echo "[ERR] DRAFTS 项应为 tag=path，收到: $_pair"; exit 1; }
    DRAFT["$_tag"]="$_path"
  done
fi

get_ip() { sudo kubectl get pods -n "$NS" -o wide | grep -- "$1" | grep -m1 master | awk '{print $6}'; }

stop_engine() {
  echo "== 优雅停机（SIGTERM，等 90s）=="
  for p in $(sudo kubectl get pods -n "$NS" -o name | grep mtp-nocache | cut -d/ -f2); do
    sudo kubectl exec "$p" -n "$NS" -- bash -c 'for pat in "vllm serve" "EngineCore" "DPCoordinator" multiproc "VLLM::"; do ps -eo pid,args | grep "$pat" | grep -v grep | awk "{print \$1}" | xargs -r kill 2>/dev/null; done' >/dev/null 2>&1
  done
  sleep 90
}

set_draft() { # set_draft <path>
  sed -i "s|\"model\": \"[^\"]*\"|\"model\": \"$1\"|" "$PNODE" "$DNODE"
  echo "  draft -> $1"
}

start_engine() {
  cd "$WORK" && yes y | sudo bash vllm.sh start
}

start_proxy() {
  cd "$WORK" && yes y | sudo bash proxy.sh start
}

wait_ready() {
  local p d i ok
  p=$(get_ip pnode); d=$(get_ip dnode)
  for i in $(seq 1 60); do
    ok=0
    curl -sf --noproxy '*' "http://$p:7100/v1/models" >/dev/null 2>&1 && ok=$((ok+1))
    curl -sf --noproxy '*' "http://$d:7100/v1/models" >/dev/null 2>&1 && ok=$((ok+1))
    [ "$ok" = "2" ] && { echo "  [$i] P/D 就绪 (p=$p d=$d)"; return 0; }
    sleep 30
  done
  echo "  [ERR] 超时未就绪"; return 1
}

replay() { # replay <tag>
  local p d
  p=$(get_ip pnode); d=$(get_ip dnode)
  cd "$EVAL" && sudo env RUN_TAG="$1" DATASET=79dw4_full \
    SERVICE_URL="http://$p:8000" PREFLIGHT_URL="http://$p:7100" METRICS_URLS="http://$d:7100" \
    MODEL=TeleChat3-285B CONCURRENT=100 TEMPERATURE=0.8 TIMEOUT=1000 PAYLOAD_MAX_TOKENS=65536 LIMIT=2300 \
    bash scripts/exp/tatest_pod_replay.sh
}

if [[ "${DRY:-0}" == "1" ]]; then
  n=0
  total=${#ROUNDS[@]}
  for tag in "${ROUNDS[@]}"; do
    n=$((n+1))
    [[ -n "${DRAFT[$tag]:-}" ]] || { echo "[ERR] 未知 tag: $tag（可用: ${!DRAFT[*]}）"; exit 1; }
    echo "第 $n/$total 轮: $tag -> ${DRAFT[$tag]}"
  done
  exit 0
fi

n=0
total=${#ROUNDS[@]}
for tag in "${ROUNDS[@]}"; do
  n=$((n+1))
  echo "==== 第 $n/$total 轮: $tag ===="
  set_draft "${DRAFT[$tag]}"
  stop_engine
  start_engine
  wait_ready || { echo "[ERR] $tag 起引擎失败，跳过本轮"; continue; }
  start_proxy
  replay "$tag"
done
echo "==== 全部完成 ===="
