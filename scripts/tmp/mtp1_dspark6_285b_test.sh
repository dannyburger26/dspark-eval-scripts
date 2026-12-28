#!/usr/bin/env bash
# 285B MTP1+DSpark 混合投机首轮测试（单 pod、TP16、eager、非 PD）。
# 用法（宿主机 pm-1f3f0182，sudo）：
#   bash scripts/tmp/mtp1_dspark6_285b_test.sh deploy
#   bash scripts/tmp/mtp1_dspark6_285b_test.sh start base|hybrid strict|perf
#   bash scripts/tmp/mtp1_dspark6_285b_test.sh ready
#   bash scripts/tmp/mtp1_dspark6_285b_test.sh replay <tag> <limit> <conc> <temp> <max_tokens>
#   bash scripts/tmp/mtp1_dspark6_285b_test.sh stop
#   bash scripts/tmp/mtp1_dspark6_285b_test.sh status
#   bash scripts/tmp/mtp1_dspark6_285b_test.sh preflight
#   bash scripts/tmp/mtp1_dspark6_285b_test.sh compare <tag1> <tag2>
#   POD=<pod> 可覆盖目标 pod（默认 tele-4nodes-1m-pnode-yfb-pergroup-ttft-master-0）
# 默认：POD=pergroup-ttft-master-0；DIR=/hpfs/huawei/yfb/mtp1-dspark6-285b
# 代码基线：vllm-ascend 006059699（容器出厂）+ patches/mtp1_dspark6-285b/ascend patch；
#           vllm 0d296ae037（容器出厂）+ patches/mtp1_dspark6-285b/vllm patch。
set -uo pipefail

NS="${NS:-lql}"
POD="${POD:-tele-4nodes-1m-pnode-yfb-pergroup-ttft-master-0}"
DIR="${DIR:-/hpfs/huawei/yfb/mtp1-dspark6-285b}"
REPO="${REPO:-/hpfs/huawei/yfb/dspark-eval-scripts}"
PATCH_DIR="${PATCH_DIR:-$REPO/patches/mtp1_dspark6-285b}"
WEIGHTS="${WEIGHTS:-/hpfs/nlp/yangzhihao/ckpts/Xing4_0-285B/285b_dsa_indexshare_id1_s2_mtpshare5_mtpindex_kv_share_1m_8_261207_5000_hf}"
DRAFT="${DRAFT:-/hpfs/huawei/lzx/weights-285b-128k-gqa-swa-think-xuxun-ckpt7-1217/checkpoints/checkpoint_best}"
VA_SHA="${VA_SHA:-006059699}"
VL_SHA="${VL_SHA:-0d296ae037}"
PORT="${PORT:-8010}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
MAX_BATCHED_TOKENS="${MAX_BATCHED_TOKENS:-16384}"
DCP_SIZE="${DCP_SIZE:-16}"
PROXY="${PROXY:-http://10.127.45.129:3128}"

cmd="${1:-}"; shift || true

KX() { sudo kubectl exec -n "$NS" "$POD" -- "$@"; }
pod_ip() { sudo kubectl get pod -n "$NS" "$POD" -o jsonpath='{.status.podIP}' 2>/dev/null; }
log() { echo "[$(date '+%F %T')] $*"; }

mkdir -p "$DIR" "$DIR/logs" "$DIR/runs"

stop_engine() {
  local pid
  pid="$(KX bash -c "cat '$DIR/engine.pid' 2>/dev/null" 2>/dev/null | tr -d '\r\n' || true)"
  if [[ "$pid" =~ ^[0-9]+$ ]]; then
    KX bash -c "if [ -r /proc/$pid/cmdline ] && tr '\0' ' ' < /proc/$pid/cmdline | grep -q 'vllm serve'; then kill -TERM $pid; echo TERM_SENT_$pid; else echo STALE_PID_$pid; fi" 2>&1 | tail -1
  else
    log "[warn] no valid $DIR/engine.pid; only reporting residual engines (not killing)"
  fi
  for i in $(seq 1 60); do
    n=$(KX bash -c 'npu-smi info 2>/dev/null | grep -c VLLMWorker || true' 2>/dev/null | tr -d '\r')
    [[ "${n:-1}" == "0" ]] && { log "NPU clean"; return 0; }
    sleep 10
  done
  log "[warn] NPU not clean after 600s; report only:"; KX bash -c 'ps -eo pid,args | grep -E "vllm serve|EngineCore|DPCoordinator|VLLM::" | grep -v grep | head -10' 2>&1 | head -12
  return 1
}

write_engine_script() {  # $1=arm(base|hybrid) $2=profile(strict|perf)
  local arm="$1" profile="$2" add spec logf
  spec="{\"method\":\"dspark\",\"num_speculative_tokens\":7,\"draft_sample_method\":\"greedy\",\"rejection_sample_method\":\"standard\",\"draft_decode_context_parallel_size\":1,\"model\":\"$DRAFT\"}"
  add='{"enable_cpu_binding": true, "enable_flashcomm1": true, "ascend_compilation_config": {"enable_npugraph_ex": true}'
  [[ "$arm" == hybrid ]] && add+=', "mtp1_dspark6": {}'
  add+='}'
  logf="$DIR/logs/engine_${arm}_${profile}.log"
  cat > "$DIR/engine_start.sh" <<EOS
#!/usr/bin/env bash
set -uo pipefail
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export VLLM_USE_V1=1 VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 VLLM_LOGGING_LEVEL=INFO
export OMP_NUM_THREADS=10 OMP_PROC_BIND=false
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=768 TASK_QUEUE_ENABLE=1 HCCL_OP_EXPANSION_MODE=AIV USE_MULTI_BLOCK_POOL=1
export VLLM_RPC_TIMEOUT=3600000 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export VLLM_ASCEND_ENABLE_FLASHCOMM1=1 VLLM_ASCEND_ENABLE_MLAPO=1
export CPU_AFFINITY_CONF=1 ASCEND_AGGREGATE_ENABLE=1 ASCEND_TRANSPORT_PRINT=1 ACL_OP_INIT_MODE=1
export PYTHONHASHSEED=0
export LD_PRELOAD=/usr/lib/aarch64-linux-gnu/libjemalloc.so.2:\${LD_PRELOAD:-}
unset LOCAL_RANK RANK WORLD_SIZE MASTER_ADDR MASTER_PORT
LOCAL_IP=\$(hostname -i | awk '{print \$1}')
export HCCL_IF_IP=\$LOCAL_IP GLOO_SOCKET_IFNAME=eno0 TP_SOCKET_IFNAME=eno0 HCCL_SOCKET_IFNAME=eno0
export HCCL_EXEC_TIMEOUT=600 HCCL_CONNECT_TIMEOUT=600
export HCCL_DETERMINISTIC=strict LCCL_DETERMINISTIC=1 ATB_MATMUL_SHUFFLE_K_ENABLE=0 CLOSE_MATMUL_K_SHIFT=1
if [[ "$profile" == strict ]]; then export ASCEND_LAUNCH_BLOCKING=1; fi
nohup vllm serve "$WEIGHTS" --host 0.0.0.0 --port $PORT \
  --tensor-parallel-size 16 --enable-expert-parallel \
  --seed 1024 --served-model-name TeleChat3-285B \
  --max-model-len $MAX_MODEL_LEN --decode-context-parallel-size $DCP_SIZE --cp-kv-cache-interleave-size 128 \
  --max-num-batched-tokens $MAX_BATCHED_TOKENS --max-num-seqs $MAX_NUM_SEQS \
  --trust-remote-code --gpu-memory-utilization 0.85 --enforce-eager --no-enable-prefix-caching \
  --speculative-config '$spec' --additional-config '$add' \
  --uvicorn-log-level error --reasoning-parser xing4_0 --enable-auto-tool-choice --tool-call-parser xing4_0 \
  --chat-template "$WEIGHTS/chat_template.jinja" --tokenizer-mode hf --enable-prompt-tokens-details \
  >> "$logf" 2>&1 &
echo \$! > "$DIR/engine.pid"
EOS
  chmod +x "$DIR/engine_start.sh"
}

wait_ready() {
  local ip i c
  ip="$(pod_ip)"; [[ -n "$ip" ]] || { log "[ERR] no pod IP"; return 1; }
  for i in $(seq 1 90); do
    c=$(curl -s --noproxy '*' -m 3 -o /dev/null -w '%{http_code}' "http://$ip:$PORT/v1/models" 2>/dev/null || true)
    [[ "$c" == "200" ]] && { log "[ok] ready http://$ip:$PORT/v1/models"; echo "$ip" > "$DIR/pod_ip"; return 0; }
    sleep 60
  done
  log "[ERR] not ready in 90min; see $DIR/logs/"
  return 1
}

case "$cmd" in
  preflight)
    python3 - "$WEIGHTS" "$DRAFT" "$PATCH_DIR" <<'PY'
import json
import os
import sys

w, d, pdir = sys.argv[1:4]
dc = json.load(open(os.path.join(d, "config.json"), encoding="utf-8"))
tc = json.load(open(os.path.join(w, "config.json"), encoding="utf-8"))
inner = dc.get("transformer_layer_config", {})
checks = []


def add(name, ok, detail=""):
    checks.append((name, bool(ok), detail))


add("target model_type=deepseek_v32", tc.get("model_type") == "deepseek_v32", str(tc.get("model_type")))
add("target num_hidden_layers=45", tc.get("num_hidden_layers") == 45, str(tc.get("num_hidden_layers")))
add("target num_nextn_predict_layers=1", tc.get("num_nextn_predict_layers") == 1, str(tc.get("num_nextn_predict_layers")))
add("draft block_size=7", dc.get("block_size") == 7, str(dc.get("block_size")))
add("draft sample_from_anchor=true", dc.get("sample_from_anchor") is True, str(dc.get("sample_from_anchor")))
add("draft markov_head_type=vanilla", dc.get("markov_head_type") == "vanilla", str(dc.get("markov_head_type")))
add("draft has no dspark_draft_topk", dc.get("dspark_draft_topk") is None, str(dc.get("dspark_draft_topk")))
add(
    "draft_vocab_size == target vocab",
    dc.get("draft_vocab_size") == tc.get("vocab_size"),
    f"{dc.get('draft_vocab_size')} vs {tc.get('vocab_size')}",
)
add("draft Qwen3DSparkModel GQA", inner.get("model_type") == "qwen3" and inner.get("num_key_value_heads") == 16, str(inner.get("model_type")))
add("draft 5 layers SWA 4096", inner.get("num_hidden_layers") == 5 and inner.get("sliding_window") == 4096, str(inner.get("num_hidden_layers")))
add("draft enable_confidence_head=true (adaptive off)", dc.get("enable_confidence_head") is True, str(dc.get("enable_confidence_head")))
for name, ok, detail in checks:
    print(("PASS" if ok else "FAIL"), name, detail)
for fname in ("285b-mtp1-dspark6-ascend.patch", "285b-mtp1-dspark6-vllm.patch"):
    path = os.path.join(pdir, fname)
    ok = os.path.isfile(path) and os.path.getsize(path) > 0
    checks.append((f"patch {fname}", ok, path))
    print(("PASS" if ok else "FAIL"), f"patch {fname}", path)
sys.exit(0 if all(ok for _, ok, _ in checks) else 1)
PY
    ;;
  compare)
    t1="${1:?tag1}"; t2="${2:?tag2}"
    python3 - "$DIR/logs/replay_${t1}.log" "$DIR/logs/replay_${t2}.log" "$t1" "$t2" <<'PY'
import re
import sys

p1, p2, t1, t2 = sys.argv[1:5]


def parse(path):
    txt = open(path, encoding="utf-8", errors="replace").read()
    m = re.search(r"Δaccepted\s+(\d+)\s+Δdrafts\s+(\d+)\s+→\s+AL\s+=\s+([\d.]+)", txt)
    pm = re.search(r"per-position:\s*([^\n]+)", txt)
    if not m:
        raise SystemExit(f"[ERR] no AL line in {path}")
    return {
        "accepted": int(m.group(1)),
        "drafts": int(m.group(2)),
        "AL": m.group(3),
        "pos": pm.group(1).strip() if pm else "",
    }


a, b = parse(p1), parse(p2)
print(f"{t1}: accepted={a['accepted']} drafts={a['drafts']} AL={a['AL']} pos={a['pos']}")
print(f"{t2}: accepted={b['accepted']} drafts={b['drafts']} AL={b['AL']} pos={b['pos']}")
ok = all(a[k] == b[k] for k in ("accepted", "drafts", "AL", "pos"))
print(("PASS identical" if ok else "DIFF — not deterministic or not identical config"))
sys.exit(0 if ok else 1)
PY
    ;;
  deploy)
    log "deploy patch -> pod=$POD"
    KX bash -lc "set -e; export http_proxy=$PROXY https_proxy=$PROXY; cd /vllm-workspace/vllm-ascend && git fetch https://github.com/dannyburger26/vllm-ascend.git sfa-dcp-only >/dev/null 2>&1 || true; git checkout -f $VA_SHA >/dev/null 2>&1; rm -f vllm_ascend/worker/v2/spec_decode/mtp1_dspark6.py tests/ut/spec_decode/test_mtp1_dspark6_hybrid.py; git apply --check $PATCH_DIR/285b-mtp1-dspark6-ascend.patch && git apply $PATCH_DIR/285b-mtp1-dspark6-ascend.patch; cd /vllm-workspace/vllm && git fetch https://github.com/dannyburger26/vllm.git dspark-merged-20261222 >/dev/null 2>&1 || true; git checkout -f $VL_SHA >/dev/null 2>&1; git apply --check $PATCH_DIR/285b-mtp1-dspark6-vllm.patch && git apply $PATCH_DIR/285b-mtp1-dspark6-vllm.patch; printf 'ascend='; git -C /vllm-workspace/vllm-ascend log --oneline -1; git -C /vllm-workspace/vllm-ascend diff --stat | tail -3; printf 'vllm='; git -C /vllm-workspace/vllm log --oneline -1; git -C /vllm-workspace/vllm diff --stat | tail -2" 2>&1 | tee "$DIR/logs/deploy.log"
    ;;
  start)
    arm="${1:?base|hybrid}"; profile="${2:-strict}"; shift 2 || true
    log "start arm=$arm profile=$profile pod=$POD"
    stop_engine || { log "[ERR] cannot stop existing engine; abort"; exit 1; }
    write_engine_script "$arm" "$profile"
    KX bash "$DIR/engine_start.sh" || { log "[ERR] launch failed"; exit 1; }
    log "launched; log -> $DIR/logs/engine_${arm}_${profile}.log"
    ;;
  ready) wait_ready ;;
  gen) write_engine_script "${1:-hybrid}" "${2:-strict}"; bash -n "$DIR/engine_start.sh" && echo "[ok] wrote $DIR/engine_start.sh" ;;
  replay)
    tag="${1:?tag}"; lim="${2:-16}"; conc="${3:-1}"; temp="${4:-0}"; mt="${5:-256}"; shift 5 || true
    ip="$(cat "$DIR/pod_ip" 2>/dev/null || pod_ip)"
    [[ -n "$ip" ]] || { log "[ERR] no pod ip; run ready first"; exit 1; }
    out="$DIR/runs/${tag}"
    mkdir -p "$out"
    log "replay tag=$tag service=http://$ip:$PORT limit=$lim conc=$conc temp=$temp max_tokens=$mt out=$out"
    SERVICE_URL="http://$ip:$PORT" PREFLIGHT_URL="http://$ip:$PORT" METRICS_URLS="http://$ip:$PORT" \
      MODEL=TeleChat3-285B DATASET="${DATASET:-79dw4_full}" LIMIT="$lim" CONCURRENT="$conc" TEMPERATURE="$temp" \
      TIMEOUT="${TIMEOUT:-1800}" PAYLOAD_MAX_TOKENS="$mt" RUN_TAG="$tag" TATEST_DIR="$out" \
      bash "$REPO/scripts/exp/tatest_pod_replay.sh" 2>&1 | tee "$DIR/logs/replay_${tag}.log"
    ;;
  stop) stop_engine ;;
  status)
    log "pod=$POD ip=$(pod_ip)"; KX bash -c 'ps -eo pid,args | grep -E "vllm serve|EngineCore|DPCoordinator|VLLM::" | grep -v grep | head -5; echo port=$(ss -ltn 2>/dev/null | grep -c ":8010")' 2>&1 | head -20
    ;;
  *) sed -n '2,12p' "$0"; exit 2 ;;
esac
