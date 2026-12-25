#!/usr/bin/env bash
# 20 条样本、温度 0（贪心），四组输出一致性验证（都在 hold-1node 单机跑，只切代码）：
#   A 纯 target（出厂代码，不开投机）
#   B 容器初始 + dspark（出厂代码 + 草稿）
#   C sfa-dcp + dspark（sfa-dcp-only 分支 + FUSE_SFA_DCP=1）
#   D per-group + dspark（dspark-merged + PER_GROUP=1 + FUSE_SFA_DCP=1）
# 预期 A=B=C=D 逐字一致；C/D 与 A 出现差异 => 对应改动影响输出内容。
#
# 用法（宿主机，单行后台）：
#   mkdir -p /hpfs/huawei/yfb/tmp/consistency_4grp && cd /hpfs/huawei/yfb/dspark-eval-scripts && \
#     sudo nohup bash scripts/tmp/consistency-4grp-20261225.sh > /hpfs/huawei/yfb/tmp/consistency_4grp/run.log 2>&1 &
# 可选覆盖：TA_SRC / SAMPLES_N(默认20) / DRAFT_PATH / MAX_TOKENS(默认1024) / ONLY_GROUPS(默认"A B C D") / POD
set -o pipefail

POD="${POD:-hold-1node-yfb-master-0}"
NS=lql
DIR=/hpfs/huawei/yfb/tmp/consistency_4grp
TA_SRC="${TA_SRC:-$(ls /hpfs/huawei/lzx/TA-dataset/100/*79dw4* 2>/dev/null | head -1)}"
SAMPLES_N="${SAMPLES_N:-20}"
MAX_TOKENS="${MAX_TOKENS:-1024}"
WEIGHTS=/hpfs/nlp/yangzhihao/ckpts/Xing4_0-285B/285b_dsa_indexshare_id1_s2_mtpshare5_mtpindex_kv_share_1m_8_261207_5000_hf
DRAFT_PATH="${DRAFT_PATH:-/hpfs/huawei/xxd/train/weights/weights-285b-80k-gqa-swa-think-xuxun-1221/checkpoints/3}"
PROXY=http://10.127.45.129:3128
ASC_FORK=https://github.com/dannyburger26/vllm-ascend.git
VLLM_FORK=https://github.com/dannyburger26/vllm.git
KX() { sudo kubectl exec -n "$NS" "$POD" -- "$@"; }

mkdir -p "$DIR"
[[ -n "$TA_SRC" ]] || { echo "[ERR] 找不到 79dw4 流量文件（TA_SRC 未设）"; exit 1; }
echo "配置: TA_SRC=$TA_SRC  N=$SAMPLES_N  MAX_TOKENS=$MAX_TOKENS  DRAFT=$DRAFT_PATH  POD=$POD"

# ---------- 1) 抽样（宿主机 python3） ----------
if [[ ! -f "$DIR/samples.json" ]]; then
python3 - "$TA_SRC" "$SAMPLES_N" "$DIR/samples.json" <<'PY'
import json, sys
src, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
rows = []
for line in open(src, encoding="utf-8"):
    line = line.strip()
    if not line: continue
    try:
        r = json.loads(line)
        p = json.loads(r["payload"]) if "payload" in r else r
        if "messages" not in p: continue
        rows.append(p)
    except Exception:
        continue
    if len(rows) >= n: break
json.dump(rows, open(out, "w", encoding="utf-8"), ensure_ascii=False)
print(f"[ok] 抽样 {len(rows)} 条 -> {out}")
PY
fi

# ---------- 2) 生成脚本（在 pod 内跑，打 127.0.0.1:8010） ----------
cat > "$DIR/gen_20.py" <<'PY'
import json, sys, urllib.request
samples, out = json.load(open(sys.argv[1], encoding="utf-8")), sys.argv[2]
mt = int(sys.argv[3])
f = open(out, "w", encoding="utf-8")
for i, p in enumerate(samples):
    q = dict(p)
    q["model"] = "TeleChat3-285B"; q["temperature"] = 0; q["max_tokens"] = mt; q["seed"] = 1024
    q.pop("stream", None); q.pop("stream_options", None); q.pop("top_p", None); q.pop("top_k", None)
    q.pop("max_completion_tokens", None)
    try:
        req = urllib.request.Request("http://127.0.0.1:8010/v1/chat/completions",
              data=json.dumps(q, ensure_ascii=False).encode(), headers={"Content-Type": "application/json"})
        r = json.load(urllib.request.urlopen(req, timeout=3600))
        ch = r["choices"][0]
        rec = {"i": i, "finish": ch.get("finish_reason"), "message": ch.get("message"),
               "usage": r.get("usage", {}).get("completion_tokens")}
    except Exception as e:
        detail = ""
        if hasattr(e, "read"):
            try: detail = e.read().decode(errors="replace")[:600]
            except Exception: pass
        rec = {"i": i, "finish": "ERROR", "message": f"ERROR: {type(e).__name__}: {e} :: {detail}", "usage": None}
    f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
    print(f"[gen] {i+1}/{len(samples)} finish={rec['finish']} tokens={rec['usage']}", flush=True)
PY

# ---------- 3) 引擎启动脚本（pod 内执行，按组注入 env / speculative） ----------
cat > "$DIR/engine_start.sh" <<'EOS'
#!/usr/bin/env bash
G="$1"
WEIGHTS=/hpfs/nlp/yangzhihao/ckpts/Xing4_0-285B/285b_dsa_indexshare_id1_s2_mtpshare5_mtpindex_kv_share_1m_8_261207_5000_hf
DRAFT=/hpfs/huawei/xxd/train/weights/weights-285b-80k-gqa-swa-think-xuxun-1221/checkpoints/3
LOG=/hpfs/huawei/yfb/tmp/consistency_4grp/engine_$G.log
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export VLLM_USE_V1=1 VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 VLLM_LOGGING_LEVEL=INFO
export VLLM_KV_CACHE_LAYOUT=BLHNC VLLM_USE_V2_MODEL_RUNNER=1
export OMP_NUM_THREADS=10 OMP_PROC_BIND=false
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=768 TASK_QUEUE_ENABLE=1 HCCL_OP_EXPANSION_MODE=AIV USE_MULTI_BLOCK_POOL=1
export VLLM_RPC_TIMEOUT=3600000 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export VLLM_ASCEND_ENABLE_FLASHCOMM1=1 VLLM_ASCEND_ENABLE_MLAPO=1
export CPU_AFFINITY_CONF=1 ASCEND_AGGREGATE_ENABLE=1 ASCEND_TRANSPORT_PRINT=1 ACL_OP_INIT_MODE=1
export PYTHONHASHSEED=0
export LD_PRELOAD=/usr/lib/aarch64-linux-gnu/libjemalloc.so.2:$LD_PRELOAD
# 确定性口径（对齐 vendor 模板 DETERMINISM=strict4 + 离线实验）：HCCL 通信确定性 + kernel 同步执行。
# batch-invariant 由 vllm-ascend 自动启用；PYTHONHASHSEED/CPU_AFFINITY_CONF/--seed 1024 已设。
export HCCL_DETERMINISTIC=strict
export ASCEND_LAUNCH_BLOCKING=1
# 容器里 LOCAL_RANK 被全局污染成 '0,1,...,15'（vllm envs.py int() 解析失败会杀掉全部 WorkerProc，
# 与 start_treedspark.sh 的 env -u 同一问题）；启动前必须清掉这组残留变量。
unset LOCAL_RANK RANK WORLD_SIZE MASTER_ADDR MASTER_PORT 2>/dev/null || true
# 网络绑定（hostNetwork pod，与 4 节点 run_dp_template 的 eno0 同款）：不绑的话 HCCL 会在
# dspark 首次 forward 懒建第二个通信组时选错接口（flannel overlay 100.97.x.x）→ EI0015 超时。
LOCAL_IP=$(hostname -i | awk '{print $1}')
export HCCL_IF_IP=$LOCAL_IP
export GLOO_SOCKET_IFNAME=eno0
export TP_SOCKET_IFNAME=eno0
export HCCL_SOCKET_IFNAME=eno0
export HCCL_EXEC_TIMEOUT=600
export HCCL_CONNECT_TIMEOUT=600
SPEC='{"method":"dspark","num_speculative_tokens":7,"draft_decode_context_parallel_size":1,"model":"'$DRAFT'"}'
case "$G" in
  A) SPEC_ARGS=() ;;
  B) SPEC_ARGS=(--speculative-config "$SPEC") ;;
  C) export VLLM_ASCEND_FUSE_SFA_DCP_METADATA=1; SPEC_ARGS=(--speculative-config "$SPEC") ;;
  D) export VLLM_PER_GROUP_KV_POOLS=1 VLLM_PER_GROUP_KV_POOLS_PROMPT_LEN=65536 VLLM_PER_GROUP_KV_POOLS_DEMAND_SCALE=0.5 VLLM_ASCEND_FUSE_SFA_DCP_METADATA=1; SPEC_ARGS=(--speculative-config "$SPEC") ;;
  *) echo "[ERR] group $G"; exit 1 ;;
esac
nohup vllm serve "$WEIGHTS" \
  --host 0.0.0.0 --port 8010 \
  --tensor-parallel-size 16 --enable-expert-parallel \
  --seed 1024 --served-model-name TeleChat3-285B \
  --max-model-len 262144 \
  --decode-context-parallel-size 16 --cp-kv-cache-interleave-size 128 \
  --max-num-batched-tokens 16384 --max-num-seqs 32 \
  --trust-remote-code --gpu-memory-utilization 0.85 --enforce-eager \
  --no-enable-prefix-caching \
  ${SPEC_ARGS[@]+"${SPEC_ARGS[@]}"} \
  --additional-config '{"enable_cpu_binding": true, "enable_flashcomm1": true, "ascend_compilation_config": {"enable_npugraph_ex": true}}' \
  --uvicorn-log-level error \
  --reasoning-parser xing4_0 --enable-auto-tool-choice --tool-call-parser xing4_0 \
  --chat-template "$WEIGHTS/chat_template.jinja" \
  --tokenizer-mode hf --enable-prompt-tokens-details \
  >> "$LOG" 2>&1 &
echo "engine($G) pid=$! log=$LOG"
EOS

stop_engine() {
  echo "-- 停引擎并等 NPU 释放"
  KX bash -c 'for pat in "vllm serve" "EngineCore" "DPCoordinator" multiproc "VLLM::"; do ps -eo pid,args | grep "$pat" | grep -v grep | awk "{print \$1}" | xargs -r kill 2>/dev/null; done' >/dev/null 2>&1
  for i in $(seq 1 30); do
    n=$(KX bash -c 'npu-smi info 2>/dev/null | grep -c VLLMWorker || true' 2>/dev/null | tr -d '\r')
    [ "${n:-1}" = "0" ] && { echo "   NPU clean"; return 0; }
    sleep 10
  done
  echo "[ERR] NPU 未清干净（VLLMWorker=$n）"; return 1
}

checkout() { # checkout <ascend_ref> <vllm_ref> <ascend_fetch> <vllm_fetch>
  echo "-- 切代码 ascend=$1 vllm=$2"
  KX bash -lc "export http_proxy=$PROXY https_proxy=$PROXY; \
    cd /vllm-workspace/vllm-ascend && { [ -z \"${3:-}\" ] || git fetch $3 >/dev/null 2>&1; }; git checkout -f $1 2>&1 | tail -1; \
    cd /vllm-workspace/vllm && { [ -z \"${4:-}\" ] || git fetch $4 >/dev/null 2>&1; }; git checkout -f $2 2>&1 | tail -1; \
    printf 'ascend='; git -C /vllm-workspace/vllm-ascend log --oneline -1; printf 'vllm='; git -C /vllm-workspace/vllm log --oneline -1" 2>&1 | sed 's/^/   /'
}

wait_ready() { # wait_ready <G>
  for i in $(seq 1 60); do
    c=$(KX bash -c 'curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8010/v1/models' 2>/dev/null | tr -d '\r')
    [ "$c" = "200" ] && { echo "   [$G] ready (${i}min)"; return 0; }
    sleep 60
  done
  echo "[ERR] [$G] 引擎 60 分钟未就绪"; return 1
}

# 注意：不能用 GROUPS 作变量名（bash 内建数组=用户 gid，root 下 $GROUPS=0，赋值被忽略）
RUN_GROUPS="${ONLY_GROUPS:-A B C D}"
for G in $RUN_GROUPS; do
  echo "==== 组 $G $(date '+%F %T') ===="
  stop_engine || exit 1
  case "$G" in
    A) checkout 006059699 0d296ae037 "$ASC_FORK dspark-merged-20261222" "$VLLM_FORK dspark-merged-20261222" ;;
    B) checkout 006059699 0d296ae037 "$ASC_FORK dspark-merged-20261222" "$VLLM_FORK dspark-merged-20261222" ;;
    C) checkout 385732477 0d296ae037 "$ASC_FORK sfa-dcp-only" "$VLLM_FORK dspark-merged-20261222" ;;
    D) checkout b2a9d314b c2674acb8b "$ASC_FORK dspark-merged-20261222" "$VLLM_FORK dspark-merged-20261222" ;;
  esac
  KX bash "$DIR/engine_start.sh" "$G"
  wait_ready "$G" || { echo "[skip] $G 引擎未起，跳过"; continue; }
  echo "-- 生成 $SAMPLES_N 条 (temperature=0, max_tokens=$MAX_TOKENS)"
  KX python3 "$DIR/gen_20.py" "$DIR/samples.json" "$DIR/out_$G.jsonl" "$MAX_TOKENS" 2>&1 | sed 's/^/   /' | tail -5
done

# ---------- 4) 对比（宿主机 python3） ----------
python3 - "$DIR" <<'PY'
import json, sys, os, re
d = sys.argv[1]
def norm(m):
    # 归一化每次请求随机生成的 tool_call id（call_xxx / chatcmpl-tool-xxx），否则逐字比较必然误报
    return re.sub(r"(call_|chatcmpl-tool-)[0-9a-zA-Z]+", "ID", json.dumps(m, ensure_ascii=False, sort_keys=True))
def load(g):
    r = {}
    p = os.path.join(d, f"out_{g}.jsonl")
    if not os.path.exists(p): return None
    for line in open(p, encoding="utf-8"):
        rec = json.loads(line); r[rec["i"]] = rec
    return r
names = {"A": "纯target(出厂,无投机)", "B": "出厂+dspark", "C": "sfa-dcp+dspark", "D": "per-group+dspark"}
base = load("A")
report = ["# 四组输出一致性对比（temperature=0）", ""]
for g in "BCD":
    other = load(g)
    if base is None or other is None:
        report.append(f"## A vs {g}（{names.get(g,g)}）：缺数据（A={'有' if base else '无'} {g}={'有' if other else '无'}）"); continue
    same = diff_i = err = 0; diffs = []
    for i in sorted(base):
        a, b = base[i], other.get(i)
        if b is None: diff_i += 1; diffs.append(f"#{i}: 缺失"); continue
        if "ERROR" in str(a.get("finish")) or "ERROR" in str(b.get("finish")): err += 1; diffs.append(f"#{i}: ERROR a={a.get('finish')} b={b.get('finish')}"); continue
        if norm(a.get("message")) == norm(b.get("message")) and a.get("finish") == b.get("finish"):
            same += 1
        else:
            diff_i += 1
            diffs.append(f"#{i}: finish {a.get('finish')}vs{b.get('finish')} tokens {a.get('usage')}vs{b.get('usage')}")
    report.append(f"## A vs {g}（{names.get(g,g)}）：一致 {same} / 差异 {diff_i} / 错误 {err}")
    report += ["  " + x for x in diffs[:20]]
    report.append("")
report.append("（一致=归一化随机 tool_call id 后 message 与 finish_reason 相同；出现差异 => 该组改动影响输出）")
txt = "\n".join(report)
open(os.path.join(d, "report.md"), "w", encoding="utf-8").write(txt)
print(txt)
PY
echo "==== 完成：$DIR/report.md ===="
