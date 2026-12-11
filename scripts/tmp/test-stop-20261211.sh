#!/usr/bin/env bash
# 临时测试：start_treedspark.sh 的 npu-smi 按 PID 归属清理 + 启动时间校验
set -uo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
R="$(mktemp -d)"
mkdir -p "$R/bin" "$R/work"

# 三个假进程：两个「我们的」（cmdline 带 /fake/model/A），一个「别人的」
exec -a "VLLMWorker_TP --model /fake/model/A" sleep 60 & P1=$!
exec -a "VLLMWorker_TP --model /other/model/B" sleep 60 & P2=$!
exec -a "python3 engine --model /fake/model/A" sleep 60 & P3=$!
sleep 1

cat > "$R/bin/npu-smi" <<EOS
#!/usr/bin/env bash
cat <<'OUT'
+---------------------------+---------------+----------------------------------------------------+
| NPU       PID    Process name    Command                                                     |
| 0         | $P1    | VLLMWorker_TP   | our worker                                             |
| 1         | $P2    | VLLMWorker_TP   | someone else                                           |
| 2         | $P3    | python3         | our engine                                             |
+---------------------------+---------------+----------------------------------------------------+
OUT
EOS
chmod +x "$R/bin/npu-smi"

echo "=== 进程 ==="
ps -p "$P1,$P2,$P3" -o pid=,args= | cut -c1-70

echo
echo "=== npu_pids 解析（应输出 3 个真实 PID）==="
PATH="$R/bin:$PATH" bash -c '
  eval "$(sed -n "/^npu_pids() {/,/^}/p" '"$REPO"'/scripts/start_treedspark.sh)"
  npu_pids'

echo
echo "=== stop 默认（按 PID 全清：3 个都应结束）==="
PATH="$R/bin:$PATH" WORK_ROOT="$R/work" MODEL_PATH=/fake/model/A DRAFT_PATH=/fake/draft PORT=8010 \
  bash "$REPO/scripts/start_treedspark.sh" stop 2>&1 | head -14
sleep 1

echo
echo "=== 结果 ==="
for p in "$P1" "$P2" "$P3"; do
  if kill -0 "$p" 2>/dev/null; then echo "$p 存活"; else echo "$p 已结束"; fi
done
kill -9 "$P1" "$P2" "$P3" 2>/dev/null

echo
echo "=== KILL_NPU_ONLY_OURS=1（只杀能归属的：P2 应存活）==="
exec -a "VLLMWorker_TP --model /fake/model/A" sleep 60 & Q1=$!
exec -a "VLLMWorker_TP --model /other/model/B" sleep 60 & Q2=$!
sleep 1
cat > "$R/bin/npu-smi" <<EOS2
#!/usr/bin/env bash
cat <<'OUT2'
| NPU       | PID    | Process name    | Command                                              |
| 0         | $Q1    | VLLMWorker_TP   | ours                                                 |
| 1         | $Q2    | VLLMWorker_TP   | someone else                                        |
OUT2
EOS2
chmod +x "$R/bin/npu-smi"
PATH="$R/bin:$PATH" WORK_ROOT="$R/work" MODEL_PATH=/fake/model/A DRAFT_PATH=/fake/draft PORT=8010 KILL_NPU_ONLY_OURS=1 \
  bash "$REPO/scripts/start_treedspark.sh" stop 2>&1 | head -10
sleep 1
for q in "$Q1" "$Q2"; do if kill -0 "$q" 2>/dev/null; then echo "$q 存活"; else echo "$q 已结束"; fi; done
kill -9 "$Q1" "$Q2" 2>/dev/null

echo
echo "=== 启动时间校验：PID 被复用时应拒绝 ==="
exec -a "sleep fake" sleep 30 & PS=$!
sleep 1
{ echo "$PS"; echo "Thu Jan  1 00:00:00 1970"; } > "$R/work/.vllm-8010.pid"
WORK_ROOT="$R/work" MODEL_PATH=/x DRAFT_PATH=/y PORT=8010 bash "$REPO/scripts/start_treedspark.sh" stop 2>&1 | head -4
if kill -0 "$PS" 2>/dev/null; then echo "✓ 复用 PID 未被杀（正确）"; kill -9 "$PS"; else echo "✗ 被误杀"; fi

echo
echo "=== 启动时间一致时应正常杀 ==="
exec -a "sleep fake2" sleep 30 & PS2=$!
sleep 1
{ echo "$PS2"; ps -p "$PS2" -o lstart= | sed 's/^[[:space:]]*//'; } > "$R/work/.vllm-8010.pid"
WORK_ROOT="$R/work" MODEL_PATH=/x DRAFT_PATH=/y PORT=8010 bash "$REPO/scripts/start_treedspark.sh" stop 2>&1 | head -5
sleep 1
if kill -0 "$PS2" 2>/dev/null; then echo "✗ 没杀掉"; kill -9 "$PS2"; else echo "✓ 已正常停止"; fi
