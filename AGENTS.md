# 约定

## 服务器上执行的 shell 命令：一律写成单行

给用户要在服务器终端里粘贴执行的命令，**必须是一整行**，不要用 `\` 折行、不要写成多行代码块。
原因：用户是直接复制粘贴到终端，多行容易漏行、换行被吃掉、或粘贴顺序出错。

✅ 正确（单行）：

```shell
DSH_ENV=env/server1.env MLPERF100_DIR=/path/to/mlperf D_CKPT1='/path/to/ckpt1' D_SFT9W='/path/to/sft9w' bash scripts/exp/online_mlperf100_2drafts_c16.sh bg
```

❌ 错误（折行）：

```shell
DSH_ENV=env/server1.env \
MLPERF100_DIR=/path/to/mlperf \
bash scripts/exp/online_mlperf100_2drafts_c16.sh bg
```

补充：

- 一条命令一个代码块；需要多条就分成多个代码块，每块都是单行。
- 仓库里**存盘**的脚本（`scripts/**.sh`、队列文件 `queue-*.txt`）不受此限，可以正常换行——这条只针对「给用户粘贴执行」的命令。
- 值里有空格就用单引号包住整段路径。

## 其它已形成的做法

- 队列（`scripts/tmp/run-queue-20261208.sh`）里的命令写**前台**形式，不要加 `bg`——加 `bg` 会立刻返回导致并行抢卡。
- 跑之前确认草稿 `config.json` 的 `block_size` == `NUM_SPEC`（默认 7）。
- 启动后用 `bash scripts/tmp/run-card-20261208.sh exp/<编号>` 打印 启动命令/PID/日志/tail，贴进本地笔记。
- 续跑要带 `RUN_ID=<原编号>`，否则会新建 run 目录全部重跑。

## 杀进程：只杀自己的，绝不全局 pkill

同一台机器上可能有**别的容器/任务**也在跑 vllm（历史上按名字/端口 pkill 误杀过别人的服务）。

- **禁止**：`pkill -9 -f vllm`、`pkill -9 -f VLLMWorker`、`npu-smi … | xargs kill -9` 这类全局杀法；
  给用户的清理命令也不能是全局的。
- **允许**：按明确 PID 杀（`kill -9 <PID>`）及其子进程（`pkill -9 -P <PID>`）；
  `bash scripts/start_treedspark.sh stop`（按 PID 文件 + 端口/模型校验）。
- 兜底清理**默认只报告**：`stop` 会列出疑似残留（端口 + 主模型都匹配）；
  确认候选都是自己的之后，才用 `SWEEP_LEFTOVER=kill bash scripts/start_treedspark.sh stop` 真杀。
- `online_stop()` 只检查并警告，**不会**自动强杀。
- 兜底清理用 `npu-smi info` 列出的 PID，**按 PID 精确杀**（不按进程名，所以不会误伤同名进程）：`stop` 默认把列出的都清掉，
  并且**循环多轮**（`STOP_ROUNDS=5`、`STOP_ROUND_WAIT=3`；第 1 轮 TERM→5s→-9，之后每轮重扫并 -9，清空即止；
  PID 1 和调用方自己的祖先进程永远跳过）；轮数用完还在的会明确报出来（stat 含 D 的 kill -9 无效）。
  共享机器上想更保守用 `KILL_NPU_ONLY_OURS=1`（只清能归属到本次服务的）。
