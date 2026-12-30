# A3 4-node 3P1D DSpark（BF16 权重，复现 950 3P1D 结构）

在 4 个 A3 pod（每 pod 16 卡、64 GiB/卡，共 64 卡）上用 BF16 主权重复现 950 的 **3 个 P 节点（pcp=4）+ 1 个 D 节点（dp=4）** 结构；把每节点卡数从 4 放大到 16 时，用 **tp=4** 补足 16 卡（同时把 dense 权重分到 4 卡，显存余量更多）。

## 并行配置（当前脚本默认值）

| 角色 | pod | 进程/engine | dp | tp | pcp | dcp | EP=dp×pcp×tp | API 端口 | 每卡权重（BF16，64 GiB 卡） |
|---|---|---|---|---:|---:|---:|---:|---|---:|
| P × 3（3 个独立实例，每 pod 1 个 vllm serve） | pnode master-0 (.118)、pnode worker-0 (.109)、dnode master-0 (.167) | 各 1 个 vllm serve | 1 | **4** | **4** | 1（默认，不传） | 1×4×4 = **16** | 7100 | dense 14.98/4 = 3.75 GiB + experts 518.03/16 = 32.38 GiB → **36.13 GiB**，剩 ~27.9 GiB |
| D（1 个节点） | dnode worker-0 (.186) | **4 个** vllm serve（DP4 × TP4；rank r 用卡 4r..4r+3） | **4** | **4** | 1 | 1 | 4×1×4 = **16** | 7600-7603，DP RPC 12362 | 3.75 + 32.38 = **36.13 GiB**，剩 ~27.9 GiB |

- 权重（BF16）：`/hpfs/nlp/yangzhihao/ckpts/Xing4_0-285B/285b_dsa_indexshare_id1_s2_mtpshare5_mtpindex_kv_share_1m_8_261207_5000_hf`（572.30 GB；experts 556.22 GB / dense 16.09 GB）；`npu-smi` 每卡 HBM 65536 MB = 64 GiB。草稿：`/hpfs/huawei/xxd/train/weights/weights-285b-128k-gqa-swa-think-xuxun-1221/checkpoints/checkpoint_best`（DSpark K=7，`draft_decode_context_parallel_size=1`）。
- P：`--tensor-parallel-size 4 --prefill-context-parallel-size 4 --enable-expert-parallel`，**不传 `--data-parallel-*`**（A3 上 dp=1 带 address 会卡 create_tcp_store）；`--enforce-eager`、`--max-num-batched-tokens 16384`、`--max-num-seqs 64`、`--gpu-memory-utilization 0.93`。
- D：4 个进程，rank r 用 4 张卡（`ASCEND_RT_VISIBLE_DEVICES=4r..4r+3`）、`--data-parallel-size 4 --data-parallel-rank r --data-parallel-address <D pod IP> --data-parallel-rpc-port 12362 --tensor-parallel-size 4 --prefill-context-parallel-size 1 --enable-expert-parallel`，端口 7600+r（7600-7603）；`--max-num-batched-tokens 1024 --max-num-seqs 64 --gpu-memory-utilization 0.96 --async-scheduling` + `FULL_DECODE_ONLY`。
- per-group/FUSE 两侧全开：`VLLM_PER_GROUP_KV_POOLS=1`、`PROMPT_LEN=65536`、`DEMAND_SCALE=0.5`、`VLLM_ASCEND_FUSE_SFA_DCP_METADATA=1`；`PYTHONPATH=/vllm-workspace/vllm-ascend:/vllm-workspace/vllm`。
- KV transfer：`MooncakeConnectorV2`（A3 当前代码/配置：P `kv_producer` kv_port 30000 engine_id 0；D `kv_consumer` kv_port 35000 engine_id 1）。`kv_connector_extra_config`（**受 `check_kv_extra_config` 校验**，`vllm_ascend/utils.py`）：
  - P `prefill: {"dp_size": 1, "tp_size": 4}`（必须等于 P 引擎自己的 dp=1 / tp=4）；`decode: {"dp_size": 4, "tp_size": 4}`
  - D `decode: {"dp_size": 4, "tp_size": 4}`（必须等于 D 引擎自己的 dp=4 / tp=4）；`prefill: {"dp_size": 1, "tp_size": 4}`
  - 别写成 950 doc 里的 `prefill.dp_size=3`（那是 3 个 P 节点总数，A3 这版代码会校验本引擎 own dp，必须 1）。
- 不传 `--decode-context-parallel-size 16` / `--cp-kv-cache-interleave-size 128`（旧 A3 TP16 配置才用）；不设 `--kv-cache-memory`，用 `--gpu-memory-utilization`。
- **必须 `unset LOCAL_RANK`**（pod 环境自带 `LOCAL_RANK='0,1,...,15'`，否则 vLLM `envs.py` int() 报错）。
- **不要 `HCCL_OP_EXPANSION_MODE=CCU_SCHED`**（A3 报 `EI0001 invalid... Expected Atlas A3: AI_CPU | AIV` → `hcclGetRootInfo parameter error`）；脚本已删除该 export。
- 950 的 V1 + `AscendStoreConnector`(memcache) 未带（A3 无 memcache_hybrid/MMC）。

## 为什么不用 pcp=16 / tp=1（之前试过）

- 内存上 `P dp=1,tp=1,pcp=16` 每卡权重 = dense 全量 14.98 + experts/16 32.38 = 47.36 GiB 也能装下（模型加载日志显示 48.28 GiB/worker，确实过 load），但 **P 在 pcp=16 下做 profile_run 的 DSpark draft（replicated draft, pcp 组=16）时设备端 `_triton_rope` 报 `vector core exception / timeout or trap`**（`profile_run → _dummy_run → speculator.propose → _generate_draft → _run_model → set_forward_context` 处抛），属于 pcp=16 路径的问题。
- 改为 **tp=4, pcp=4**：既保留 950 的 pcp=4，又把 dense 分到 4 卡，每卡 36.13 GiB（比 pcp=16 的 47.36 更宽松）；D 用 **dp=4, tp=4**（保留 950 的 dp=4，4 个 API 端口 7600-7603，TP4 每 rank 4 卡）。

## 使用（服务器，root，单行）

同步脚本：

    sudo rm -rf /tmp/dspark-eval-scripts && sudo env http_proxy=http://10.127.45.129:3128 https_proxy=http://10.127.45.129:3128 git clone --depth 1 -b main https://github.com/dannyburger26/dspark-eval-scripts.git /tmp/dspark-eval-scripts && sudo mkdir -p /hpfs/huawei/yfb/3p1d-dspark && sudo cp -a /tmp/dspark-eval-scripts/scripts/tmp/3p1d-dspark/. /hpfs/huawei/yfb/3p1d-dspark/ && sudo chmod +x /hpfs/huawei/yfb/3p1d-dspark/*.sh

先停旧/清日志（旧失败日志别混淆）：

    sudo bash /hpfs/huawei/yfb/3p1d-dspark/stop_3p1d.sh ; sudo rm -f /hpfs/huawei/yfb/3p1d-dspark/logs/prefill_*.log /hpfs/huawei/yfb/3p1d-dspark/logs/decode_*.log

启动（P 3 个 7100 端口 + D 4 个 7600-7603 端口，等 7/7 个 `/v1/models` 200）：

    sudo bash /hpfs/huawei/yfb/3p1d-dspark/start_3p1d.sh

看状态 / 日志 / 停止：

    sudo bash /hpfs/huawei/yfb/3p1d-dspark/status_3p1d.sh
    sudo tail -f /hpfs/huawei/yfb/3p1d-dspark/logs/prefill_10.126.16.118_7100.log
    sudo bash /hpfs/huawei/yfb/3p1d-dspark/stop_3p1d.sh

## 若还有报错

- 先看最新 `prefill_*.log` / `decode_*.log` 的第一条 traceback：`sudo grep -an 'Traceback (most recent call last)' <log> | head -3`，再 `sudo sed -n '<行号>,<行号+100>p' <log>`。
- 如果仍出现 pcp/draft 相关 device error，可试 `PCP=2 TP=8`（`PCP=2 TP=8 bash run_prefill.sh` 环境变量可覆盖）或 `PCP=1 TP=16`；D 也可 `DP=2 TP=8` 等，只要 TP×PCP=16、DP×TP=16 即可。
