# A3 4-node 3P1D DSpark（BF16 权重，复现 950 3P1D 结构）

目标：在 4 个 A3 pod（每个 16 卡，64 卡）上用 BF16 主权重复现 `docs/950-3P1D-285b-dspark-pd-config-20261229.md` 的 **3 个 P 节点 + 1 个 D 节点** 结构，每节点 16 卡。

## 并行配置（核心）

| 角色 | pod | 进程/engine | dp | tp | pcp | dcp | EP=dp×pcp×tp | 端口 | 每卡权重（BF16，64 GiB 卡） |
|---|---|---|---|---:|---:|---:|---:|---|---:|
| P（3 个独立实例，对应 950 的 3 个 P 节点） | pnode master-0 (.118)、pnode worker-0 (.109)、dnode master-0 (.167) | 每个 pod 1 个 vllm serve | 1 | 1 | **16** | 1（默认，不传） | 1×16×1 = **16** | 7100 | dense 14.98 GiB（TP=1 不切）+ experts 518.03/16 = 32.38 GiB → **47.36 GiB**，剩 ~16.6 GiB |
| D（1 个节点，对应 950 的 D 节点 dp4,tp1） | dnode worker-0 (.186) | 1 个 pod 起 **16 个** vllm serve（DP16，rank r 用卡 r） | **16** | 1 | 1 | 1 | 16×1×1 = **16** | 7600-7615（API），DP RPC 12362 | dense 14.98 GiB + experts 518.03/16=32.38 GiB → **47.36 GiB**，剩 ~16.6 GiB |

- 权重：`/hpfs/nlp/yangzhihao/ckpts/Xing4_0-285B/285b_dsa_indexshare_id1_s2_mtpshare5_mtpindex_kv_share_1m_8_261207_5000_hf`（BF16，572.30 GB：experts 556.22 GB / dense 16.09 GB；`npu-smi` 每卡 HBM 65536 MB = 64 GiB）。
- 草稿：`/hpfs/huawei/xxd/train/weights/weights-285b-128k-gqa-swa-think-xuxun-1221/checkpoints/checkpoint_best`（DSpark K=7，`draft_decode_context_parallel_size=1`）。
- P：`--tensor-parallel-size 1 --prefill-context-parallel-size 16 --enable-expert-parallel`，**不传 `--data-parallel-*`**（A3 上 dp=1 传 address 会卡 create_tcp_store）；`--enforce-eager`、`--max-num-batched-tokens 16384`、`--max-num-seqs 64`、`--gpu-memory-utilization 0.93`。
- D：16 个进程，每个 `ASCEND_RT_VISIBLE_DEVICES=$r`、`--data-parallel-size 16 --data-parallel-rank $r --data-parallel-address <D pod IP> --data-parallel-rpc-port 12362 --tensor-parallel-size 1 --prefill-context-parallel-size 1 --enable-expert-parallel`，端口 7600-7615；`--max-num-batched-tokens 1024 --max-num-seqs 64 --gpu-memory-utilization 0.96 --async-scheduling` + `FULL_DECODE_ONLY`。
- 两者都开 per-group/FUSE：`VLLM_PER_GROUP_KV_POOLS=1`、`PROMPT_LEN=65536`、`DEMAND_SCALE=0.5`、`VLLM_ASCEND_FUSE_SFA_DCP_METADATA=1`；`PYTHONPATH=/vllm-workspace/vllm-ascend:/vllm-workspace/vllm`。
- **不要传 `--decode-context-parallel-size 16`/`--cp-kv-cache-interleave-size 128`**（旧的 A3 TP16 配置才用）：
  - P（tp=1, pcp=16）：`parallel.py` 要求 `pcp>1` 时 DCP ∈ {1, pcp, tp*pcp}，这里只能取 1 或 16，本脚本取默认 1（与 950 一致）；
  - D（tp=1, pcp=1）：`tp % dcp == 0` → 只能 dcp=1，传 16 会直接报错。
- **不要设 `--kv-cache-memory`**：改用 `--gpu-memory-utilization`（0.93/0.96），由 vLLM 按剩余显存算 KV（权重 47.36 GiB，剩 ~16.6 GiB 要放 draft/KV/激活/图捕获；如果起不来先看日志的 Initial free memory）。
- KV transfer：`MooncakeConnectorV2`（A3 代码/当前配置：P `kv_producer` kv_port 30000 engine_id 0；D `kv_consumer` kv_port 35000 engine_id 1）；`prefill: {"dp_size": 1, "tp_size": 1}`、`decode: {"dp_size": 16, "tp_size": 1}`。**注意**：vllm-ascend 的 `check_kv_extra_config`（`vllm_ascend/utils.py:1854-1881`）要求：kv_producer 的 `prefill.dp_size/tp_size` 必须等于本 P 引擎自己的 dp/tp（这里是 1/1）；kv_consumer 的 `decode.dp_size/tp_size` 必须等于本 D 引擎自己的 dp/tp（这里是 16/1）。不能在 P 的 prefill 里写 3，否则启动报 `KV transfer 'prefill' config has a conflicting data parallel size. Expected 1, but got 3.`950 的 V1+`AscendStoreConnector` memcache 未带（A3 无 memcache_hybrid/MMC）。

## 与 950 的对应/差异

| 项 | 950 配置 | A3 BF16 复现 |
|---|---|---|
| 拓扑 | P 3 节点 + D 1 节点，每节点 4 卡（共 16 卡） | P 3 节点 + D 1 节点，每节点 16 卡（共 64 卡） |
| P 每节点并行 | dp=1, tp=1, pcp=4 | **dp=1, tp=1, pcp=16** |
| D 节点并行 | dp=4, tp=1, pcp=1（4 个 API 端口 7600-7603） | **dp=16, tp=1, pcp=1**（16 个 API 端口 7600-7615） |
| 每卡 EP | 4 | **16** |
| 主权重 | mxfp4 量化 169.5 GB（每卡 47.63 GiB） | BF16 572.3 GB（每卡 47.36 GiB，因 EP 4→16） |
| 每卡剩余 | ~16.4 GiB | ~16.6 GiB |
| 量化 flag | `--quantization ascend` | 不传（BF16） |
| KV connector | MooncakeConnectorV1 + AscendStoreConnector | MooncakeConnectorV2（无 memcache） |

## 使用（服务器，root，单行）

同步脚本：

    sudo rm -rf /tmp/dspark-eval-scripts && sudo env http_proxy=http://10.127.45.129:3128 https_proxy=http://10.127.45.129:3128 git clone --depth 1 -b main https://github.com/dannyburger26/dspark-eval-scripts.git /tmp/dspark-eval-scripts && sudo mkdir -p /hpfs/huawei/yfb/3p1d-dspark && sudo cp -a /tmp/dspark-eval-scripts/scripts/tmp/3p1d-dspark/. /hpfs/huawei/yfb/3p1d-dspark/ && sudo chmod +x /hpfs/huawei/yfb/3p1d-dspark/*.sh

启动（先检查 3 台 P 的 7100 与 D 的 7600-7615 未被占用；起 3 个 P 实例 + 16 个 D rank，等 3+16 个 `/v1/models` 返回 200）：

    sudo bash /hpfs/huawei/yfb/3p1d-dspark/start_3p1d.sh

看状态：

    sudo bash /hpfs/huawei/yfb/3p1d-dspark/status_3p1d.sh

看日志（P：`logs/prefill_<ip>_7100.log`；D：`logs/decode_<ip>_7600.log` ... `decode_<ip>_7615.log`）：

    sudo tail -f /hpfs/huawei/yfb/3p1d-dspark/logs/prefill_10.126.16.118_7100.log

停止（按 cwd+cmdline 精确 PID；排除 PID1/self；不 pkill）：

    sudo bash /hpfs/huawei/yfb/3p1d-dspark/stop_3p1d.sh

## 备选（如果 47.36 GiB/卡太紧或 pcp16/dp16 跑不起来）

- P 三个 pod 组成一个 **dp=3, tp=1, pcp=16** 的 DP 组（每 pod rank 一个，EP=48）：每卡权重 dense 14.98 + experts 518.03/48=10.79 → **25.78 GiB**（余量 38 GiB）；
- D 单 pod 用更高 TP 减少 dense 复制：`dp=1, tp=16` → dense 0.94 + experts 32.38 = **33.31 GiB**；或 `dp=2, tp=8` → 1.87+32.38=34.25 GiB；或 `dp=4, tp=4` → 3.75+32.38=36.13 GiB。
- 若改用 mxfp4 权重 `/hpfs/huawei/yl/model/285b_indexshare_mtp-mxfp4-wq_b`（169.5 GB，dense 11.70 GB / experts 157.77 GB）并要 950 的 4 卡/节点原样：P `tp=1, pcp=4, dp=1`（EP=4）、D `dp=4, tp=1, pcp=1`（EP=4），每卡约 47.63 GiB；需加 `--quantization ascend`，并另写 4 卡版本的启动脚本（当前脚本默认 16 卡）。

- **HCCL_OP_EXPANSION_MODE 不要用 CCU_SCHED**：那是 950 配置的值；A3（Atlas A3）上会报 `Config_Error_Invalid_Environment_Variable(EI0001): Value CCU_SCHED for environment variable HCCL_OP_EXPANSION_MODE is invalid. Expected value: Atlas A3: AI_CPU | AIV`，随后 `hcclGetRootInfo ... parameter error`、`WorkerProc initialization failed`。脚本已删除该 export，用默认值即可（A3 旧配置也没设它）。

- **必须 `unset LOCAL_RANK`**：这些 pod 的容器环境里预先有 `LOCAL_RANK='0,1,...,15'`（逗号列表），vLLM 的 `envs.py` 会 `int(os.environ.get("LOCAL_RANK","0"))` → 报 `ValueError: invalid literal for int() with base 10: '0,1,...,15'`（P 每个 Worker_PCPx_EPx 都在 model load 后挂在 `enable_envs_cache()`）。两个脚本已在 `source set_env.sh` 后 `unset LOCAL_RANK`（与旧 start.sh 做法一致）。
