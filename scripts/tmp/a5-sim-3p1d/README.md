# A5(950) 仿真 3P1D：MTP5 vs DSpark（tp=4/pcp=4，并发 64）

> 目标：在 A3 4 节点（每 pod 16 卡）上按下面拓扑对比 MTP5 与 DSpark，模拟 A5(950) 的部署形态：
> - **P**：3 个 pod，每 pod 1 个实例，16 卡全用 → `tp=4, pcp=4, dp=1, dcp=16`，EP=16，端口 7100。
> - **D**：1 个 pod，1 个引擎，16 卡全用 → `tp=16, dp=1, pcp=1, dcp=16`，EP=16，端口 7600，DP RPC 12362。
> - 并发：引擎 `max_num_seqs=64`，回放 `CONCURRENT=64`。
> - 代码：**MTP 用基础镜像代码（vllm-ascend `006059699` / vllm `0d296ae037`）**；**DSpark 用 per-group 之后的代码（vllm-ascend `5af2620a2` / vllm `678841e064`（feat 分支纯 DSpark 基线））**。四个 pod 的基础镜像是同一个 `vllm-ascend:vllm_v0.35.0_ascend_main_v2`；所谓“换镜像”在不用删 pod 的前提下等价于在 4 个 pod 内 `git fetch + git checkout -f` 到对应 commit（`deploy_code.sh` 完成）。

## 文件

| 文件 | 作用 |
|---|---|
| `run_prefill.sh` | P 侧启动（由 start 调起；ARM=mtp/dspark 决定默认参数） |
| `run_decode.sh` | D 侧启动（4 个 DP rank × TP4） |
| `deploy_code.sh` | 4 个 pod 内切代码：`ARM=mtp` → 006059699/0d296ae037；`ARM=dspark` → 5af2620a2/678841e064 |
| `start_3p1d.sh` | 起 P×3 + D×4，等就绪，在 P0:8000 起 3P→4D 代理 |
| `stop_3p1d.sh` | 只停 cwd 在本目录下的 vllm 进程 + pid 文件记录的 `pd_proxy.py`（按 PID，不 pkill） |
| `status_3p1d.sh` | 查端口/进程/代码 commit/日志报错 |
| `replay_64.sh` | 调 `tatest_pod_replay.sh`，并发 64，79dw4_full（默认 LIMIT=300） |
| `pd_proxy.py` | 3 个 prefiller → 4 个 decoder 的 PD 路由代理 |

## 两臂的具体配置

| 项 | MTP5（基础镜像） | DSpark（feat 5af2620a2） |
|---|---|---|
| 权重（BF16，未量化） | `/hpfs/nlp/yangzhihao/ckpts/Xing4_0-285B/285b_dsa_indexshare_id1_s2_mtpshare5_mtpindex_kv_share_1m_8_261207_5000_hf` | 同左 |
| 量化 | 无（不传 `--quantization`；A3 用不了 mxfp4） | 同左 |
| max_model_len | **262144**（DCP=16，KV layout 不显式设置，由引擎自动解析；A3 BF16 下无 DCP 放不下） | **262144**（同左） |
| max_num_seqs | 64 | 64 |
| speculative | `{"method":"mtp","num_speculative_tokens":5,"enforce_eager":true}` | `{"method":"dspark","num_speculative_tokens":7,"draft_decode_context_parallel_size":1,"model":"<1221 checkpoint_best>"}` |
| KV dtype | **不传（BF16 KV）**：A3 不支持 FP8_ATTENTION，`vllm_ascend/platform.py` 会 assert；950 的 fp8 KV 只能 A5 用 | 不传（默认 BF16 KV，同 950 DSpark） |
| block-size | P 128 / D 128 | P 128 / D 128 |
| prefix caching | 开 | 开 |
| per-group / FUSE | 均关 | `VLLM_PER_GROUP_KV_POOLS=0`（A3 默认关闭，避免 39.3GB/rank 私有池需求；可显式设 1 覆盖）、`PROMPT_LEN=65536`、`DEMAND_SCALE=0.5`、`VLLM_ASCEND_FUSE_SFA_DCP_METADATA=1`；**不设置 `ALLOW_SHARED_FALLBACK`** |
| KV connector | 默认 `MooncakeConnectorV2`（`USE_ASCEND_STORE=0`）；`USE_ASCEND_STORE=1` 时 `MultiConnector` = `MooncakeConnectorV2` + `AscendStoreConnector`（memcache，layerwise=true，prefetch=3；lookup 0/5） | 同左（P 40200/engine2，D 30500/engine1） |
| P gpu util | 0.92 | 0.93 |
| D gpu util | **0.90**（0.98/0.95 时 shared KV 池吃满，warmup/图捕获只剩 ~1.7 GiB、需 1.77 GiB 而 OOM；0.90 约留 10% ≈ 6 GiB 给激活/图捕获，KV 池约 15 GiB/卡） | **0.90**（同上） |
| P max-num-batched-tokens | **16384**（按 950 对齐） | **16384**（同上） |
| D max-num-batched-tokens | 1024 | 1024 |
| P HCCL_BUFFSIZE | **2048 MB**（按 950 对齐） | **2048 MB** |
| D HCCL_BUFFSIZE | **2048 MB**（按 950 对齐） | **2048 MB** |
| D additional-config | `enable_cpu_binding / multistream_overlap_shared_expert / enable_mlapo / enable_shared_expert_dp / enable_fused_mc2=1 / recompute_scheduler_enable / ascend_compilation_config{npugraph_ex,static_kernel,super_kernel}` | `enable_cpu_binding / multistream_overlap_shared_expert / recompute_scheduler_enable / enable_mlapo / enable_shared_expert_dp / enable_fused_mc2=1 / ascend_compilation_config{npugraph_ex}` |
| D cudagraph capture sizes | `[1,2,3,4,8,16,32,60,64]` FULL_DECODE_ONLY | `[7,8,14,16,21,24,28,32,35,42,48,56,64,70,96,98,128,133,192,196,256]` FULL_DECODE_ONLY（砍掉 >256 省图捕获显存；更大 batch 走 eager；配合 D util=0.90 留 warmup/图捕获余量） |

> **KV layout**：MTP 臂默认不显式设置（自动解析）；**DSpark 臂默认强制 `BLHNC`**（TP4 的 GQA draft 每 rank 有多个 KV head，MooncakeConnectorV2 在 NHD/LBNHC 下会报 `MooncakeConnector NHD requires exactly one KV head per TP rank`，因此 DSpark P/D 都需 block-outer HND 的 BLHNC）。
>
> **AscendStore 只在 P 侧启用**：A3 非 A5 设备的 decode KV pooling 需要 HDK >= 26.1.0，当前 D 侧启用 AscendStore 会报 `Decode KV pooling requires HDK 26.1.0 or later on non-A5 devices`。因此 `USE_ASCEND_STORE=1` 只作用于 P；D 默认仍只用 `MooncakeConnectorV2`（`USE_ASCEND_STORE_D=1` 可在升级 HDK 后重新打开）。
>
> **AscendStoreConnector（MemCache）**：`MultiConnector` 内嵌 `MooncakeConnectorV2` + `AscendStoreConnector`（memcache、use_layerwise=true、layerwise_prefetch_layers=3；P lookup=0、D lookup=5）。需要 pod 内能访问 `/mnt/tdsc-rw/huawei/yl/xing4.1_285B_TA/mmc/mmc-local.conf` 和 `/usr/local/python3.12.16/lib/python3.12/site-packages/memcache_hybrid`。

## 和 950(A5) 原配置的已知差异（模拟口径要记住）

1. **权重是 BF16 而非 A5 的 mxfp4**：BF16 在 TP4/EP16 下每卡权重约 36.13 GiB（mxfp4 约 11.9 GiB），KV 余量小很多；实测 196608 需要 12.87 GiB KV、只有 11.42 GiB（估算最大约 174336），默认改为 **172032**（1344 个 128 token block）。仍可用 `MAX_MODEL_LEN` 覆盖；若还报 KV 不足，按日志 `estimated maximum model length` 再向下取整（如 163840/131072）。
2. **AscendStoreConnector（MemCache）在 A3 上需要独立 MemCache 服务**：默认 `USE_ASCEND_STORE=0`，连接器只用 `MooncakeConnectorV2`（可直接启动）。设为 1 时使用 `MultiConnector`（`MooncakeConnectorV2` + `AscendStoreConnector`，memcache、layerwise=true、prefetch=3），但 A3 上要求：① worker 的 `MMC_LOCAL_CONFIG_PATH` 指向零容量配置（`dram.size=0GB`、`hbm.size=0GB`、`storage.enabled=false`）；② 每个节点先启动 standalone MemCache LocalService（另有 MetaService）；A3 容器里没有 950 的 `/mnt/tdsc-rw/.../mmc-local.conf`，当前会报 `AscendStore on A3 requires standalone MemCache ... No such file or directory`。若要用 AscendStore，需先准备该独立服务与配置文件（或用 `backend=mooncake` + `mooncake_master`），或设 `USE_ASCEND_STORE=0` 先跑通。
3. **HCCL_BUFFSIZE 和 P max-num-batched-tokens**：已按 950 改为 P `max_num_batched_tokens=16384`、P/D `HCCL_BUFFSIZE=2048`（P 两臂 GPU util 仍 0.92/0.93）。若 EP16 下 2048 不够导致 HCCL 窗口断言或 P OOM，再回退。
4. **A3 是 64GB 卡、eno0**，A5(950DT) 是 96GB 卡、bond4；绝对数值不可直接等同，重点看 MTP/DSpark 在同一 A3 拓扑下的相对差。
5. 950 MTP5 的 `P block-size=32 / D=128` 保留；但 **A3 不支持 `FP8_ATTENTION`**（platform.py 的 `assert get_current_hardware_profile().supports(FP8_ATTENTION)`），因此 MTP 两臂的 KV dtype 改为不传（BF16 KV）。这是相对 A5 的已知差异。
6. **DCP=16（两臂 P/D 均开），KV layout 不显式设置**：A3 64GB + BF16 下，P 无 DCP 时 262144 需 17.16 GiB KV、可用仅 6.47 GiB（估算最大 98816）；D 无 DCP 时 `capture_model` OOM。开启 DCP16 后 target MLA KV 按 16 卡切分，262144 可放下；这是相对 950（无 DCP）的已知差异。P 仍保留 `PCP=4`（`DCP = PCP*TP = 16`）。layout 由引擎自动解析，不再强制 BLHNC。
7. **DSpark per-group 在 A3 上默认关闭（`VLLM_PER_GROUP_KV_POOLS=0`），且不设置 `ALLOW_SHARED_FALLBACK`**：保留 `PROMPT_LEN=65536`、`DEMAND_SCALE=0.5` 仅作 950 口径记录。950（A5）的 P 日志实际是 `VLLM_PER_GROUP_KV_POOLS=1 but there is only one device KV cache group, so the shared pool stays`——per-group 在 A5 上也未真正启用；A3 因 DCP16 走 block-outer layout，target/draft 形成多个 device group，per-group 才真正尝试分配私有池。实测不关时 P 每 rank 预算约 9.50 GB，而 per-group 64×65536 需要 39.32 GB（max_supported_concurrency=15），直接 `InsufficientKVMemory`；且 `AscendStoreConnector` 不在 private-pool connector 白名单（`MultiConnector child 'AscendStoreConnector'` 会被拒绝）。因此 A3 上跑 950 对齐配置（含 AscendStoreConnector）时用 shared KV pool。若要真正启用私有池，只能去掉 AscendStoreConnector 并把 `PROMPT_LEN` 降到约 15360（保证并发长度变短，65536 下实际最多约 15 并发）或降低 `max_num_seqs`/换更大显存。

## 执行步骤（服务器，全部单行）

### 0）准备目录（本地 push 后，服务器拉最新脚本）

```shell
sudo rm -rf /tmp/dspark-eval-scripts && sudo env http_proxy=http://10.127.45.129:3128 https_proxy=http://10.127.45.129:3128 git clone --depth 1 -b main https://github.com/dannyburger26/dspark-eval-scripts.git /tmp/dspark-eval-scripts && sudo mkdir -p /hpfs/huawei/yfb/a5-sim-3p1d && sudo cp -a /tmp/dspark-eval-scripts/scripts/tmp/a5-sim-3p1d/. /hpfs/huawei/yfb/a5-sim-3p1d/ && sudo chmod +x /hpfs/huawei/yfb/a5-sim-3p1d/*.sh
```

### 1）先停掉旧的 3P1D 引擎（旧目录 cwd 在 /hpfs/huawei/yfb/3p1d-dspark）

```shell
sudo bash /hpfs/huawei/yfb/3p1d-dspark/stop_3p1d.sh
```

### 2）MTP5 臂（基础镜像代码 006059699/0d296ae037）

切代码 → 清日志 → 起服务：

```shell
sudo env ARM=mtp bash /hpfs/huawei/yfb/a5-sim-3p1d/deploy_code.sh
```

```shell
sudo rm -f /hpfs/huawei/yfb/a5-sim-3p1d/logs/prefill_*.log /hpfs/huawei/yfb/a5-sim-3p1d/logs/decode_*.log /hpfs/huawei/yfb/a5-sim-3p1d/logs/proxy_*.log /hpfs/huawei/yfb/a5-sim-3p1d/logs/proxy.pid
```

```shell
sudo env ARM=mtp bash /hpfs/huawei/yfb/a5-sim-3p1d/start_3p1d.sh
```

状态/就绪检查：

```shell
sudo bash /hpfs/huawei/yfb/a5-sim-3p1d/status_3p1d.sh | head -35
```

回放（并发 64，先 100 题冒烟，成功后再 300/2300）：

```shell
sudo env ARM=mtp LIMIT=100 bash /hpfs/huawei/yfb/a5-sim-3p1d/replay_64.sh
```

```shell
sudo env ARM=mtp LIMIT=300 bash /hpfs/huawei/yfb/a5-sim-3p1d/replay_64.sh
```

### 3）切到 DSpark 臂（feat 分支代码 5af2620a2/678841e064）

```shell
sudo bash /hpfs/huawei/yfb/a5-sim-3p1d/stop_3p1d.sh
```

```shell
sudo env ARM=dspark bash /hpfs/huawei/yfb/a5-sim-3p1d/deploy_code.sh
```

```shell
sudo rm -f /hpfs/huawei/yfb/a5-sim-3p1d/logs/prefill_*.log /hpfs/huawei/yfb/a5-sim-3p1d/logs/decode_*.log /hpfs/huawei/yfb/a5-sim-3p1d/logs/proxy_*.log /hpfs/huawei/yfb/a5-sim-3p1d/logs/proxy.pid
```

```shell
sudo env ARM=dspark bash /hpfs/huawei/yfb/a5-sim-3p1d/start_3p1d.sh
```

```shell
sudo bash /hpfs/huawei/yfb/a5-sim-3p1d/status_3p1d.sh | head -35
```

```shell
sudo env ARM=dspark LIMIT=100 bash /hpfs/huawei/yfb/a5-sim-3p1d/replay_64.sh
```

```shell
sudo env ARM=dspark LIMIT=300 bash /hpfs/huawei/yfb/a5-sim-3p1d/replay_64.sh
```

### 4）查看/收集结果

- 回放脚本会输出 `AL`、`吞吐`、`TTFT`、`TPOT` 等；产物在 `/hpfs/huawei/yfb/a5-sim-3p1d/results/a5sim_<arm>_c64/`。
- 两臂跑完可打包结果目录（本地用 `python /hpfs/huawei/yfb/dump_file.py <路径>` 取回）。

## 常见失败点

- **`HCCL_BUFFSIZE_EP is too SMALL`**：P 侧把 `P_HCCL_BUFFSIZE` 调大（或 `P_MAX_NUM_BATCHED_TOKENS` 调小）；D 侧日志会给出 `NECESSARY_HCCL_BUFFSIZE=...`，按它抬 `D_HCCL_BUFFSIZE`。
- **KV cache 规划不足**：mxfp4+TP4 每卡权重约 12 GiB（vs 16 卡 EP16 的 20 GiB），262144 应能放下；若 `available KV` 仍不足，把 `P_GPU_MEM_UTIL`/`D_GPU_MEM_UTIL` 提到 0.97/0.98，或降 `MAX_MODEL_LEN`（但 79dw4_full 长 prompt 需要 262144）。
- **MTP5 fp8 KV 在 A3 不支持**：日志若报 `kv_cache_dtype fp8` 不支持，给 MTP 两脚本传 `P_KV_DTYPE=auto D_KV_DTYPE=auto P_INDEXER_KV_DTYPE=auto D_INDEXER_KV_DTYPE=auto`（需要 P/D block 仍 32/128 或一起改 128）。
- **`No module named memcache_hybrid`**：本方案已不使用 AscendStoreConnector，不会触发；若后续要加，需要 A3 上有 memcache_hybrid/MMC。
- **P/D 起不来先看** `status_3p1d.sh` 末尾的最近错误，或 `ls -t /hpfs/huawei/yfb/a5-sim-3p1d/logs/*.log | head`。

## 8 台并行（两套 4-pod 同时跑）

- A 组（旧 4 pod `*-mtp-nocache-*`）：DEPLOY=`/hpfs/huawei/yfb/a5-sim-3p1d`，ARM=mtp。
- B 组（新 4 pod `*-a5sim2-*`）：DEPLOY=`/hpfs/huawei/yfb/a5-sim-3p1d-b`，ARM=dspark。
- 两个 DEPLOY 目录放同一份脚本（`pd_proxy.py` 也要各有一份），pod 名用 P0/P1/P2/D0 环境变量覆盖，RUN_TAG 默认按 ARM 区分，日志/结果不会互相覆盖。
- 两组的 P0/P1/P2 对应：pnode-master-0 / pnode-worker-0 / dnode-master-0；D0 对应 dnode-worker-0。
- 启动/回放都用 `sudo nohup env ... bash ... > /tmp/xxx.out 2>&1 &` 放到后台，两组可同时跑。


## A3 上 TP4+PCP4/D 多进程的 HCCL 端口冲突（本轮修复）

- 现象：DSpark 臂在 profile 阶段报 `EI0019 ... Failed to enable listening for the host network adapter socket. Reason: The IP address ... and port 60000 have already been bound.`；同一 pod 内 TP x PCP 的多个 HCCL group root 或 D 的 4 个 vllm serve 进程共用默认 base port 60000。
- 修复：vllm 两个臂各加一个兼容 commit：`WorkerProc.worker_main` 里按 worker rank 把 `HCCL_IF_BASE_PORT` 偏移 `rank * HCCL_IF_BASE_PORT_STEP`：
  - MTP 臂 vllm `5d3d397dd8`（基于 0d296ae037，分支 fix/a5sim-port-mtp）
  - DSpark 臂 vllm `7f3c890210`（基于 678841e064，分支 fix/a5sim-port-dspark）
  - vllm-ascend commit 不变（MTP 006059699，DSpark 5af2620a2）。
- 端口分配：P `HCCL_IF_BASE_PORT=50000`、step=500（16 workers → 50000–57500）；D 每个 DP rank 进程 base=58000+r*1000、step=100（4 workers → 58000–58300/59000–59300/60000–60300/61000–61300）。
- 这个 patch 只用于本 A5 仿真；不改 vllm-ascend 臂代码。
