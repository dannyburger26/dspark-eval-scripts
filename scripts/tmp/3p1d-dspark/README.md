# A3 4-node 3P1D DSpark 部署（2026-12-30）

对 `docs/950-3P1D-285b-dspark-pd-config-20261229.md` 的 A3 适配：用当前 4 个 `mtp-nocache` pod（每个 16 卡，共 64 卡）+ 我们 2P1D 实验用的主权重/草稿，按 3P1D 拓扑起：

| 角色 | pod | 并行 | 端口 | 说明 |
|---|---|---|---|---|
| P rank 0 | pnode master-0 (10.126.16.118) | DP3 × TP16（16 卡） | 7100 | DP address / rpc 12321 |
| P rank 1 | pnode worker-0 (10.126.16.109) | DP3 × TP16（16 卡） | 7100 | 同上 DP 组 |
| P rank 2 | dnode master-0 (10.126.16.167) | DP3 × TP16（16 卡） | 7100 | 同上 DP 组 |
| D（单实例） | dnode worker-0 (10.126.16.186) | TP16，DP1（16 卡，不传 `--data-parallel-*`） | 7600 | 单节点 |

**为什么不能照抄 950 的 tp=1 / pcp=4 / dp=4**
- 950 用的是量化权重 `285b_indexshare_mtp-mxfp4-wq_b`（mxfp4），P 每节点 4 卡（tp=1, pcp=4），D 1 节点 4 卡（dp=4, tp=1）。
- `--prefill-context-parallel-size` 只切 prefill 序列，不切 TP 权重（PCP 在 TP 组外单独一维）；tp=1 意味着每张卡要放完整非专家权重 + 自己的 expert shard。我们 A3 实验权重是 `...5000_hf`（非 mxfp4），A3 上现有 2P1D 都是 TP16 才放得下，所以 A3 版必须 TP16（每 pod 16 卡）。
- 因此本适配只保留「3 个 P 节点 + 1 个 D 节点」结构：P 三节点组成一个 DP3×TP16 组（`prefill.dp_size=3, tp_size=16`），D 一节点 TP16×DP1（`decode.dp_size=1, tp_size=16`）。D 只有一个 pod，做不到 950 的 D dp4。

**与 950 配置的其它差异（按 A3 现用配置写）**
- 连接器：`MooncakeConnectorV2`（A3 当前代码/配置；950 是 `MooncakeConnectorV1` + `AscendStoreConnector` memcache）。A3 没有 950 的 memcache_hybrid/MMC 路径，未加 `AscendStoreConnector`。
- kv_port：P `30000` engine_id `0` / D `35000` engine_id `1`（A3 现用值；950 是 40000/0 与 40500/4）。
- 主权重：`/hpfs/nlp/yangzhihao/ckpts/Xing4_0-285B/285b_dsa_indexshare_id1_s2_mtpshare5_mtpindex_kv_share_1m_8_261207_5000_hf`；草稿：`/hpfs/huawei/xxd/train/weights/weights-285b-128k-gqa-swa-think-xuxun-1221/checkpoints/checkpoint_best`（都可用环境变量 `WEIGHTS`/`DRAFT_MODEL` 覆盖）。
- 保留 A3 已验证的 flags：`--decode-context-parallel-size 16 --cp-kv-cache-interleave-size 128`、`--kv-cache-memory=36852786688`、`--max-num-batched-tokens 16384(P)/1024(D)`、`--max-num-seqs 32`、P `--enforce-eager`、D `FULL_DECODE_ONLY` + `--async-scheduling`、`--additional-config {enable_cpu_binding, enable_flashcomm1, ascend_compilation_config.enable_npugraph_ex}`、`PYTHONPATH=/vllm-workspace/vllm-ascend:/vllm-workspace/vllm`（容器代码；当前版本 ad4183f40 / 71a229d71f）。
- per-group/FUSE 两侧全开：`VLLM_PER_GROUP_KV_POOLS=1`、`PROMPT_LEN=65536`、`DEMAND_SCALE=0.5`、`VLLM_ASCEND_FUSE_SFA_DCP_METADATA=1`。

## 使用（服务器，root，单行）

更新脚本到 `/hpfs/huawei/yfb/3p1d-dspark/`：

    sudo rm -rf /tmp/dspark-eval-scripts && sudo env http_proxy=http://10.127.45.129:3128 https_proxy=http://10.127.45.129:3128 git clone --depth 1 -b main https://github.com/dannyburger26/dspark-eval-scripts.git /tmp/dspark-eval-scripts && sudo mkdir -p /hpfs/huawei/yfb/3p1d-dspark && sudo cp -a /tmp/dspark-eval-scripts/scripts/tmp/3p1d-dspark/. /hpfs/huawei/yfb/3p1d-dspark/ && sudo chmod +x /hpfs/huawei/yfb/3p1d-dspark/*.sh && ls -la /hpfs/huawei/yfb/3p1d-dspark

启动（会先确认 4 台 7100/7600 没被占；先起 P0→P1→P2→D0，再等 4 个端点 200）：

    sudo bash /hpfs/huawei/yfb/3p1d-dspark/start_3p1d.sh

看状态：

    sudo bash /hpfs/huawei/yfb/3p1d-dspark/status_3p1d.sh

看启动日志（P：`logs/prefill_<ip>_7100.log`，D：`logs/decode_<ip>_7600.log`）：

    sudo tail -f /hpfs/huawei/yfb/3p1d-dspark/logs/prefill_10.126.16.118_7100.log

停止（按 cwd+cmdline 精确 PID；排除 PID1/self；不 pkill）：

    sudo bash /hpfs/huawei/yfb/3p1d-dspark/stop_3p1d.sh

## 就绪检查点

- 3 个 P pod：`curl -s --noproxy '*' -o /dev/null -w '%{http_code}\n' http://<P_ip>:7100/v1/models` = 200
- D pod：`http://<D_ip>:7600/v1/models` = 200（只有 7600 一个口，因为 D DP1）
- 日志有 `Per-group KV pools enabled`、`Initializing Mooncake Scheduler/worker`，无 `Traceback`/`ERROR`。
- 风险：D 从 2P1D 的 2 节点（DP2×TP16，weight 分在 32 卡）变为 1 节点（TP16，16 卡），EP=16，每卡权重约翻倍；如 OOM 可降低 `--kv-cache-memory`（如 20GB）后再试。
- 还没有起压测（回放 300/2300 需要另起/配置 PD proxy：P=3 个 7100 端点，D=1 个 7600 端点）。

## 显存核算（2026-12-30 实测）

- 主权重目录 `572.30 GB`（= 533.0 GiB）：`experts=556.22 GB`（518.0 GiB），`dense=16.09 GB`（14.98 GiB）。
- A3 每卡 HBM = `65536 MB` = **64 GiB**（`npu-smi info`，4 个 pod 一致）；每 pod 16 卡 = 1024 GiB。
- 切分（TP 切 dense；开启 expert-parallel 时 experts 按 EP 组 = `dp × pcp × tp` 切，见 `parallel_state.py` 的 `all_ranks` reshape 与 `_MC2` 组）：

| 方案 | 每卡 dense | 每卡 experts | 每卡权重 | + KV(34.33 GiB) | 结果 |
|---|---:|---:|---:|---:|---|
| 950 P（tp1, pcp4, dp1, EP4） | 14.98 GiB | 518/4=129.50 GiB | **144.48 GiB** | — | 远超 64 GiB，不可能 |
| 950 D（tp1, dp4, pcp1, EP4） | 14.98 GiB | 129.50 GiB | **144.48 GiB** | — | 远超 64 GiB，不可能 |
| A3 P DP3×TP16（EP48） | 0.94 GiB | 518/48=10.79 GiB | **11.73 GiB** | 46.06 GiB | 可行（留 ~18 GiB） |
| A3 D TP16×DP1（EP16） | 0.94 GiB | 518/16=32.38 GiB | **33.31 GiB** | 67.64 GiB | 超 64 GiB，故 D 默认 KV 降到 20 GB（18.63 GiB）→ 51.94 GiB，留 ~12 GiB |
| A3 上 tp1 铺满 16 卡（P 独立 dp1×pcp16，EP16；或 D dp16×tp1） | 14.98 GiB | 32.38 GiB | **47.36 GiB** | 81.69 GiB | 仅权重可放，KV 只剩 ~16.6 GiB，风险高 |

- `--kv-cache-memory` 是**逐 worker/逐卡**的 KV cache 字节数（`vllm_ascend/worker/worker.py:858-870` 的 `determine_available_memory()`）；脚本里做成环境变量 `KV_CACHE_MEMORY`（P 默认 `36852786688`，D 默认 `20000000000`），D OOM 时继续降（如 `15000000000`）。
