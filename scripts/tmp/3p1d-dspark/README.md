# A3 4-node 3P1D DSpark（BF16 权重，tp=1 复现 950 结构）

4 个 A3 pod（每 pod 16 卡、64 GiB/卡，共 64 卡），BF16 主权重，**tp=1**；把 950 的每节点 4 卡放大到 16 卡时，P 用 `pcp=16` 填满、D 用 `dp=16` 填满。

## 并行配置（当前脚本默认值，tp=1）

| 角色 | pod | 进程/engine | dp | tp | pcp | dcp | EP=dp×pcp×tp | API 端口 | 每卡权重（BF16，64 GiB 卡） |
|---|---|---|---|---:|---:|---:|---:|---|---:|
| P × 3（3 个独立实例，每 pod 1 个 vllm serve） | pnode master-0 (.118)、pnode worker-0 (.109)、dnode master-0 (.167) | 各 1 个 vllm serve | 1 | **1** | **16** | 1（默认，不传） | 1×1×16 = **16** | 7100 | dense 14.98（TP=1 不切）+ experts 518.03/16 = 32.38 → **47.36 GiB**，剩 ~16.6 GiB |
| D（1 个节点） | dnode worker-0 (.186) | **16 个** vllm serve（DP16 × TP1；rank r 用卡 r） | **16** | **1** | 1 | 1 | 16×1×1 = **16** | 7600-7615，DP RPC 12362 | 14.98 + 32.38 = **47.36 GiB**，剩 ~16.6 GiB |

- 权重（BF16）：`/hpfs/nlp/yangzhihao/ckpts/Xing4_0-285B/285b_dsa_indexshare_id1_s2_mtpshare5_mtpindex_kv_share_1m_8_261207_5000_hf`（572.30 GB；experts 556.22 GB / dense 16.09 GB）；`npu-smi` 每卡 HBM 65536 MB = 64 GiB。草稿：`/hpfs/huawei/xxd/train/weights/weights-285b-128k-gqa-swa-think-xuxun-1221/checkpoints/checkpoint_best`（DSpark K=7，`draft_decode_context_parallel_size=1`）。
- P：`--tensor-parallel-size 1 --prefill-context-parallel-size 16 --enable-expert-parallel`，**不传 `--data-parallel-*`**；`--enforce-eager`、`--max-num-batched-tokens 8192`（可用环境变量 `MAX_NUM_BATCHED_TOKENS` 覆盖）、`--max-num-seqs 64`、`--gpu-memory-utilization 0.93`。
- D：16 个进程，rank r 用卡 r（`ASCEND_RT_VISIBLE_DEVICES=r`）、`--data-parallel-size 16 --data-parallel-rank r --data-parallel-address <D pod IP> --data-parallel-rpc-port 12362 --tensor-parallel-size 1 --prefill-context-parallel-size 1 --enable-expert-parallel`，端口 7600+r；`--max-num-batched-tokens 1024 --max-num-seqs 64 --gpu-memory-utilization 0.96 --async-scheduling` + `FULL_DECODE_ONLY`。
- per-group/FUSE 两侧全开：`VLLM_PER_GROUP_KV_POOLS=1`、`PROMPT_LEN=65536`、`DEMAND_SCALE=0.5`、`VLLM_ASCEND_FUSE_SFA_DCP_METADATA=1`；`PYTHONPATH=/vllm-workspace/vllm-ascend:/vllm-workspace/vllm`。
- KV transfer：`MooncakeConnectorV2`；`check_kv_extra_config`（`vllm_ascend/utils.py`）要求 producer 的 `prefill.dp_size/tp_size` == P 自己的 dp/tp（1/1），consumer 的 `decode.dp_size/tp_size` == D 自己的 dp/tp（16/1）。脚本里 `prefill {"dp_size":1,"tp_size":1}`、`decode {"dp_size":16,"tp_size":1}`。
- 不传 `--decode-context-parallel-size 16` / `--cp-kv-cache-interleave-size 128`；不设 `--kv-cache-memory`（用 `--gpu-memory-utilization` 0.93/0.96）。
- **必须 `unset LOCAL_RANK`**（pod 自带 `LOCAL_RANK='0,1,...,15'`）。
- **不要 `HCCL_OP_EXPANSION_MODE=CCU_SCHED`**（A3 只接受 `AI_CPU`/`AIV`，脚本已删）。
- 950 的 V1 + `AscendStoreConnector`(memcache) 未带（A3 无 memcache_hybrid/MMC）。

## tp=1 已知问题（pcp=16 下 P profile 挂 _triton_rope）

- 上一次 `pcp=16` 启动：模型加载成功（P worker `Model loading took 48.28 GiB`），随后在 P 的 `determine_available_memory → profile_run → _dummy_run → speculator.propose → DSpark _generate_draft → _run_model → set_forward_context` 处挂：设备端 `fftsplus aivector error ... vector core exception / timeout or trap error`，`current working operator name is _triton_rope`；`mc2_mask[:num_actual_tokens] = True` 是下一个 op 把前一个异步 kernel 错误抛出。**不是 OOM**。
- 尚未确定是 pcp=16 的 draft profile 路径 bug，还是单卡（Worker_PCP5/Device 5）的瞬时硬件/算子错误。判别方法：看 3 个 P pod 的全部 PCP rank 是否都报同样错误（`grep -aE 'vector core exception|_triton_rope' logs/prefill_*.log`）；若只有个别 rank/单 pod，则可能是瞬时问题，重跑一次可能就过。
- 已把 P 的 `max-num-batched-tokens` 从 16384 改成 950 用的 **8192**（可用 `MAX_NUM_BATCHED_TOKENS` 覆盖），以减小 pcp=16 下 replicated draft profile 的 token 数；可再试 `MAX_NUM_BATCHED_TOKENS=4096`/`2048`、`MAX_NUM_SEQS=32`。
- 若 pcp=16 确定不可用而又必须 tp=1：只剩 950 原样 `tp=1, pcp=4`（每 P 节点 4 卡），但那要用 mxfp4 权重 `/hpfs/huawei/yl/model/285b_indexshare_mtp-mxfp4-wq_b`（每卡约 47.63 GiB；BF16 在 4 卡下 144.5 GiB 放不下）。


## 使用（服务器，root，单行）

同步脚本：

    sudo rm -rf /tmp/dspark-eval-scripts && sudo env http_proxy=http://10.127.45.129:3128 https_proxy=http://10.127.45.129:3128 git clone --depth 1 -b main https://github.com/dannyburger26/dspark-eval-scripts.git /tmp/dspark-eval-scripts && sudo mkdir -p /hpfs/huawei/yfb/3p1d-dspark && sudo cp -a /tmp/dspark-eval-scripts/scripts/tmp/3p1d-dspark/. /hpfs/huawei/yfb/3p1d-dspark/ && sudo chmod +x /hpfs/huawei/yfb/3p1d-dspark/*.sh

先停旧/清日志（旧失败日志别混淆）：

    sudo bash /hpfs/huawei/yfb/3p1d-dspark/stop_3p1d.sh ; sudo rm -f /hpfs/huawei/yfb/3p1d-dspark/logs/prefill_*.log /hpfs/huawei/yfb/3p1d-dspark/logs/decode_*.log

启动（P 3 个 7100 端口 + D 16 个 7600-7615 端口，等 19/19 个 `/v1/models` 200）：

    sudo bash /hpfs/huawei/yfb/3p1d-dspark/start_3p1d.sh

看状态 / 日志 / 停止：

    sudo bash /hpfs/huawei/yfb/3p1d-dspark/status_3p1d.sh
    sudo tail -f /hpfs/huawei/yfb/3p1d-dspark/logs/prefill_10.126.16.118_7100.log
    sudo bash /hpfs/huawei/yfb/3p1d-dspark/stop_3p1d.sh

## 若还有报错

- 先看最新 `prefill_*.log` / `decode_*.log` 的第一条 traceback：`sudo grep -an 'Traceback (most recent call last)' <log> | head -3`，再 `sudo sed -n '<行号>,<行号+100>p' <log>`。
- 如果仍出现 pcp/draft 相关 device error，可先试降低 P 的 `MAX_NUM_BATCHED_TOKENS`（如 4096/2048）或 `MAX_NUM_SEQS=32`；若确认 pcp=16 不可用，则退回 950 式 `tp=1, pcp=4`（4 卡/pod，需 mxfp4 权重）或改 `TP=4 PCP=4`（每卡 36.13 GiB，D `DP=4 TP=4`）。

## pcp=16 P 的 MoE dispatch 窗口断言（14:54 失败根因）

- 三个 P pod 全部 16 个 `Worker_PCPx_EPx` 都报：`moe_distribute_dispatch_v2_a3.cpp:50: Assertion 'realWinSize >= minWinSize`（`[AIV Block xx/48] [ASSERT] ... moe_distribute_dispatch_v2_512_tilingkey ... QuantMode=0 ScaleMode=false FullMesh=0 CommMode=0 ArchTag=A3`），随后 WorkerProc exception；之前看到的 `_triton_rope` / `mc2_mask[:num_actual_tokens]` 只是异步失败后下一个 op 的表面报错。
- 含义：`moe_distribute_dispatch_v2` 的 HCCL 通信窗口（由 `HCCL_BUFFSIZE` MB 决定，脚本默认 2048MB）< 该次 dispatch 需要的 `minWinSize`。P 在 pcp=16 下 profile 的每 rank token 数与 EP=16、topk=8、hidden=7168 组合，`max-num-batched-tokens=16384` 时约需 16×1632×8×7168×2B ≈ 3.0GB > 2GB，因此断言。
- 处理：P 的 `--max-num-batched-tokens` 默认降到 **4096**（`get_pcp_profile_num_tokens` 算出的 profile tokens≈864，需求约 1.5GB < 2GB），并支持环境变量 `HCCL_BUFFSIZE`（默认 2048）覆盖；`start_3p1d.sh` 透传 `MAX_NUM_BATCHED_TOKENS` / `MAX_NUM_SEQS` / `HCCL_BUFFSIZE`。也可以保持 8192 token 而把 `HCCL_BUFFSIZE` 提到 4096（多占 2GB/卡显存）。
- 若断言仍出现，继续降 `MAX_NUM_BATCHED_TOKENS`（2048）或升 `HCCL_BUFFSIZE`。


## MooncakeConnector NHD requires exactly one KV head per TP rank（12-30 复现）

- 现象：D 启动 register_kv_caches 时抛 `ValueError: MooncakeConnector NHD requires exactly one KV head per TP rank.`
- 原因：target 285B 是 MLA（`model_config.use_mla=True`，单 latent KV head），`MooncakeConnector.get_required_kvcache_layout` 直接返回 `None`，KV cache 采用默认 NHD（LBNHC）；但 DSpark draft 是 GQA（16 KV heads/rank）且 tp=1，多 head NHD 走进了只允许 `heads==1` 的旧分支（`vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/base_worker.py` 的 `_get_transfer_block_shape`）。
- 上游修复：vllm-ascend `e00aff5a785`（PR #27481，12-25）“Support equal-TP1 multi-head NHD PD transfers”，支持 P/D 均 TP1 的多 head NHD 整页传输；但当前容器是旧代码（ad4183f40），不能直接整包升级（含大量 285B 定制 patch）。
- 正确修复（已做）：把 `e00aff5a785` 的运行时改动 cherry-pick 到我们 fork 的 `ad4183f40` 上，提交 **`e9002f745`**，分支 `fix/tp1-multihead-nhd`（基于容器部署快照 `75c6d6ee6`，即 ad4183f40 + 容器内未提交 patch；只在其上增加 mooncake base_worker/pull_worker/push_worker/base_scheduler/metadata/connector 6 个运行时文件的改动）。部署时在 4 个 pod 内 `git fetch` 并 `git checkout -f e9002f745` 后重启即可，不需要重建镜像。**不要 checkout 9ea8014b5**：它基于 ad4183f40，会丢掉容器快照里的 `kv_cache_compat.py` distinct_specs 补丁等未提交改动，导致 `KVCacheGroup has no attribute distinct_specs`。
- 临时规避（未升级代码时）：P/D 同时设 `VLLM_KV_CACHE_LAYOUT=HND`（LBHNC），target MLA 字节等价、draft GQA 走已有 HND 路径。脚本默认已恢复为不设该变量（走默认 NHD，验证真正的 NHD 修复），仍可用同名环境变量强制 HND。
