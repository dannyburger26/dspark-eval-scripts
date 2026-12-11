# indexshare 2P1D 部署（复用现有 4 个 pod）

285B + MTP 五层参数共享 + Index Share 的 **4 节点 PD 分离**部署，用仓库里的脚本一条命令拉起，
不再手工改服务化工程。

- 服务化工程（只读原件，**拷贝一份用**）：`/hpfs/huawei/lfk/k8s/indexshare_TeleChat4-285B-4node-2P1D-1M`
- 我们的拷贝：`/hpfs/yfb/indexshare_TeleChat4-285B-4node-2P1D-1M`（`INDEXSHARE_DIR`）
- 原工程期望 2 个 acjob（P: master+worker、D: master+worker）；这里**复用已有的 1 个 4 节点 acjob**：

| 引擎 | 角色 | pod |
|---|---|---|
| P（kv_producer） | master | `telechat4-285b-lzx-infer2-4node-master-0` |
| P | slave | `telechat4-285b-lzx-infer2-4node-worker-0` |
| D（kv_consumer） | master | `telechat4-285b-lzx-infer2-4node-worker-1` |
| D | slave | `telechat4-285b-lzx-infer2-4node-worker-2` |

D 组没有 `-master-0`，所以 master/slave 角色由 `env.sh` 里的 `P_MASTER` / `D_MASTER` **显式指定**。

## 用法

```bash
cd /hpfs/yfb/dspark-eval-scripts && git pull

bash scripts/indexshare/up.sh        # 起 P → 起 D → 等端口 → 起 proxy（幂等）
bash scripts/indexshare/status.sh    # pod / 引擎端口 / 入口
bash scripts/indexshare/down.sh      # 停 proxy + 引擎（pod 保留）
```

覆盖变量（都可用环境变量改）：

```bash
POD_PREFIX=telechat4-285b-lzx-infer2-4node ACJOB_NS=lql PROXY_PORT=8000 \
MODEL_PATH=/hpfs/nlp/yangzhihao/ckpts/Xing4_0-285B/285b_dsa_indexshare_id1_s2_mtpshare5_mtpindexshare_1m_8_261204_5000_hf \
NUM_SPEC=5 bash scripts/indexshare/up.sh
```

## 前置条件（`up.sh` 会逐项检查，不满足就报错退出）

1. 4 个 pod 都在 `Running`；
2. **pod 内能看到** `INDEXSHARE_DIR`（`pnode/start.sh`、`dnode/start.sh`）、仓库里的 `scripts/indexshare/pod_env.sh`、以及权重目录
   → 也就是 pod 必须挂载 `/hpfs/yfb`（和 `/hpfs/nlp`）；
3. 权重：`mtp5` = MTP 五层参数共享 + Index Share 的整包（主模型 + MTP 在一个目录里）：
   `/hpfs/nlp/yangzhihao/ckpts/Xing4_0-285B/285b_dsa_indexshare_id1_s2_mtpshare5_mtpindexshare_1m_8_261204_5000_hf`
   （config 里 `num_nextn_predict_layers=1`、`index_share_for_mtp_iteration=True`、`use_index_cache=True`）
   `mtp3`（对照）：`/hpfs/huawei/lpb/300b/weights/285b_20_5T_dsa_id9_s3_1m_8_261124_16262_onlymtp_share_hf`

## 权重/投机参数怎么生效

`up.sh` 在 pod 内先 `source scripts/indexshare/pod_env.sh`（导出 `MODEL_PATH` / `NUM_SPEC` / `NUM_SPECULATIVE_TOKENS`），
再调用工程里的 `pnode/start.sh` / `dnode/start.sh`。

- 如果 `start.sh` 用这些变量（或允许 env 覆盖）→ 自动生效；
- 如果 `start.sh` 把权重路径 / `num_speculative_tokens` **写死** → 需要把这两份 `start.sh` 纳入仓库做一份我们的版本（见下）。

### 完全自包含（可选）

把 `pnode/start.sh`、`dnode/start.sh`、`proxy/master_pnode_proxy.sh`、`proxy/stop.sh`、`tool/kill_vllm_engine.sh`
的内容纳入 `scripts/indexshare/vendor/`，并把 `INDEXSHARE_DIR` 指向仓库内的目录——这样整套部署就完全由 GitHub 仓库管理，
不再依赖 `/hpfs/yfb` 下的拷贝。**需要这几个文件的内容才能做**（目前 `up.sh` 是引用 `INDEXSHARE_DIR` 里的原件）。

## 压测

入口是 proxy（**P/D 的 kv_port 不是 API 口**）：

```bash
curl -s --noproxy '*' http://<P master podIP>:8000/v1/models | head -c 300
```

- 客户回放方式：`config.json` 的 `url` 改成 `http://<P master podIP>:8000/v1/chat/completions`，再 `python test.py --config config.json`
  （我们的版本：`scripts/exp/tatest_285b_enzh.sh`，把 `PORT`/url 指到 proxy）。
- AL：`/metrics` 前后差值 → `1 + Δspec_decode_num_accepted_tokens_total / Δspec_decode_num_drafts_total`
  （P/D 两侧都有 metrics，proxy 8000 的 `/metrics` 覆盖哪一部分要确认）。
- ⚠️ 这套是 **PD 分离 + Index Share + MTP5**，和「单节点串行权威口径」「客户 4 机 DP 回放」都不同，数字**单独记**，不要进现有 AL 汇总表。

## 停止

```bash
bash scripts/indexshare/down.sh     # 停 proxy + 4 个 pod 上的引擎，pod 保留
```

（要彻底释放节点：`kubectl delete` 那个 acjob —— 那是别人的 acjob，**别删**。）
