# A3 独立 MemCache（AscendStoreConnector backend=memcache）启动说明

A3 上 `AscendStoreConnector` 的 `memcache` 后端要求**独立 MemCache 服务**：一个 MetaService +
每个 A3 节点一个 standalone LocalService provider；vLLM worker 只使用零容量 `mmc-local.conf` 连接。

## 前置检查（在 pod 内执行）

```shell
python3 -m pip show memcache-hybrid memfabric-hybrid
ls -l /usr/local/Ascend/driver/version.info /etc/hccn.conf
ls -ld /usr/local/python3.12.16/lib/python3.12/site-packages/memcache_hybrid \
       /usr/local/python3.12.16/lib/python3.12/site-packages/memfabric_hybrid
free -h
```

需要 `memcache-hybrid >= 1.3.0`、`memfabric-hybrid >= 1.3.0`、可读的 Ascend driver `version.info`
和 `/etc/hccn.conf`。`device_sdma` 协议要求 A3 HCCS/LingQu 计算网络 >= 1.5；否则用
`PROTOCOL=device_rdma`（或其他集群支持的协议）启动。

## 启动顺序（必须先停 vLLM）

1. 停两套 vLLM（`stop_3p1d.sh`）并清 `/dev/shm`。
2. 启动 MetaService + 8 个 pod 的 provider（先确认 `free -h` 有足够 host DRAM；默认每个 provider 64GB）：

```shell
sudo env DRAM_GB=64 META_POD=tele-4nodes-1m-pnode-yfb-mtp-nocache2-master-0 \
  bash /hpfs/huawei/yfb/a5-sim-3p1d/memcache/start_memcache.sh
```

脚本会：
- 用 `META_POD` 的 pod IP 生成 `memcache/run/{mmc-meta.conf,mmc-local.conf,mmc-local-standalone.conf}`；
- 在 `META_POD` 启动 MetaService（端口 55037/56037/58037，避开 proxy 8000）；
- 在 8 个 pod 各启动一个 `memcache_standalone.py`，等待每个日志出现
  `Successfully initialized Memcache`；
- 默认 `PROTOCOL=device_sdma`、`WORLD_SIZE=256`（128 个 vLLM worker + 8 个 provider 足够）。

3. 用 `USE_ASCEND_STORE=1`、`MMC_CONFIG_PATH=/hpfs/huawei/yfb/a5-sim-3p1d/memcache/run` 启动两套 3P1D：

```shell
sudo env ARM=mtp DEPLOY=/hpfs/huawei/yfb/a5-sim-3p1d USE_ASCEND_STORE=1 \
  MMC_CONFIG_PATH=/hpfs/huawei/yfb/a5-sim-3p1d/memcache/run \
  P0=tele-4nodes-1m-pnode-yfb-mtp-nocache2-master-0 \
  P1=tele-4nodes-1m-pnode-yfb-mtp-nocache2-worker-0 \
  P2=tele-4nodes-1m-dnode-yfb-mtp-nocache2-master-0 \
  D0=tele-4nodes-1m-dnode-yfb-mtp-nocache2-worker-0 \
  bash /hpfs/huawei/yfb/a5-sim-3p1d/start_3p1d.sh > /tmp/a5sim_mtp_start.out 2>&1 &
```

DSpark 臂同理：`ARM=dspark DEPLOY=...-b`，pod 名用 `a5sim3`，同样设置
`USE_ASCEND_STORE=1 MMC_CONFIG_PATH=.../memcache/run`。

4. 停止顺序：先停 vLLM（`stop_3p1d.sh`），再停 MemCache：

```shell
sudo bash /hpfs/huawei/yfb/a5-sim-3p1d/memcache/stop_memcache.sh
```

## 注意

- provider 占用设备 0 做 MemFabric 初始化（`store.init(0)`），必须先等 provider 初始化完成再起 vLLM；
  重启 provider/pod 后要重跑 `start_memcache.sh` 并重新生成配置（META_POD IP 变更时）。
- `DRAM_GB` 是每个节点贡献的 host DRAM 池容量，默认 64GB；按 `free -h` 调整，不要把主机内存全部占满。
- 若仍失败，先看 `memcache/run/meta.log` 和 `memcache/run/provider_<pod>.log`。
