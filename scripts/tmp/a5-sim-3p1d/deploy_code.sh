#!/usr/bin/env bash
# 在 4 个 pod 内切换 vllm-ascend / vllm 代码版本（A5 仿真的两臂）
#   ARM=mtp    : 基础镜像代码 vllm-ascend 006059699 + vllm 5d3d397dd8（0d296ae037 + 每 worker HCCL 端口补丁）
#   ARM=dspark : feat 分支 5af2620a2 + vllm 7f3c890210（678841e064 + 每 worker HCCL 端口补丁）
# 用法：sudo env ARM=mtp bash /hpfs/huawei/yfb/a5-sim-3p1d/deploy_code.sh
set -uo pipefail
if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then echo "[ERR] run as root: sudo env ARM=mtp|dspark bash $0" >&2; exit 1; fi

NS="${NS:-lql}"
DEPLOY="${DEPLOY:-/hpfs/huawei/yfb/a5-sim-3p1d}"
P0="${P0:-tele-4nodes-1m-pnode-yfb-mtp-nocache-master-0}"
P1="${P1:-tele-4nodes-1m-pnode-yfb-mtp-nocache-worker-0}"
P2="${P2:-tele-4nodes-1m-dnode-yfb-mtp-nocache-master-0}"
D0="${D0:-tele-4nodes-1m-dnode-yfb-mtp-nocache-worker-0}"
ARM="${ARM:-dspark}"
if [[ "$ARM" == "mtp" ]]; then
  VA_SHA="006059699"; VL_SHA="5d3d397dd8"; VA_BR="container-deploy-20261215"; VL_BR="fix/a5sim-port-mtp"
elif [[ "$ARM" == "dspark" ]]; then
  VA_SHA="5af2620a2"; VL_SHA="7f3c890210"; VA_BR="feat/mtp1-dspark6-285b-5af"; VL_BR="fix/a5sim-port-dspark"
else
  echo "[ERR] ARM 只能是 mtp 或 dspark，当前=$ARM"; exit 1
fi
log() { echo "[$(date '+%F %T')] $*"; }
log "ARM=$ARM -> vllm-ascend=$VA_SHA ($VA_BR), vllm=$VL_SHA ($VL_BR)"
for pod in "$P0" "$P1" "$P2" "$D0"; do
  log "checkout in pod=$pod"
  sudo kubectl exec -n "$NS" "$pod" -- bash -lc "export http_proxy=http://10.127.45.129:3128 https_proxy=http://10.127.45.129:3128; cd /vllm-workspace/vllm-ascend && git fetch https://github.com/dannyburger26/vllm-ascend.git $VA_BR >/dev/null 2>&1 && git checkout -f $VA_SHA 2>&1 | tail -1 && printf 'ascend=' && git log --oneline -1; cd /vllm-workspace/vllm && git fetch https://github.com/dannyburger26/vllm.git $VL_BR >/dev/null 2>&1 && git checkout -f $VL_SHA 2>&1 | tail -1 && printf 'vllm=' && git log --oneline -1" || { log "[ERR] checkout failed pod=$pod"; exit 1; }
done
log "===== deploy code done (ARM=$ARM) ====="
