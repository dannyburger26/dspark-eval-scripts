#!/usr/bin/env bash
# indexshare 2P1D 公共函数（up.sh / down.sh / status.sh 共用）。全部通过 kubectl exec 在 pod 内执行。

# kubectl 包装：KUBECTL_SUDO=1 时用 sudo（root 的 kubeconfig）
kctl() {
  if [[ "${KUBECTL_SUDO:-0}" == "1" ]]; then sudo kubectl "$@"; else kubectl "$@"; fi
}

kexec() {  # kexec <pod> <在 pod 内执行的命令...>
  local pod="$1"; shift
  kctl exec "$pod" -n "$ACJOB_NS" -- bash -c "$*"
}

pod_ip() {
  kctl get pod "$1" -n "$ACJOB_NS" -o jsonpath='{.status.podIP}' 2>/dev/null
}

pod_running() {
  [[ "$(kctl get pod "$1" -n "$ACJOB_NS" -o jsonpath='{.status.phase}' 2>/dev/null)" == "Running" ]]
}

# 该 pod 上 vllm serve 监听的端口（可能多行）
engine_ports() {
  kexec "$1" '
    mapfile -t pids < <(ps -ef | grep "vllm serve" | grep -v grep | awk "{print \$2}")
    for pid in "${pids[@]}"; do
      netstat -tulpn 2>/dev/null | grep "${pid}/python3" | awk "{print \$4}" | grep "0.0.0.0" | awk -F ":" "{print \$2}"
    done'
}

# 等某个 pod 的引擎端口出现（285B 起服务慢，默认最多 30 分钟）
wait_engine_ports() {  # wait_engine_ports <pod> <label> [tries]
  local pod="$1" label="$2" tries="${3:-180}" i
  for i in $(seq 1 "$tries"); do
    local ports; ports="$(engine_ports "$pod" | tr '\n' ' ')"
    if [[ -n "${ports// /}" ]]; then
      echo "[ok] $label 引擎端口就绪: $ports"
      return 0
    fi
    sleep 10
  done
  echo "[ERR] 等 $label 引擎端口超时（$pod）"
  return 1
}
