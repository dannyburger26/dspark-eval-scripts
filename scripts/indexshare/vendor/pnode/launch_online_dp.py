import argparse
import multiprocessing
import os
import subprocess
import sys


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dp-size", type=int, required=True, help="Data parallel size.")
    parser.add_argument("--tp-size", type=int, default=1, help="Tensor parallel size.")
    parser.add_argument("--dp-size-local", type=int, default=-1, help="Local data parallel size.")
    parser.add_argument("--dp-rank-start", type=int, default=0, help="Starting rank for data parallel.")
    parser.add_argument("--dp-address", type=str, required=True, help="IP address for data parallel master node.")
    parser.add_argument("--dp-rpc-port", type=str, default=12345, help="Port for data parallel master node.")
    parser.add_argument("--vllm-start-port", type=int, default=9000, help="Starting port for the engine.")
    parser.add_argument("--local-ip", type=str, required=True, help="Local ip.")
    parser.add_argument("--nic-name", type=str, required=True, help="Nic name.")
    parser.add_argument("--kv-port", type=int, required=True, help="KV port.")
    parser.add_argument("--engine-id", type=int, required=True, help="Engine id.")
    parser.add_argument("--decode-dp-size", type=int, required=True, help="Decode dp size.")
    parser.add_argument("--decode-tp-size", type=int, required=True, help="Decode tp size.")
    parser.add_argument("--pcp-size", type=int, default=1, help="Prefill Context parallel size.")
    return parser.parse_args()


args = parse_args()
dp_size = args.dp_size
tp_size = args.tp_size
pcp_size = args.pcp_size
dp_size_local = args.dp_size_local
if dp_size_local == -1:
    dp_size_local = dp_size
dp_rank_start = args.dp_rank_start
dp_address = args.dp_address
dp_rpc_port = args.dp_rpc_port
vllm_start_port = args.vllm_start_port
local_ip = args.local_ip
nic_name = args.nic_name
kv_port = args.kv_port
engine_id = args.engine_id
decode_dp_size = args.decode_dp_size
decode_tp_size = args.decode_tp_size


def run_command(visible_devices, dp_rank, vllm_engine_port):
    command = [
        "bash",
        "./run_dp_template.sh",
        visible_devices,
        str(vllm_engine_port),
        str(dp_size),
        str(dp_rank),
        dp_address,
        dp_rpc_port,
        str(tp_size),
        local_ip,
        nic_name,
        str(kv_port),
        str(engine_id),
        str(decode_dp_size),
        str(decode_tp_size),
        str(pcp_size),
    ]
    subprocess.run(command, check=True)


if __name__ == "__main__":
    template_path = "./run_dp_template.sh"
    if not os.path.exists(template_path):
        print(f"Template file {template_path} does not exist.")
        sys.exit(1)

    processes = []
    num_cards = dp_size_local * tp_size * pcp_size
    for i in range(dp_size_local):
        dp_rank = dp_rank_start + i
        vllm_engine_port = vllm_start_port + i
        visible_devices = ",".join(str(x) for x in range(i * tp_size * pcp_size, (i + 1) * tp_size * pcp_size))
        process = multiprocessing.Process(target=run_command, args=(visible_devices, dp_rank, vllm_engine_port))
        processes.append(process)
        process.start()

    for process in processes:
        process.join()
