#!/bin/bash
# Node 0: Launch vLLM inference server (DP=4, 4 GPUs)
# Runs INSIDE the container on the inference node.
#
# Usage: node1_inference.sh [inference_toml]
# Default: experiments/mkv_rl/inference.toml
set -e

INF_TOML="${1:-experiments/mkv_rl/inference.toml}"

cd /pscratch/sd/s/siddart2/mkv-rl
source .venv/bin/activate
unset NCCL_SOCKET_IFNAME

# Override editable install path so imports use mkv-rl source
export PYTHONPATH=/pscratch/sd/s/siddart2/mkv-rl/src:${PYTHONPATH:-}

echo "=== Starting MKV-RL inference server (DP=4) ==="
echo "Host: $(hostname)"
echo "Config: $INF_TOML"

CUDA_VISIBLE_DEVICES=0,1,2,3 uv run inference @ "$INF_TOML"
