#!/bin/bash
# Node 0: Launch vLLM inference server (DP=4, 4 GPUs)
# Runs INSIDE the container on the inference node.
set -e

cd /pscratch/sd/s/siddart2/mkv-rl
source .venv/bin/activate
unset NCCL_SOCKET_IFNAME

# Override editable install path so imports use mkv-rl source
export PYTHONPATH=/pscratch/sd/s/siddart2/mkv-rl/src:${PYTHONPATH:-}

echo "=== Starting MKV-RL inference server (DP=4) ==="
echo "Host: $(hostname)"

CUDA_VISIBLE_DEVICES=0,1,2,3 uv run inference @ experiments/mkv_rl/inference.toml
