#!/bin/bash
# Node 1: Launch FSDP trainer + orchestrator (no teacher)
# Runs INSIDE the container on the trainer node.
#
# Usage: node2_rl.sh <resolved_toml_path>
set -e

TOML_PATH="${1:?Usage: node2_rl.sh <resolved_toml_path>}"

cd /pscratch/sd/s/siddart2/mkv-rl
source .venv/bin/activate
unset NCCL_SOCKET_IFNAME
export WANDB_API_KEY=595199cad0de28f309ce22cb212dcbeeb21b06d8

# Override editable install path so imports use mkv-rl source; rg-mix-env must also be importable
export PYTHONPATH=/pscratch/sd/s/siddart2/mkv-rl/src:/pscratch/sd/s/siddart2/mkv-rl/experiments/rg_mix:${PYTHONPATH:-}

echo "=== Starting MKV-RL trainer + orchestrator ==="
echo "Host: $(hostname)"
echo "Trainer GPUs: 0,1,2,3"
echo "Config: $TOML_PATH"

uv run rl @ "$TOML_PATH" --trainer_gpu_ids 0,1,2,3
