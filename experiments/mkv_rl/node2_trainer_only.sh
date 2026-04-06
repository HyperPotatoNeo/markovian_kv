#!/bin/bash
# Node 1: FSDP trainer only (all 4 GPUs) + orchestrator
# No local inference — inference is on Node 0 only.
set -e

TOML_PATH="${1:?Usage: node2_trainer_only.sh <resolved_toml_path>}"

cd /pscratch/sd/s/siddart2/mkv-rl
source .venv/bin/activate
unset NCCL_SOCKET_IFNAME
export WANDB_API_KEY=595199cad0de28f309ce22cb212dcbeeb21b06d8

export PYTHONPATH=/pscratch/sd/s/siddart2/mkv-rl/src:/pscratch/sd/s/siddart2/mkv-rl/experiments/rg_mix:/pscratch/sd/s/siddart2/mkv-rl/experiments/mkv_rl/markov_thinker:/pscratch/sd/s/siddart2/mkv-rl/experiments/mkv_rl/mkv_detached:${PYTHONPATH:-}

echo "=== Starting MKV-RL Node 1: trainer (all 4 GPUs) ==="
echo "Host: $(hostname)"
echo "Config: $TOML_PATH"

# Launch trainer on all 4 GPUs (no local inference)
uv run rl @ "$TOML_PATH" --trainer_gpu_ids 0,1,2,3
