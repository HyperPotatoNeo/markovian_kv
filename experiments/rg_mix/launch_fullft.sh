#!/bin/bash
#SBATCH -A m5017
#SBATCH -C "gpu&hbm80g"
#SBATCH --qos=premium
#SBATCH --time=48:00:00
#SBATCH --gpus-per-node=4
#SBATCH --nodes=1
#SBATCH --job-name=rg-mix-fullft
#SBATCH --output=/pscratch/sd/s/siddart2/logs/rg_mix_fullft_%j.log
#SBATCH --error=/pscratch/sd/s/siddart2/logs/rg_mix_fullft_%j.err

set -e

cd /global/homes/s/siddart2
export HOME=/pscratch/sd/s/siddart2
export PODMANHPC_PODMAN_BIN=/global/common/shared/das/podman-4.7.0/bin/podman
cd $HOME

echo "=== RG-Mix Full FT Baseline ==="
echo "Node: $(hostname)"
echo "Job: $SLURM_JOBID"
echo "Start: $(date)"
echo "Config: fullft, lr=1e-6, wd=0.01, 600 steps, batch=512, K=8"
echo "GPUs: 2 inference + 2 trainer"
echo "QOS: premium"
echo "Dataset: pre-generated at /pscratch/sd/s/siddart2/datasets/rg_mix_7500"
echo ""

podman-hpc run --rm -it \
  --user "$(id -u):$(id -g)" \
  --replace \
  --name rg-mix-fullft \
  --group-add keep-groups \
  --userns keep-id \
  --gpu \
  --nccl \
  --shm-size=8g \
  -e SCRATCH -e HOME \
  -e WANDB_API_KEY=595199cad0de28f309ce22cb212dcbeeb21b06d8 \
  -e PRIME_API_KEY=pit_0a2fd99176bf67b4f8265f194574f36990c424d78463a6b7e1d17ecad26bc3ed \
  -e HF_HOME=/pscratch/sd/s/siddart2/hf_cache \
  -e TVM_FFI_CACHE_DIR=/pscratch/sd/s/siddart2/tvm_ffi_cache \
  -v "$HOME":"$HOME" \
  -w "$HOME/prime-rl" \
  docker.io/novaskyai/skyrl-train-ray-2.51.1-py3.12-cu12.8 \
  bash -c '
    set -e
    unset NCCL_SOCKET_IFNAME
    source .venv/bin/activate
    export WANDB_API_KEY=595199cad0de28f309ce22cb212dcbeeb21b06d8
    echo "Python: $(python --version)"
    nvidia-smi -L 2>/dev/null | head -4
    echo ""
    rl @ /pscratch/sd/s/siddart2/prime-rl/experiments/rg_mix/rl_fullft.toml 2>&1
  '

echo ""
echo "=== Training Complete ==="
echo "End: $(date)"
