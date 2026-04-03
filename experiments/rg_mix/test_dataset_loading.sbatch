#!/bin/bash
#SBATCH --account=m5017
#SBATCH --qos=debug
#SBATCH --constraint=gpu&hbm80g
#SBATCH --time=00:20:00
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --job-name=rg-mix-test
#SBATCH --output=/pscratch/sd/s/siddart2/datasets/rg_mix_test_%j.out

cd /pscratch/sd/s/siddart2/prime-rl
source .venv/bin/activate
export TVM_FFI_CACHE_DIR=/pscratch/sd/s/siddart2/.tvm_cache
export UV_CACHE_DIR=/pscratch/sd/s/siddart2/.uv_cache
export PATH="/pscratch/sd/s/siddart2/.local/bin:$PATH"

echo "=== Testing dataset_path loading ==="
echo "Started at $(date)"

# Run a 2-step RL training to verify the environment loads correctly
rl @ experiments/rg_mix/rl_test.toml

echo "Finished at $(date)"
