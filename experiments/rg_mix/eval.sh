#!/bin/bash
#SBATCH -A m5017
#SBATCH -C "gpu&hbm80g"
#SBATCH -q premium
#SBATCH -t 4:00:00
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH -J rg-mix-eval
#SBATCH -o /pscratch/sd/s/siddart2/logs/rg_mix_eval_%j.out
#SBATCH -e /pscratch/sd/s/siddart2/logs/rg_mix_eval_%j.err

set -euo pipefail

cd /pscratch/sd/s/siddart2/prime-rl
source .venv/bin/activate
export HF_HOME=/pscratch/sd/s/siddart2/hf_cache

# Use scratch for TVM-FFI cache (HOME FS locking is unreliable)
export TVM_FFI_CACHE_DIR=/pscratch/sd/s/siddart2/tvm_ffi_cache
mkdir -p "$TVM_FFI_CACHE_DIR"

# Pre-build TVM-FFI library (single process) before vLLM workers start
echo "Pre-building TVM-FFI library to $TVM_FFI_CACHE_DIR..."
python -c "
import os
os.environ['TVM_FFI_CACHE_DIR'] = '/pscratch/sd/s/siddart2/tvm_ffi_cache'
import tvm_ffi
try:
    tvm_ffi.torch_dlpack
except Exception as e:
    print(f'TVM-FFI build note: {e}')
" 2>&1 || true
echo "TVM-FFI pre-build done"
ls -la "$TVM_FFI_CACHE_DIR"

echo "=== Starting rg-mix eval ==="
echo "Node: $(hostname)"
echo "GPUs: $(nvidia-smi -L 2>/dev/null | wc -l)"
echo "Time: $(date)"

python /pscratch/sd/s/siddart2/prime-rl/experiments/rg_mix/run_rg_mix_eval.py

echo "=== Eval complete ==="
echo "Time: $(date)"
