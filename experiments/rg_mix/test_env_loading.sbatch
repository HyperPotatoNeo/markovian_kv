#!/bin/bash
#SBATCH --account=m5017
#SBATCH --qos=shared
#SBATCH --constraint=cpu
#SBATCH --time=00:10:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --job-name=rg_mix_test
#SBATCH --output=/pscratch/sd/s/siddart2/datasets/rg_mix_env_test_%j.out

cd /pscratch/sd/s/siddart2/prime-rl/experiments/rg_mix
source /pscratch/sd/s/siddart2/prime-rl/.venv/bin/activate
export TVM_FFI_CACHE_DIR=/pscratch/sd/s/siddart2/.tvm_cache

python test_env_loading.py /pscratch/sd/s/siddart2/datasets/rg_mix_7500
