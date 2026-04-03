#!/bin/bash
#SBATCH --account=m5017
#SBATCH --qos=shared
#SBATCH --constraint=cpu
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --job-name=rg_mix_gen
#SBATCH --output=/pscratch/sd/s/siddart2/datasets/rg_mix_gen_%j.out

cd /pscratch/sd/s/siddart2/prime-rl/experiments/rg_mix
source /pscratch/sd/s/siddart2/prime-rl/.venv/bin/activate
export TVM_FFI_CACHE_DIR=/pscratch/sd/s/siddart2/.tvm_cache

echo "Starting dataset generation at $(date)"
python generate_rg_mix_dataset.py \
    --output /pscratch/sd/s/siddart2/datasets/rg_mix_7500 \
    --num-train 7500 \
    --num-test 100 \
    --seed 42
echo "Finished at $(date)"
