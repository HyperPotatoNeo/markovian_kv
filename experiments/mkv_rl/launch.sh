#!/bin/bash
# ==========================================================================
# MKV-RL Multi-Node Launch Script (2 nodes, 8 GPUs total)
# ==========================================================================
#
# Architecture:
#   Node 0 (4 GPUs): vLLM inference server (DP=4)
#   Node 1 (4 GPUs): FSDP trainer (4 GPUs) + Orchestrator (CPU)
#
# Usage:
#   sbatch -A m5017 -C "gpu&hbm80g" --qos=regular --time 24:00:00 \
#     --gpus-per-node 4 --nodes=2 experiments/mkv_rl/launch.sh [config.toml]
#
# Default config: experiments/mkv_rl/full_context/rl.toml
# ==========================================================================
set -e

SCRATCH=/pscratch/sd/s/siddart2
MKV_DIR="$SCRATCH/mkv-rl"
EXP_DIR="$MKV_DIR/experiments/mkv_rl"
CONTAINER_IMAGE="docker.io/novaskyai/skyrl-train-ray-2.51.1-py3.12-cu12.8"
CONTAINER_INF="skyrl-mkv-inf"
CONTAINER_TRAIN="skyrl-mkv-train"

# Config: first arg or default
TOML_TEMPLATE="${1:-$EXP_DIR/full_context/rl.toml}"
# Derive a unique resolved config name from the template to avoid races
TOML_BASENAME=$(basename "$(dirname "$TOML_TEMPLATE")")_$(basename "$TOML_TEMPLATE" .toml)
TOML_RESOLVED="$EXP_DIR/resolved_${TOML_BASENAME}.toml"

# ==========================================================================
# Step 1: Validate SLURM allocation
# ==========================================================================
if [ -z "$SLURM_JOB_NODELIST" ]; then
    echo "ERROR: No SLURM allocation. Submit with sbatch --nodes=2"
    exit 1
fi

NODES=($(scontrol show hostnames $SLURM_JOB_NODELIST))
if [ "${#NODES[@]}" -lt 2 ]; then
    echo "ERROR: Need 2 nodes, got ${#NODES[@]}"
    exit 1
fi

NODE0=${NODES[0]}  # Inference
NODE1=${NODES[1]}  # Trainer

echo "==========================================="
echo "MKV-RL Multi-Node Launch"
echo "==========================================="
echo "Config:   $TOML_TEMPLATE"
echo "Node 0 (inference): $NODE0"
echo "Node 1 (trainer):   $NODE1"
echo "==========================================="

# ==========================================================================
# Step 2: Generate resolved config
# ==========================================================================
sed -e "s/__INFERENCE_NODE__/$NODE0/g" -e "s/__TRAINER_NODE__/$NODE1/g" "$TOML_TEMPLATE" > "$TOML_RESOLVED"
echo "Resolved config: $TOML_RESOLVED"

# ==========================================================================
# Step 3: Setup containers on both nodes
# ==========================================================================
setup_container() {
    local NODE=$1 CNAME=$2
    echo "Setting up $CNAME on $NODE..."
    ssh "$NODE" "export HOME=$SCRATCH && export PODMANHPC_PODMAN_BIN=/global/common/shared/das/podman-4.7.0/bin/podman && cd $SCRATCH && podman-hpc run --rm -d --user \$(id -u):\$(id -g) --replace --name $CNAME --group-add keep-groups --userns keep-id --net=host --gpu --nccl --shm-size=8g -e SCRATCH -e HOME -e WANDB_API_KEY=595199cad0de28f309ce22cb212dcbeeb21b06d8 -v $SCRATCH:$SCRATCH -v /global/homes/s/siddart2:/global/homes/s/siddart2 -w $MKV_DIR $CONTAINER_IMAGE sleep infinity"
}

setup_container "$NODE0" "$CONTAINER_INF" &
setup_container "$NODE1" "$CONTAINER_TRAIN" &
wait
echo "Containers ready."

# ==========================================================================
# Step 4: Launch inference on Node 0
# ==========================================================================
# Select MKV inference config if the RL config uses mkv-env
INF_TOML="$EXP_DIR/inference.toml"
if grep -q 'mkv-env\|enable_mkv' "$TOML_TEMPLATE" 2>/dev/null; then
    INF_TOML="$EXP_DIR/inference_mkv.toml"
    echo "Detected MKV config, using $INF_TOML for inference"
fi

echo "=== Launching inference on $NODE0 ==="
ssh "$NODE0" "export HOME=$SCRATCH && export PODMANHPC_PODMAN_BIN=/global/common/shared/das/podman-4.7.0/bin/podman && podman-hpc exec $CONTAINER_INF bash $EXP_DIR/node1_inference.sh $INF_TOML" > "$EXP_DIR/inference_${SLURM_JOB_ID}.log" 2>&1 &
PID_INF=$!

# ==========================================================================
# Step 5: Wait for inference to be ready
# ==========================================================================
echo "Waiting for inference server..."
MAX_WAIT=300
WAITED=0
while [ $WAITED -lt $MAX_WAIT ]; do
    if ! kill -0 $PID_INF 2>/dev/null; then
        echo "ERROR: Inference died. Check: tail -50 $EXP_DIR/inference_${SLURM_JOB_ID}.log"
        exit 1
    fi
    if ssh "$NODE0" "export HOME=$SCRATCH && export PODMANHPC_PODMAN_BIN=/global/common/shared/das/podman-4.7.0/bin/podman && podman-hpc exec $CONTAINER_INF curl -s http://localhost:8000/v1/models" 2>/dev/null | grep -q "Qwen"; then
        break
    fi
    sleep 5
    WAITED=$((WAITED + 5))
    echo "  waiting... ($WAITED/$MAX_WAIT s)"
done

if [ $WAITED -ge $MAX_WAIT ]; then
    echo "ERROR: Inference not ready after ${MAX_WAIT}s"
    kill $PID_INF 2>/dev/null
    exit 1
fi
echo "Inference ready on $NODE0!"

# ==========================================================================
# Step 6: Launch trainer on Node 1
# ==========================================================================
echo "=== Launching trainer on $NODE1 ==="
ssh "$NODE1" "export HOME=$SCRATCH && export PODMANHPC_PODMAN_BIN=/global/common/shared/das/podman-4.7.0/bin/podman && podman-hpc exec $CONTAINER_TRAIN bash $EXP_DIR/node2_rl.sh $TOML_RESOLVED" &
PID_TRAIN=$!

echo "==========================================="
echo "MKV-RL training launched!"
echo "  Inference: $NODE0 (PID $PID_INF)"
echo "  Trainer:   $NODE1 (PID $PID_TRAIN)"
echo "==========================================="

# Wait for trainer
wait $PID_TRAIN
TRAIN_EXIT=$?

# Cleanup
echo "Stopping inference..."
kill $PID_INF 2>/dev/null; wait $PID_INF 2>/dev/null || true
echo "Cleaning up containers..."
ssh "$NODE0" "export HOME=$SCRATCH && export PODMANHPC_PODMAN_BIN=/global/common/shared/das/podman-4.7.0/bin/podman && podman-hpc rm -f $CONTAINER_INF" 2>/dev/null || true
ssh "$NODE1" "export HOME=$SCRATCH && export PODMANHPC_PODMAN_BIN=/global/common/shared/das/podman-4.7.0/bin/podman && podman-hpc rm -f $CONTAINER_TRAIN" 2>/dev/null || true

echo "Done (exit $TRAIN_EXIT)."
exit $TRAIN_EXIT
