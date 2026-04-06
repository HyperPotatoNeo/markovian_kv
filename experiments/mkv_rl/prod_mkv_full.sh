#!/bin/bash
# 2-node MKV-Full production launcher.
# Node 0 = 4 independent DP=1 inference servers (ports 8000-8003).
# Node 1 = 4-GPU FSDP trainer, no local inference.
#
# Submit with:
#   sbatch -A m4881 -C "gpu&hbm80g" --qos=premium --time 48:00:00 \
#     --gpus-per-node 4 --nodes=2 --job-name=mkv-full-prod \
#     -o /pscratch/sd/s/siddart2/mkv-rl/slurm-%j.out \
#     experiments/mkv_rl/prod_mkv_full.sh
set -e

SCRATCH=/pscratch/sd/s/siddart2
MKV_DIR="$SCRATCH/mkv-rl"
EXP_DIR="$MKV_DIR/experiments/mkv_rl"
CONTAINER_IMAGE="docker.io/novaskyai/skyrl-train-ray-2.51.1-py3.12-cu12.8"
CONTAINER_INF="skyrl-mkvfull-prod-inf"
CONTAINER_TRAIN="skyrl-mkvfull-prod-train"
TOML_TEMPLATE="$EXP_DIR/mkv_full/rl.toml"
TOML_RESOLVED="$EXP_DIR/resolved_mkv_full_prod_${SLURM_JOB_ID}.toml"

NODES=($(scontrol show hostnames $SLURM_JOB_NODELIST))
NODE0=${NODES[0]}
NODE1=${NODES[1]}

echo "==========================================="
echo "MKV-Full PROD (1:1 split)"
echo "  Node 0 (inference DP=4 = 4 DP=1 servers): $NODE0"
echo "  Node 1 (trainer 4-GPU FSDP): $NODE1"
echo "  Template: $TOML_TEMPLATE"
echo "==========================================="

# Clean stale checkpoint/weight/broadcast state from prior runs so the trainer
# doesn't auto-resume at the wrong step. Set RESUME=1 to skip cleanup and keep
# checkpoints for auto-resume (config must have [ckpt] resume_step = -1).
OUTPUT_DIR=$(grep -E '^output_dir' "$TOML_TEMPLATE" | head -1 | sed -E 's/.*= *"([^"]+)"/\1/')
OUTPUT_DIR="$MKV_DIR/$OUTPUT_DIR"
if [ "${RESUME:-0}" = "1" ]; then
    echo "RESUME=1: keeping existing checkpoints in $OUTPUT_DIR"
elif [ -d "$OUTPUT_DIR" ]; then
    echo "Cleaning stale checkpoint/weight/broadcast state in $OUTPUT_DIR ..."
    rm -rf "$OUTPUT_DIR/checkpoints" "$OUTPUT_DIR/weights" \
           "$OUTPUT_DIR/run_default/checkpoints" "$OUTPUT_DIR/run_default/broadcasts"
fi

sed -e "s/__INFERENCE_NODE__/$NODE0/g" -e "s/__TRAINER_NODE__/$NODE1/g" "$TOML_TEMPLATE" > "$TOML_RESOLVED"
echo "Resolved config: $TOML_RESOLVED"

# Setup containers
setup_container() {
    local NODE=$1 CNAME=$2
    ssh "$NODE" "export HOME=$SCRATCH && export PODMANHPC_PODMAN_BIN=/global/common/shared/das/podman-4.7.0/bin/podman && cd $SCRATCH && podman-hpc run --rm -d --user \$(id -u):\$(id -g) --replace --name $CNAME --group-add keep-groups --userns keep-id --net=host --gpu --nccl --shm-size=8g -e SCRATCH -e HOME -e WANDB_API_KEY=595199cad0de28f309ce22cb212dcbeeb21b06d8 -v $SCRATCH:$SCRATCH -v /global/homes/s/siddart2:/global/homes/s/siddart2 -w $MKV_DIR $CONTAINER_IMAGE sleep infinity" 2>&1
}

echo "Setting up containers..."
setup_container "$NODE0" "$CONTAINER_INF" &
setup_container "$NODE1" "$CONTAINER_TRAIN" &
wait
echo "Containers ready."

# Start 4 independent inference servers on Node 0 (1 GPU each, ports 8000-8003)
echo "Starting 4 inference servers on $NODE0..."
ssh "$NODE0" "export HOME=$SCRATCH && export PODMANHPC_PODMAN_BIN=/global/common/shared/das/podman-4.7.0/bin/podman && podman-hpc exec $CONTAINER_INF bash $EXP_DIR/node1_inference_multi.sh $EXP_DIR/inference_mkv_dp1.toml" > "$EXP_DIR/mkv_full_prod_inf_${SLURM_JOB_ID}.log" 2>&1 &
PID_INF=$!

echo "Waiting for all 4 inference servers..."
MAX_WAIT=600
WAITED=0
while [ $WAITED -lt $MAX_WAIT ]; do
    if ! kill -0 $PID_INF 2>/dev/null; then
        echo "ERROR: Inference died."
        tail -50 "$EXP_DIR/mkv_full_prod_inf_${SLURM_JOB_ID}.log"
        exit 1
    fi
    ALL_READY=true
    for PORT in 8000 8001 8002 8003; do
        if ! ssh "$NODE0" "export HOME=$SCRATCH && export PODMANHPC_PODMAN_BIN=/global/common/shared/das/podman-4.7.0/bin/podman && podman-hpc exec $CONTAINER_INF curl -s http://localhost:$PORT/v1/models" 2>/dev/null | grep -q "Qwen"; then
            ALL_READY=false
            break
        fi
    done
    if $ALL_READY; then
        break
    fi
    sleep 10
    WAITED=$((WAITED + 10))
    echo "  waiting... ($WAITED/$MAX_WAIT s)"
done
if [ $WAITED -ge $MAX_WAIT ]; then
    echo "ERROR: Inference not ready"
    tail -80 "$EXP_DIR/mkv_full_prod_inf_${SLURM_JOB_ID}.log"
    exit 1
fi
echo "All 4 inference servers ready!"

# Start trainer on Node 1 (all 4 GPUs, no local inference)
echo "Starting trainer on $NODE1 (4-GPU FSDP, no local inference)..."
ssh "$NODE1" "export HOME=$SCRATCH && export PODMANHPC_PODMAN_BIN=/global/common/shared/das/podman-4.7.0/bin/podman && podman-hpc exec $CONTAINER_TRAIN bash $EXP_DIR/node2_trainer_only.sh $TOML_RESOLVED" 2>&1
TRAIN_EXIT=$?

# Cleanup
echo "Cleaning up..."
kill $PID_INF 2>/dev/null; wait $PID_INF 2>/dev/null || true
ssh "$NODE0" "export HOME=$SCRATCH && export PODMANHPC_PODMAN_BIN=/global/common/shared/das/podman-4.7.0/bin/podman && podman-hpc rm -f $CONTAINER_INF" 2>/dev/null || true
ssh "$NODE1" "export HOME=$SCRATCH && export PODMANHPC_PODMAN_BIN=/global/common/shared/das/podman-4.7.0/bin/podman && podman-hpc rm -f $CONTAINER_TRAIN" 2>/dev/null || true

echo "Done. Trainer exit: $TRAIN_EXIT"
exit $TRAIN_EXIT
