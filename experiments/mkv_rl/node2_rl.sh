#!/bin/bash
# Node 1: Launch trainer (+ optional local inference) on the trainer node.
# Runs INSIDE the container on the trainer node.
#
# 1-1 split (single base_url): all 4 GPUs for trainer, no local inference.
# 2-1 split (two base_urls):   GPUs 0,1 for local inference, GPUs 2,3 for trainer.
#
# Usage: node2_rl.sh <resolved_toml_path>
set -e

TOML_PATH="${1:?Usage: node2_rl.sh <resolved_toml_path>}"
EXP_DIR="/pscratch/sd/s/siddart2/mkv-rl/experiments/mkv_rl"

cd /pscratch/sd/s/siddart2/mkv-rl
source .venv/bin/activate
unset NCCL_SOCKET_IFNAME
export WANDB_API_KEY=595199cad0de28f309ce22cb212dcbeeb21b06d8

# Override editable install path so imports use mkv-rl source.
# Include env directories so load_environment() can find them:
#   rg_mix/               -> rg_mix_env (rg-mix-env)
#   mkv_rl/markov_thinker -> sliding_window_env (sliding-window-env)
#   mkv_rl/mkv_detached   -> mkv_env (mkv-env)
export PYTHONPATH=/pscratch/sd/s/siddart2/mkv-rl/src:/pscratch/sd/s/siddart2/mkv-rl/experiments/rg_mix:/pscratch/sd/s/siddart2/mkv-rl/experiments/mkv_rl/markov_thinker:/pscratch/sd/s/siddart2/mkv-rl/experiments/mkv_rl/mkv_detached:${PYTHONPATH:-}

echo "=== Starting MKV-RL Node 1 ==="
echo "Host: $(hostname)"
echo "Config: $TOML_PATH"

# Detect split mode: count base_url entries in config
NUM_URLS=$(grep -o 'http://' "$TOML_PATH" 2>/dev/null | wc -l)

if [ "$NUM_URLS" -le 1 ]; then
    # 1-1 split: all 4 GPUs for trainer, no local inference
    echo "1-1 split: all 4 GPUs for trainer (no local inference)"
    uv run rl @ "$TOML_PATH" --trainer_gpu_ids 0,1,2,3
else
    # 2-1 split: local inference on GPUs 0,1 + trainer on GPUs 2,3
    echo "2-1 split: inference (GPUs 0,1) + trainer (GPUs 2,3)"

    # Select inference config: use MKV variant if RL config uses mkv-env
    INF_TOML="$EXP_DIR/inference_dp2.toml"
    if grep -q 'mkv-env\|enable_mkv' "$TOML_PATH" 2>/dev/null; then
        INF_TOML="$EXP_DIR/inference_mkv_dp2.toml"
        echo "Detected MKV config, using $INF_TOML"
    fi

    # Launch local inference on GPUs 0,1 in background
    echo "Starting local inference server (DP=2, GPUs 0,1)..."
    CUDA_VISIBLE_DEVICES=0,1 uv run inference @ "$INF_TOML" > "$EXP_DIR/inference_node1.log" 2>&1 &
    PID_LOCAL_INF=$!

    # Wait for local inference to be ready
    MAX_WAIT=300
    WAITED=0
    while [ $WAITED -lt $MAX_WAIT ]; do
        if ! kill -0 $PID_LOCAL_INF 2>/dev/null; then
            echo "ERROR: Local inference died. Log:"
            tail -30 "$EXP_DIR/inference_node1.log"
            exit 1
        fi
        if curl -s http://localhost:8000/v1/models 2>/dev/null | grep -q "Qwen"; then
            break
        fi
        sleep 5
        WAITED=$((WAITED + 5))
        echo "  waiting for local inference... ($WAITED/$MAX_WAIT s)"
    done

    if [ $WAITED -ge $MAX_WAIT ]; then
        echo "ERROR: Local inference not ready after ${MAX_WAIT}s"
        tail -30 "$EXP_DIR/inference_node1.log"
        kill $PID_LOCAL_INF 2>/dev/null
        exit 1
    fi
    echo "Local inference ready!"

    # Launch trainer on GPUs 2,3
    uv run rl @ "$TOML_PATH" --trainer_gpu_ids 2,3
    TRAIN_EXIT=$?

    # Cleanup local inference
    kill $PID_LOCAL_INF 2>/dev/null; wait $PID_LOCAL_INF 2>/dev/null || true
    exit $TRAIN_EXIT
fi
