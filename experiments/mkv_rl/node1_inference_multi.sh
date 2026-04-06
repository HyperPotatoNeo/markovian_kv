#!/bin/bash
# Node 0: Launch 4 independent vLLM servers (1 GPU each, ports 8000-8003)
# True data parallelism — each server handles different requests
set -e

INF_TOML="${1:-experiments/mkv_rl/inference_mkv_dp1.toml}"

cd /pscratch/sd/s/siddart2/mkv-rl
source .venv/bin/activate
unset NCCL_SOCKET_IFNAME

export PYTHONPATH=/pscratch/sd/s/siddart2/mkv-rl/src:${PYTHONPATH:-}

echo "=== Starting 4 independent MKV inference servers ==="
echo "Host: $(hostname)"
echo "Config: $INF_TOML"

# Launch 4 servers on different GPUs and ports
for i in 0 1 2 3; do
    PORT=$((8000 + i))
    echo "Starting server $i on GPU $i, port $PORT..."
    CUDA_VISIBLE_DEVICES=$i uv run inference @ "$INF_TOML" --port $PORT &
done

# Wait for all to be ready
echo "Waiting for all 4 servers..."
for PORT in 8000 8001 8002 8003; do
    MAX_WAIT=300
    WAITED=0
    while [ $WAITED -lt $MAX_WAIT ]; do
        if curl -s http://localhost:$PORT/v1/models 2>/dev/null | grep -q "Qwen"; then
            echo "  Server on port $PORT ready"
            break
        fi
        sleep 5
        WAITED=$((WAITED + 5))
    done
    if [ $WAITED -ge $MAX_WAIT ]; then
        echo "ERROR: Server on port $PORT not ready after ${MAX_WAIT}s"
        exit 1
    fi
done

echo "All 4 servers ready!"
# Keep running (wait for all background processes)
wait
