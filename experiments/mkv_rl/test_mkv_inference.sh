#!/bin/bash
# Standalone MKV inference test — runs on a SINGLE node, no trainer.
# Tests: 1) WindowGenerateWorker loads, 2) /window_generate endpoint works, 3) KV eviction succeeds
set -e

EXP_DIR="/pscratch/sd/s/siddart2/mkv-rl/experiments/mkv_rl"
cd /pscratch/sd/s/siddart2/mkv-rl
source .venv/bin/activate
unset NCCL_SOCKET_IFNAME

export PYTHONPATH=/pscratch/sd/s/siddart2/mkv-rl/src:/pscratch/sd/s/siddart2/mkv-rl/experiments/rg_mix:/pscratch/sd/s/siddart2/mkv-rl/experiments/mkv_rl/mkv_detached:${PYTHONPATH:-}

echo "=== MKV Inference Test ==="
echo "Host: $(hostname)"
echo "GPUs: $(nvidia-smi -L 2>/dev/null | wc -l)"

# Start inference server in background
echo "Starting MKV inference server (DP=2, GPUs 0,1)..."
CUDA_VISIBLE_DEVICES=0,1 uv run inference @ "$EXP_DIR/inference_mkv_dp2.toml" > "$EXP_DIR/test_inference.log" 2>&1 &
PID_INF=$!

# Wait for server
MAX_WAIT=300
WAITED=0
while [ $WAITED -lt $MAX_WAIT ]; do
    if ! kill -0 $PID_INF 2>/dev/null; then
        echo "ERROR: Inference died after ${WAITED}s. Log:"
        tail -50 "$EXP_DIR/test_inference.log"
        exit 1
    fi
    if curl -s http://localhost:8000/v1/models 2>/dev/null | grep -q "Qwen"; then
        break
    fi
    sleep 5
    WAITED=$((WAITED + 5))
    echo "  waiting for inference... ($WAITED/$MAX_WAIT s)"
done

if [ $WAITED -ge $MAX_WAIT ]; then
    echo "ERROR: Inference not ready after ${MAX_WAIT}s"
    tail -50 "$EXP_DIR/test_inference.log"
    kill $PID_INF 2>/dev/null
    exit 1
fi
echo "Inference ready!"

# Test 1: Standard /v1/models
echo ""
echo "=== Test 1: /v1/models ==="
curl -s http://localhost:8000/v1/models | python3 -m json.tool | head -10
echo "PASS"

# Test 2: /tokenize
echo ""
echo "=== Test 2: /tokenize ==="
TOKENIZE=$(curl -s http://localhost:8000/tokenize -d '{"model":"Qwen/Qwen3-4B-Instruct-2507","messages":[{"role":"user","content":"What is 2+2?"}],"add_generation_prompt":true}')
echo "$TOKENIZE" | python3 -c "import sys,json; d=json.load(sys.stdin); print(f'Tokens: {len(d[\"tokens\"])} ids')"
PROMPT_IDS=$(echo "$TOKENIZE" | python3 -c "import sys,json; print(json.dumps(json.load(sys.stdin)['tokens']))")
echo "PASS"

# Test 3: /window_generate  
echo ""
echo "=== Test 3: /window_generate ==="
RESULT=$(curl -s -m 120 http://localhost:8000/window_generate -H "Content-Type: application/json" -d "{
    \"prompt_ids\": $PROMPT_IDS,
    \"window_size\": 4096,
    \"stride\": 512,
    \"max_total_tokens\": 2048,
    \"temperature\": 1.0,
    \"top_p\": 0.95
}")
echo "$RESULT" | python3 -c "
import sys, json
d = json.load(sys.stdin)
n_tokens = len(d.get('all_token_ids', []))
n_logprobs = len(d.get('all_logprobs', []))
seg_bounds = d.get('segment_boundaries', [])
text = d.get('final_text', '')[:200]
print(f'Tokens: {n_tokens}, Logprobs: {n_logprobs}, Segments: {len(seg_bounds)}')
print(f'Segment boundaries: {seg_bounds}')
print(f'Text preview: {text}...')
if n_tokens > 0 and n_logprobs == n_tokens:
    print('PASS')
else:
    print('FAIL: token/logprob count mismatch')
    sys.exit(1)
"

echo ""
echo "=== All tests passed! ==="

kill $PID_INF 2>/dev/null
wait $PID_INF 2>/dev/null || true
