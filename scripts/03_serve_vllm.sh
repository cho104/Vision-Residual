#!/usr/bin/env bash
set -euo pipefail

# Launch persistent vLLM servers for Qwen2.5-VL-7B-Instruct.
# Usage: bash scripts/03_serve_vllm.sh [6|8] [MODEL_ID]
NUM_SERVERS="${1:-6}"
MODEL_ID="${2:-Qwen/Qwen2.5-VL-7B-Instruct}"
BASE_PORT=18100
LOG_DIR="logs"
mkdir -p "$LOG_DIR"

unset CUDA_VISIBLE_DEVICES

echo "Stopping any existing vLLM servers..."
pkill -f "[v]llm.entrypoints.openai.api_server" || true
pkill -f "[v]llm serve" || true
sleep 2

for ((i=0; i<NUM_SERVERS; i++)); do
    PORT=$((BASE_PORT + i))
    LOG_FILE="${LOG_DIR}/vllm_gpu${i}_port${PORT}.log"
    echo "Starting vLLM server on GPU ${i}, port ${PORT} (${MODEL_ID})..."
    CUDA_VISIBLE_DEVICES="${i}" nohup "vllm" serve "${MODEL_ID}" \
        --port "${PORT}" \
        --host 127.0.0.1 \
        --dtype bfloat16 \
        --enable-prefix-caching \
        --gpu-memory-utilization 0.80 \
        --max-model-len 4096 \
        --limit-mm-per-prompt '{"image":4}' \
        --disable-log-requests \
        > "${LOG_FILE}" 2>&1 &
done

echo "Launched ${NUM_SERVERS} vLLM workers. Waiting for health..."
"python" - <<EOF
import time, urllib.request
ports = [18100 + i for i in range(${NUM_SERVERS})]
deadline = time.time() + 300
while time.time() < deadline:
    ready = []
    for p in ports:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{p}/health", timeout=2) as r:
                if r.status == 200:
                    ready.append(p)
        except Exception:
            pass
    if len(ready) == len(ports):
        print(f"ALL {len(ports)} vLLM SERVERS READY on ports {ports}!")
        raise SystemExit(0)
    time.sleep(3)
raise SystemExit(f"Timed out waiting for vLLM servers. Ready={ready}, Expected={ports}")
EOF
if [[ "${3:-}" == "--keep-alive" ]]; then
    echo "Keeping vLLM daemon alive (waiting on child processes)..."
    wait
fi
