#!/bin/bash

# --- CONFIGURATION ---
# Active model (override with: LLAMA_MODEL=/path/to/model.gguf ./enrichment.sh)
MODEL_PATH="${LLAMA_MODEL:-/home/copper/models/Sharp-MiniCPM5-2B-Q8_K_M.gguf}"

# Alternates (copy one into MODEL_PATH above, or pass via LLAMA_MODEL)
MODEL_LFM="/home/copper/Desktop/Project/Model/LFM2.5-1.2B-Instruct-Q8_0.gguf"
MODEL_GEMMA="/media/copper/USB_STICK/Models/gemma-4-E2B-it-UD-Q4_K_XL.gguf"

# Max tokens the model may spend on thinking per request
REASONING_BUDGET="${LLAMA_REASONING_BUDGET:-4096}"
# GPU layers: offload as many as fit. Ignored by llama.cpp when no GPU is present.
NGL="${LLAMA_NGL:-99}"

PYTHON_MODULE="qp_pipeline.Enricher"
HOST="${LLAMA_HOST:-localhost}"
PORT="${LLAMA_PORT:-8080}"
PROJECT_ROOT=$(pwd)
LOG_FILE="$PROJECT_ROOT/data/server_log.txt"
HEALTH_URL="http://$HOST:$PORT/v1/models"

# Enricher.py reads these to find the server
export LLAMA_HOST="$HOST" LLAMA_PORT="$PORT"

mkdir -p "$PROJECT_ROOT/data"

SERVER_PID=""
TAIL_PID=""
STARTED_BY_US=false

cleanup() {
    [ -n "$TAIL_PID" ] && kill "$TAIL_PID" 2>/dev/null
    # Only stop a server this script started. (The old script ran `pkill` on
    # every llama process, including the one the web app manages.)
    if [ "$STARTED_BY_US" = true ] && [ -n "$SERVER_PID" ]; then
        echo "🛑 Stopping llama serve (PID $SERVER_PID)..."
        kill "$SERVER_PID" 2>/dev/null
        wait "$SERVER_PID" 2>/dev/null
    fi
}
trap cleanup EXIT

is_healthy() {
    [ "$(curl -s -o /dev/null -w '%{http_code}' "$HEALTH_URL")" = "200" ]
}

# 1. Reuse a server that is already up (e.g. started by the web app)
if is_healthy; then
    echo "♻️  llama server already running on $HOST:$PORT — reusing it."
else
    if [ ! -f "$MODEL_PATH" ]; then
        echo "❌ Model not found: $MODEL_PATH"
        exit 1
    fi

    # 2. Start llama serve
    echo "🚀 Starting llama serve ($(basename "$MODEL_PATH"), ngl=$NGL, reasoning budget=$REASONING_BUDGET)..."
    llama serve \
        -m "$MODEL_PATH" \
        --host "$HOST" \
        --port "$PORT" \
        -ngl "$NGL" \
        --reasoning-budget "$REASONING_BUDGET" \
        > "$LOG_FILE" 2>&1 &
    SERVER_PID=$!
    STARTED_BY_US=true

    # 3. Startup verification
    echo "⏳ Waiting for server to initialize (PID: $SERVER_PID)..."
    tail -f "$LOG_FILE" --pid=$SERVER_PID &
    TAIL_PID=$!

    sleep 10
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "❌ CRITICAL ERROR: Server process died immediately! See $LOG_FILE"
        exit 1
    fi

    # 4. Health check loop (wait for the model to be READY)
    SERVER_READY=false
    echo "🏥 Waiting for model to finish loading..."
    for i in {1..60}; do
        if is_healthy; then
            echo -e "\n✅ Model is LOADED and ready!"
            SERVER_READY=true
            break
        fi
        echo -n "."
        sleep 3
    done

    kill "$TAIL_PID" 2>/dev/null
    TAIL_PID=""

    if [ "$SERVER_READY" = false ]; then
        echo "❌ Timeout waiting for server health check."
        cat "$LOG_FILE"
        exit 1
    fi

    # Show whether the GPU is actually being used
    # (this llama build does not log an "offloaded N/N layers" line, so ask nvidia-smi)
    if command -v nvidia-smi >/dev/null 2>&1; then
        VRAM=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | grep "^$SERVER_PID," | head -1)
        if [ -n "$VRAM" ]; then echo "🎮 llama serve holds VRAM: ${VRAM#*, }"; else echo "ℹ️  llama serve holds no VRAM — running on CPU."; fi
    fi
fi

# 5. Run Python enrichment via uv
echo "🐍 Starting Python Enrichment Pipeline..."
uv run -m $PYTHON_MODULE
STATUS=$?

# 6. Cleanup happens in the EXIT trap
echo "✅ Done (exit code $STATUS)."
exit $STATUS
