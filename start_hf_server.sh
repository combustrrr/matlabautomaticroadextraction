#!/bin/bash
# Start the HuggingFace segmentation server in the background.
# The model loads ONCE, then all images process fast.
#
# Usage:
#   ./start_hf_server.sh                 # Default: segformer-b5-ade, port 18789
#   ./start_hf_server.sh mask2former-ade # Different model
#
# To stop: kill %1  or  kill $(cat hf_server.pid)

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
MODEL_KEY="${1:-segformer-b5-ade}"
PORT="${2:-18789}"

PIDFILE="$SCRIPT_DIR/hf_server.pid"
LOGFILE="$SCRIPT_DIR/hf_server.log"

# Check if already running
if [ -f "$PIDFILE" ]; then
    PID=$(cat "$PIDFILE")
    if kill -0 "$PID" 2>/dev/null; then
        echo "[INFO] Server already running (PID $PID) on port $PORT"
        echo "  To restart: kill $PID && rm $PIDFILE"
        exit 0
    else
        echo "[INFO] Stale PID file found, cleaning up"
        rm -f "$PIDFILE"
    fi
fi

echo "[INFO] Starting HF server with model: $MODEL_KEY on port $PORT"
echo "[INFO] Log file: $LOGFILE"
echo ""

cd "$SCRIPT_DIR"
python3 -u segment_transformers_server.py "$MODEL_KEY" "$PORT" > "$LOGFILE" 2>&1 &
SERVER_PID=$!
echo "$SERVER_PID" > "$PIDFILE"

echo "Server PID: $SERVER_PID"
echo ""

# Wait for server to be ready (model loaded)
echo -n "[INFO] Waiting for model to load"
for i in $(seq 1 120); do
    sleep 3
    if grep -q "Listening" "$LOGFILE" 2>/dev/null; then
        echo " Ready!"
        echo ""
        tail -5 "$LOGFILE"
        echo ""
        echo "[INFO] Server is ready. Run the GNU Octave pipeline now."
        echo "[INFO] To stop: kill $SERVER_PID"
        exit 0
    fi
    if [ $((i % 10)) -eq 0 ]; then
        echo -n "."
    fi
done

echo ""
echo "[INFO] Download still in progress. Check with:"
echo "  tail -f $LOGFILE"
echo "  du -sh ~/.cache/huggingface/hub/models--nvidia--segformer-b5-finetuned-ade-640-640/"
echo ""
echo "[INFO] The GNU Octave pipeline will fall back to subprocess mode until server is ready."
