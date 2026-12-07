#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR/../.."

# VARIANT=base (stock), VARIANT=ablit (abliterated), or any other
# family in scripts/hardware.py (9b, gemma-26b, ...).
# With no VARIANT set, resolve it from what is on disk -- see the
# KILN_PICK block in lib_variants.sh.
KILN_PICK=disk . "$SCRIPT_DIR/lib_variants.sh"

# Resolves MODEL / MTP / MMPROJ / FIT_ARGS against the weights
# actually on disk and the GPU actually present. QUANT= still
# overrides the choice of file.
echo "  build   : ${V_LABEL}"
. "$SCRIPT_DIR/lib_select.sh"
BINARY="./llama-bin/llama-server"
PORT=8080
LOG="./server.log"
CF_LOG="./cloudflared.log"

# ── pre-flight checks ────────────────────────────────────────
if [ ! -f "$BINARY" ]; then
    echo "ERROR: $BINARY not found. Run: ./kiln.sh setup"
    exit 1
fi
if [ ! -f "$MODEL" ]; then
    echo "ERROR: $MODEL not found. Run: VARIANT=${V_ID} ./kiln.sh get"
    exit 1
fi

# ── API key (the tunnel URL is public — see lib_api_key.sh) ──
. "$SCRIPT_DIR/lib_api_key.sh"

# ── per-family flags: sampling, MTP head, vision (lib_select.sh) ─
# Before the stop below: a build too old for this family exits
# here, and should leave whatever is serving now alone.
kiln_model_args "$BINARY"

# ── stop any running instances ───────────────────────────────
echo "Stopping any existing instances..."
# Only kiln's own server and the tunnel to this port: other llama-servers
# and cloudflared processes are not ours.
. "$SCRIPT_DIR/lib_server.sh"
kiln_stop_server "$PORT" || true
. "$SCRIPT_DIR/lib_tunnel.sh"
kiln_stop_tunnel "$PORT" || true
sleep 1

# ── start llama-server ───────────────────────────────────────

# No tunnel yet. The trap below reads CF_PID when Ctrl+C arrives.
CF_PID=""
# -b 4096 -ub 1024, as start.bat and slurm-llama.sh pass, and as
# hardware.py sizes the compute buffer (COMPUTE_BUF_MIB). Without them
# llama.cpp's 2048/512 applied here: on the 5090 (b12973), Qwen3.8-27B
# at its 112K plan prefilled 3.5-4% slower, with the same generation
# speed. A family that pins its own ubatch (V_UBATCH, already in EXTRA)
# keeps it; llama.cpp warns when --ubatch-size is given twice.
BATCH_ARGS=(--batch-size 4096 --ubatch-size 1024)
if [ -n "${V_UBATCH:-}" ]; then
    BATCH_ARGS=(--batch-size 4096)
fi
echo "Starting llama-server..."
"$BINARY" \
    --model        "$MODEL" \
    "${FIT_ARGS[@]}" \
    --n-gpu-layers 99 \
    --flash-attn   auto \
    --cache-type-k q8_0 \
    --cache-type-v q8_0 \
    --parallel     1 \
    "${BATCH_ARGS[@]}" \
    --jinja \
    --reasoning-format deepseek \
    --port         $PORT \
    --host         0.0.0.0 \
    --alias        "$V_ALIAS" \
    --api-key-file "$API_KEY_FILE" \
    "${EXTRA[@]}" \
    --log-file     "$LOG" &
SERVER_PID=$!
# Installed now, not with the tunnel: the health poll below takes
# minutes, and a background job started by a script ignores SIGINT, so
# without this Ctrl+C would leave the server holding the GPU.
trap 'kiln_shutdown "$SERVER_PID" "$CF_PID"' INT TERM

# ── wait for server to be ready (health poll) ────────────────
echo "Waiting for server to load (1-2 min for a 30 GB model)..."
# The key goes to curl through a config on stdin rather than -H:
# argv is world-readable in /proc, and slurm-llama.sh runs this same
# poll on a shared cluster node. printf is a shell builtin, so the
# key never reaches another process's command line.
until printf 'header = "Authorization: Bearer %s"\n' "$API_KEY" \
        | curl -sf -K - "http://localhost:$PORT/health" >/dev/null 2>&1; do
    sleep 5
    # abort if server process died
    if ! kill -0 $SERVER_PID 2>/dev/null; then
        echo "ERROR: llama-server exited unexpectedly. Check $LOG for details."
        exit 1
    fi
done
echo "Server is ready."
# A reason left by the last start that had no tunnel; this one may.
rm -f "$KILN_TUNNEL_ERROR"
# OpenCode and pi start on this model, where kiln has set them up.
kiln_clients_follow

# ── start cloudflared tunnel ─────────────────────────────────
# KILN_NO_TUNNEL=1 skips the tunnel: no public URL, though the LAN
# can still reach the port. The benchmark in kiln tui sets it, so
# measuring a setup never puts a server on the internet.
if [ -n "${KILN_NO_TUNNEL:-}" ] || ! command -v cloudflared &>/dev/null; then
    if [ -n "${KILN_NO_TUNNEL:-}" ]; then
        echo "Tunnel skipped (KILN_NO_TUNNEL) -- no public URL."
    else
        echo "WARNING: cloudflared not found. Skipping tunnel."
    fi
    # Cursor reaches the model only through a tunnel.
    kiln_cursor_unfollow
    echo "The API is reachable at http://localhost:$PORT/v1"
    echo "API key: $API_KEY"
    echo "Press Ctrl+C to stop the server."
    wait $SERVER_PID
    exit 0
fi

echo "Starting Cloudflare tunnel..."
cloudflared tunnel --url "http://localhost:$PORT" >"$CF_LOG" 2>&1 &
CF_PID=$!
TUNNEL_URL="$(kiln_wait_tunnel_url "$CF_LOG" "$CF_PID")"
# Cursor follows the tunnel once `kiln cursor` has been run here.
if [ -n "$TUNNEL_URL" ]; then
    kiln_cursor_follow "$TUNNEL_URL/v1"
fi

# ── print tunnel URL ─────────────────────────────────────────
echo
echo "============================================================"
if [ -n "$TUNNEL_URL" ]; then
    echo " Base URL: $TUNNEL_URL/v1"
else
    kiln_tunnel_failed "$CF_LOG" "$PORT"
fi
echo
echo " API key (paste into Cursor's OpenAI API Key field):"
echo "   $API_KEY"
echo
echo " The tunnel URL is public. Requests without the key are rejected."
if [ ! -f .kiln/cursor.json ]; then
    echo
    echo " \`kiln cursor\` sets Cursor up, and keeps it on each new tunnel."
fi
echo "============================================================"
echo
echo "Press Ctrl+C to stop everything."

# ── keep running until interrupted ───────────────────────────
wait $SERVER_PID
