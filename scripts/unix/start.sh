#!/usr/bin/env bash
# Start kiln's server and its tunnel on macOS or Linux:
#   start.sh mac|linux|fedora
# kiln.sh start runs it, and start_mac.sh / start_linux.sh /
# start_fedora.sh run it for their platform.
set -euo pipefail
# An exported CDPATH makes cd print where it went, into the paths below.
unset CDPATH
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR/../.."
PLATFORM="${1:-}"
case "$PLATFORM" in
    # Linux setup puts cloudflared in ~/.local/bin.
    linux) export PATH="${HOME}/.local/bin:${PATH}" ;;
    mac|fedora) ;;
    *) echo "Usage: start.sh mac|linux|fedora" >&2; exit 2 ;;
esac

# VARIANT=base (stock), VARIANT=ablit (abliterated), or any other
# family in kiln/core/hardware.py (9b, gemma-26b, ...).
# With no VARIANT set, resolve it from what is on disk -- see the
# KILN_PICK block in lib_variants.sh.
# QUANT as it was given: lib_select.sh fills it in when it was not.
ASKED_QUANT="${QUANT:-}"
KILN_PICK=disk . "$SCRIPT_DIR/lib_variants.sh"

# Resolves MODEL / MTP / MMPROJ / FIT_ARGS against the weights
# actually on disk and the GPU actually present. QUANT= still
# overrides the choice of file.
echo "  build   : ${V_LABEL}"
. "$SCRIPT_DIR/lib_select.sh"
BINARY="./llama-bin/llama-server"
# 8080 on every platform: kiln opencode, kiln pi and the Cursor tunnel
# all assume it, and kiln.sh and control.py read it from this line.
PORT=8080
LOG="./server.log"
CF_LOG="./cloudflared.log"

# ── pre-flight checks ────────────────────────────────────────
if [ ! -f "$BINARY" ]; then
    echo "ERROR: $BINARY not found. Run: ./kiln.sh setup"
    exit 1
fi
if [ ! -f "$MODEL" ]; then
    echo "ERROR: $MODEL not found. Run: VARIANT=${V_ID} ${ASKED_QUANT:+QUANT=$ASKED_QUANT }./kiln.sh get"
    exit 1
fi
# As a full disk leaves it. Here, before anything that serves is stopped.
if [ -n "${MODEL_EMPTY:-}" ]; then
    echo "ERROR: $MODEL is empty (0 bytes), so it cannot be loaded."
    echo "       To download it again: VARIANT=${V_ID} ${ASKED_QUANT:+QUANT=$ASKED_QUANT }./kiln.sh get"
    exit 1
fi

# ── API key (the tunnel URL is public — see lib_api_key.sh) ──
. "$SCRIPT_DIR/lib_api_key.sh"
# kiln's own tunnel and server, found by the port they use, and the
# shutdown handler. Other llama-servers and cloudflared processes are
# not ours.
. "$SCRIPT_DIR/lib_tunnel.sh"
. "$SCRIPT_DIR/lib_server.sh"
# Which features are on, and their hooks: kiln_feature_on, kiln_hooks.
. "$SCRIPT_DIR/lib_features.sh"

# ── per-family flags: sampling, MTP head, vision (lib_select.sh) ─
# Before the stop below: a build too old for this family exits
# here, and should leave whatever is serving now alone.
kiln_model_args "$BINARY"

# ── stop any running instances ───────────────────────────────
# KILN_NO_TUNNEL=1 gives this start no tunnel: no public URL, though
# the LAN can still reach the port. The benchmark in kiln tui sets it,
# so measuring a setup never puts a server on the internet. So does
# turning the tunnel off: kiln disable tunnel.
TUNNEL_OFF=""
kiln_feature_on tunnel || TUNNEL_OFF=1
NO_TUNNEL=""
if [ -n "${KILN_NO_TUNNEL:-}" ] || [ -n "$TUNNEL_OFF" ]; then
    NO_TUNNEL=1
fi
# From here a Ctrl+C has to close what is up: no server is behind the
# last start's tunnel until this one has loaded, which takes minutes, and
# a background job started by a script ignores SIGINT, so the server
# would go on holding the GPU. Before the stop, it changes nothing.
SERVER_PID=""
CF_PID=""
trap 'kiln_shutdown "$SERVER_PID" "$CF_PID" "$PORT"' INT TERM
# A closed terminal. The shell in it can send a second HUP, which would
# end the stop hooks half way, and with nowhere to print an echo fails.
trap 'trap "" HUP; exec </dev/null >/dev/null 2>&1
      kiln_shutdown "$SERVER_PID" "$CF_PID" "$PORT"' HUP

# Linux leaves the tunnel up across restarts, for a stable URL. Not
# for a start that is to have none: left until the new server had
# loaded, the old public URL reached it for those minutes, and for
# good when the load failed.
if [ -n "${KILN_SWITCH_LOAD:-}" ]; then
    # The coordinator verified the files. Check again that the source
    # model is ours and idle immediately before releasing it.
    "$KILN_PY" kiln/__main__.py switch --handoff || exit 3
    kiln_stop_server "$PORT" || true
    if [ -z "${KILN_SWITCH_KEEP:-}" ] || [ -n "$NO_TUNNEL" ]; then
        kiln_stop_tunnel "$PORT" || true
    fi
elif [ "$PLATFORM" = linux ] && [ -z "$NO_TUNNEL" ]; then
    echo "Stopping any existing llama-server (cloudflared left running for stable URL)..."
    kiln_stop_server "$PORT" || true
else
    echo "Stopping any existing instances..."
    kiln_stop_server "$PORT" || true
    kiln_stop_tunnel "$PORT" || true
fi

# With kiln's own server gone, the port is free unless another program
# has it. That program would answer for a server that cannot start.
if kiln_port_taken "$PORT" 2>/dev/null; then
    echo "ERROR: another program is using port $PORT, so llama-server cannot."
    echo "       Close that program, then run kiln start again."
    # A tunnel left up would lead to it.
    if kiln_close_tunnel "$PORT"; then kiln_hooks stop; fi
    exit 1
fi

# A switch must release the old server's VRAM before measuring what
# other applications hold. No Python or --fit on keeps the original
# launch. Only accept the optimizer's named rows, never shell code.
OPT_KEY=""
OPT_LIMIT=""
RETRIES=0
kiln_optimize() {
    OPT_CTX=""
    kiln_read_kv OPT_CTX OPT_SLOTS OPT_SESSION OPT_SUGGESTED OPT_KEY OPT_LIMIT OPT_BUILD \
        < <("$KILN_PY" kiln/__main__.py optimize "$@" || true)
    [ -n "$OPT_CTX" ] || return 1
    if [ "$OPT_CTX" -lt "$CTX" ]; then
        if [ "$1" = --retry ]; then
            echo "Out of memory. Retrying with $OPT_CTX tokens and $OPT_SLOTS slot(s)."
        elif [ "$OPT_CTX" -lt "$OPT_LIMIT" ]; then
            echo "Using a previously working window of $OPT_CTX tokens and $OPT_SLOTS slot(s)."
        else
            echo "VRAM in use. Adjusting to $OPT_CTX tokens and $OPT_SLOTS slot(s)."
        fi
        # The context kiln is for (hardware.py). An agent's first prompt
        # may not fit in less.
        if [ "$OPT_CTX" -lt "${MIN_CTX:-0}" ]; then
            echo "That is a small window for an agent. Close other GPU apps${ACTIVE_MTP:+, or try kiln start --no-mtp}."
        fi
        CTX="$OPT_CTX"
        SLOTS="$OPT_SLOTS"
        SESSION_CTX="$OPT_SESSION"
        SLOTS_SUGGESTED="$OPT_SUGGESTED"
        FIT_ARGS=(--ctx-size "$CTX")
    fi
}
if [ "${CTX:-0}" -gt 0 ] && [ -n "${KILN_PY:-}" ] && [ -z "${KILN_NO_OPTIMIZE:-}" ]; then
    kiln_optimize --plan "$MODEL" "$ACTIVE_MTP" "$MMPROJ" "$CTX" "$SLOTS" || true
fi

# ── start llama-server ───────────────────────────────────────
# -b 4096 -ub 1024, as start.bat passes, and as
# hardware.py sizes the compute buffer (COMPUTE_BUF_MIB). Without them
# llama.cpp's 2048/512 applied here: on the 5090 (b12973), Qwen3.8-27B
# at its 112K plan prefilled 3.5-4% slower, with the same generation
# speed. A family that pins its own ubatch (V_UBATCH, already in EXTRA)
# keeps it; llama.cpp warns when --ubatch-size is given twice. macOS
# keeps llama.cpp's own sizes.
BATCH_ARGS=(--batch-size 4096 --ubatch-size 1024)
if [ -n "${V_UBATCH:-}" ]; then
    BATCH_ARGS=(--batch-size 4096)
fi
LOAD_TIME="1-2 min for a 30 GB model"
if [ "$PLATFORM" = mac ]; then
    BATCH_ARGS=()
    LOAD_TIME="2-4 min for a 30 GB model on Apple Silicon"
fi
kiln_launch_server() {
    # FIT_ARGS is either an explicit --ctx-size computed by
    # kiln/core/hardware.py for the GPU present, or --fit on when there
    # was nothing to compute from. On Apple Silicon the computed number
    # budgets ~75% of unified memory, which is roughly what Metal's
    # recommendedMaxWorkingSetSize hands a single process -- --fit
    # alone sees the whole pool and can be optimistic about it.
    # q8_0 KV, not q4_0: 48 of Qwen3.8's 64 layers are recurrent, and
    # quantization error accumulates along the sequence in those rather
    # than being re-anchored each token.
    #
    # ${A[@]+"${A[@]}"}, not "${A[@]}": macOS runs this with bash 3.2,
    # where an empty array counts as unset under set -u and the launch
    # dies.
    "$BINARY" \
        --model        "$MODEL" \
        ${FIT_ARGS[@]+"${FIT_ARGS[@]}"} \
        --n-gpu-layers 99 \
        --flash-attn   auto \
        --cache-type-k q8_0 \
        --cache-type-v q8_0 \
        ${SLOT_ARGS[@]+"${SLOT_ARGS[@]}"} \
        ${BATCH_ARGS[@]+"${BATCH_ARGS[@]}"} \
        --jinja \
        --reasoning-format deepseek \
        --port         $PORT \
        --host         0.0.0.0 \
        --alias        "$V_ALIAS" \
        --api-key-file "$API_KEY_FILE" \
        ${EXTRA[@]+"${EXTRA[@]}"} \
        --log-file     "$LOG" &
    SERVER_PID=$!
    # Numbers come round again after a restart of WSL or a container. A
    # record with this one is about an earlier server.
    if kiln_was_stopped "$SERVER_PID"; then rm -f "$KILN_STOPPED"; fi
}

while :; do
    kiln_slot_args "$BINARY"
    # A failure before the first log line must not retry on an old OOM.
    if [ -n "$OPT_LIMIT" ]; then : > "$LOG"; fi
    echo "Starting llama-server..."
    if [ -n "${KILN_SWITCH_LOAD:-}" ]; then
        # The switch command returns after verification. Leave no open
        # handles on the caller's terminal or the TUI job log.
        kiln_launch_server </dev/null >/dev/null 2>&1
    else
        kiln_launch_server
    fi
    # ── wait for server to be ready (health poll) ────────────────
    echo "Waiting for server to load ($LOAD_TIME)..."
    # Checks every half second, with the key kept off curl's command line,
    # for as long as the load takes -- see lib_server.sh.
    if kiln_wait_healthy "$PORT" "$SERVER_PID"; then
        break
    fi
    wait "$SERVER_PID" || true
    # Whoever stopped it looks after the tunnel.
    if [ -z "${KILN_SWITCH_LOAD:-}" ] && kiln_was_stopped "$SERVER_PID"; then
        echo "Stopped while loading."
        exit 1
    fi
    if [ -z "$OPT_LIMIT" ] || ! kiln_optimize --retry "$LOG" "$CTX" "$SLOTS" "$RETRIES"; then
        echo "ERROR: llama-server exited unexpectedly. Check $LOG for details."
        # A switch goes back to the last model, on the tunnel it had.
        if [ -z "${KILN_SWITCH_LOAD:-}" ]; then
            if kiln_close_tunnel "$PORT" 2>/dev/null; then kiln_hooks stop; fi
        fi
        exit 1
    fi
    RETRIES=$((RETRIES + 1))
done
if [ -n "$OPT_KEY" ]; then
    "$KILN_PY" kiln/__main__.py optimize --remember "$OPT_KEY" "$MODEL" \
        "$OPT_BUILD" "$OPT_LIMIT" "$CTX" "$SLOTS" || true
fi
echo "Server is ready."
# A reason left by the last start that had no tunnel; this one may.
rm -f "$KILN_TUNNEL_ERROR"
# The ready hooks before the tunnel: OpenCode and pi start on this
# model, where kiln has set them up (KILN_NO_CLIENTS=1 skips them).
# A switch verifies the alias and quant before running the hooks itself.
if [ -n "${KILN_SWITCH_LOAD:-}" ]; then exit 0; fi
KILN_STARTED_MODEL="$MODEL" KILN_STARTED_NO_MTP="${KILN_NO_MTP:-0}" kiln_hooks ready

# ── start cloudflared tunnel ─────────────────────────────────
# Not for a start that is to have none (NO_TUNNEL, above: any tunnel
# to this port was stopped before the server started).
if [ -n "$NO_TUNNEL" ] || ! command -v cloudflared &>/dev/null; then
    if [ -n "${KILN_NO_TUNNEL:-}" ]; then
        echo "Tunnel skipped (KILN_NO_TUNNEL) -- no public URL."
    elif [ -n "$TUNNEL_OFF" ]; then
        echo "Tunnel skipped (the tunnel is turned off: kiln enable tunnel) -- no public URL."
    else
        echo "WARNING: cloudflared not found. Skipping tunnel."
    fi
    # Cursor reaches the model only through a tunnel.
    kiln_hooks stop
    echo "The API is reachable at http://localhost:$PORT/v1"
    echo "API key: $API_KEY"
    echo "Press Ctrl+C to stop the server."
    wait "$SERVER_PID" || kiln_server_crashed $? "$PORT" "$SERVER_PID"
    exit 0
fi

# Linux says which key goes with the URL it printed above; the others
# print the two together.
tunnel_banner() {
    local pad="  "
    echo
    echo "============================================================"
    if [ "$PLATFORM" = linux ]; then
        echo "  API key (paste into Cursor's OpenAI API Key field):"
        echo
        echo "    $API_KEY"
        echo
        echo "  The tunnel URL is public. Requests without this key are"
        echo "  rejected."
    else
        pad=" "
        if [ -n "$TUNNEL_URL" ]; then
            echo " Base URL: $TUNNEL_URL/v1"
        else
            kiln_tunnel_failed "$CF_LOG" "$PORT"
        fi
        echo
        echo " API key (paste into Cursor's OpenAI API Key field):"
        echo "   $API_KEY"
        if [ -n "$TUNNEL_URL" ]; then
            echo
            echo " The tunnel URL is public. Requests without the key are rejected."
        fi
    fi
    if [ ! -f "$KILN_TUNNEL_ERROR" ] && [ ! -f .kiln/cursor.json ] && kiln_feature_on cursor; then
        echo
        echo "$pad\`kiln cursor\` sets Cursor up, and keeps it on each new tunnel."
    fi
    echo "============================================================"
}

echo "Starting Cloudflare tunnel..."
TUNNEL_URL=""
if [ "$PLATFORM" = linux ] && [ -n "$(kiln_tunnel_pids "$PORT")" ]; then
    echo "cloudflared already running; URL unchanged."
    if [ -f ./cloudflared.url ]; then cat ./cloudflared.url; fi
else
    # kiln_tunnel_pids (lib_tunnel.sh) finds the tunnel on the next
    # start whether it was given 127.0.0.1 or localhost.
    CF_HOST=localhost
    if [ "$PLATFORM" = linux ]; then CF_HOST=127.0.0.1; fi
    # An update would restart it on a new address, which nothing here reads.
    cloudflared tunnel --no-autoupdate --url "http://$CF_HOST:$PORT" >"$CF_LOG" 2>&1 &
    CF_PID=$!
    # A URL left from an earlier tunnel is for a process that is gone.
    rm -f ./cloudflared.url
    TUNNEL_URL="$(kiln_wait_tunnel_url "$CF_LOG" "$CF_PID")"
    if [ -n "$TUNNEL_URL" ]; then
        echo "$TUNNEL_URL/v1" > ./cloudflared.url
        mkdir -p .kiln
        echo "$CF_PID" > .kiln/tunnel.pid
        if [ "$PLATFORM" = linux ]; then cat ./cloudflared.url; fi
    else
        # Not left to come up later, with nobody told its address.
        kill "$CF_PID" 2>/dev/null || true
        CF_PID=""
        if [ "$PLATFORM" = linux ]; then kiln_tunnel_failed "$CF_LOG" "$PORT"; fi
    fi
fi
# The ready hooks after the tunnel: Cursor follows it once `kiln cursor`
# has been run here.
if [ -n "$TUNNEL_URL" ]; then
    kiln_hooks ready "$TUNNEL_URL/v1"
elif [ -f ./cloudflared.url ]; then
    kiln_hooks ready "$(cat ./cloudflared.url)"
fi
# On Linux, not without a tunnel: there is nothing to paste the key next to.
if [ "$PLATFORM" != linux ] || [ ! -f "$KILN_TUNNEL_ERROR" ]; then tunnel_banner; fi
# Without a tunnel Cursor points nowhere.
if [ -f "$KILN_TUNNEL_ERROR" ]; then kiln_hooks stop; fi
echo
echo "Press Ctrl+C to stop everything."

# ── keep running until interrupted ───────────────────────────
wait "$SERVER_PID" || kiln_server_crashed $? "$PORT" "$SERVER_PID"
