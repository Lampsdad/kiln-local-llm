# shellcheck shell=bash
# ============================================================
#  kiln's own llama-server, and the public address it is served at.
#
#  Sourced by kiln.sh, the start scripts, benchmark.sh and
#  quality.sh.
#
#    kiln_server_pids PORT        llama-server processes serving PORT,
#                                 one PID a line
#    kiln_stop_server PORT        stop them and wait for the memory to
#                                 be freed; returns 1 if there were none
#    kiln_wait_tunnel_url LOG PID the quick-tunnel address cloudflared
#                                 prints into LOG, or nothing
#    kiln_shutdown SERVER CF      the Ctrl+C handler of the start scripts
#    kiln_clients_follow          start OpenCode and pi on the model now
#                                 served, where kiln has set them up
#
#  Matching llama-server by name stopped every llama-server on the
#  machine, including another project's and another kiln checkout's on
#  another port. kiln's server is the one whose command line has
#  `--port PORT` for kiln's own port, which is how the start scripts
#  launch it.
# ============================================================

kiln_server_pids() {
    local pid comm
    # pgrep -f matches the command line, which for a script is its
    # interpreter's too; ps then confirms the program is llama-server.
    for pid in $(pgrep -f -- "llama-server.* --port $1( |\$)" 2>/dev/null); do
        comm="$(ps -o comm= -p "$pid" 2>/dev/null)" || continue
        # macOS prints the full path here, Linux the bare name.
        [ "${comm##*/}" = llama-server ] && echo "$pid"
    done
    return 0
}

kiln_stop_server() {
    local pids left i
    pids="$(kiln_server_pids "$1")"
    [ -n "$pids" ] || return 1
    # shellcheck disable=SC2086  # one PID per word
    kill $pids 2>/dev/null || true
    # The next launch needs the memory this one holds, so wait for the
    # process to go rather than sleep for a guessed time.
    i=0
    while [ "$i" -lt 10 ]; do
        left="$(kiln_server_pids "$1")"
        [ -n "$left" ] || return 0
        sleep 1
        i=$((i + 1))
    done
    # shellcheck disable=SC2086  # one PID per word
    kill -9 $left 2>/dev/null || true
    return 0
}

kiln_wait_tunnel_url() {
    local log="$1" pid="$2" url="" n=0
    # cloudflared prints its address a few seconds after it starts, and
    # later on a slow link. Stop early if it has already died.
    while [ "$n" -lt 30 ]; do
        url="$(grep -o 'https://[^ ]*trycloudflare\.com' "$log" 2>/dev/null | head -1 || true)"
        [ -n "$url" ] && break
        kill -0 "$pid" 2>/dev/null || break
        sleep 2
        n=$((n + 1))
    done
    echo "$url"
}

kiln_shutdown() {
    echo
    echo "Shutting down..."
    kill "$1" 2>/dev/null || true
    if [ -n "${2:-}" ]; then kill "$2" 2>/dev/null || true; fi
    # As kiln stop does: Cursor would otherwise keep pointing at a tunnel
    # that has just gone, and its own models would not answer either.
    if command -v kiln_cursor_unfollow >/dev/null 2>&1; then
        kiln_cursor_unfollow
    fi
    exit 0
}

# kiln_tunnel_failed LOG PORT: the tunnel URL never appeared. Says why in
# words, from cloudflared's own log, and leaves the reason in
# .kiln/tunnel-error for kiln tui and kiln status (each start clears it).
# Cloudflare's quick tunnels answer a burst of requests with HTTP 429,
# which kiln used to report only as "check cloudflared.log".
KILN_TUNNEL_ERROR=".kiln/tunnel-error"
kiln_tunnel_failed() {
    local log="$1" port="$2" why
    if grep -q -E 'status 429|Tunnelstore request failed' "$log" 2>/dev/null; then
        why="Cloudflare refused a new quick tunnel (HTTP 429, too many requests). It is on Cloudflare's side and usually passes within a few minutes."
    else
        why="cloudflared gave no URL. Its last words: $(tail -n 1 "$log" 2>/dev/null | cut -c1-160)"
    fi
    mkdir -p .kiln
    printf '%s\n' "$why" > "$KILN_TUNNEL_ERROR"
    echo
    echo "WARNING: no tunnel. $why"
    echo "The model is up for tools on this machine (OpenCode, pi) at"
    echo "http://localhost:$port/v1. Cursor needs the tunnel: run kiln start"
    echo "again in a few minutes to try for one."
}

# Once the server answers: every OpenCode and pi config `kiln opencode` or
# `kiln pi` set up starts on the model now served, on both sides of WSL.
# KILN_NO_CLIENTS=1 skips it; the benchmark sets it. Never fails the
# caller: the server is up whatever the clients make of it.
kiln_clients_follow() {
    [ -z "${KILN_NO_CLIENTS:-}" ] && [ -n "${KILN_PY:-}" ] || return 0
    "$KILN_PY" scripts/clients.py || true
}
