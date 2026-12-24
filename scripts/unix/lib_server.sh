# shellcheck shell=bash
# ============================================================
#  kiln's own llama-server, and the public address it is served at.
#
#  Sourced by kiln.sh, start.sh and sweep.sh, from the checkout's
#  root.
#
#    kiln_server_pids PORT        llama-server processes serving PORT,
#                                 one PID a line
#    kiln_stop_server PORT        stop them and wait for the memory to
#                                 be freed; returns 1 if there were none
#    kiln_port_taken PORT         something answers on PORT, and still
#                                 does 5 s later
#    kiln_wait_healthy PORT PID   wait, however long the load takes, for
#                                 the server to answer with $API_KEY;
#                                 returns 1 once PID has exited
#    kiln_wait_tunnel_url LOG PID the quick-tunnel address cloudflared
#                                 prints into LOG, or nothing
#    kiln_shutdown SERVER CF PORT the Ctrl+C handler of the start scripts
#    kiln_server_crashed CODE PORT PID   what the start that ran PID does
#                                 once it has exited with an error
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

# Which servers were stopped on purpose, for kiln_server_crashed.
KILN_STOPPED=".kiln/stopped-servers"

kiln_stop_server() {
    local pids left end
    pids="$(kiln_server_pids "$1")"
    [ -n "$pids" ] || return 1
    # Before the kill, so the start that ran it finds its PID here.
    { mkdir -p .kiln && printf '%s\n' "$pids" > "$KILN_STOPPED"; } 2>/dev/null || true
    # shellcheck disable=SC2086  # one PID per word
    kill $pids 2>/dev/null || true
    # The next launch needs the memory this one holds, so wait for the
    # process to go rather than sleep for a guessed time: up to 10 s,
    # looking every 0.2 s so the next step starts as soon as it has.
    # A sleep that took only whole seconds would fail at once and turn
    # this into a busy loop, so it falls back to 1 s.
    end=$((SECONDS + 10))
    while [ "$SECONDS" -lt "$end" ]; do
        left="$(kiln_server_pids "$1")"
        [ -n "$left" ] || return 0
        sleep 0.2 2>/dev/null || sleep 1
    done
    # shellcheck disable=SC2086  # one PID per word
    kill -9 $left 2>/dev/null || true
    # Nothing after this sleeps any more, and the next launch needs the
    # memory, so give the kernel a moment to take the process down.
    end=$((SECONDS + 3))
    while [ "$SECONDS" -lt "$end" ] && [ -n "$(kiln_server_pids "$1")" ]; do
        sleep 0.2 2>/dev/null || sleep 1
    done
    return 0
}

# On 0.0.0.0 the port can look free to the server while another program
# has it on 127.0.0.1, where kiln would then read that program's answer.
# Not on the first answer: a server on its way out loses its command
# line, which kiln_server_pids reads, before its port. Each try is
# capped: connecting to a program that has hung takes over a minute.
kiln_port_taken() {
    local rc end=$((SECONDS + 5))
    while :; do
        rc=0
        curl -s -o /dev/null --noproxy '*' --connect-timeout 1 --max-time 1 \
            "http://127.0.0.1:$1/" 2>/dev/null || rc=$?
        # 7: refused, so nothing is there. 127: no curl to ask with.
        case "$rc" in 7 | 127) return 1 ;; esac
        [ "$SECONDS" -lt "$end" ] || return 0
        sleep 0.2 2>/dev/null || sleep 1
    done
}

# kiln_was_stopped PID: kiln stop, another start or a switch stopped it.
kiln_was_stopped() {
    grep -qx "$1" "$KILN_STOPPED" 2>/dev/null
}

kiln_wait_healthy() {
    local quoted
    # A " or \ in the key would end or change the quoted value below.
    quoted="$(printf '%s' "$API_KEY" | sed 's/[\\"]/\\&/g')"
    # The key goes to curl through a config on stdin rather than -H:
    # argv is world-readable in /proc, to every user of a shared machine
    # such as a cluster node. printf is a shell builtin, so the key never
    # reaches another process's command line.
    # Each try is capped, so a connection that hangs costs one try, not
    # the wait. The wait itself has no deadline: a cold load from a slow
    # disk can take minutes, and it ends when the server dies.
    until printf 'header = "Authorization: Bearer %s"\n' "$quoted" \
            | curl -sf --noproxy '*' --connect-timeout 1 --max-time 2 -K - \
                "http://localhost:$1/health" >/dev/null 2>&1; do
        # Every half second, so the start carries on within moments of
        # the load; a 5 s tick added up to 5 s to every start. The 1 s
        # fallback is for a sleep that takes whole seconds only.
        sleep 0.5 2>/dev/null || sleep 1
        kill -0 "$2" 2>/dev/null || return 1
    done
    # Another program that took the port meanwhile answers too, and then
    # PID is on its way out.
    sleep 0.3 2>/dev/null || sleep 1
    kill -0 "$2" 2>/dev/null
}

kiln_wait_tunnel_url() {
    local log="$1" pid="$2" url="" n=0
    # cloudflared prints its address a few seconds after it starts, and
    # later on a slow link. Stop early if it has already died.
    while [ "$n" -lt 30 ]; do
        # Not api.trycloudflare.com: cloudflared names that when it could
        # not reach it to ask for a tunnel.
        url="$(grep -o 'https://[^ ]*trycloudflare\.com' "$log" 2>/dev/null |
               grep -v '^https://api\.' | head -1 || true)"
        [ -n "$url" ] && break
        kill -0 "$pid" 2>/dev/null || break
        sleep 2
        n=$((n + 1))
    done
    echo "$url"
}

kiln_shutdown() {
    local end
    echo
    echo "Shutting down..."
    kill "$1" 2>/dev/null || true
    if [ -n "${2:-}" ]; then
        kill "$2" 2>/dev/null || true
        rm -f ./cloudflared.url
    fi
    # A start can serve through the tunnel an earlier one opened, which
    # goes too. Not when it has yet to stop that one's server.
    if [ -n "${3:-}" ]; then
        if [ -z "$1" ] && [ -n "$(kiln_server_pids "$3")" ]; then exit 0; fi
        kiln_close_tunnel "$3" || true
    fi
    # The judge's stop hook keeps the judge while the model still
    # answers, so let the server go first: up to 5 s, looking every
    # 0.2 s, as kiln_stop_server does. An exited process its parent has
    # not collected yet (state Z) has gone too.
    end=$((SECONDS + 5))
    while [ "$SECONDS" -lt "$end" ]; do
        case "$(ps -o stat= -p "$1" 2>/dev/null)" in
            "" | *Z*) break ;;
        esac
        sleep 0.2 2>/dev/null || sleep 1
    done
    # As kiln stop does (lib_features.sh): Cursor would otherwise keep
    # pointing at a tunnel that has just gone.
    if command -v kiln_hooks >/dev/null 2>&1; then
        kiln_hooks stop
    fi
    exit 0
}

# kiln_server_crashed CODE PORT PID: exits with CODE. A crash leaves the
# tunnel this checkout opened leading nowhere, or to whatever takes the
# port next, so that goes, and Cursor with it (the stop hooks). Not when
# kiln stop, another start or a switch stopped PID, nor when a new server
# is up within 3 s: those look after the tunnel, whose address they keep.
kiln_server_crashed() {
    local n=0
    if kiln_was_stopped "$3"; then exit "$1"; fi
    while [ "$n" -lt 10 ]; do
        if [ -n "$(kiln_server_pids "$2")" ]; then exit "$1"; fi
        sleep 0.3 2>/dev/null || { sleep 1; n=$((n + 2)); }
        n=$((n + 1))
    done
    echo
    echo "ERROR: llama-server stopped by itself (exit code $1). Check server.log."
    if kiln_close_tunnel "$2"; then echo "Its tunnel is closed."; fi
    kiln_hooks stop
    exit "$1"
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
    elif grep -q 'failed to request quick Tunnel' "$log" 2>/dev/null; then
        why="cloudflared could not reach Cloudflare to ask for a tunnel. Check this machine's internet connection."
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
