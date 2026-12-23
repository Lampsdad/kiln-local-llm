# shellcheck shell=bash
# ============================================================
#  kiln's own Cloudflare quick tunnel, and no one else's.
#
#  Sourced by kiln.sh and the start scripts.
#
#    kiln_tunnel_pids PORT   cloudflared processes forwarding to
#                            PORT, one PID a line
#    kiln_stop_tunnel PORT   stop them; returns 1 if there were none
#    kiln_close_tunnel PORT  stop only the one a kiln start opened
#                            (KILN_TUNNEL_PID), not cursor_tunnel.sh's;
#                            returns 1 if it is not up
#
#  The tunnel feature's shell half (kiln disable tunnel turns it off).
#  What follows the tunnel, Cursor, is a hook: kiln_hooks in
#  lib_features.sh.
#
#  Other programs run cloudflared too: a named tunnel, T3 Code's
#  remote access, another project's quick tunnel. `pkill -x
#  cloudflared` stopped every one of them. kiln's tunnel is the
#  quick tunnel to kiln's own port, started as
#  `cloudflared tunnel --url http://127.0.0.1:PORT` (or localhost,
#  as the macOS and Fedora scripts and older kiln write it), so
#  that is all these touch.
# ============================================================

kiln_tunnel_pids() {
    local pid comm
    # pgrep -f matches the command line, which for a script is its
    # interpreter's too; ps then confirms the program is cloudflared.
    for pid in $(pgrep -f -- "tunnel .*--url http://(localhost|127\\.0\\.0\\.1):$1( |\$)" 2>/dev/null); do
        comm="$(ps -o comm= -p "$pid" 2>/dev/null)" || continue
        # macOS prints the full path here, Linux the bare name.
        [ "${comm##*/}" = cloudflared ] && echo "$pid"
    done
    return 0
}

# The PID of the tunnel a start opened. Later starts keep that tunnel.
KILN_TUNNEL_PID=".kiln/tunnel.pid"

kiln_stop_tunnel() {
    local pids
    # The address goes whether or not its tunnel is still up.
    rm -f ./cloudflared.url "$KILN_TUNNEL_PID"
    pids="$(kiln_tunnel_pids "$1")"
    [ -n "$pids" ] || return 1
    # shellcheck disable=SC2086  # one PID per word
    kill $pids 2>/dev/null
    return 0
}

kiln_close_tunnel() {
    local pid mine
    mine="$(cat "$KILN_TUNNEL_PID" 2>/dev/null)" || return 1
    for pid in $(kiln_tunnel_pids "$1"); do
        if [ "$pid" = "$mine" ]; then
            kill "$pid" 2>/dev/null
            rm -f ./cloudflared.url "$KILN_TUNNEL_PID"
            return 0
        fi
    done
    return 1
}
