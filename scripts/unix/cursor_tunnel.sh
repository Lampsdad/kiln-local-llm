#!/usr/bin/env bash
# Run the Cursor quick tunnel and keep Cursor's OpenAI workaround in
# step with it. cloudflared is a child of this process, not a pkill,
# so a different cloudflared (T3's named tunnel) is left alone.
# Cursor follows it the way it follows kiln start, through the hooks
# (lib_features.sh), once `kiln cursor` has been run in this checkout.
# On the way out the override goes off again; systemd can also run
# `kiln/__main__.py hooks stop` on ExecStopPost.
# The switches count here as they do for kiln start: with the tunnel
# turned off none is opened, and with Cursor turned off it is left alone.
set -euo pipefail
# An exported CDPATH makes cd print where it went, into the paths below.
unset CDPATH

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
. "$ROOT/scripts/unix/lib_python.sh"
. "$ROOT/scripts/unix/lib_features.sh"
if ! kiln_feature_on tunnel; then
    # Exit 0: `kiln disable tunnel` closes this script's tunnel, and
    # Restart=on-failure must not then start it again and again.
    echo "kiln: the tunnel is turned off here, so none was opened. Turn it on with: kiln enable tunnel" >&2
    exit 0
fi
LOG="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/qwen-cursor-tunnel.log"
# macOS has no such folder, nor has a session without logind.
[ -d "${LOG%/*}" ] || LOG="$ROOT/cloudflared-cursor.log"
# Fedora setup drops cloudflared in /usr/local/bin; the WSL/Debian
# installer uses ~/.local/bin. Prefer PATH, then those two locations.
CF_BIN="$(command -v cloudflared 2>/dev/null || true)"
if [ -z "$CF_BIN" ]; then
    for candidate in /usr/local/bin/cloudflared "${HOME}/.local/bin/cloudflared"; do
        if [ -x "$candidate" ]; then
            CF_BIN="$candidate"
            break
        fi
    done
fi
if [ -z "$CF_BIN" ]; then
    echo "kiln: cloudflared not found (tried PATH, /usr/local/bin, ~/.local/bin)." >&2
    exit 1
fi
CF=(
    "$CF_BIN"
    tunnel --no-autoupdate --protocol quic --url http://127.0.0.1:8080
)

down() {
    # The next kiln start keeps a tunnel that is up, and reads its URL here.
    if [ -n "${url:-}" ]; then rm -f "$ROOT/cloudflared.url"; fi
    kiln_hooks stop
}
trap down EXIT

: >"$LOG"
"${CF[@]}" >>"$LOG" 2>&1 &
pid=$!

# A clean stop (SIGTERM from systemd) must exit 0 so Restart=on-failure
# does not bring the tunnel straight back. EXIT still runs `down`.
term() {
    kill -TERM "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    exit 0
}
trap term TERM INT

url=""
for _ in $(seq 1 60); do
    if ! kill -0 "$pid" 2>/dev/null; then
        echo "cloudflared exited before a public URL appeared." >&2
        tail -n 40 "$LOG" >&2 || true
        wait "$pid"
        exit $?
    fi
    # Not api.: cloudflared names that when it could not reach it. The
    # first: it also logs each request that fails, with the address a
    # stranger asked for.
    url="$(grep -Eo 'https://[-a-z0-9]+\.trycloudflare\.com' "$LOG" |
           grep -v '^https://api\.' | head -n 1 || true)"
    if [ -n "$url" ]; then
        if kiln_feature_on cursor && [ ! -f "$ROOT/.kiln/cursor.json" ]; then
            echo "Run \`kiln cursor\` once to have Cursor follow this tunnel." >&2
        fi
        # Says what it did, and what it could not: never stops the tunnel.
        echo "${url}/v1" > "$ROOT/cloudflared.url"
        kiln_hooks ready "${url}/v1"
        echo "Cursor base URL: ${url}/v1"
        break
    fi
    sleep 1
done

if [ -z "$url" ]; then
    echo "No trycloudflare hostname after 60s. Leaving the tunnel process up." >&2
    tail -n 20 "$LOG" >&2 || true
fi

wait "$pid"
exit $?
