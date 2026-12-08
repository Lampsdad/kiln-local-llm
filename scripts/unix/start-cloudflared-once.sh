#!/usr/bin/env bash
# Start cloudflared once; persist URL to cloudflared.url. Do not restart if already running.
# The manual companion to slurm-llama.sh: a quick tunnel to its port 8081.
# Set up for one cluster: edit ROOT first.
set -euo pipefail
export PATH="${HOME}/.local/bin:${PATH}"
ROOT="${HOME}/research/Local-LLM-setup-for-cursor"
cd "$ROOT"
PORT=8081
CF_LOG="./cloudflared.log"
URL_FILE="./cloudflared.url"
# The command line this script starts the tunnel with, so a later run
# finds that tunnel and no other cloudflared on the node.
TUNNEL="cloudflared tunnel --url http://127\\.0\\.0\\.1:${PORT}( |\$)"

# The quick-tunnel address in the log, or nothing. grep finds nothing
# until cloudflared has printed it, and under set -e that must not end
# the script. api.trycloudflare.com is the service cloudflared asks for
# a tunnel, named in its error when that fails; it is not a tunnel.
tunnel_url() {
  grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' "$CF_LOG" 2>/dev/null \
    | grep -v '^https://api\.' | tail -1 || true
}

if pgrep -f "$TUNNEL" >/dev/null 2>&1; then
  if [ -f "$URL_FILE" ]; then
    cat "$URL_FILE"
    exit 0
  fi
  # Running, but its URL was never saved. It is in that tunnel's log;
  # starting another would put two tunnels on one port.
else
  if ! command -v cloudflared >/dev/null 2>&1; then
    echo "ERROR: cloudflared not found on PATH or in ~/.local/bin." >&2
    exit 1
  fi
  # A fresh log, so the URL read below is this tunnel's and not one an
  # earlier run left; and no saved URL until this one is known.
  rm -f "$URL_FILE"
  nohup cloudflared tunnel --url "http://127.0.0.1:${PORT}" >"$CF_LOG" 2>&1 &
fi

# cloudflared prints its address a few seconds after it starts, and
# later on a slow link. Stop early if the tunnel has died.
n=0
while [ "$n" -lt 40 ]; do
  url="$(tunnel_url)"
  if [ -n "$url" ]; then
    echo "${url}/v1" | tee "$URL_FILE"
    exit 0
  fi
  sleep 2
  pgrep -f "$TUNNEL" >/dev/null 2>&1 || break
  n=$((n + 1))
done
echo "ERROR: could not read tunnel URL from ${ROOT}/${CF_LOG#./}" >&2
tail -n 5 "$CF_LOG" >&2 2>/dev/null || true
if pgrep -f "$TUNNEL" >/dev/null 2>&1; then
  echo "cloudflared is still running: run this again to keep waiting, or stop it to start a new tunnel." >&2
fi
exit 1