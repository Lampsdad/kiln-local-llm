#!/usr/bin/env bash
# sweep.sh bench    speed: quant, ubatch, KV precision and depth
# sweep.sh quality  each quant's KL-divergence against Q8_0
# of Qwen3.8-27B on this machine. The steps are in
# kiln/features/sweep.py; kiln's own server is stopped here first, and
# its tunnel closed.
set -euo pipefail
unset CDPATH
cd "$(dirname "$0")/../.."
. ./scripts/unix/lib_python.sh
[ -n "$KILN_PY" ] || { echo "kiln: needs python3 for kiln $1." >&2; exit 1; }
"$KILN_PY" kiln/__main__.py sweep "$1" unix check

echo "Stopping any running llama-server to free VRAM/unified memory..."
# kiln's own server, on the port the start scripts use.
. ./scripts/unix/lib_server.sh
kiln_stop_server 8080 || true
# Its tunnel too, and what follows it, as kiln stop does: left open, it
# would lead the public address to whatever takes the port next.
. ./scripts/unix/lib_tunnel.sh
. ./scripts/unix/lib_features.sh
kiln_stop_tunnel 8080 || true
kiln_hooks stop
exec "$KILN_PY" kiln/__main__.py sweep "$1" unix
