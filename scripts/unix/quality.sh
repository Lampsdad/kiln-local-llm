#!/usr/bin/env bash
# The quality cost of each Qwen3.8-27B quant on your own copies of the
# files: KL-divergence against Q8_0. The steps are in kiln/features/sweep.py;
# kiln's own server is stopped here first.
set -euo pipefail
cd "$(dirname "$0")/../.."
. ./scripts/unix/lib_python.sh
[ -n "$KILN_PY" ] || { echo "kiln: needs python3 to measure quant quality." >&2; exit 1; }
"$KILN_PY" kiln/__main__.py sweep quality unix check

echo "Stopping any running llama-server to free VRAM..."
# kiln's own server, on the port the start scripts use.
. ./scripts/unix/lib_server.sh
kiln_stop_server 8080 || true
exec "$KILN_PY" kiln/__main__.py sweep quality unix
