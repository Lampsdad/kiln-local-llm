#!/usr/bin/env bash
# Benchmark Qwen3.8-27B on this machine: quant, ubatch, KV precision
# and depth sweeps with llama-bench. The steps are in scripts/tools.py;
# kiln's own server is stopped here first.
set -euo pipefail
cd "$(dirname "$0")/../.."
. ./scripts/unix/lib_python.sh
[ -n "$KILN_PY" ] || { echo "kiln: needs python3 to run the benchmark." >&2; exit 1; }
"$KILN_PY" scripts/tools.py bench unix check

echo "Stopping any running llama-server to free VRAM/unified memory..."
# kiln's own server, on the port the start scripts use.
. ./scripts/unix/lib_server.sh
kiln_stop_server 8080 || true
sleep 3
exec "$KILN_PY" scripts/tools.py bench unix
