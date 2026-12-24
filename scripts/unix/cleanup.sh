#!/usr/bin/env bash
# Free disk space: superseded GGUFs, deleted only when DELETE is typed.
# The steps are in kiln/core/tools.py.
set -euo pipefail
unset CDPATH
cd "$(dirname "$0")/../.."
. ./scripts/unix/lib_python.sh
[ -n "$KILN_PY" ] || { echo "kiln: needs python3 to reclaim disk space." >&2; exit 1; }
exec "$KILN_PY" kiln/__main__.py tools clean unix
