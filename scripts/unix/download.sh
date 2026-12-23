#!/usr/bin/env bash
# Download model weights, sized to the machine present. The steps are
# in kiln/core/download.py.
#
#    QUANT=Q8_0 ./kiln.sh get           # override the quant
#    VARIANT=ablit ./kiln.sh get        # override the model
#    VARIANT=base QUANT=UD-Q4_K_XL ./kiln.sh get    # both
#    ./kiln.sh get --dry-run            # list the files and size only
#    ./kiln.sh get --yes                # no question at a terminal
set -euo pipefail
# An exported CDPATH makes cd print where it went, into the paths below.
unset CDPATH
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR/../.."

# With no VARIANT set, resolve it from this GPU -- see the
# KILN_PICK block in lib_variants.sh.
KILN_PICK=hw . "$SCRIPT_DIR/lib_variants.sh"

if [ -z "$KILN_PY" ]; then
    echo "ERROR: no working Python found. Install Python 3.8+ first."
    echo "       (On Windows, a bare \"python3\" on PATH may be the"
    echo "        Microsoft Store stub rather than a real install.)"
    exit 1
fi
export V_ID V_LABEL V_REPO V_PREFIX V_QUANTS V_SPLIT V_THIRD_PARTY
exec "$KILN_PY" kiln/__main__.py download unix "$@"
