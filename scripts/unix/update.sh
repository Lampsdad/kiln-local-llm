#!/usr/bin/env bash
# ============================================================
#  kiln update on macOS and Linux, WSL included: the newest
#  llama.cpp build into llama-bin/, with the one it replaces
#  kept by its number, in llama-bin-bNNNNN/. The Unix half of
#  scripts/windows/update.bat. ./kiln.sh update runs it.
#
#    update.sh mac|linux|fedora
#
#  kiln get runs it too, before it downloads a model that needs
#  a newer build than llama-bin/ holds. The build is picked as
#  setup picks it (lib_llama_bin.sh). It works from the checkout
#  wherever kiln was typed, so every path here is the repo's.
# ============================================================
set -euo pipefail
# An exported CDPATH makes cd print where it went, into the paths below.
unset CDPATH
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR/../.."

PLATFORM="${1:-}"
case "$PLATFORM" in
    mac|linux|fedora) ;;
    *) echo "usage: update.sh mac|linux|fedora  (./kiln.sh update picks one)" >&2; exit 1 ;;
esac

echo "============================================================"
echo " Update llama.cpp"
echo "============================================================"
echo

# shellcheck source=lib_llama_bin.sh
. "$SCRIPT_DIR/lib_llama_bin.sh"
if [ "$PLATFORM" = mac ]; then
    kiln_update_llama_bin macos "$(kiln_mac_arch)"
else
    kiln_update_llama_bin auto
fi
