# shellcheck shell=bash
# ============================================================
#  kiln's feature switches (kiln enable / kiln disable), and the
#  hooks the start and stop paths run.
#
#  Sourced by kiln.sh and start.sh, after lib_python.sh, from the
#  checkout's root.
#
#    kiln_feature_on NAME     false only when feature NAME is off
#    kiln_hooks EVENT [URL]   run the features' EVENT hooks:
#                             ready   the server answers (OpenCode, pi)
#                             ready URL  the tunnel is up (Cursor)
#                             stop    no server, or no public URL
#
#  kiln/core/features.py reads .kiln/config.json and decides; these
#  only ask it. Without Python every feature counts as on, which is
#  how kiln behaved before it had switches. Neither ever fails the
#  caller.
# ============================================================

# What `features --kv` printed, between newlines, read on first use.
KILN_FEATURES=""

kiln_feature_on() {
    local key
    if [ -z "$KILN_FEATURES" ]; then
        KILN_FEATURES=$'\n'
        if [ -n "${KILN_PY:-}" ]; then
            # stderr stays: a config.json that cannot be read says so.
            KILN_FEATURES+="$("$KILN_PY" kiln/__main__.py features --kv | tr -d '\r' || true)"$'\n'
        fi
    fi
    # tr, not ${1^^}: macOS ships bash 3.2.
    key="FEATURE_$(printf '%s' "$1" | tr '[:lower:]' '[:upper:]')=0"
    case "$KILN_FEATURES" in
        *$'\n'"$key"$'\n'*) return 1 ;;
    esac
    return 0
}

kiln_hooks() {
    [ -n "${KILN_PY:-}" ] || return 0
    "$KILN_PY" kiln/__main__.py hooks "$@" || true
}
