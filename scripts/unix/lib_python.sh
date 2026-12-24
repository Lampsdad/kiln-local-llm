# shellcheck shell=bash
# ============================================================
#  Find a Python that actually runs, and read KEY=VALUE from it.
#  Also kiln_variants, the names of the models.
#
#  Sets KILN_PY to an interpreter, or leaves it empty. Every
#  caller degrades when it is empty rather than failing, so the
#  repo still works on a machine that has weights but no Python.
#
#  Two traps this exists to avoid, both of which fail SILENTLY --
#  the command appears to run and simply produces nothing, so the
#  caller falls back and never says why:
#
#   1. `command -v python3` is not proof of a Python. On Windows
#      (Git Bash, MSYS, WSL interop) it commonly resolves to
#      %LOCALAPPDATA%\Microsoft\WindowsApps\python3.exe -- the
#      Store "App Execution Alias" stub, which exits 0, prints
#      nothing, and opens the Store when run interactively. So
#      run something trivial and check it answers.
#
#   2. Python on Windows writes "\r\n" in text mode. Read with
#      IFS='=' the CR lands at the END OF THE VALUE, so V_MTP
#      becomes $'1\r' and every [ "$V_MTP" = "1" ] test is false
#      while `echo` still prints something that looks like "1".
#      kiln_read_kv strips it.
# ============================================================

KILN_PY=""
for _kp in python3 python py; do
    if command -v "$_kp" >/dev/null 2>&1 &&
       "$_kp" -c "import sys" >/dev/null 2>&1; then
        KILN_PY="$(command -v "$_kp")"
        break
    fi
done
unset _kp

kiln_strip_cr() {
    tr -d '\r'
}

# kiln_variants ROOT: every model the registry knows, in its order, as
# "a, b, c". Read from DISK_ORDER in the file itself, so that a message
# can name them without Python too.
kiln_variants() {
    awk -F'"' '/^DISK_ORDER = \[/ { on = 1 }
               on { for (i = 2; i < NF; i += 2) { printf "%s%s", sep, $i; sep = ", " } }
               on && /\]/ { exit }' "$1/kiln/core/models.py" 2>/dev/null
}

# kiln_read_kv KEY... < stream
# Assigns each named KEY from the KEY=VALUE lines read, and nothing
# else. printf -v, not eval, so a value is never run; a key the
# caller did not name is never set. Every CR is dropped first, as
# kiln_strip_cr does. A caller's `local KEY` is the one assigned.
kiln_read_kv() {
    local _kv_k _kv_v _kv_w _kv_cr=$'\r'
    while IFS='=' read -r _kv_k _kv_v; do
        _kv_k="${_kv_k//$_kv_cr/}"; _kv_v="${_kv_v//$_kv_cr/}"
        for _kv_w in "$@"; do
            if [ "$_kv_k" = "$_kv_w" ]; then printf -v "$_kv_k" '%s' "$_kv_v"; break; fi
        done
    done
}
