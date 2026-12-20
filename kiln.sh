#!/usr/bin/env bash
# ============================================================
#  kiln -- macOS / Linux front door.
#
#    ./kiln.sh                full-screen TUI
#    ./kiln.sh status         status board
#    ./kiln.sh setup          llama.cpp + cloudflared + models/
#    ./kiln.sh update         upgrade llama.cpp
#    ./kiln.sh hardware       what this GPU can run
#    ./kiln.sh get [VARIANT|both]
#    ./kiln.sh rm VARIANT     delete a model's files
#    ./kiln.sh start [VARIANT] [--no-mtp]
#    ./kiln.sh default [VARIANT|none]  the model a bare start runs
#    ./kiln.sh slots [N]      conversations the server runs at once
#    ./kiln.sh doctor         check the setup and the local model
#    ./kiln.sh optimize       show working launch settings
#    ./kiln.sh switch 9b      wait for active replies and change models
#    ./kiln.sh share          prepare a report of measured speeds to post
#    ./kiln.sh stop           stop server and tunnel
#    ./kiln.sh key [show|rotate|set KEY]
#    ./kiln.sh cursor         point Cursor at the model, and keep it there
#    ./kiln.sh opencode       list the local models in OpenCode
#    ./kiln.sh pi             list the local models in pi
#    ./kiln.sh self-update    update kiln itself from GitHub
#    ./kiln.sh tui            full-screen app, with a benchmark
#    ./kiln.sh bench | quality | clean | help
#    ./kiln.sh path [--remove] put kiln on PATH (~/.local/bin)
#    ./kiln.sh features       which features are on
#    ./kiln.sh enable NAME | disable NAME
#
#  Bare `kiln` opens the TUI. `kiln status` prints the board.
#  This dispatches to the per-platform scripts in scripts/unix/.
#  It deliberately holds no launch logic of its own -- those
#  scripts stay the single source of truth.
# ============================================================
set -uo pipefail

# A ~/.local/bin/kiln symlink has to resolve to this checkout, not
# to ~/.local/bin. macOS readlink has no -f on older releases, so
# walk the chain. Relative targets are joined to the link's directory.
_kiln_src="${BASH_SOURCE[0]}"
_kiln_n=0
while [ -L "$_kiln_src" ]; do
    _kiln_n=$((_kiln_n + 1))
    if [ "$_kiln_n" -gt 20 ]; then
        echo "kiln: too many symlinks resolving ${_kiln_src}" >&2
        exit 1
    fi
    _kiln_dir="$(cd -P "$(dirname "$_kiln_src")" && pwd -P)" || exit 1
    _kiln_next="$(readlink "$_kiln_src")" || exit 1
    case "$_kiln_next" in
        /*) _kiln_src="$_kiln_next" ;;
        *)  _kiln_src="${_kiln_dir}/${_kiln_next}" ;;
    esac
done
ROOT="$(cd -P "$(dirname "$_kiln_src")" && pwd -P)" || {
    echo "kiln: cannot find the repo from ${_kiln_src}" >&2
    exit 1
}
unset _kiln_src _kiln_dir _kiln_next _kiln_n
UNIX="$ROOT/scripts/unix"
cd "$ROOT"

# ---- platform ----------------------------------------------
case "$(uname -s)" in
    Darwin) PLATFORM=mac ;;
    Linux)
        # Fedora/RHEL need a different CUDA package path and put
        # cloudflared elsewhere, which install.sh handles.
        if [ -r /etc/os-release ] &&
           grep -qiE '^(ID|ID_LIKE)=.*(fedora|rhel|centos)' /etc/os-release; then
            PLATFORM=fedora
        else
            PLATFORM=linux
        fi
        ;;
    *)
        echo "kiln.sh supports macOS and Linux. On Windows use:  kiln" >&2
        exit 1
        ;;
esac

START="$UNIX/start.sh"

have() { command -v "$1" >/dev/null 2>&1; }

# The port the start script serves on. kiln's server and tunnel are
# found by it, so the status board and kiln stop agree on which
# processes are kiln's.
server_port() {
    local port
    port="$(sed -n 's/^PORT=\([0-9][0-9]*\)$/\1/p' "$START" 2>/dev/null | head -1)"
    echo "${port:-8080}"
}

# hardware.py sizes every launch and holds the model registry.
# Empty when Python is absent; every caller below degrades rather
# than failing, so kiln still works on a machine that only has
# weights already on disk. lib_python.sh rejects the Windows
# Store stub, which is on PATH as "python3" but runs nothing.
. "$UNIX/lib_python.sh"
PY="$KILN_PY"
# shellcheck source=scripts/unix/lib_server.sh
. "$UNIX/lib_server.sh"
# kiln enable / kiln disable: kiln_feature_on, kiln_hooks.
# shellcheck source=scripts/unix/lib_features.sh
. "$UNIX/lib_features.sh"

# need_py WHY: a verb that only Python can do stops here without it.
need_py() {
    [ -n "$PY" ] && return 0
    echo "kiln: needs python3 $1" >&2
    exit 1
}

# need_feature NAME: a verb of a feature that is off stops here, and
# says how to turn it back on. features.py knows which switch that is:
# its own, or the one of a feature it needs (kiln tui needs bench).
need_feature() {
    local what="" fix=""
    kiln_feature_on "$1" && return 0
    IFS='|' read -r what fix < <("$PY" "$ROOT/kiln/__main__.py" features --why "$1" | tr -d '\r')
    echo "kiln: ${what:-$1 is turned off here.} ${fix:-Turn it on with: kiln enable $1}" >&2
    exit 1
}

# Every family the registry knows, in its order. kiln picks Qwen4 or
# Qwen3.8 for you; Gemma 4, Inkling 2 Mini and Muse Glimmer run when
# named, or when one of them is all that is on disk.
VARIANTS="qwen4-35b, qwen4-35b-ablit, base, ablit, 9b, 4b, gemma-31b, gemma-26b, gemma-12b, gemma-e4b, inkling-mini, inkling-mini-ablit, glimmer-30b"

# A family id hardware.py knows. The Qwen ids pass without Python
# too, so lib_variants.sh can say what is missing.
is_variant() {
    case "$1" in
        ""|-*)            return 1 ;;
        base|ablit|9b|4b) return 0 ;;
    esac
    [ -n "$PY" ] && "$PY" "$ROOT/kiln/__main__.py" hardware --variant "$1" >/dev/null 2>&1
}

# The oldest llama.cpp build a family runs on, or 0 when Python cannot
# say.
min_build_of() {
    [ -n "$PY" ] || { echo 0; return; }
    "$PY" "$ROOT/kiln/__main__.py" hardware --variant "$1" 2>/dev/null |
        kiln_strip_cr | sed -n 's/^V_MIN_BUILD=//p' | head -1
}

# The status board's name for a weights file: its own name, or, for
# part 1 of a quant published in parts, the quant's name. Fails for
# the other parts, so each quant is one row.
weights_label() {
    local b parts; b="$(basename "$1")"
    case "$b" in
        *-00001-of-[0-9][0-9][0-9][0-9][0-9].gguf)
            parts="${b##*-of-}"; parts="${parts%.gguf}"
            echo "${b%-00001-of-*}.gguf ($((10#$parts)) parts)" ;;
        *-[0-9][0-9][0-9][0-9][0-9]-of-[0-9][0-9][0-9][0-9][0-9].gguf)
            return 1 ;;
        *) echo "$b" ;;
    esac
}

# ---- status board ------------------------------------------
status() {
    local bin="./llama-bin/llama-server" bin_help=""
    printf '\n'
    sed 's/^/  /' "$ROOT/scripts/banner.txt" 2>/dev/null || true
    printf '\n'
    printf ' %s\n' '------------------------------------------------------------'

    # kiln itself: the version, and whether GitHub has a newer one.
    # selfupdate.py asks at most once a day and gives up after a few
    # seconds offline, so this is free on almost every render.
    local KILN_VERSION="" KILN_UPDATE=""
    if [ -n "$PY" ]; then
        kiln_read_kv KILN_VERSION KILN_UPDATE \
            < <("$PY" "$ROOT/kiln/__main__.py" selfupdate --notice 2>/dev/null || true)
    fi
    if [ -n "$KILN_UPDATE" ]; then
        printf '  %-14s %s\n' "kiln" "${KILN_VERSION:-unknown}  $KILN_UPDATE available  ./kiln.sh self-update"
    else
        printf '  %-14s %s\n' "kiln" "${KILN_VERSION:-unknown}"
    fi

    local build=0 mtp=1
    if [ -x "$bin" ]; then
        if [ -n "$PY" ]; then
            build="$("$PY" "$ROOT/kiln/__main__.py" hardware --build "$bin" 2>/dev/null |
                     kiln_strip_cr | sed -n 's/^BUILD=//p' | head -1)"
        fi
        if [ "${build:-0}" -gt 0 ]; then
            printf '  %-14s %s\n' "llama.cpp" "installed  build $build"
        else
            printf '  %-14s %s\n' "llama.cpp" "installed"
        fi
        # Read whole, not piped into grep -q, which quits at the first
        # match and fails the pipeline under pipefail. See lib_select.sh.
        bin_help="$("$bin" --help 2>&1 || true)"
        case "$bin_help" in
            *draft-mtp*)
                printf '  %-14s %s\n' "MTP support" "available" ;;
            *)
                mtp=0
                printf '  %-14s %s\n' "MTP support" "unavailable  build predates b9180" ;;
        esac
    else
        printf '  %-14s %s\n' "llama.cpp" "not installed    ./kiln.sh setup"
    fi

    # The tunnel's row, unless it is turned off.
    if ! kiln_feature_on tunnel; then
        :
    elif have cloudflared; then
        printf '  %-14s %s\n' "cloudflared" "installed"
    else
        printf '  %-14s %s\n' "cloudflared" "not installed"
    fi

    if have nvidia-smi; then
        printf '  %-14s %s\n' "GPU" \
            "$(nvidia-smi "--query-gpu=name,memory.total" --format=csv,noheader 2>/dev/null | head -1)"
    elif [ "$PLATFORM" = mac ]; then
        # Metal is Apple Silicon only. llama.cpp's Intel build runs on the CPU.
        if [ "$(sysctl -n hw.optional.arm64 2>/dev/null)" = "1" ]; then
            printf '  %-14s %s\n' "GPU" "$(sysctl -n machdep.cpu.brand_string 2>/dev/null) (Metal)"
        else
            printf '  %-14s %s\n' "GPU" "$(sysctl -n machdep.cpu.brand_string 2>/dev/null) (CPU only)"
        fi
    fi

    # What this card can actually run -- answers "will it run on my
    # GPU" on the board itself, rather than sending the reader to a
    # table to match their card by name.
    local TIER_LABEL="" REC_FAMILY="" REC_QUANT="" REC_CTX=0
    if [ -n "$PY" ]; then
        kiln_read_kv TIER_LABEL REC_FAMILY REC_QUANT REC_CTX \
            < <("$PY" "$ROOT/kiln/__main__.py" hardware --recommend 2>/dev/null || true)
    fi
    if [ -n "$TIER_LABEL" ] && [ -n "$REC_QUANT" ]; then
        printf '  %-14s %s\n' "profile" "$TIER_LABEL  runs $REC_FAMILY $REC_QUANT at $((REC_CTX / 1024))K ctx"
    elif [ -n "$TIER_LABEL" ]; then
        printf '  %-14s %s\n' "profile" "$TIER_LABEL  nothing here fits"
    fi

    printf ' %s\n' '------------------------------------------------------------'
    local found=0 f n
    # Qwen4 first, as in every list. Its heads and projector are
    # mtp-Qwen4-* and mmproj-Qwen4-*, and Qwen3.8's never start Qwen4.
    # The abliterated files start Qwen4-35B-A3B- too, so the stock
    # glob skips them and they get their own row.
    local qwen4=0
    for f in ./models/Qwen4-35B-A3B-*.gguf; do
        case "$f" in */Qwen4-35B-A3B-Uncensored-*) continue ;; esac
        [ -e "$f" ] && n="$(weights_label "$f")" || continue
        printf '  %-14s %s\n' "Qwen4-35B-A3B" "$n"; found=1; qwen4=1
    done
    for f in ./models/Qwen4-35B-A3B-Uncensored-*.gguf; do
        [ -e "$f" ] && n="$(weights_label "$f")" || continue
        printf '  %-14s %s\n' " abliterated" "$n"; found=1; qwen4=1
    done
    for f in ./models/Qwen3.8-27B-*.gguf; do
        [ -e "$f" ] && n="$(weights_label "$f")" || continue
        printf '  %-14s %s\n' "Qwen3.8-27B" "$n"; found=1
    done
    for f in ./models/Huihui-Qwen3.8-27B-abliterated-*.gguf; do
        [ -e "$f" ] && n="$(weights_label "$f")" || continue
        printf '  %-14s %s\n' " abliterated" "$n"; found=1
    done
    for f in ./models/Qwen3.8-9B-*.gguf; do
        [ -e "$f" ] && n="$(weights_label "$f")" || continue
        printf '  %-14s %s\n' " 9B distill" "$n"; found=1
    done
    for f in ./models/Qwen3.8-4B-*.gguf; do
        [ -e "$f" ] && n="$(weights_label "$f")" || continue
        printf '  %-14s %s\n' " 4B distill" "$n"; found=1
    done
    # Gemma 4 is opt-in, so it has rows only once something is on
    # disk. Its MTP heads and projectors are named mtp-gemma-4-* and
    # mmproj-gemma-4-*, so this glob only finds weights.
    local gemma=0
    for f in ./models/gemma-4-*.gguf; do
        [ -e "$f" ] && n="$(weights_label "$f")" || continue
        printf '  %-14s %s\n' "Gemma 4" "$n"; found=1; gemma=1
    done
    # Inkling 2 Mini likewise. Its projectors are mmproj-Inkling-*.
    # The abliterated files start Inkling-2-Mini- too, so the stock
    # glob skips them and they get their own row.
    local inkling=0
    for f in ./models/Inkling-2-Mini-*.gguf; do
        case "$f" in */Inkling-2-Mini-abliterated-*) continue ;; esac
        [ -e "$f" ] && n="$(weights_label "$f")" || continue
        printf '  %-14s %s\n' "Inkling 2 Mini" "$n"; found=1; inkling=1
    done
    for f in ./models/Inkling-2-Mini-abliterated-*.gguf; do
        [ -e "$f" ] && n="$(weights_label "$f")" || continue
        printf '  %-14s %s\n' " abliterated" "$n"; found=1; inkling=1
    done
    # Muse Glimmer likewise. Its drafter is dflash-Muse-Glimmer-* and
    # its projector mmproj-Muse-Glimmer-*, so this finds only weights.
    local glimmer=0
    for f in ./models/Muse-Glimmer-1.5-30B-*.gguf; do
        [ -e "$f" ] && n="$(weights_label "$f")" || continue
        printf '  %-14s %s\n' "Muse Glimmer" "$n"; found=1; glimmer=1
    done
    [ "$found" = 0 ] && printf '  %-14s %s\n' "weights" "none         ./kiln.sh get"

    printf ' %s\n' '------------------------------------------------------------'
    local port running
    port="$(server_port)"
    running="$(kiln_server_pids "$port")"
    if [ -n "$running" ]; then
        printf '  %-14s %s\n' "server" "running"
    else
        printf '  %-14s %s\n' "server" "stopped"
    fi
    if [ -f ./api_key.txt ]; then
        local k; k="$(tr -d '\r\n' < ./api_key.txt)"
        printf '  %-14s %s...%s   ./kiln.sh key show\n' "API key" \
            "${k:0:6}" "${k: -4}"
    else
        printf '  %-14s %s\n' "API key" "not generated yet"
    fi
    printf ' %s\n\n' '------------------------------------------------------------'

    # The first unmet dependency, so following it repeatedly walks
    # an empty checkout all the way to a served model.
    # The opt-in lines on disk that need a newer llama.cpp than
    # Qwen does. The newest requirement wins, since one build serves
    # them all.
    local gmin=0 gname="" _min
    if [ "$gemma" = 1 ]; then
        _min="$(min_build_of gemma-12b)"
        if [ "${_min:-0}" -gt "$gmin" ]; then gmin="$_min"; gname="Gemma 4"; fi
    fi
    if [ "$inkling" = 1 ]; then
        _min="$(min_build_of inkling-mini)"
        if [ "${_min:-0}" -gt "$gmin" ]; then gmin="$_min"; gname="Inkling 2 Mini"; fi
    fi
    if [ "$qwen4" = 1 ]; then
        _min="$(min_build_of qwen4-35b)"
        if [ "${_min:-0}" -gt "$gmin" ]; then gmin="$_min"; gname="Qwen4-35B-A3B"; fi
    fi
    if [ "$glimmer" = 1 ]; then
        _min="$(min_build_of glimmer-30b)"
        if [ "${_min:-0}" -gt "$gmin" ]; then gmin="$_min"; gname="Muse Glimmer 1.5"; fi
    fi
    if   [ ! -x "$bin" ];   then echo " Next:  ./kiln.sh setup    install llama.cpp"
    elif [ "$mtp" = 0 ];    then echo " Next:  ./kiln.sh update   upgrade llama.cpp for MTP speculative decoding"
    elif [ "$found" = 0 ];  then echo " Next:  ./kiln.sh get      download the weights"
    elif [ "${build:-0}" -gt 0 ] && [ "${build:-0}" -lt "${gmin:-0}" ]; then
        echo " Next:  ./kiln.sh update   ${gname} needs llama.cpp b${gmin} or newer; this is b${build}"
    elif [ -z "$running" ]; then
                                 echo " Next:  ./kiln.sh start    start a model"
    else                         next_hint
    fi
    printf '\n'
}

# The Next line for a server that is up: the first hint a feature
# that is on gives (features.py next_hint), OpenCode, pi, then Cursor.
next_hint() {
    local NEXT_NOTE="" NEXT_VERB="" NEXT_TEXT=""
    if [ -n "$PY" ]; then
        kiln_read_kv NEXT_NOTE NEXT_VERB NEXT_TEXT \
            < <("$PY" "$ROOT/kiln/__main__.py" next --kv sh 2>/dev/null || true)
        if [ -n "$NEXT_NOTE" ]; then echo " $NEXT_NOTE"; fi
        if [ -n "$NEXT_VERB" ]; then
            printf ' Next:  ./kiln.sh %-8s %s\n' "$NEXT_VERB" "$NEXT_TEXT"
        fi
        return 0
    fi
    # No Python, so no switches either: every feature is on.
    if   unwired opencode;  then echo " Next:  ./kiln.sh opencode connect OpenCode (installed here)"
    elif unwired pi;        then echo " Next:  ./kiln.sh pi       connect pi (installed here)"
    elif [ -f .kiln/cursor.json ] && [ -f .kiln/tunnel-error ]; then
        # The start's tunnel failed (Cloudflare 429, say): Cursor points
        # nowhere until a start gets one.
        echo " Server is up, but there is no tunnel for Cursor: $(cut -c1-120 .kiln/tunnel-error)"
        echo " Next:  ./kiln.sh start    restart to try for a tunnel"
    elif [ -f .kiln/cursor.json ]; then
                                 echo " Server is up. Cursor follows its tunnel."
    else                         echo " Next:  ./kiln.sh cursor   connect Cursor to the server"
    fi
}

# unwired TOOL: TOOL (opencode or pi) is on PATH and its config has no
# kiln provider, the way kiln opencode and kiln pi write one. A grep,
# not a parse: the board only suggests, and those commands check.
unwired() {
    local cfg
    command -v "$1" >/dev/null 2>&1 || return 1
    case "$1" in
        opencode)
            local d="${XDG_CONFIG_HOME:-$HOME/.config}/opencode"
            cfg="$d/opencode.json"
            for f in "$d/opencode.jsonc" "$d/opencode.json" "$d/config.json"; do
                if [ -f "$f" ]; then cfg="$f"; break; fi
            done ;;
        pi) cfg="${PI_CODING_AGENT_DIR:-$HOME/.pi/agent}/models.json" ;;
        *)  return 1 ;;
    esac
    ! grep -q '"kiln"[[:space:]]*:' "$cfg" 2>/dev/null
}

# No arguments open the TUI. A missing Python, or a non-terminal,
# cannot run it: say why and print the board. stdin counts too --
# `kiln </dev/null` still has a terminal stdout, and the app would
# block waiting on it. With the TUI turned off (kiln disable tui) the
# board is what kiln shows, so it does not say why.
open_tui() {
    if ! kiln_feature_on tui; then
        status
        return 0
    fi
    if [ ! -t 0 ] || [ ! -t 1 ]; then
        echo "kiln: not a terminal, so the TUI cannot start. Showing the status board." >&2
        status
        return 0
    fi
    if [ -z "$PY" ]; then
        echo "kiln: no Python, so the TUI cannot start. Showing the status board." >&2
        status
        return 0
    fi
    exec "$PY" "$ROOT/kiln/__main__.py" tui
}

usage() {
    cat <<'USAGE'

 Usage:  kiln COMMAND [ARGUMENT]     (./kiln.sh is the same command)

   status            print the status board: what is installed,
                     downloaded and running
   doctor [--no-inference] [--json]
                     check the setup, clients, chat and tool calling
   optimize [--reset | --restore]
                     show or forget working windows, or restore a build
   switch [VARIANT | --back | --cancel] [--no-mtp] [--quant NAME]
                     list installed models or switch after replies finish
   share [--json]    prepare a report of the speeds the benchmark (b in
                     kiln tui) measured, with a link to post it for
                     others; sends nothing itself
   setup             llama.cpp, cloudflared and models/
   update            upgrade llama.cpp to the newest build, keeping the
                     old one by its number, in llama-bin-bNNNNN/ (kiln
                     get does this itself for a model that needs a
                     newer build)
   hardware          what this GPU can run, and at what context
   get [VARIANT|both]
                     download weights; no argument takes the build
                     this GPU is sized for
   rm VARIANT [--yes]
                     delete a model's files from models/, after asking
                     (--yes does not ask); a head or projector another
                     model on disk uses is kept
   start [VARIANT] [--no-mtp]
                     serve a model to Cursor; --no-mtp trades the
                     MTP draft head for a larger context window
   default [VARIANT|none]
                     the model start runs when you name none; no
                     argument shows it, none goes back to the first
                     model on disk in kiln's own order
   slots [N]         how many conversations the server runs at once,
                     in one shared window, so subagents do not wait
                     their turn; no argument shows it and what kiln
                     suggests here, 1 is one at a time
   stop              stop llama-server and cloudflared
   key [show|rotate|set KEY]
                     the API key Cursor needs; set KEY uses yours instead
   cursor            point Cursor at the model and keep it there across
                     restarts (--off to undo, --status, --print,
                     --url URL for a tunnel of your own)
   opencode          list the local models in OpenCode on this machine,
                     and on Windows too from WSL; each start then moves
                     it to the model served (--print to preview,
                     --remove to undo, --url URL to pin the address)
   pi                the same for pi (the same --print, --remove and
                     --url)
   judge [test|start|stop]
                     a local allow / ask / deny check on each tool
                     call, for OpenCode's auto-approve; off until
                     kiln enable judge. test scores the model served
   self-update       update kiln itself to the newest release
                     (--main to follow every change on main,
                     --release to go back to releases,
                     --check to only report what is available)
   tui               full-screen app, with an interactive benchmark
                     (the default: kiln with no command does this)
   bench             speed benchmarks
   quality           KL-divergence of each quant vs Q8_0
   clean             reclaim space from superseded GGUFs
   path [--remove]   put kiln on PATH, so it runs from any directory
                     (setup does this; --remove undoes it)
   features          which features are on, and what each one is
   enable NAME       turn a feature on
   disable NAME      turn one off: its commands, its rows on the status
                     board and its keys in kiln tui go with it
   help              this text

 With no command, kiln opens the TUI.
 kiln status prints the status board.
 If the TUI cannot start (no Python, or not a terminal), kiln
 prints a short reason and then the status board.

 Variants:
   qwen4-35b              Qwen4-35B-A3B: MoE, 3B active, MTP, vision,
   qwen4-35b-ablit        stock or abliterated. kiln's pick on NVIDIA
                          cards of 32 GB and up. Needs llama.cpp b13005+.
   base ablit 9b 4b       Qwen3.8: 27B, 27B abliterated, 9B and 4B
                          distills. kiln's pick on smaller cards, and
                          on Macs and other non-NVIDIA GPUs.
   gemma-31b gemma-26b    Gemma 4: 31B dense, 26B-A4B MoE, 12B and
   gemma-12b gemma-e4b    E4B. Opt-in. Needs llama.cpp b11059+.
   inkling-mini           Inkling 2 Mini: 26B MoE, 3.4B active, 24 GB
   inkling-mini-ablit     and up on NVIDIA, 32 GB elsewhere, stock or
                          abliterated. Opt-in. Needs llama.cpp b12942+.
   glimmer-30b            Muse Glimmer 1.5: 30B dense, DFlash drafter,
                          vision, 24 GB and up. Opt-in. Needs llama.cpp
                          b13489+.

USAGE
}

CMD="${1:-}"
ARG="${2:-}"

case "$CMD" in
    "")         open_tui ;;
    status)     status ;;
    setup)      exec "$UNIX/install.sh" "$PLATFORM" ;;
    update)     exec "$UNIX/update.sh" "$PLATFORM" ;;
    get)
        case "$ARG" in
            both)
                # Stock first: it brings down the MTP head and the
                # vision projector, which the abliterated run then
                # finds present and skips.
                VARIANT=base  "$UNIX/download.sh" || exit $?
                VARIANT=ablit exec "$UNIX/download.sh"
                ;;
            "")         exec "$UNIX/download.sh" ;;
            *)
                if is_variant "$ARG"; then
                    exec env VARIANT="$ARG" "$UNIX/download.sh"
                fi
                echo "kiln: unknown variant '$ARG' (use $VARIANTS or both)" >&2
                exit 1
                ;;
        esac
        ;;
    start)
        # Either order, as start.bat takes them: start ablit --no-mtp.
        # The first variant wins, as it does there.
        shift
        WANT=""
        for a in "$@"; do
            if [ "$a" = --no-mtp ]; then
                export KILN_NO_MTP=1
            elif is_variant "$a"; then
                [ -n "$WANT" ] || WANT="$a"
            else
                echo "kiln: unknown start option '$a' (use $VARIANTS or --no-mtp)" >&2
                exit 1
            fi
        done
        if [ -n "$WANT" ]; then exec env VARIANT="$WANT" "$START" "$PLATFORM"; fi
        exec "$START" "$PLATFORM"
        ;;
    rm|remove|delete)
        need_py "to delete a model."
        shift
        exec "$PY" "$ROOT/kiln/__main__.py" tools rm unix "$@"
        ;;
    default)
        # Kept in .kiln/config.json. start.sh reads it where it picks
        # a model for a start with none named (hardware --pick-on-disk).
        need_py "to set the default model."
        shift
        exec "$PY" "$ROOT/kiln/__main__.py" tools default unix "$@"
        ;;
    slots)
        # Kept in .kiln/config.json. start.sh reads it where it sizes
        # the window (hardware --size-model): lib_select.sh.
        need_py "to set the slots."
        shift
        exec "$PY" "$ROOT/kiln/__main__.py" tools slots unix "$@"
        ;;
    stop)
        # Only kiln's own server and tunnel, on the port the start script
        # serves. Another llama-server, a named tunnel or T3 Code's remote
        # access are left running.
        port="$(server_port)"
        kiln_stop_server "$port" && echo " stopped llama-server" || echo " llama-server was not running"
        # shellcheck source=scripts/unix/lib_tunnel.sh
        . "$UNIX/lib_tunnel.sh"
        # Even with the tunnel turned off: one may be left from before.
        kiln_stop_tunnel "$port" && echo " stopped cloudflared" || true
        # The stop hooks: with no tunnel, Cursor's OpenAI override points
        # nowhere, so it is off until the next start, if `kiln cursor`
        # set it up.
        kiln_hooks stop
        ;;
    key)
        case "$ARG" in
            set)
                # Your own key in place of the generated one, as kiln.bat does.
                # llama-server compares it verbatim, so any single line will do.
                # An empty value is no key at all, and a line break is cut off
                # when the file is read back, so neither is accepted.
                VALUE="${3:-}"
                case "$VALUE" in
                    "")
                        echo "usage: kiln key set KEY" >&2
                        exit 1
                        ;;
                    *$'\n'*|*$'\r'*)
                        echo "usage: kiln key set KEY  (one line, no line breaks)" >&2
                        exit 1
                        ;;
                esac
                # Written to a new file and renamed over the old one: writing
                # into an existing file keeps its mode, which may be
                # world-readable, and the new key would show through until a
                # chmod caught up.
                if ! ( umask 077; printf '%s' "$VALUE" > ./api_key.txt.tmp ) ||
                   ! mv -f ./api_key.txt.tmp ./api_key.txt; then
                    rm -f ./api_key.txt.tmp
                    echo "kiln: could not write api_key.txt" >&2
                    exit 1
                fi
                echo " key set"
                echo " Restart the server to load it."
                ;;
            ""|show|rotate)
                [ "$ARG" = rotate ] && rm -f ./api_key.txt
                # shellcheck source=scripts/unix/lib_api_key.sh
                . "$UNIX/lib_api_key.sh"
                echo
                echo " API key -- paste into Cursor's OpenAI API Key field"
                echo
                echo "   $API_KEY"
                echo
                echo " Stored in api_key.txt, readable only by you."
                echo
                ;;
            *)
                echo "usage: kiln key [show|rotate|set KEY]" >&2
                exit 1
                ;;
        esac
        ;;
    hardware|hw)
        # Its own command rather than more rows on the board: this is
        # the answer to "will it run on my GPU", and it is meant to be
        # pasteable into a hardware report.
        need_py "to size a launch."
        "$PY" "$ROOT/kiln/__main__.py" hardware --report unix | kiln_strip_cr
        ;;
    cursor)
        need_py "to edit Cursor's settings."
        need_feature cursor
        # The key to paste into Cursor has to exist first.
        # shellcheck source=scripts/unix/lib_api_key.sh
        . "$UNIX/lib_api_key.sh"
        shift
        exec "$PY" "$ROOT/kiln/__main__.py" cursor "$@"
        ;;
    opencode)
        need_py "to write the OpenCode config."
        need_feature opencode
        # The config references api_key.txt rather than copying it,
        # and OpenCode will not start if that file is missing.
        # shellcheck source=scripts/unix/lib_api_key.sh
        . "$UNIX/lib_api_key.sh"
        shift
        exec "$PY" "$ROOT/kiln/__main__.py" opencode "$@"
        ;;
    pi)
        need_py "to write pi's models.json."
        need_feature pi
        # pi reads api_key.txt on its first request to the server, so
        # make sure there is one to read.
        # shellcheck source=scripts/unix/lib_api_key.sh
        . "$UNIX/lib_api_key.sh"
        shift
        exec "$PY" "$ROOT/kiln/__main__.py" pi_agent "$@"
        ;;
    switch)
        need_py "to switch models."
        need_feature switch
        shift
        exec "$PY" "$ROOT/kiln/__main__.py" switch "$@"
        ;;
    share)
        need_py "to prepare a report."
        need_feature community
        shift
        exec "$PY" "$ROOT/kiln/__main__.py" community "$@"
        ;;
    optimize)
        need_py "to manage working launch settings."
        need_feature optimize
        shift
        exec "$PY" "$ROOT/kiln/__main__.py" optimize "$@"
        ;;
    doctor)
        need_py "to check the local setup."
        need_feature doctor
        shift
        exec "$PY" "$ROOT/kiln/__main__.py" doctor "$@"
        ;;
    judge)
        need_py "to run the judge."
        need_feature judge
        shift
        exec "$PY" "$ROOT/kiln/__main__.py" judge "$@"
        ;;
    self-update)
        need_py "to update itself. Or by hand: git pull"
        # exec, so bash is not left reading a kiln.sh the update has
        # just replaced.
        shift
        exec "$PY" "$ROOT/kiln/__main__.py" selfupdate "$@"
        ;;
    tui)
        need_py "for the TUI."
        need_feature tui
        shift
        exec "$PY" "$ROOT/kiln/__main__.py" tui "$@"
        ;;
    bench)    need_feature bench; exec "$UNIX/benchmark.sh" ;;
    quality)  need_feature bench; exec "$UNIX/quality.sh" ;;
    features|enable|disable)
        # kiln features lists them; kiln enable NAME / kiln disable NAME
        # switch one, in .kiln/config.json (kiln/core/features.py).
        need_py "to switch features."
        [ "$CMD ${2:-}" = "disable tunnel" ] || exec "$PY" "$ROOT/kiln/__main__.py" "$@"
        "$PY" "$ROOT/kiln/__main__.py" "$@" || exit
        # Off means no public URL from here on, so a tunnel that is up
        # goes now, and Cursor with it (the stop hooks), as on kiln stop.
        # shellcheck source=scripts/unix/lib_tunnel.sh
        . "$UNIX/lib_tunnel.sh"
        if kiln_stop_tunnel "$(server_port)"; then
            echo " stopped cloudflared: the tunnel that was up is closed"
            kiln_hooks stop
        fi
        ;;
    clean)    exec "$UNIX/cleanup.sh" ;;
    path)     shift; exec "$UNIX/kiln_path.sh" "$@" ;;
    help|-h|--help) usage ;;
    *)  echo "kiln: unknown command '$CMD'" >&2; usage; exit 1 ;;
esac
