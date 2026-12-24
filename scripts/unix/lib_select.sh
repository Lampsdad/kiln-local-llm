# shellcheck shell=bash
# ============================================================
#  Resolve what to load and how big to size it.
#
#  Sourced by start.sh
#  AFTER lib_variants.sh, which supplies V_PREFIX / V_QUANTS /
#  V_MTP_FILES / V_MMPROJ_FILES.
#
#  Sets:
#    MODEL      path to the weights that will be loaded
#    MODEL_EMPTY  1 when that file, or a part of it, is empty
#    MTP        path to the draft model (an MTP head; Muse
#               Glimmer's DFlash drafter), or empty
#    MMPROJ     path to the vision projector, or empty
#    FIT_ARGS   array: either (--ctx-size N) or (--fit on)
#    CTX        the context that was computed, or 0
#
#  and defines kiln_model_args, which the start scripts call once
#  they know their binary.
#
#  Why this exists: the three start scripts each carried their own
#  copy of this preamble, hardcoded to UD-Q5_K_XL and one MTP
#  filename. Three copies meant three places to forget when a quant
#  was added, and all three assumed the 32 GB card this repo was
#  tuned on.
#
#  On --fit vs an explicit --ctx-size: llama.cpp's --fit on sizes
#  the window against free VRAM at load time and does it well. It
#  is kept as the fallback, and it is still what runs when Python
#  or nvidia-smi is unavailable. But it cannot know that this repo
#  wants ONE slot at a large window rather than a merely safe one,
#  and on Apple Silicon it sees the whole unified pool rather than
#  what Metal will actually hand a single process. Where
#  hardware.py can compute a number, that number is used.
# ============================================================

_sel_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_sel_root="$(cd "$_sel_dir/../.." && pwd)"
# KILN_PY, not `command -v python3` -- see lib_python.sh for why.
. "$_sel_dir/lib_python.sh"
_sel_py="$KILN_PY"
_sel_entry="$_sel_root/kiln/__main__.py"

# kiln_whole FILE: neither it nor, when it is part 1 of several, any
# other part is empty, as a full disk or an interrupted copy leaves one.
# llama-server cannot load that.
kiln_whole() {
    local part
    for part in ${1/-00001-of-/-?????-of-}; do
        [ -s "$part" ] || return 1
    done
}

MODEL=""
MTP=""
MMPROJ=""
CTX=0
FIT_ARGS=()

# ── weights ─────────────────────────────────────────────────
# An explicit QUANT wins. Otherwise take the best one present, in
# registry order -- V_QUANTS is ordered best quality first, so the
# first hit is the one you would have chosen by hand. V_SPLIT names
# part 1 of a quant published in parts; llama-server finds the rest.
if [ -n "${QUANT:-}" ]; then
    MODEL="./models/${V_PREFIX}-${QUANT}${V_SPLIT:-}.gguf"
else
    _empty=""
    for _q in ${V_QUANTS}; do
        _f="./models/${V_PREFIX}-${_q}${V_SPLIT:-}.gguf"
        [ -f "$_f" ] || continue
        # An empty one only when there is no other, for start.sh to name.
        if kiln_whole "$_f"; then MODEL="$_f"; QUANT="$_q"; break; fi
        echo "  [WARN] skipping $_f: it is empty (0 bytes)"
        _empty="${_empty:-$_q}"
    done
    if [ -z "$MODEL" ] && [ -n "$_empty" ]; then
        QUANT="$_empty"
        MODEL="./models/${V_PREFIX}-${QUANT}${V_SPLIT:-}.gguf"
    fi
    # Nothing on disk: name the historical default so the
    # "not found" message below points somewhere real.
    if [ -z "$MODEL" ]; then
        case "$V_ID" in
            9b|4b) QUANT="Q5_K_M" ;;
            *)     QUANT="UD-Q5_K_XL" ;;
        esac
        # Or the family's smallest, when it has no such quant (Inkling).
        if [ -n "${V_QUANTS}" ]; then
            case " ${V_QUANTS} " in
                *" $QUANT "*) ;;
                *) QUANT="${V_QUANTS##* }" ;;
            esac
        fi
        MODEL="./models/${V_PREFIX}-${QUANT}${V_SPLIT:-}.gguf"
    fi
fi

MODEL_EMPTY=""
if [ -f "$MODEL" ] && ! kiln_whole "$MODEL"; then MODEL_EMPTY=1; fi

# ── MTP head and vision projector ───────────────────────────
# The family lists its own, best precision first; kiln get
# downloads whichever the card had room for. Families without
# them list nothing. V_MTP_FILES holds the family's draft model
# whatever its kind: V_SPEC_TYPE says how llama.cpp runs it and
# V_DRAFT_NAME what to call it (MTP, or DFlash for Muse Glimmer).
#
# These are plain ifs rather than `[ -f x ] && VAR=y`: under
# set -e a failing test makes the list non-zero and aborts the
# script, which is how a missing mmproj used to kill start_mac.sh
# before it printed anything.
for _f in ${V_MTP_FILES:-}; do
    if [ -z "$MTP" ] && [ -s "./models/$_f" ]; then
        MTP="./models/$_f"
    fi
done
# --no-mtp (kiln.sh sets KILN_NO_MTP=1) trades the draft head for
# context: cleared here, before sizing, so the VRAM it would have used
# becomes KV cache. Generation is roughly half as fast without it.
if [ "${KILN_NO_MTP:-0}" = "1" ]; then
    MTP=""
fi
for _f in ${V_MMPROJ_FILES:-}; do
    if [ -z "$MMPROJ" ] && [ -s "./models/$_f" ]; then
        MMPROJ="./models/$_f"
    fi
done

# ── context ─────────────────────────────────────────────────
REC_SAME=1
REC_FAMILY=""
REC_QUANT=""
REC_CTX=0
TIER_LABEL=""
# Slots (kiln slots N) and the RAM the waiting conversations may use:
# kiln_slot_args, below.
SLOTS=1
SLOTS_SET=1
SLOTS_SUGGESTED=1
SESSION_CTX=0
CACHE_RAM=""
MIN_CTX=0

if [ -n "$_sel_py" ] && [ -f "$_sel_entry" ] && [ -f "$MODEL" ]; then
    kiln_read_kv CTX TIER_LABEL REC_SAME REC_FAMILY REC_QUANT REC_CTX \
                 SLOTS SLOTS_SET SLOTS_SUGGESTED SESSION_CTX CACHE_RAM MIN_CTX \
        < <("$_sel_py" "$_sel_entry" hardware --size-model "$MODEL" \
                --mtp "$MTP" --mmproj "$MMPROJ" || true)
fi
case "$SLOTS" in ''|*[!0-9]*) SLOTS=1 ;; esac
# One it could not read has been said by now, and each python this start
# runs from here would say it again.
if [ -n "${KILN_MIN_CTX:-}" ] && [ "${MIN_CTX:-0}" -gt 0 ]; then
    export KILN_MIN_CTX="$MIN_CTX"
fi

if [ "${CTX:-0}" -gt 0 ] 2>/dev/null; then
    FIT_ARGS=(--ctx-size "$CTX")
else
    # No GPU information, or no Python. llama.cpp sizes it itself.
    CTX=0
    FIT_ARGS=(--fit on)
fi

# ── say what was chosen, and what would have been ───────────
echo "  weights : $MODEL"
if [ -n "$TIER_LABEL" ]; then
    echo "  hardware: $TIER_LABEL"
fi
if [ "$CTX" -gt 0 ]; then
    echo "  context : $CTX  ($((CTX / 1024))K)"
else
    echo "  context : sized by llama.cpp (--fit on)"
fi
if [ -n "$MTP" ]; then
    printf '  %-8s: %s\n' "${V_DRAFT_NAME:-MTP}" "$(basename "$MTP")"
else
    printf '  %-8s: none\n' "${V_DRAFT_NAME:-MTP}"
fi
if [ -n "$MMPROJ" ]; then
    echo "  vision  : $(basename "$MMPROJ")"
fi

# What is on disk always wins -- re-picking behind the user's back
# would be worse than knowingly running the wrong file. Just say so.
if [ "$REC_SAME" = "0" ] && [ -n "$REC_QUANT" ]; then
    echo
    echo "  [note] on this GPU kiln would pick ${REC_FAMILY} ${REC_QUANT}"
    echo "         at $((REC_CTX / 1024))K context:  ./kiln.sh get ${REC_FAMILY}"
fi
# The warning start.bat prints, for any abliterated build.
if [ "${V_UNCENSORED:-0}" = "1" ]; then
    echo
    echo "  This build has had its refusal behaviour ablated. It answers"
    echo "  requests the stock model declines and has had no safety"
    echo "  evaluation. Keep the tunnel's API key to yourself."
fi
echo

# ── kiln_bin_help BINARY ────────────────────────────────────
# Reads the build's --help into KILN_BIN_HELP, once: what it can do
# is asked of the help, not guessed from its number.
#
# The help is read whole, not piped into grep -q: grep quits at the
# first match, and llama-server's SIGPIPE for the rest of its help
# then fails the pipeline under pipefail, which turns MTP off with
# no word about why. A smaller pipe buffer makes that likely.
KILN_BIN_HELP=""
kiln_bin_help() {
    if [ -z "$KILN_BIN_HELP" ]; then
        KILN_BIN_HELP="$("$1" --help 2>&1 || true)"
    fi
}

# ── kiln_model_args BINARY ──────────────────────────────────
# Fills EXTRA with the flags that depend on the family: sampling,
# reasoning and its effort, ubatch, the MTP head and the projector.
# Exits when the build is too old for the family at all.
#
# MTP speculative decoding merged into llama.cpp in b9180
# (2026-05-16). Older builds reject --spec-type draft-mtp, so
# probe for it rather than assuming. The same probe covers a
# family whose draft model is another kind (V_SPEC_TYPE).
kiln_model_args() {
    local bin="$1" build=0
    EXTRA=()
    if [ "${V_MIN_BUILD:-0}" -gt 0 ]; then
        if [ -n "$KILN_PY" ]; then
            build="$("$KILN_PY" "$_sel_entry" hardware --build "$bin" 2>/dev/null |
                     kiln_strip_cr | sed -n 's/^BUILD=//p' | head -1)"
        fi
        if [ "${build:-0}" -gt 0 ] && [ "$build" -lt "$V_MIN_BUILD" ]; then
            # kiln update keeps the old build in llama-bin-bNNNNN/, so
            # a bad new one does not cost the build that still runs Qwen.
            echo "ERROR: ${V_LABEL} needs llama.cpp b${V_MIN_BUILD} or newer;"
            echo "       this is b${build}. For the newest build:"
            echo "       kiln update"
            exit 1
        elif [ "${build:-0}" -eq 0 ]; then
            echo "[WARN] could not read the llama.cpp build. ${V_LABEL}"
            echo "       needs b${V_MIN_BUILD} or newer."
        fi
    fi

    # Word-split on purpose: the registry keeps these to plain flags.
    # shellcheck disable=SC2206
    EXTRA+=(${V_SAMPLING:---temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0})
    if [ -n "${V_REASONING:-}" ]; then
        EXTRA+=(--reasoning "$V_REASONING")
    fi
    # The template's default thinking level (Inkling: medium). A
    # request that sends reasoning_effort still gets its own.
    if [ -n "${V_EFFORT:-}" ]; then
        EXTRA+=(--reasoning-effort "$V_EFFORT")
        echo "Reasoning effort: $V_EFFORT (a request can ask for another)"
    fi
    # The context was sized for this ubatch (Inkling's compute buffer
    # grows with it). start.sh drops its own --ubatch-size when this
    # is set, so the flag appears once.
    if [ -n "${V_UBATCH:-}" ]; then
        EXTRA+=(--ubatch-size "$V_UBATCH")
    fi
    local bin_help="" mtp_ok=0
    local spec_type="${V_SPEC_TYPE:-draft-mtp}" draft="${V_DRAFT_NAME:-MTP}"
    if [ -n "$MTP" ]; then
        kiln_bin_help "$bin"
        bin_help="$KILN_BIN_HELP"
        case "$bin_help" in *"$spec_type"*) mtp_ok=1 ;; esac
    fi
    ACTIVE_MTP=""
    if [ "$mtp_ok" = 1 ]; then
        ACTIVE_MTP="$MTP"
        # Sampled drafts at their own n-max (Qwen3.8 27B on CUDA:
        # probabilistic, 4) where the build has the flag, b11368+.
        # Without it the family's plain n-max: the deeper one only
        # pays with sampled drafts.
        local spec_n="${V_SPEC_N:-3}" spec_mode=""
        if [ -n "${V_SPEC_SAMPLING:-}" ] && [ -n "${V_SPEC_SAMPLING_N:-}" ]; then
            case "$bin_help" in
                *--spec-draft-sampling*)
                    spec_n="$V_SPEC_SAMPLING_N"
                    spec_mode="$V_SPEC_SAMPLING" ;;
            esac
        fi
        EXTRA+=(--spec-type "$spec_type"
                --spec-draft-model "$MTP"
                --spec-draft-ngl 99
                --spec-draft-n-max "$spec_n")
        if [ -n "$spec_mode" ]; then
            EXTRA+=(--spec-draft-sampling "$spec_mode")
            echo "$draft speculative decoding: enabled ($spec_mode drafts, n-max $spec_n)"
        else
            echo "$draft speculative decoding: enabled"
        fi
    elif [ -n "$MTP" ] && [ "$spec_type" = draft-mtp ]; then
        echo "MTP speculative decoding: unavailable (need llama.cpp b9180+)"
    elif [ -n "$MTP" ]; then
        echo "$draft speculative decoding: unavailable (this llama.cpp has no $spec_type)"
    elif [ -z "${V_MTP_FILES:-}" ]; then
        echo "$draft speculative decoding: off (this model has none)"
    elif [ "${KILN_NO_MTP:-0}" = 1 ]; then
        echo "$draft speculative decoding: off (--no-mtp)"
    else
        echo "$draft speculative decoding: off (no $draft file in models/)"
        echo "  ./kiln.sh get $V_ID downloads it where the GPU has room."
    fi
    if [ -n "$MMPROJ" ]; then
        EXTRA+=(--mmproj "$MMPROJ")
        echo "Vision: enabled"
    fi
}

# ── kiln_slot_args BINARY ───────────────────────────────────
# Fills SLOT_ARGS: how many conversations the server holds at once,
# and how much system RAM the ones that are waiting may use. What was
# measured is in docs/NOTES.md ("Slots and the RAM cache").
#
# One slot unless `kiln slots N` says more. With more, --kv-unified
# has them share the one window --ctx-size opened, where plain
# --parallel N would cut it into N parts. A build without the flag
# starts with one slot and says so.
#
# SLOTS is what this start opens: as many as are wanted (SLOTS_SET:
# kiln slots, or two while the judge is on) and the window has room
# for (SLOTS_SUGGESTED), which kiln/core/hardware.py works out
# (slots_open). KILN_SLOTS=N opens N whatever the window.
#
# --slot-prompt-similarity 0.5: a request takes over a slot that
# already holds half of its prompt, and the one idle longest
# otherwise. llama.cpp's own is a tenth, which the system prompt a
# subagent shares with the conversation that started it can meet, and
# the subagent then takes that conversation's slot.
#
# --cache-ram: llama.cpp's own 8 GiB does not hold a long conversation
# and its subagents, and the one it throws out is read again from its
# first token. kiln/core/hardware.py sizes it from system RAM
# (cache_ram_mib); empty leaves llama.cpp's own.
kiln_slot_args() {
    local bin="$1" told=""
    SLOT_ARGS=(--parallel 1)
    if [ "$SLOTS" -gt 1 ]; then
        kiln_bin_help "$bin"
        case "$KILN_BIN_HELP" in
            *--kv-unified*)
                SLOT_ARGS=(--parallel "$SLOTS" --kv-unified
                           --slot-prompt-similarity 0.5)
                if [ "${SESSION_CTX:-0}" -gt 0 ] 2>/dev/null; then
                    told=" (a client is told $((SESSION_CTX / 1024))K)"
                fi
                echo "Slots: $SLOTS, sharing one window$told"
                # KILN_SLOTS. More conversations than the window has
                # room for make llama.cpp stop one and read it again.
                if [ "$SLOTS" -gt "${SLOTS_SUGGESTED:-1}" ] 2>/dev/null &&
                   [ "${CTX:-0}" -gt 0 ] 2>/dev/null; then
                    echo "[note] kiln suggests ${SLOTS_SUGGESTED} for a $((CTX / 1024))K window."
                fi ;;
            *)
                echo "[WARN] this llama.cpp cannot share one window between slots"
                echo "       (no --kv-unified), so the server starts with one."
                echo "       For the newest build: kiln update"
                SLOTS=1; SLOTS_SET=1 ;;
        esac
    fi
    # Fewer than were wanted: say why.
    if [ "${SLOTS_SET:-1}" -gt "$SLOTS" ] 2>/dev/null; then
        if [ "${CTX:-0}" -gt 0 ] 2>/dev/null; then
            echo "Slots: $SLOTS of the $SLOTS_SET wanted: this $((CTX / 1024))K window has room for $SLOTS"
        else
            echo "Slots: $SLOTS of the $SLOTS_SET wanted: kiln could not size this window"
        fi
    fi
    if [ -n "$CACHE_RAM" ]; then
        kiln_bin_help "$bin"
        case "$KILN_BIN_HELP" in
            *--cache-ram*) SLOT_ARGS+=(--cache-ram "$CACHE_RAM") ;;
        esac
    fi
}

unset _sel_dir _sel_root _sel_py _q _f _empty
