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
    for _q in ${V_QUANTS}; do
        if [ -f "./models/${V_PREFIX}-${_q}${V_SPLIT:-}.gguf" ]; then
            MODEL="./models/${V_PREFIX}-${_q}${V_SPLIT:-}.gguf"
            QUANT="$_q"
            break
        fi
    done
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
    if [ -z "$MTP" ] && [ -f "./models/$_f" ]; then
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
    if [ -z "$MMPROJ" ] && [ -f "./models/$_f" ]; then
        MMPROJ="./models/$_f"
    fi
done

# ── context ─────────────────────────────────────────────────
REC_SAME=1
REC_FAMILY=""
REC_QUANT=""
REC_CTX=0
TIER_LABEL=""

if [ -n "$_sel_py" ] && [ -f "$_sel_entry" ] && [ -f "$MODEL" ]; then
    kiln_read_kv CTX TIER_LABEL REC_SAME REC_FAMILY REC_QUANT REC_CTX \
        < <("$_sel_py" "$_sel_entry" hardware --size-model "$MODEL" \
                --mtp "$MTP" --mmproj "$MMPROJ" 2>/dev/null || true)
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
    # The help is read whole, not piped into grep -q: grep quits at the
    # first match, and llama-server's SIGPIPE for the rest of its help
    # then fails the pipeline under pipefail, which turns MTP off with
    # no word about why. A smaller pipe buffer makes that likely.
    local bin_help="" mtp_ok=0
    local spec_type="${V_SPEC_TYPE:-draft-mtp}" draft="${V_DRAFT_NAME:-MTP}"
    if [ -n "$MTP" ]; then
        bin_help="$("$bin" --help 2>&1 || true)"
        case "$bin_help" in *"$spec_type"*) mtp_ok=1 ;; esac
    fi
    if [ "$mtp_ok" = 1 ]; then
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
    elif [ "$spec_type" = draft-mtp ]; then
        echo "MTP speculative decoding: off (no MTP head for this build)"
    else
        echo "$draft speculative decoding: off (no $draft drafter for this build)"
    fi
    if [ -n "$MMPROJ" ]; then
        EXTRA+=(--mmproj "$MMPROJ")
        echo "Vision: enabled"
    fi
}

unset _sel_dir _sel_root _sel_py _q _f
