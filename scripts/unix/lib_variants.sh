# shellcheck shell=bash
# Sourced by the download / start scripts. Shell twin of
# lib_variants.bat.
#
#   VARIANT=ablit scripts/unix/start.sh linux
#   (./kiln.sh start ablit sets VARIANT and runs that)
#
# Sets: V_ID V_LABEL V_REPO V_PREFIX V_ALIAS V_UNCENSORED
#       V_THIRD_PARTY V_QUANTS V_SPLIT
#       V_MTP_FILES V_MMPROJ_FILES V_SPEC_N V_SPEC_SAMPLING
#       V_SPEC_SAMPLING_N V_SPEC_TYPE V_DRAFT_NAME V_SAMPLING
#       V_REASONING V_MIN_BUILD V_UBATCH V_EFFORT
#
# The registry itself lives in kiln/core/hardware.py, which is also
# what sizes the launch -- one file knows what a variant IS, so
# adding a family does not mean editing four scripts and hoping they
# agree. This asks it and parses KEY=VALUE.
#
# The base/ablit fallback below exists for one case: Python missing
# on a machine that already has the weights (someone copied the GGUFs
# in by hand). It covers the two original 27B variants only -- every
# other family (9b, 4b, Gemma 4, Inkling, Qwen4, Muse Glimmer) is
# Python-path only, because you cannot have downloaded it without
# Python in the first place.

_kiln_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# KILN_PY, not `command -v python3`: on Windows that resolves to
# the Store alias stub, which runs, prints nothing and exits 0.
. "$(dirname "${BASH_SOURCE[0]}")/lib_python.sh"
_kiln_py="$KILN_PY"

# ── what does "no VARIANT given" mean? ──────────────────────
# It depends on who is asking, so the caller says:
#
#   KILN_PICK=hw    download.sh -- nothing is on disk yet, so the
#                   right default is whatever this GPU is sized for
#   KILN_PICK=disk  start.sh    -- weights exist, so run the best
#                   family actually present rather than insisting
#                   on base and failing
#   unset           plain "base", the historical behaviour
#
# An explicit VARIANT= always wins over both.
if [ -z "${VARIANT:-}" ]; then
    case "${KILN_PICK:-}" in
        disk)
            # Best family first, so a machine holding several starts
            # the one you would have picked by hand. The order is
            # DISK_ORDER in hardware.py; the list below is the
            # no-Python fallback.
            if [ -n "$_kiln_py" ]; then
                VARIANT="$("$_kiln_py" "$_kiln_root/kiln/__main__.py" hardware \
                    --pick-on-disk 2>/dev/null | kiln_strip_cr |
                    sed -n 's/^VARIANT=//p' | head -1)"
            else
                for _cand in "Qwen3.8-27B:base" \
                             "Huihui-Qwen3.8-27B-abliterated:ablit" \
                             "Qwen3.8-9B:9b" "Qwen3.8-4B:4b"; do
                    _pfx="${_cand%%:*}"
                    # A literal glob test: compgen is bash-only but
                    # this file is already bash (BASH_SOURCE above).
                    if compgen -G "$_kiln_root/models/${_pfx}-*.gguf" >/dev/null; then
                        VARIANT="${_cand##*:}"
                        break
                    fi
                done
            fi
            ;;
    esac
    # Nothing on disk to start: the model kiln get would download here,
    # for start.sh to name.
    if [ -z "${VARIANT:-}" ] && [ -n "${KILN_PICK:-}" ] && [ -n "$_kiln_py" ]; then
        VARIANT="$("$_kiln_py" "$_kiln_root/kiln/__main__.py" hardware \
            --recommend 2>/dev/null | kiln_strip_cr |
            sed -n 's/^REC_FAMILY=//p' | head -1)"
    fi
    : "${VARIANT:=base}"
fi

V_ID=""; V_LABEL=""; V_REPO=""; V_PREFIX=""; V_ALIAS=""
V_UNCENSORED=0; V_THIRD_PARTY=0; V_QUANTS=""; V_SPLIT=""
V_MTP_FILES=""; V_MMPROJ_FILES=""; V_SPEC_N=3; V_SPEC_SAMPLING=""
V_SPEC_SAMPLING_N=""; V_SAMPLING=""; V_REASONING=""; V_MIN_BUILD=0
V_UBATCH=""; V_EFFORT=""
# The draft model's --spec-type and what to call it. Muse Glimmer's
# is a DFlash drafter; every other family's is an MTP head.
V_SPEC_TYPE="draft-mtp"; V_DRAFT_NAME="MTP"

if [ -n "$_kiln_py" ] && [ -f "$_kiln_root/kiln/__main__.py" ]; then
    # Only the keys named here are read (kiln_read_kv, lib_python.sh).
    kiln_read_kv V_ID V_LABEL V_REPO V_PREFIX V_ALIAS V_UNCENSORED \
        V_THIRD_PARTY V_QUANTS V_SPLIT V_MTP_FILES V_MMPROJ_FILES V_SPEC_N \
        V_SPEC_SAMPLING V_SPEC_SAMPLING_N V_SPEC_TYPE V_DRAFT_NAME \
        V_SAMPLING V_REASONING V_MIN_BUILD V_UBATCH V_EFFORT \
        < <("$_kiln_py" "$_kiln_root/kiln/__main__.py" hardware \
                --variant "${VARIANT:-base}" 2>/dev/null)
fi

if [ -z "$V_ID" ]; then
    # --- fallback: the two 27B variants, hardcoded ---------------
    # Why these two share their MTP head and vision projector:
    # huihui-ai's UD-* quants are re-ablations of the same
    # unsloth/Qwen3.8-27B-GGUF files, and the MTP and vision weights
    # are left unmodified by the ablation.
    case "${VARIANT:-base}" in
        base|stock)
            V_ID="base"
            V_LABEL="Qwen3.8-27B"
            V_REPO="unsloth/Qwen3.8-27B-GGUF"
            V_PREFIX="Qwen3.8-27B"
            V_ALIAS="qwen3.8-27b"
            V_UNCENSORED=0
            ;;
        ablit|abliterated)
            V_ID="ablit"
            V_LABEL="Qwen3.8-27B abliterated"
            V_REPO="huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF"
            V_PREFIX="Huihui-Qwen3.8-27B-abliterated"
            V_ALIAS="qwen3.8-27b-abliterated"
            V_UNCENSORED=1
            ;;
        *)
            if [ -z "$_kiln_py" ]; then
                echo "ERROR: without python3 on PATH kiln can start only base and ablit," >&2
                echo "       not '${VARIANT}'." >&2
                exit 1
            fi
            echo "ERROR: unknown VARIANT '${VARIANT}'." >&2
            echo "       Use qwen4-35b, qwen4-35b-ablit, base, ablit, 9b, 4b," >&2
            echo "       gemma-31b, gemma-26b, gemma-12b, gemma-e4b, inkling-mini," >&2
            echo "       inkling-mini-ablit or glimmer-30b." >&2
            echo "       (All but base and ablit need python3 on PATH.)" >&2
            exit 1
            ;;
    esac
    V_QUANTS="UD-Q8_K_XL Q8_0 UD-Q6_K_XL UD-Q5_K_XL UD-Q4_K_XL UD-IQ4_XS UD-Q3_K_XL UD-IQ3_S UD-IQ3_XXS UD-Q2_K_XL UD-IQ2_S"
    V_MTP_FILES="mtp-Qwen3.8-27B-Q8_0.gguf mtp-Qwen3.8-27B-Q4_0.gguf"
    V_MMPROJ_FILES="mmproj-F16.gguf mmproj-Qwen3.8-27B-Q8_0.gguf"
    V_SAMPLING="--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0"
fi

unset _kiln_root _kiln_py
