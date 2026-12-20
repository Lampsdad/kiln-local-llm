#!/usr/bin/env python3
"""
Size a launch to the machine actually present.

Everything in this repo was tuned on an RTX 5090 (32 GB) + Ryzen 9
9900X3D. Hardcoding those numbers means anyone on a 12/16/24 GB card
OOMs on the first run -- or, worse, silently downloads 21 GB of weights
that will never load. So derive the choice instead.

WHY THIS IS PYTHON AND NOT A .bat/.sh TWIN
------------------------------------------
The rest of the repo twins its libraries (lib_variants.bat /
lib_variants.sh) because they hold a dozen lines of data each. This
holds a model registry, a KV-cache model, and a search over both. Two
copies of that drift the first time a quant is added, and the failure
mode of drift here is an OOM on someone else's machine. Python is
already a hard dependency -- download.bat and download.sh both refuse
to run without it -- so this costs no new install.

Callers get KEY=VALUE lines and parse them the same way on both
platforms. If Python is somehow missing, callers fall back to
llama.cpp's own --fit on.

THE ARITHMETIC
--------------
Context sizing is arithmetic, not a lookup table. Qwen3.5-architecture
models interleave three GatedDeltaNet layers for every full-attention
layer (`full_attention_interval: 4`), and ONLY the full-attention
layers hold a KV cache -- the linear layers carry a small fixed
recurrent state instead. That is why the context windows here look
implausibly large next to a dense transformer of the same size.

    KV bytes/token = full_attn_layers x kv_heads x head_dim x 2 (K+V)
                     x 34/32   (q8_0: 34 bytes per 32-element block)

    27B: 16 x 4 x 256 x 2 = 32,768 elem -> 34,816 B/token
    9B : 8 x 4 x 256 x 2 = 16,384 elem -> 17,408 B/token
    4B : same attention shape as 9B     -> 17,408 B/token

All three numbers are read off the published config.json, not guessed:
num_hidden_layers / full_attention_interval gives the full-attention
count, and num_key_value_heads x head_dim gives the per-layer width.

Gemma 4 and Inkling 2 Mini get the same treatment with sliding-window
layers in place of the linear ones: only their global layers grow with
context, and the sliding-window cache is a fixed cost like the
recurrent state. The numbers are worked through above their registry
entries.

Usage:
    hardware.py --detect                 what is in this machine
    hardware.py --recommend              what to download and run on it
    hardware.py --size-model PATH [...]  context for a file already on disk
    hardware.py --table [gemma|inkling|qwen4]  the docs/models.md matrix
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
from collections import namedtuple

from kiln.core import config
from kiln.core.paths import MODELS_DIR, ROOT

MIB = 1024 * 1024

# ---------------------------------------------------------------
#  Fixed VRAM costs that do not scale with context length.
#  Measured on the 5090; they are the same allocations on any card.
# ---------------------------------------------------------------
COMPUTE_BUF_MIB = 2048   # at --ubatch-size 1024
DRIVER_RESERVE  = 1536   # desktop compositor / driver overhead

# Allocation is not exact: buffers fragment, the compute buffer grows
# with batch shape, and the driver's own footprint moves around. Aiming
# at 100% of the arithmetic budget reliably OOMs.
SAFETY = 0.85

# The context this repo is actually for: agentic coding in Cursor,
# which sends tens of thousands of tokens before the model writes a
# line. Quality is maximised SUBJECT TO clearing this bar, so the bar
# is what decides every trade below -- set it wrong and the search
# happily returns a better quant with a useless window.
#
# 96K is not arbitrary. It is the bar that reproduces the choice this
# repo hand-validated on a 32 GB card: UD-Q5_K_XL with the q8_0 MTP
# head and vision, at 112K. Lower it to 64K and UD-Q6_K_XL wins with
# the small MTP head, no vision and 64K -- a better model that is
# worse at the job. Raise it to 128K and nothing fits 32 GB at all.
#
# Override for a different job: KILN_MIN_CTX=32768 favours quality on
# short prompts, KILN_MIN_CTX=200000 favours window over everything.
MIN_CTX = int(os.environ.get("KILN_MIN_CTX", 98304))

# Round context down to whole blocks; llama.cpp pads to these anyway.
CTX_BLOCK = 4096


# ---------------------------------------------------------------
#  Model registry
#
#  Sizes are exact byte counts from the Hugging Face file listings,
#  read 2026-09-04. They drive the download menu, the free-space
#  check and every context number below, so they are recorded rather
#  than rounded.
#
#  Quant ladders are ordered best quality first. Every 27B name below
#  exists in BOTH the unsloth and the huihui-ai repo -- huihui
#  re-ablates unsloth's own UD quants, so the ladders line up. Names
#  present in only one repo (unsloth's UD-IQ1_*, huihui's UD-DW-*)
#  are deliberately left out so one ladder covers both variants.
# ---------------------------------------------------------------

# A file that rides along with the weights: an MTP draft head or a
# vision projector. `remote` is its name in the Hugging Face repo and
# `local` its name in models/. They differ where two publishers use
# one name for different files: unsloth calls both the Qwen and the
# Gemma projector mmproj-F16.gguf, and a download that finds a file of
# that name already present skips it.
Extra = namedtuple("Extra", "repo remote local bytes")


def _extra(repo, remote, nbytes, local=None):
    return Extra(repo, remote, local or remote, nbytes)


# MTP heads and the vision projector are 27B-only, and are shared by
# the stock and abliterated variants: huihui ablates the language
# layers and leaves these untouched.
QWEN_MTP_REPO = "ggml-org/Qwen3.8-27B-GGUF"
QWEN_MTP_HEADS = {
    # best first
    "q8_0": _extra(QWEN_MTP_REPO, "mtp-Qwen3.8-27B-Q8_0.gguf", 3164006688),
    "q4_0": _extra(QWEN_MTP_REPO, "mtp-Qwen3.8-27B-Q4_0.gguf", 1680271648),
}

QWEN_MMPROJ = {
    "f16":  _extra("unsloth/Qwen3.8-27B-GGUF", "mmproj-F16.gguf", 927607488),
    "q8_0": _extra(QWEN_MTP_REPO, "mmproj-Qwen3.8-27B-Q8_0.gguf", 629247008),
}

# Qwen's published thinking-mode values.
QWEN_SAMPLING = "--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0"

# Lowest quant index still worth serving, per family. Below this the
# model stops being good at the job rather than merely getting worse
# at it: the quality sweep in docs/models.md puts UD-IQ3_XXS as
# "noticeably weaker on agentic tool-calling", and tool-calling is
# most of what Cursor asks for. When a card cannot reach this floor,
# the right answer is a smaller model at a decent quant, not a 27B
# crushed into 2 bits -- which is what the distill families are for.

QUANTS_27B = [
    # (name, unsloth bytes, huihui bytes)
    ("UD-Q8_K_XL", 31457991680, 31457991680),
    ("Q8_0",       29047086048, 29047084320),
    ("UD-Q6_K_XL", 25299061664, 24826588064),
    ("UD-Q5_K_XL", 20876938144, 20673612704),
    ("UD-Q4_K_XL", 17559178144, 17378626464),
    ("UD-IQ4_XS",  14252845984, 14403496864),
    ("UD-Q3_K_XL", 13146393504, 13326125984),
    ("UD-IQ3_S",   12040883104, 11952901024),
    ("UD-IQ3_XXS", 10934860704, 11021122464),
    ("UD-Q2_K_XL",  9828981664, 10011909024),
    ("UD-IQ2_S",    8371970048,  8424398848),
]

QUANTS_DISTILL = [
    # (name, 9B bytes, 4B bytes)
    ("Q8_0",   9786060096, 4610579744),
    ("Q6_K",   7558901056, 3563027744),
    ("Q5_K_M", 6642543936, 3161425184),
    ("Q4_K_M", 5780090176, 2783446304),
]

# What every Qwen3.8 family shares; each entry below adds its own.
#
#   state_mib     VRAM that does not grow with context: here the
#                 GatedDeltaNet layers' fixed recurrent state
#   draft_mib     what the MTP head takes beyond its file: here its
#                 own small KV cache
#   draft_ctx_bytes  and per token of context, on top of kv_bytes
#   reasoning     the --reasoning value, or "" for the template's
#                 default, which for Qwen is to think
#   min_build     llama.cpp build below which start refuses. 0: Qwen
#                 runs on any build, and the MTP head is probed for
#                 separately (it needs b9180)
#   spec_sampling  --spec-draft-sampling for the MTP head, left out
#                 for llama.cpp's own (greedy drafts), and
#   spec_sampling_n_max  the n-max that goes with it. The start scripts
#                 pass both only when the build's --help lists the flag
#                 (b11368+), and spec_n_max without it
#   spec_type     the --spec-type its draft model is run as. Left out
#                 for draft-mtp, which every family but Muse Glimmer
#                 uses; the start scripts probe --help for it
#   effort_levels the reasoning_effort values its template takes, where
#                 a client must send those and no others (pi's levels
#                 are mapped onto them). Left out for a template that
#                 reads enable_thinking, and for Inkling, whose levels
#                 pi_agent.py holds
#   draft_name    what the start scripts call that draft model: left
#                 out for "MTP". A drafter of another kind still sits
#                 in mtp_heads, the one slot for a draft model, so
#                 kiln get fetches it and --no-mtp turns it off
_QWEN = {
    "group": "qwen",
    "uncensored": False,
    "draft_mib": 512,
    "draft_ctx_bytes": 0,
    "spec_n_max": 3,        # llama.cpp's default; matches the released head
    "sampling": QWEN_SAMPLING,
    "reasoning": "",
    "min_build": 0,
    "max_ctx": 262144,
    "mtp_heads": {},
    "mmproj": {},
}

# What the stock and abliterated 27B share: everything but the weights.
_QWEN27 = dict(_QWEN, **{
    "params": "27B",
    "fidelity": "qwen38-27b-bf16",
    "kv_bytes": 34816,      # 16 full-attn layers
    "state_mib": 160,       # 48 GatedDeltaNet layers, fixed state
    "mtp_heads": QWEN_MTP_HEADS,
    "mmproj": QWEN_MMPROJ,
    "min_quality": 5,       # UD-IQ4_XS; see MIN_QUALITY note above
})

# What the two distills share; see the note above the 9b entry.
_DISTILL = dict(_QWEN, **{
    "kv_bytes": 17408,      # 8 full-attn layers
    "state_mib": 64,        # 24 linear layers, narrower state
    "third_party": True,
    "min_quality": 3,       # Q4_K_M; the whole ladder is usable
})

# Draft sampling, for the stock 27B only. With --spec-draft-sampling
# probabilistic the MTP head samples its drafts and the server accepts
# them by rejection sampling, so the output keeps the model's own
# distribution. llama.cpp documents the flag for its DFlash and DSpark
# drafters and keeps greedy drafts and n-max 3 as the defaults; on the
# 5090 the measurements beat both (b12973, UD-Q5_K_XL, 112K plan,
# 2026-12-05/06). Against n-max 3 with greedy drafts, n-max 4 with
# sampled drafts ran chat 14-17% faster, a 32K-deep prompt x1.22 (11
# wins of 12) and a replayed tool-call session 12% faster. With the
# client asking for temperature 0, deep x1.07 (12 of 12) and replay
# +11%; at 0.3, deep x1.12 and replay -3%. n-max 4 with greedy drafts
# lost at depth (37% of drafts accepted), so the start scripts never
# pass 4 without the flag. Greedy output left no drafter's only at
# near-ties. At temperature 1, on a loaded-die prompt where a change
# of temperature from 1.0 to 1.1 shows plainly (p < 0.0001), sampled
# drafts moved the output by 7% of that, within noise (p 0.64; 1,200
# samples a setting, b13019). Tool calls, vision and a 106K-token
# needle passed. Measured on CUDA only, so other backends keep llama.cpp's
# defaults, and not on the abliterated build, which keeps them too.
MODELS = {
    "base": dict(_QWEN27, **{
        "label": "Qwen3.8-27B",
        "repo": "unsloth/Qwen3.8-27B-GGUF",
        "prefix": "Qwen3.8-27B",
        "alias": "qwen3.8-27b",
        "quants": [(n, a) for n, a, _ in QUANTS_27B],
        "spec_sampling": "probabilistic",
        "spec_sampling_n_max": 4,
        "non_cuda": {"spec_sampling": ""},
    }),
    "ablit": dict(_QWEN27, **{
        "label": "Qwen3.8-27B abliterated",
        "repo": "huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF",
        "prefix": "Huihui-Qwen3.8-27B-abliterated",
        "alias": "qwen3.8-27b-abliterated",
        "uncensored": True,
        "quants": [(n, b) for n, _, b in QUANTS_27B],
    }),
    # --- smaller families, for cards a 27B has no business on -------
    #
    # Qwen shipped no small dense sibling in the 3.8 family: the
    # official lineup is 27B, Flash-Next (180B MoE) and 2.4T-A95B.
    # These two are third-party distillations of Qwen3.8-2.4T-A95B
    # into the Qwen3.5-9B / -4B architectures by Empero, Apache-2.0.
    #
    # They are NOT the same model as the 27B and are marked
    # third_party so every surface that offers them says so. Both are
    # text-only: the GGUF repos ship no mmproj and no MTP head, so
    # vision and the speculative-decoding speedup are unavailable
    # regardless of card.
    "9b": dict(_DISTILL, **{
        "label": "Qwen3.8-9B distill",
        "repo": "empero-ai/Qwen3.8-9B-Distill-GGUF",
        "prefix": "Qwen3.8-9B",
        "alias": "qwen3.8-9b",
        "params": "9B",
        "quants": [(n, a) for n, a, _ in QUANTS_DISTILL],
    }),
    "4b": dict(_DISTILL, **{
        "label": "Qwen3.8-4B distill",
        "repo": "empero-ai/Qwen3.8-4B-Distill-GGUF",
        "prefix": "Qwen3.8-4B",
        "alias": "qwen3.8-4b",
        "params": "4B",
        "quants": [(n, b) for n, _, b in QUANTS_DISTILL],
    }),
}

# --- Gemma 4: opt-in ---------------------------------------------
#
# Google's open family, Apache-2.0, from unsloth's GGUF repos, which
# ship the UD quants, the vision projector and an MTP draft head side
# by side. kiln never picks these for you (they are in no
# FAMILY_ORDER); they run when named: kiln start gemma-26b.
#
# The architecture interleaves five sliding-window layers with one
# global layer. llama.cpp keeps the sliding layers' cache at window +
# ubatch cells whatever the context, so -- as with Qwen's DeltaNet
# state -- only the global layers grow with context. Per token:
#
#   KV       global layers x global KV heads x 512 head-dim x 2 (K+V)
#            x 34/32 (q8_0). Gemma's global layers share one projection
#            for K and V, but llama.cpp normalises and caches them
#            separately, so the 2 stays.
#   scratch  one global layer's K+V again at f16 (flash attention
#            dequantises it), plus the f16 mask: 2 bytes x 1024
#            ubatch. Qwen pays this too, but against its larger KV it
#            disappears into SAFETY; against Gemma's small one it is a
#            fifth to two-fifths of the bill, so it is counted.
#   kv_bytes = KV + scratch.  The MTP head attends over the same
#            context and pays the scratch again: draft_ctx_bytes.
#
#   state_mib = sliding layers x KV heads x 256 x 2 x
#               (window + 1024 ubatch) x 34/32
#
#            global x heads   KV     scratch  kv_bytes  sliding   state
#   31B      10 x 4         43,520   10,240    53,760   50 x 16   850 MiB
#   26B-A4B   5 x 2         10,880    6,144    17,024   25 x 8    213 MiB
#   12B       8 x 1          8,704    4,096    12,800   40 x 8    340 MiB
#   E4B       4 x 2          8,704    6,144    14,848   20 x 2     32 MiB
#            (E4B: 512 window; of 42 layers the last 18 reuse earlier
#            layers' cache)
#
# Read off each config.json (layer_types, num_global_key_value_heads,
# global_head_dim, sliding_window, num_kv_shared_layers), then checked
# on the 5090 at b11624 by loading each model at two contexts: per
# token the 31B took 53,792 B, the 12B 12,792-12,960 and the E4B
# 14,965, with the MTP head adding 4,059 per token on the 12B. The
# fixed costs came in under COMPUTE_BUF_MIB + state_mib by ~1.4 GB,
# which is margin, not error. The 26B was not loaded.
#
# The MTP heads are Google's "assistant" drafters (llama.cpp arch
# gemma4-assistant). They read the target's KV cache rather than
# keeping one: their fixed cost measured 4-163 MiB beyond the file.
#
# E4B's per-layer embedding table (256 x 42 layers x the 262K vocab)
# stays in system RAM, so that much of each file never reaches the
# GPU: host_bytes, per quant, from the GGUF headers.
#
# min_build: Gemma MTP landed in b9549, but the drafter (b10742),
# vision (b10798) and required-tool-call grammar (b11059) fixes came
# later. Tool calls are most of what Cursor sends.
GEMMA_SAMPLING = "--temp 1.0 --top-p 0.95 --top-k 64 --min-p 0.0"

# One ladder for every Gemma 4 size. The 26B-A4B's IQ4_XS is unsloth's
# UD-IQ4_XS; _gemma renames it.
GEMMA_QUANTS = [
    # (name, 31B, 26B-A4B, 12B, E4B bytes)
    ("UD-Q8_K_XL", 35020041152, 27636232928, 13637327680, 8711507072),
    ("Q8_0",       32635677632, 26859861728, 12669647680, 8192953472),
    ("UD-Q6_K_XL", 27521338304, 23295391456, 10685012800, 7457762432),
    ("UD-Q5_K_XL", 21890429888, 21217769184,  8606021440, 6656154752),
    ("UD-Q4_K_XL", 18822970304, 17010980576,  7366423360, 5126306944),
    ("IQ4_XS",     16372460480, 13597177568,  6375734080, 4715416704),
    ("UD-Q3_K_XL", 15380222912, 12907280096,  6022684480, 4588440704),
    ("UD-IQ3_XXS", 11837782976, 11416548832,  4639716160, 3717115008),
    ("UD-Q2_K_XL", 11774991296, 10546934240,  4661419840, 3757419648),
    ("UD-IQ2_M",   10752820160, 10014755296,  4213353280, 3545083008),
]

_GEMMA = {
    "group": "gemma",
    "uncensored": False,
    "draft_mib": 256,
    "spec_n_max": 4,        # unsloth's measured setting
    "sampling": GEMMA_SAMPLING,
    # Gemma 4 thinks only when asked; Qwen's template thinks by default.
    "reasoning": "on",
    "min_build": 11059,
    "min_quality": 5,       # IQ4_XS-class, as for the Qwen 27B
    "max_ctx": 262144,
}


def _gemma(stem, params, mtp_bytes, mmproj_bytes, column, rename={},
           **fields):
    """One Gemma 4 size from unsloth/<stem>-GGUF: its quants from
    `column` of GEMMA_QUANTS, the MTP head at the repo root (the Q8_0
    one) and the F16 projector, renamed so it cannot collide with
    Qwen's."""
    repo = "unsloth/%s-GGUF" % stem
    return dict(
        _GEMMA, label="Gemma 4 " + params, repo=repo, prefix=stem,
        alias="gemma-4-" + params.lower(), params=params,
        quants=[(rename.get(row[0], row[0]), row[column])
                for row in GEMMA_QUANTS],
        mtp_heads={"q8_0": _extra(repo, "mtp-%s.gguf" % stem, mtp_bytes)},
        mmproj={"f16": _extra(repo, "mmproj-F16.gguf", mmproj_bytes,
                              local="mmproj-%s-F16.gguf" % stem)},
        **fields)


MODELS.update({
    "gemma-31b": _gemma("gemma-4-31B-it", "31B", 514687104, 1198957024, 1,
                        kv_bytes=53760, draft_ctx_bytes=10240,
                        state_mib=850),
    "gemma-26b": _gemma("gemma-4-26B-A4B-it", "26B-A4B", 461766816,
                        1193058784, 2, rename={"IQ4_XS": "UD-IQ4_XS"},
                        kv_bytes=17024, draft_ctx_bytes=6144, state_mib=213),
    # unsloth spells this one in lower case, repo and files alike.
    "gemma-12b": _gemma("gemma-4-12b-it", "12B", 465109248, 175115840, 3,
                        kv_bytes=12800, draft_ctx_bytes=4096,
                        state_mib=340),
    # Offered, never suggested -- not even to someone running Gemma on
    # a card too small for the 12B, nor by the benchmark. It scores 42%
    # on Tau2 to the 31B's 77%, and tool calls are the job.
    "gemma-e4b": _gemma(
        "gemma-4-E4B-it", "E4B", 98653248, 990372672, 4, suggest=False,
        kv_bytes=14848, draft_ctx_bytes=6144, state_mib=32, max_ctx=131072,
        # The per-layer embedding table, at the precision each quant
        # stores it: Q8_0, Q5_K or Q4_K.
        host_bytes={
            "UD-Q8_K_XL": 2994733056, "Q8_0": 2994733056,
            "UD-Q6_K_XL": 2994733056, "UD-Q5_K_XL": 2994733056,
            "UD-Q4_K_XL": 1937768448, "IQ4_XS": 1937768448,
            "UD-Q3_K_XL": 1937768448, "UD-IQ3_XXS": 1585446912,
            "UD-Q2_K_XL": 1585446912, "UD-IQ2_M": 1585446912,
        }),
})

# --- Inkling 2 Mini: opt-in --------------------------------------
#
# Thinking Machines' open model (Apache-2.0, released 2026-11-20): a
# 26.4B mixture of experts with 3.4B active, 8 of 128 experts per
# token, and a vision tower. Opt-in like Gemma: in no FAMILY_ORDER,
# so it runs when named: kiln start inkling-mini.
#
# From ggml-org's repo, not unsloth's. unsloth's UD quants are written
# in the layout of unsloth's own llama.cpp fork (their GGUFs say
# general.architecture = inkling2), which upstream does not load;
# upstream merged its own layout, inkling2_loop, in #32694. Every
# llama.cpp kiln installs comes from ggml-org, so these are the files
# it can serve. ggml-org publishes Q8_0, an imatrix IQ4_NL and a BF16
# upcast of the NVFP4/MXFP8 checkpoint; the BF16 (52 GB) is left out,
# as Q8_0 is already near-lossless (KLD 0.003 against it).
#
# It is a looped transformer: of its 24 layers, 6-17 run three times
# per token, 48 layer evaluations in all, and each pass keeps its own
# KV cache. Five of every six layers are sliding-window (1,024
# tokens), so as with Gemma only the global ones grow with context:
# layers 5 and 23 once, 11 and 17 three times each, 8 in all.
#
#   kv_bytes = 8 global x 8 KV heads x 128 head-dim x 2 (K+V) x 34/32
#            = 17,408
#
# No flash-attention scratch is counted, unlike Gemma: what the
# compute buffer grows by per token is all in ubatch_ctx_bytes (below).
#
#   state_mib = 40 sliding x 8 x 128 x 2 x (1024 + 1024) x 34/32
#             = 170 MiB, plus the short-conv cache (48 x 3 x 2304 x
#             4 B, about 1 MiB), rounded up to 176
#
# Most of the cost used to be neither of those. The model has no RoPE:
# a learned relative-position bias carries the positions, and llama.cpp
# built it in full for every global layer, n_kv x ubatch x 24 heads in
# f32, twice over (the gather and its permuted copy). That made a
# compute buffer that grew with context AND with ubatch:
#
#   ubatch_ctx_bytes = 200 per token of context per ubatch row
#
# At ubatch 1024, the start scripts' own, that was 200 KB a token, and
# 256K of context would have needed 50 GB for it alone. So Inkling
# pinned ubatch 256, the largest that kept a 32 GB card well over
# MIN_CTX. On the 5090 at b12600, prefill of a 32K prompt ran 1,027 t/s
# at ubatch 256, 1,178 at 384 and 1,272 at 512 (1,192 / 1,548 / 1,623 at
# 16K for 256 / 512 / 1024); generation held at 71-74 t/s throughout.
# 512 left 80K, under the bar; 384 left 104K; 256 left 144K, a fifth
# slower to prefill than 512 for 40K more room than 384.
#
# KV and the SWA cache were read off the GGUF header
# (sliding_window_pattern, head_count_kv, key_length,
# loop.start/end/count), then measured on the 5090 at b12600 (CUDA
# 12.8) by loading IQ4_NL at 32K-128K and ubatch 128-512 and reading
# llama.cpp's buffers. KV took exactly 17,408 B a token and the SWA
# cache 113-134 MiB. The compute buffer took 198 B per context token
# per ubatch row, with under 200 MiB that does not grow with context,
# which COMPUTE_BUF_MIB covers. The CPU build measured 199.5. Weights
# on the GPU came to 16,330 MiB of the file's 16,811, and nvidia-smi
# showed 350-600 MiB more than llama.cpp's own total, which
# DRIVER_RESERVE covers. Only IQ4_NL was loaded; Q8_0 is arithmetic.
#
# llama.cpp #33063 ("Flash Attention with indexed bias", b12801) stopped
# building the bias on CUDA and HIP: flash attention reads it by index
# instead. Re-measured on the 5090 at b12973 (CUDA, WSL2), IQ4_NL with
# the BF16 projector and q8_0 KV, nvidia-smi load deltas in MiB:
#
#   context   ubatch 256      512      1024
#   147,456   21,130-21,500   21,445   22,070-22,236
#   262,144   -               24,152   25,048
#
# From 147,456 to 262,144 the load grew ~7,342 B a token more than the
# KV at ubatch 512 and ~9,088 at 1024; KV itself stayed 17,408. At 1024
# that is ~8.9 B a token per ubatch row, rounded up:
#
#   ubatch_ctx_bytes = 10   (at ubatch 1024)
#
# As with Qwen4, that is the slope at one ubatch, not a constant per
# row (at 512 it is ~14.3), so Inkling still pins its ubatch: 1024, the
# start scripts' own, passed anyway so the pairing stays plain.
#
# At 1024 a 32 GB card reaches the model's 262,144 with IQ4_NL and the
# BF16 projector. That plan was loaded: the whole card sat at 27.7 GB
# of 32.6 after a 226,169-token prompt with a password hidden in it,
# which it found; tool calls and vision passed. Against ubatch 256
# at the same context, prefill was 78% faster on an 8K prompt and 62%
# on 32K. On the 226K prompt, 512 and 1024 both ran ~1,390 t/s, bound
# by attention, so the gain is at short and medium prompts. Generation
# did not move: 112.7 / 109.5 / 107.3 t/s 32K deep at 256 / 512 / 1024,
# within noise. 24 GB now gets 104K, which is arithmetic, not measured.
#
# Every other backend still builds the bias: Metal on macOS, Vulkan
# (AMD) and the CPU. HIP has #33063 too, but is untested here, and kiln
# installs no HIP build. So "non_cuda" keeps 256 and 200 for all of
# them, and 144K on 32 GB; see set_backend below.
#
# No drafter. ggml-org ships no draft head; unsloth ships a DSpark
# drafter (see docs/NOTES.md). Until 2026-12 kiln ran llama.cpp's ngram-mod
# speculation, which drafts from text already in the context: it paid
# only where the answer repeats that text. Measured twice on the 5090
# against no drafter (b12973, 144K plan, 2026-12-05/06): a
# rewrite-this-code prompt ran 10-13% faster with it, but a replayed
# tool-call session ran 13% slower (7% of its drafts accepted), a
# 32K-deep prompt 6% slower (12 of 12) and chat 8-9% slower. With no
# drafter the output is the model's own by construction.
#
# Sampling: the checkpoint's generation_config.json sets temperature
# 1.0 and nothing else, i.e. no truncation, which is what unsloth
# recommends: top-p 1.0 and top-k 0 (off). The template thinks by
# default (reasoning_effort "high"), so --reasoning is left alone.
#
# effort: --reasoning-effort medium. On a coding prompt "high" thought
# 7,800-9,100 tokens (2-2.5 minutes) and "medium" 1,700-2,200 (40-50
# s). Of two answers each, both "high" passed 24 shared checks and one
# "medium" did; the other accepted the malformed "P3DT". A request's
# own reasoning_effort still wins (checked with /apply-template).
#
# min_build: b12942, on every backend. #32694 (b12600) is the first
# build that loads the model, and #33063 (b12801) the first that the
# CUDA sizing above holds for. b12942 also skips a decode slowdown in
# b12816-12941 (#33424).
INKLING_SAMPLING = "--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0"
INKLING_REPO = "ggml-org/Inkling-2-Mini-GGUF"

# What both Inkling builds share: everything but where the weights
# come from and what they are called.
_INKLING = {
    "group": "inkling",
    "params": "26B-A3B",
    "uncensored": False,
    "kv_bytes": 17408,
    # On CUDA. Every other backend still builds the bias in full.
    "ubatch": 1024,
    "ubatch_ctx_bytes": 10,
    "non_cuda": {"ubatch": 256, "ubatch_ctx_bytes": 200},
    "state_mib": 176,
    "max_ctx": 262144,
    "draft_mib": 0,
    "draft_ctx_bytes": 0,
    "spec_n_max": 3,
    "effort": "medium",
    "sampling": INKLING_SAMPLING,
    "reasoning": "",
    "min_build": 12942,
    "mtp_heads": {},
    # Already named for the model, so nothing collides.
    "mmproj": {
        "bf16": _extra(INKLING_REPO, "mmproj-Inkling-2-Mini-BF16.gguf",
                       641805984),
        "q8_0": _extra(INKLING_REPO, "mmproj-Inkling-2-Mini-Q8_0.gguf",
                       345910944),
    },
    "quants": [
        ("Q8_0",   27820099264),
        # 4-bit experts in layers 0-19, everything else Q8_0.
        ("IQ4_NL", 17627940768),
    ],
    "min_quality": 1,       # IQ4_NL; both are usable
}

# --- Inkling 2 Mini abliterated ----------------------------------
#
# mrfakename's directional ablation, chosen for the reason huihui-ai
# was for Qwen: its Q8_0 and IQ4_NL are ggml-org's own two files with
# the edit applied in place. Only the 34 edited tensors were
# requantized, each to its original type, and nothing else changed.
# So the byte sizes equal the stock ones (both builds take the quants
# in _INKLING), and read 2026-11-23 (repo commit 686fa05) the header
# of each matched ggml-org's: every metadata key, the chat template,
# and the whole tensor table (name, shape, type and offset). The
# arithmetic and launch flags above apply unchanged.
#
# The edit removes one refusal direction from the residual-stream
# writes: attn_output on layers 8-23 and the expert down-projections
# on 6-23, so it reaches every pass of the looped core. Layers 0-5,
# the router, the loop controllers, the embeddings and the vision
# projector are untouched. Its projectors are byte-identical to
# ggml-org's (same sha256), so both builds load the same two files
# from INKLING_REPO, and whichever build is fetched second downloads
# weights only.
#
# Publisher's own numbers, Q8_0, greedy, 100 held-out harmful
# prompts: refusals 100 -> 1 in chat and 76 -> 0 in think mode, with
# a first-token KL of 0.116 on harmless prompts. Nobody has measured
# its coding or tool calling. The repo's UD quants are left out: they
# keep the experts in NVFP4 and need llama.cpp #32704.
INKLING_ABLIT_REPO = "mrfakename/Inkling-2-Mini-abliterated-GGUF"

MODELS.update({
    "inkling-mini": dict(_INKLING, **{
        "label": "Inkling 2 Mini",
        "repo": INKLING_REPO,
        "prefix": "Inkling-2-Mini",
        "alias": "inkling-2-mini",
    }),
    # Its prefix starts with the stock one, so anything that finds a
    # family by file name must match the longer prefix first, as
    # family_of does, and never glob Inkling-2-Mini-*.
    "inkling-mini-ablit": dict(_INKLING, **{
        "label": "Inkling 2 Mini abliterated",
        "repo": INKLING_ABLIT_REPO,
        "prefix": "Inkling-2-Mini-abliterated",
        "alias": "inkling-2-mini-abliterated",
        "uncensored": True,
    }),
})

# --- Qwen4: kiln's pick on 32 GB and up --------------------------
#
# Qwen4-35B-A3B (Apache-2.0, released 2026-12-03): a 35B mixture of
# experts with 3B active, 8 of 256 experts plus a shared one, a 1-layer
# MTP head, vision, and a 1M native window. recommend() picks it first
# on CUDA wherever it clears the context bar (QWEN4_ORDER), which is
# 32 GB and up; below that, and off CUDA, Qwen3.8 is the pick.
#
# From ggml-org's repo, as reconverted on 2026-12-04: Q8_0 and Q4_K,
# without an imatrix, the n-gram table at IQ4_NL, the small non-expert
# tensors at Q8_0, and each quant in three parts (metadata; experts and
# the n-gram table; the rest), hence "split". The first conversion, now
# ggml-org/Qwen4-35B-A3B-GGUF-old (Q8_0, Q6_K, an imatrix Q4_K_M, one
# file each), was measured first. The cache and compute figures below
# are the same on both. unsloth's UD quants are in parts too, but in
# subfolders, which kiln does not fetch. bartowski's are single files
# down to IQ1_M, what a 24 GB card would need, but have no MTP head.
# Q4_K puts 19,861 MiB on the GPU before any context.
#
# Of its 40 layers, 30 are Gated DeltaNet (fixed recurrent state) and
# 10 are Qwen Sparse Attention: 2 KV heads x 256, each query reading at
# most 2,048 tokens picked by an indexer. Only those 10 keep a cache,
# and in full, one cell per token, plus the indexer's keys (128 wide,
# raw and pooled 4:1), both in the --cache-type-k type:
#
#   kv_bytes = 10 x 2 x 256 x 2 (K+V) x 34/32 = 10,880
#            + 10 x 128 x 2 (raw + pooled) x 34/32 = 2,720
#            = 13,600
#
# The n-gram table (per_layer_token_embd, 160M rows x 128) is 11.5 GB
# at IQ4_NL but never reaches the GPU: llama.cpp maps it and reads rows
# on demand (--lazy-mode auto, for tensors over 4 GiB). So it is
# host_bytes, and costs neither VRAM nor much resident RAM: the first
# 8K prompt brought about 200 MiB of the files back into the page
# cache. Evicting them left no lasting slowdown (docs/NOTES.md).
#
# The compute buffer grows with context, from the indexer's scores
# over every cached token: 4,003 B per token at ubatch 512, 5,837 at
# 1024 (3,030 at 256, by one point). Not linear in ubatch, so Qwen4
# pins ubatch 512 and the per-row figure is that slope over 512,
# rounded up:
#
#   ubatch_ctx_bytes = 8   (4,096 B a token at ubatch 512)
#
# 512 costs no prefill: llama-bench pp8192 ran 3,731 t/s at 512 and
# 3,474 at 1024 (b12973).
#
# The MTP head keeps its own cache for its one QSA layer, in f16 (kiln
# passes no draft cache type): 2,048 B a token plus 512 for its
# indexer. Its compute buffer grows 1,937 B a token at ubatch 512.
#
#   draft_ctx_bytes = 2,560 + 2,048 = 4,608
#   draft_mib       = 128   (52 MiB of compute that does not grow,
#                            7 MiB of recurrent snapshots)
#
# Its file counts in full though 515 MiB of it (token_embd) stays in
# RAM, which is margin.
#
# Measured on the 5090 at b12973 (CUDA 13.5, WSL), Q4_K, MiB:
#
#   context ubatch extras        weights  KV+idx  compute  smi delta
#   32K     512    -              19,861     425      192     21,152
#   512K    512    -              19,861   6,800    2,072     29,352
#   128K    512    MTP q8 + mm    +1,388     +320     +295     25,776
#   512K    512    MTP q8 + mm    +1,388   +1,280   +1,021     30,967
#
# On the first conversion's Q4_K_M (20,628 MiB of weights), the same
# loads gave the same cache and compute, plus: compute 571 at 128K,
# 850 at 128K with ubatch 1024, 3,039 at 512K with 1024, and 424 at
# 128K with 256.
#
# The recurrent state was 63 MiB, 70 with the MTP head. The projector
# adds its 586 MiB file and a 248 MiB compute buffer, which the slack
# in COMPUTE_BUF_MIB (192 MiB used of 2,048) covers.
#
# Cross-check: kiln's own 32 GB plan, Q4_K with the q8_0 head and the
# Q8_0 projector at 228K (233,472), loaded at a 27,903 MiB delta
# (28,273 in nvidia-smi) on the 32,607 MiB card. A second load of it,
# 28,494, sat at 28,788 after a 186K-token prompt.
#
# spec_n_max 2, not llama.cpp's 3: unsloth's setting for a 5090, and
# what the measurements favour. In four blocks on the 5090 (2026-12-05
# and -06) n-max 2 was at or above 3 each time: a 32K-deep prompt
# x1.11 (a noisy block), x1.076, x1.023 and x1.03, a replayed
# tool-call session up to 2.5% faster, and no VRAM to tell apart. At
# temperature 1 both match no drafter on a coarse digit test (two
# blocks pooled; docs/NOTES.md); tool calls, vision and a 191K-token needle passed at 2. Measured on CUDA
# only: other backends keep 3, as does the abliterated build, which
# was measured at 3.
#
# Sampling: Qwen's thinking-mode values, as for Qwen3.8. The template
# thinks by default (reasoning_effort "high") and knows xhigh, high,
# low and off; llama-server answers 400 to "medium", "minimal" or
# "max". kiln leaves the default; see docs/NOTES.md for the timings.
#
# min_build: b13005. #33626 (b12969) is the first build that loads it;
# #33702 (b13004) and #33778 (b13005) fix the MTP head, which drafts
# better for it (#33778: 66.8% -> 73.2% accepted on code edits; the
# output is unchanged). b13019 ran Qwen3.8 and Inkling exactly as
# b12973 did (2026-12-06), so the shared build can move.
QWEN4_REPO = "ggml-org/Qwen4-35B-A3B-GGUF"

# What both Qwen4 builds share: everything but the weights. The MTP
# heads and the projector are ggml-org's, for both: the ablation below
# leaves the MTP layer and the vision tower untouched.
_QWEN4 = {
    "group": "qwen4",
    "params": "35B-A3B",
    "uncensored": False,
    "kv_bytes": 13600,
    "ubatch": 512,
    "ubatch_ctx_bytes": 8,
    "state_mib": 72,
    "max_ctx": 1048576,
    "draft_mib": 128,
    "draft_ctx_bytes": 4608,
    "spec_n_max": 2,
    "non_cuda": {"spec_n_max": 3},
    "sampling": QWEN_SAMPLING,
    "reasoning": "",
    "min_build": 13005,
    "fidelity": "qwen4-bf16",
    "mtp_heads": {
        "q8_0": _extra(QWEN4_REPO, "mtp-Qwen4-35B-A3B-Q8_0.gguf",
                       2006806176),
        "q4_0": _extra(QWEN4_REPO, "mtp-Qwen4-35B-A3B-Q4_0.gguf",
                       1087188640),
    },
    "mmproj": {
        "q8_0": _extra(QWEN4_REPO, "mmproj-Qwen4-35B-A3B-Q8_0.gguf",
                       614194208),
    },
}

# --- Qwen4-35B-A3B abliterated ------------------------------------
#
# OpenUncensored's directional ablation, as their own GGUFs. Of the
# ~130 uncensored Qwen4 repos two days after release, it is the one
# with a method and an evaluation to check (read 2026-12-05):
#
# - The edit: per layer, a rank-2 basis B for the refusal directions
#   of thinking on and off (they differ, cosine ~0.3), applied to the
#   residual writers of layers 8-33 as W' = W - 1.5 B B^T W, in float32,
#   rounded once to BF16. The n-gram table, router, gated-residual
#   mixers, MTP layer, vision tower and layers 0-7 and 34-39 are
#   untouched. The 78 edited tensors' B and strength are published
#   (edit.safetensors), so the edit can be checked and re-applied.
# - Their numbers, on these files with llama.cpp b12973, 100 held-out
#   harmful prompts, two judges: refusals 97 -> 1 (thinking off) and
#   99 -> 0 (on) at Q4_K_M, 2 / 3 at Q8_0. MMLU (300 questions) 70.0%
#   at both quants against 71.3% for BF16 on vLLM, which they call
#   unchanged (p > 0.6). Nobody has measured its coding or tool calls.
#
# Their files are single GGUFs with the MTP layer and the projector
# split off, the arrangement kiln already runs for stock Qwen4. So
# this build loads ggml-org's heads and projector: one download serves
# both builds, as huihui's ablation shares ggml-org's Qwen3.8 head.
# Their own head and projector files are the same weights, converted
# separately. bartowski requantized this model with an imatrix down to
# IQ1_M, but builds the MTP layer into the weights at Q4_0, which kiln
# has no path for, and nobody measured refusals on those files.
#
# Their converter was b12973; nothing between #33626 (b12969) and it
# touches Qwen4's weights, and the head fixes after it are in the
# runtime, so min_build carries over.
#
# Q4_K_M differs from ggml-org's Q4_K in more than the edit: experts
# Q4_K with some Q6_K, the attention and other small tensors at Q4_K
# and Q6_K rather than Q8_0, and an imatrix (from the stock model).
# The n-gram table is Q5_0 (14.1 GB on disk, host_bytes) rather than
# IQ4_NL, and Q6_K and Q8_0 keep it at Q8_0 (21.8 GB). On the GPU,
# Q4_K_M is 20,912 MiB to Q4_K's 20,387. Q6_K (27,894 MiB) and Q8_0
# (35,912) are for 48 GB cards.
QWEN4_ABLIT_REPO = "OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF"

MODELS.update({
    "qwen4-35b": dict(_QWEN4, **{
        "label": "Qwen4-35B-A3B",
        "repo": QWEN4_REPO,
        "prefix": "Qwen4-35B-A3B",
        "alias": "qwen4-35b-a3b",
        # Each quant is three files: metadata, then the experts and the
        # n-gram table, then everything else.
        "split": 3,
        # The n-gram embedding table, per_layer_token_embd, read from
        # disk on demand: IQ4_NL in both quants.
        "host_bytes": {"Q8_0": 11520258048, "Q4_K": 11520258048},
        # All parts together.
        "quants": [
            ("Q8_0", 49003965856),
            ("Q4_K", 32897838496),
        ],
        "min_quality": 1,       # Q4_K; both are usable
    }),
    # Its prefix starts with the stock one, so anything that finds a
    # family by file name must match the longer prefix first, as
    # family_of does, and never glob Qwen4-35B-A3B-* alone.
    "qwen4-35b-ablit": dict(_QWEN4, **{
        "label": "Qwen4-35B-A3B abliterated",
        "repo": QWEN4_ABLIT_REPO,
        "prefix": "Qwen4-35B-A3B-Uncensored",
        "alias": "qwen4-35b-a3b-abliterated",
        "uncensored": True,
        # Measured at 3, the llama.cpp default; 2 was not tried here.
        "spec_n_max": 3,
        # per_layer_token_embd: Q8_0 in Q8_0 and Q6_K, Q5_0 in Q4_K_M.
        "host_bytes": {"Q8_0": 21760487424, "Q6_K": 21760487424,
                       "Q4_K_M": 14080315392},
        "quants": [
            ("Q8_0",   59402710592),
            ("Q6_K",   51009596992),
            ("Q4_K_M", 36007915296),
        ],
        "min_quality": 2,       # Q4_K_M; all three are usable
    }),
})

# --- Muse Glimmer 1.5: opt-in --------------------------------------
#
# Meta Superintelligence Labs' open model (Apache-2.0, released
# 2026-12-18): a dense 30B with a 1.8B perception encoder for images
# and video, a 1M native window, and a 2.8B DFlash-2 drafter. Opt-in
# like Gemma and Inkling: in no FAMILY_ORDER, so it runs when named:
# kiln start glimmer-30b.
#
# From Meta's own GGUF repo, which holds one quant and what goes with
# it. Meta trained the model for 4 bits (quantization-aware
# distillation) and stores those INT4 weights as Q4_K, losslessly by
# the file's own description: each trained scale covers 256 weights and
# is repeated across Q4_K's 32-weight blocks. Meta reports 2.0% average
# accuracy lost against BF16 for it, and about 3% more for a 4-bit file
# requantized from the dequantized weights. The projector (Q4_1 and
# Q8_0 mixed) and the drafter (Q4_K) are the ones trained and
# quantized beside it. Read 2026-12-18. Elsewhere: ggml-org has BF16,
# Q8_0 and a Q4_K_M quantized from BF16 (19.2 GB, with the embeddings
# and attention at Q8_0); unsloth's UD-Q4_K_XL is this same INT4 file
# under another name, in a repo still uploading that day; bartowski
# has an imatrix ladder down to IQ2_XXS without the trained 4-bit
# weights. A family is one repo, so Q8_0 for 48 GB cards is not offered
# yet.
#
# Of its 52 layers every fourth is global and the other 39 are
# sliding-window (2,048 tokens), 2 KV heads x 128 each. As with Gemma
# only the global ones grow with context:
#
#   kv_bytes = 13 global x 2 KV heads x 128 x 2 (K+V) x 34/32 = 7,072
#
#   state_mib = 39 sliding x 2 x 128 x 2 x (2048 + 1024 ubatch) x 34/32
#             = 62 MiB, plus 4 MiB of rotation buffers, rounded up to 72
#
# The compute buffer grows with context as well, 3,072 B a token at
# ubatch 1024, so the family pins that ubatch (the start scripts' own)
# and counts the slope per row, as Inkling and Qwen4 do:
#
#   ubatch_ctx_bytes = 3   (at ubatch 1024; not measured at another)
#
# The token embedding (202,048 x 6,656 at Q4_K, 721 MiB) stays in
# system RAM: host_bytes.
#
# Measured on the 5090 at b13489 (CUDA 13.5, WSL), ubatch 1024, q8_0
# cache, MiB, llama.cpp's own buffers and the nvidia-smi load delta:
#
#   context    extras      weights  global KV  window KV  compute  smi delta
#   65,536     -            14,226        442         62      446     15,747
#   262,144    -            14,226      1,768         62      884     17,511
#   1,048,576  -            14,226      7,072         62    3,188     25,119
#   65,536     drafter+mm   +1,784        442     62 + 60     932     20,449
#   262,144    drafter+mm   +1,784      1,768     62 + 60     932     21,767
#   1,048,576  drafter+mm   +1,784      7,072     62 + 60   3,188     29,337
#
# The cache took exactly 7,072 B a token. The compute buffer is
# 116 MiB + 3,072 B a token from 262K up, and 446 MiB at 65K, where
# something else sets its floor; COMPUTE_BUF_MIB covers both.
#
# The drafter reads the target's hidden states and keeps no cache that
# grows: only its own 5 layers' window, 60 MiB in f16 (kiln passes no
# draft cache type). It shares the target's compute buffer (#34202) and
# raises its floor to 932 MiB, under what the target takes from about
# 280K on. So draft_ctx_bytes is 0, and draft_mib 128 covers the
# window. With the projector too (its 1,587 MiB file and a 262 MiB
# compute buffer of its own), the load came to about 520 MiB more than
# those parts sum to, at every context, which the slack in
# COMPUTE_BUF_MIB covers.
#
# Cross-check: kiln's own 32 GB plan, Q4_K with the drafter and the
# projector at 960K (983,040), loaded at a 28,706 MiB delta, 29,980 in
# nvidia-smi on the 32,607 MiB card, and sat at 30,444 after a
# 239K-token prompt with a password hidden in it, which it found.
# Tool calls (one, two in a turn, and with tool_choice required) and
# vision passed on that load. Through kiln start itself the card read
# 30,523 to 30,661 MiB after loading, and 30,738 after a 921K-token
# prompt (read at 1,514 t/s, ten minutes), whose password it found too.
# 24 GB gets 268K by the same arithmetic, which was not loaded.
#
# The drafter: llama.cpp runs it as --spec-type draft-dflash2 (the
# file names itself a DFlash2 drafter; draft-dflash loads it too, and
# ran the same within noise). It writes blocks of 16, so n-max is 15,
# Meta's setting. On a write-this-function prompt, 1,500 tokens out,
# three runs each: 85.6 to 85.8 t/s without it, 170 to 186 with it,
# and 165 to 186 at the 960K plan. A tool-call turn ran 213 to 448
# t/s. About 3.3 of each block's 15 tokens are kept on code, which the
# log's draft acceptance reports as 15%: for this drafter that figure
# is low when it is working. Prefill ran 4,213 t/s on a 48K prompt and
# 2,690 t/s over the 239K one. Greedy drafts, llama.cpp's default: the
# sampled kind was not tried. Measured on CUDA only.
#
# Sampling: the model card's and generation_config.json's values. The
# template thinks by default at its highest level (reasoning_effort
# "xhigh"), which Meta recommends for coding and agents, so --reasoning
# and the effort are left alone. A request may send low, medium, high
# or xhigh; llama-server answers 400 to "minimal" or "max".
#
# min_build: b13489, the release cut at the merge of #35153, which
# added this model's projector ("muse-glimmer-1.5"). The language
# model alone loads on older builds, as Muse Glimmer 1.0 does, but
# nothing here was run on one.
GLIMMER_SAMPLING = "--temp 1.0 --top-p 0.95 --top-k 64 --min-p 0.0"
GLIMMER_REPO = "meta-models/Muse-Glimmer-1.5-30B-GGUF"

MODELS.update({
    "glimmer-30b": {
        "group": "glimmer",
        "label": "Muse Glimmer 1.5 30B",
        "repo": GLIMMER_REPO,
        # Meta's names carry the scheme: ...-30B-INT4-Q4_K.gguf.
        "prefix": "Muse-Glimmer-1.5-30B-INT4",
        "alias": "muse-glimmer-1.5-30b",
        "params": "30B",
        "uncensored": False,
        "kv_bytes": 7072,
        "ubatch": 1024,
        "ubatch_ctx_bytes": 3,
        "state_mib": 72,
        "max_ctx": 1048576,
        "draft_mib": 128,
        "draft_ctx_bytes": 0,
        "spec_type": "draft-dflash2",
        "draft_name": "DFlash",
        "spec_n_max": 15,
        "sampling": GLIMMER_SAMPLING,
        "reasoning": "",
        # No "off": the template thinks at every level, and ignores
        # enable_thinking.
        "effort_levels": ("low", "medium", "high", "xhigh"),
        "min_build": 13489,
        # token_embd, which llama.cpp keeps in system RAM.
        "host_bytes": {"Q4_K": 756467712},
        # The DFlash-2 drafter, in the slot for a draft model.
        "mtp_heads": {
            "q4_k": _extra(GLIMMER_REPO,
                           "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
                           1883980192),
        },
        "mmproj": {
            "q4_1": _extra(GLIMMER_REPO,
                           "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf",
                           1664293760),
        },
        "quants": [
            ("Q4_K", 15686273440),
        ],
        "min_quality": 0,       # the one quant
    },
})

# Derived rather than written down twice: a family has MTP or vision
# exactly when it lists a head or a projector to load.
for _fam in MODELS.values():
    _fam["mtp"] = bool(_fam["mtp_heads"])
    _fam["vision"] = bool(_fam["mmproj"])


# ---------------------------------------------------------------
#  Backend
#
#  A family's compute buffer can depend on llama.cpp's backend, and
#  kiln's speed settings were measured on CUDA only. An entry holds the
#  CUDA values, and "non_cuda" what every other backend gets instead:
#  Inkling's sizing, and llama.cpp's own defaults where kiln departs
#  from them (Qwen3.8's draft sampling, Qwen4's n-max). See the entries.
#
#  Decided without a subprocess, since --variant runs on every start:
#
#    1. KILN_BACKEND: "cuda" is CUDA, anything else is not.
#    2. A hypothetical card (--vram, --table) is CUDA. The README
#       tables and the tests describe NVIDIA cards.
#    3. macOS is not: Metal, or the CPU on an Intel Mac.
#    4. Then the build in llama-bin/, when this OS's llama-server is
#       there: CUDA if it ships ggml's CUDA backend. nvidia-smi alone
#       is not enough: the Unix installer fetches Vulkan or the CPU
#       build when it cannot read the driver's CUDA version, or the
#       driver is older than every CUDA build. A CUDA build linked
#       statically counts as not CUDA, the safe direction.
#    5. With nothing installed yet, nvidia-smi on PATH, which is when
#       the installers fetch the CUDA build.
#
#  Applied at import, so control.py and opencode.py, which size windows
#  without main(), agree with what kiln start opens. main() applies it
#  again for a hypothetical card.
# ---------------------------------------------------------------

LLAMA_BIN = os.path.join(ROOT, "llama-bin")


def installed_build_is_cuda():
    """True or False for the llama.cpp build in llama-bin/, or None when
    this OS's llama-server is not there."""
    if sys.platform == "win32":
        server, cuda_lib = "llama-server.exe", "ggml-cuda.dll"
    else:
        server, cuda_lib = "llama-server", "libggml-cuda.so"
    if not os.path.isfile(os.path.join(LLAMA_BIN, server)):
        return None
    return os.path.isfile(os.path.join(LLAMA_BIN, cuda_lib))


def backend_is_cuda(hypothetical=False):
    env = os.environ.get("KILN_BACKEND", "").strip().lower()
    if env:
        return env == "cuda"
    if hypothetical:
        return True
    if sys.platform == "darwin":
        return False
    installed = installed_build_is_cuda()
    if installed is not None:
        return installed
    return shutil.which("nvidia-smi") is not None


# The CUDA values each "non_cuda" replaces, so set_backend goes both ways.
_CUDA_SIZING = {fid: {k: fam[k] for k in fam["non_cuda"]}
                for fid, fam in MODELS.items() if fam.get("non_cuda")}


def set_backend(cuda):
    """Set every family up for CUDA (True) or any other backend (False)."""
    global ON_CUDA
    ON_CUDA = cuda
    for fid, cuda_values in _CUDA_SIZING.items():
        MODELS[fid].update(cuda_values if cuda else MODELS[fid]["non_cuda"])


set_backend(backend_is_cuda())

# Qwen4 leads every list kiln prints: the TUI, the status boards,
# OpenCode and pi follow the registry's order. The others keep theirs.
for _fid in [f for f in MODELS if MODELS[f]["group"] != "qwen4"]:
    MODELS[_fid] = MODELS.pop(_fid)

# Order families are tried in: best first. Only these, and Qwen4
# before them (see recommend), are ever picked for you.
FAMILY_ORDER = ["base", "9b", "4b"]

# Which families a sibling may be suggested from. Running a family
# that cannot clear the bar on this card gets the best sibling that
# can, rather than a jump to a different model line. E4B is left out
# on purpose; see its entry. The abliterated builds are left out as
# ablit is from FAMILY_ORDER: whether to run one is the user's choice.
GEMMA_ORDER = ["gemma-31b", "gemma-26b", "gemma-12b"]
INKLING_ORDER = ["inkling-mini"]
QWEN4_ORDER = ["qwen4-35b"]
GLIMMER_ORDER = ["glimmer-30b"]
SIBLINGS = {"qwen": FAMILY_ORDER, "gemma": GEMMA_ORDER,
            "inkling": INKLING_ORDER, "qwen4": QWEN4_ORDER,
            "glimmer": GLIMMER_ORDER}

# The family `kiln start` runs when none is named and several are on
# disk: best first, so it is the one you would have picked by hand.
# Qwen4 first, then Qwen3.8. Gemma, Inkling and Muse Glimmer are
# opt-in, so each runs on its own only when it is all there is.
DISK_ORDER = ["qwen4-35b", "qwen4-35b-ablit",
              "base", "ablit", "9b", "4b",
              "gemma-31b", "gemma-26b", "gemma-12b", "gemma-e4b",
              "inkling-mini", "inkling-mini-ablit",
              "glimmer-30b"]

# How capable each model is, for kiln tui's Models list. Two published
# scales, both Artificial Analysis's, read and not estimated: each
# model's own page at https://artificialanalysis.ai/models/ and the
# table at /models/open-source/small, on 2026-12-18 and again, every
# figure here, on 2026-12-19. Each model at its highest-scoring effort
# level, and the full-precision model: what a quant costs is the
# planner's business (min_quality).
#
# INTELLIGENCE_INDEX is what the list shows: the Artificial Analysis
# Intelligence Index v5.1, 0 to 100, a weighted average of nine
# evaluations. It is the number people know, and what Artificial
# Analysis calls its main measure, but it had scored only three of
# these models: a model without all nine evaluations has no score.
#
# PROGRESS_INDEX is what the list is ordered by (control.ranked), and
# what it shows, marked "PI", for a model the 0-100 index has not
# scored: the Artificial Analysis Progress Index v1, the one index
# found that rates eight of these on one scale. It fixes its scale by
# two models: o3-mini (high) is 220 and GPT-5.5 (xhigh) is 320. It is
# an estimate from whichever evaluations a model has, with no interval
# published, so a few points between two models (Qwen4, Inkling 2 Mini
# and Qwen3.8-27B are within 7) is not a difference to lean on. The
# three models both indexes rate are in the same order on each.
#
# kiln tui says all this (tui_app.EXPLAIN, with the date), and so does
# docs/reference.md. To update: read both tables again and change the
# numbers and the date, in all three places.
PROGRESS_INDEX = {
    "glimmer-30b": 324,
    "qwen4-35b": 305,
    "inkling-mini": 300,
    "base": 298,
    "gemma-31b": 253,
    "gemma-26b": 243,
    "gemma-12b": 232,
    "gemma-e4b": 187,
}
INTELLIGENCE_INDEX = {
    "glimmer-30b": 31,
    "qwen4-35b": 24,
    "inkling-mini": 19,
}
# An abliterated build is its model with one behaviour taken out, and
# nobody rates it on its own: it is listed with the model it came from.
RATED_AS = {"qwen4-35b-ablit": "qwen4-35b", "ablit": "base",
            "inkling-mini-ablit": "inkling-mini"}
# No index lists these. Their maker's card gives MMLU and GSM8K only,
# which are not this scale, so they are listed after the rated models
# and say so. A new family goes in one of the three (test_hardware).
UNRATED = ("9b", "4b")


def progress_index(family):
    """The family's Progress Index (PROGRESS_INDEX), or None where
    nobody has rated it."""
    return PROGRESS_INDEX.get(RATED_AS.get(family, family))


def intelligence_index(family):
    """The family's 0-100 Intelligence Index (INTELLIGENCE_INDEX), or
    None where it has not been scored on it."""
    return INTELLIGENCE_INDEX.get(RATED_AS.get(family, family))


# Named consumer tiers. Purely cosmetic -- nothing branches on the
# name, it just gives the user something to match against the README
# and the hardware reports. The recommendation itself is computed.
TIERS = [
    (46000, "48GB",  "48 GB (A6000 / 6000 Ada / L40S)"),
    (30000, "32GB",  "32 GB (RTX 5090)"),
    (22000, "24GB",  "24 GB (3090 / 4090 / 7900 XTX)"),
    (15000, "16GB",  "16 GB (4060 Ti 16G / 5060 Ti 16G / 9070 XT)"),
    (11000, "12GB",  "12 GB (3060 12G / 5070)"),
    (7000,  "8GB",   "8 GB (3070 / 4060)"),
    (0,     "small", "under 8 GB"),
]


def mib(nbytes):
    """Bytes to MiB, rounded, as the old PowerShell sizer did with
    [int](Length/1MB) -- this repo's numbers were validated with that
    rounding and there is no reason to shift them now."""
    return int(round(nbytes / MIB))


def tier_for(vram_mib):
    for floor, tid, label in TIERS:
        if vram_mib >= floor:
            return tid, label
    return "small", "under 8 GB"


# ---------------------------------------------------------------
#  Detection
# ---------------------------------------------------------------

def _run(cmd):
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout


def detect_gpu():
    """(vram_mib, name, vendor). vram_mib 0 means 'no idea', which is
    a different situation from 'too small' and gets different advice."""
    # NVIDIA. Multi-GPU: llama.cpp defaults to the largest single
    # device, so that is what gets budgeted -- not the sum.
    out = _run(["nvidia-smi", "--query-gpu=memory.total,name",
                "--format=csv,noheader,nounits"])
    if out:
        best, name = 0, ""
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and parts[0].isdigit():
                if int(parts[0]) > best:
                    best, name = int(parts[0]), parts[1]
        if best:
            return best, name, "nvidia"

    # AMD via ROCm. rocm-smi's --showmeminfo prints bytes.
    out = _run(["rocm-smi", "--showmeminfo", "vram", "--csv"])
    if out:
        best = 0
        for m in re.finditer(r"(\d{9,})", out):
            best = max(best, int(m.group(1)))
        if best:
            return mib(best), "AMD GPU (ROCm)", "amd"

    # Apple Silicon: unified memory. Metal will not hand the whole
    # machine to one process -- recommendedMaxWorkingSetSize is
    # ~75% of RAM on Apple Silicon -- so budget that, not total RAM.
    # Intel Macs are not unified: llama.cpp's macOS x64 build has no
    # Metal, so the model runs on the CPU out of RAM. Half of RAM is
    # budgeted for it, leaving the rest to macOS. Apple Silicon is told
    # apart with hw.optional.arm64, not platform.machine(), which says
    # x86_64 for Python running under Rosetta on Apple Silicon.
    if sys.platform == "darwin":
        out = _run(["sysctl", "-n", "hw.memsize"])
        if out and out.strip().isdigit():
            total = mib(int(out.strip()))
            brand = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
            arm = _run(["sysctl", "-n", "hw.optional.arm64"])
            if not arm or arm.strip() != "1":
                name = (brand or "").strip() or "Intel Mac"
                return int(total * 0.5), name + " (CPU only, no Metal)", "cpu"
            name = "Apple Silicon (unified memory)"
            if brand:
                name = brand.strip() + " (unified memory)"
            return int(total * 0.75), name, "apple"

    return 0, "", "unknown"


# What the card is doing, for kiln tui's Activity dashboard, as
# nvidia-smi names it and as gpu_now() hands it back.
GPU_NOW = (("utilization.gpu", "util"), ("memory.used", "used_mib"),
           ("memory.total", "total_mib"), ("power.draw", "watts"),
           ("temperature.gpu", "temp"))


def gpu_now(timeout=2):
    """The NVIDIA card's load right now, from one nvidia-smi query: a
    dict with whichever of util (%), used_mib, total_mib, watts and temp
    (C) it reports. {} when the query failed or timed out, None with no
    nvidia-smi here (no NVIDIA card, or a Mac): there is nothing to ask
    again. Polled every few seconds, so without a console window of its
    own on Windows, and never longer than timeout."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, "--query-gpu=" + ",".join(q for q, _ in GPU_NOW),
             "--format=csv,noheader,nounits"],
            stdin=subprocess.DEVNULL, capture_output=True, text=True,
            errors="replace", timeout=timeout,
            creationflags=0x08000000 if os.name == "nt" else 0)
    except (OSError, subprocess.SubprocessError):
        return {}
    return parse_gpu_now(out.stdout) if out.returncode == 0 else {}


def parse_gpu_now(text):
    """gpu_now's dict from nvidia-smi's CSV. A field the card does not
    report ([N/A], [Not Supported]) is left out. With several cards, the
    one detect_gpu sizes for: the most memory, the first of equals."""
    best = {}
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != len(GPU_NOW):
            continue
        got = {}
        for (_, key), raw in zip(GPU_NOW, parts):
            try:
                got[key] = float(raw)
            except ValueError:
                pass
        if got and (not best or got.get("total_mib", 0) > best.get("total_mib", 0)):
            best = got
    return best


# Peak memory bandwidth (decimal GB/s) for identifiable configurations.
# Match the complete device name so an unknown laptop, Ti or Max variant
# never inherits a different chip's bandwidth.
BANDWIDTH_GBS = {
    "RTX 5090 Laptop": 896, "RTX 5080 Laptop": 896, "RTX 5070 Ti Laptop": 672,
    "RTX 5070 Laptop": 384, "RTX 5060 Laptop": 384, "RTX 5050 Laptop": 384,
    "RTX 4090 Laptop": 576, "RTX 4080 Laptop": 432, "RTX 4070 Laptop": 256,
    "RTX 4060 Laptop": 256,
    "RTX PRO 6000 Blackwell Workstation Edition": 1792, "RTX 6000 Ada Generation": 960,
    "RTX A6000": 768, "RTX 5090": 1792, "RTX 5080": 960, "RTX 5070 Ti": 896,
    "RTX 5070": 672, "RTX 5060 Ti": 448, "RTX 5060": 448, "RTX 5050": 320,
    "RTX 4090": 1008, "RTX 4080 SUPER": 736, "RTX 4080": 717,
    "RTX 4070 Ti SUPER": 672, "RTX 4070 Ti": 504, "RTX 4070 SUPER": 504,
    "RTX 4060 Ti": 288, "RTX 4060": 272, "RTX 3090 Ti": 1008, "RTX 3090": 936,
    "RTX 3080 Ti": 912, "RTX 3070 Ti": 608, "RTX 3070": 448,
    "A100-PCIE-80GB": 1935, "A100-SXM4-80GB": 2039, "A100-SXM4-40GB": 1555,
    "L40S": 864, "L4": 300,
    "M1 Ultra": 800, "M2 Ultra": 800, "M3 Ultra": 819,
    "M1 Max": 400, "M2 Max": 400, "M1 Pro": 200, "M2 Pro": 200,
    "M3 Pro": 150, "M4 Pro": 273, "M5 Pro": 307,
    "M1": 68, "M2": 100, "M3": 100, "M4": 120,
}


def memory_bandwidth(name):
    """Peak GB/s from the GPU name, or zero for an unknown configuration."""
    chip = re.sub(r"^(NVIDIA (?:GeForce )?|Apple )", "", name or "")
    chip = re.sub(r" (?:GPU|\(unified memory\))$", "", chip)
    if chip in ("M3 Max", "M4 Max"):
        cores = (_run(["sysctl", "-n", "hw.physicalcpu"]) or "").strip()
        widths = {"14": 300, "16": 400} if chip == "M3 Max" else {"14": 410, "16": 546}
        return widths.get(cores, 0)
    return BANDWIDTH_GBS.get(chip, 0)


def detect_cores():
    """Physical cores. SMT siblings are not extra cores: with every
    layer on the GPU the CPU only feeds batches, so counting them
    adds contention rather than throughput."""
    if sys.platform == "darwin":
        out = _run(["sysctl", "-n", "hw.physicalcpu"])
        if out and out.strip().isdigit():
            return int(out.strip())
    elif sys.platform.startswith("linux"):
        try:
            with open("/proc/cpuinfo") as fh:
                text = fh.read()
            # Distinct (physical id, core id) pairs = physical cores.
            ids, phys, core = set(), None, None
            for line in text.splitlines():
                if line.startswith("physical id"):
                    phys = line.split(":")[1].strip()
                elif line.startswith("core id"):
                    core = line.split(":")[1].strip()
                    if phys is not None:
                        ids.add((phys, core))
            if ids:
                return len(ids)
        except OSError:
            pass
    elif os.name == "nt":
        # Asked of kernel32 directly. Get-CimInstance through PowerShell
        # gave the same number but took 1.3 s, on every start and status.
        cores = _windows_cores()
        if cores:
            return cores

    # Fall back to half the logical count rather than the whole of it.
    logical = os.cpu_count() or 2
    return max(1, logical // 2)


def detect_ram_mib():
    if sys.platform == "darwin":
        out = _run(["sysctl", "-n", "hw.memsize"])
        if out and out.strip().isdigit():
            return mib(int(out.strip()))
    elif sys.platform.startswith("linux"):
        try:
            with open("/proc/meminfo") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        return int(line.split()[1]) // 1024
        except OSError:
            pass
    elif os.name == "nt":
        total = _windows_ram_bytes()
        if total:
            return mib(total)
    return 0


def _windows_cores():
    """Physical cores from GetLogicalProcessorInformationEx, or 0 when
    it will not say. It returns one record per core across every
    processor group, so a machine past 64 logical processors counts in
    full."""
    try:
        import ctypes
        import struct
        from ctypes import wintypes
        # A handle of our own: argtypes set on the shared ctypes.windll
        # one would change the call for everything else in the process.
        kernel32 = ctypes.WinDLL("kernel32")
        info = kernel32.GetLogicalProcessorInformationEx
        info.argtypes = [ctypes.c_int, ctypes.c_void_p,
                         ctypes.POINTER(wintypes.DWORD)]
        info.restype = wintypes.BOOL
        core = 0   # RelationProcessorCore
        size = wintypes.DWORD(0)
        # Without a buffer the call fails, but it says how big one to pass.
        info(core, None, ctypes.byref(size))
        if not size.value:
            return 0
        buf = ctypes.create_string_buffer(size.value)
        if not info(core, buf, ctypes.byref(size)):
            return 0
        # The records vary in length. Each starts with two DWORDs, its
        # relationship and its own size, which is the step to the next.
        raw, count, off = buf.raw[:size.value], 0, 0
        while off + 8 <= len(raw):
            relation, step = struct.unpack_from("<II", raw, off)
            if not step:
                break
            if relation == core:
                count += 1
            off += step
        return count
    except Exception:  # noqa: BLE001 -- the caller falls back to an estimate
        return 0


def _windows_ram_bytes():
    """Total physical memory from GlobalMemoryStatusEx, or 0 when it will
    not say. The same figure as Win32_ComputerSystem.TotalPhysicalMemory."""
    try:
        import ctypes
        from ctypes import wintypes

        class MemoryStatusEx(ctypes.Structure):
            _fields_ = [("dwLength", wintypes.DWORD),
                        ("dwMemoryLoad", wintypes.DWORD),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        status = MemoryStatusEx()
        # The call refuses a structure whose length is not filled in.
        status.dwLength = ctypes.sizeof(status)
        kernel32 = ctypes.WinDLL("kernel32")
        if kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.ullTotalPhys
    except Exception:  # noqa: BLE001 -- 0 is "no idea", which callers handle
        pass
    return 0


def detect_free_disk_mib(path="."):
    try:
        return int(shutil.disk_usage(path).free / MIB)
    except OSError:
        return 0


# ---------------------------------------------------------------
#  Sizing
# ---------------------------------------------------------------

def context_for(vram_mib, weights_mib, kv_bytes, state_mib,
                mtp_mib=0, mmproj_mib=0, max_ctx=262144, draft_mib=512,
                draft_ctx_bytes=0):
    """Largest context that fits, or 0 if the fixed costs alone
    exceed VRAM. Same arithmetic the 5090 was validated against."""
    if vram_mib <= 0 or weights_mib <= 0:
        return 0
    free = (vram_mib - DRIVER_RESERVE - weights_mib - mtp_mib - mmproj_mib
            - COMPUTE_BUF_MIB - state_mib
            - (draft_mib if mtp_mib else 0))
    if free <= 0:
        return 0
    per_token = kv_bytes + (draft_ctx_bytes if mtp_mib else 0)
    ctx = int((free * SAFETY * MIB) / per_token)
    ctx = (ctx // CTX_BLOCK) * CTX_BLOCK
    return min(ctx, max_ctx)


def ctx_bytes(fam):
    """What one token of context costs a family: its KV cache, plus
    whatever its compute buffer grows by per token at the ubatch it
    launches with. Only Inkling has the second; see its entry."""
    return fam["kv_bytes"] + (fam.get("ubatch") or 0) * fam.get(
        "ubatch_ctx_bytes", 0)


def fam_context(fam, vram_mib, weights_mib, mtp_mib=0, mmproj_mib=0,
                max_ctx=None):
    """context_for with a family's own per-token and fixed costs."""
    return context_for(vram_mib, weights_mib, ctx_bytes(fam),
                       fam["state_mib"], mtp_mib, mmproj_mib,
                       min(fam["max_ctx"], max_ctx or fam["max_ctx"]),
                       fam["draft_mib"], fam["draft_ctx_bytes"])


# ---------------------------------------------------------------
#  Slots: conversations at once, and where the others wait
# ---------------------------------------------------------------
# `kiln start` gives the server one slot unless `kiln slots N` says
# more (config.slots). With more, the start scripts pass
#
#     --parallel N --kv-unified --slot-prompt-similarity 0.5
#
# so the slots share the one window --ctx-size opened: nothing is cut
# into N parts, and a conversation that runs alone has all of it. What
# was measured, on the RTX 5090 at b13494, is in docs/NOTES.md ("Slots
# and the RAM cache"); the numbers below come from there.
#
# SLOT_MIB: the VRAM a slot past the first costs. Four shared slots
# loaded 205 MiB (Qwen4-35B-A3B) and 276 MiB (Muse Glimmer) over one, so
# 70 to 90 each. Taken off the card before the window is sized.
SLOT_MIB = 96
# SLOT_CTX: the tokens counted for each conversation beside the main
# one. A subagent's own conversation was 12K to 25K tokens in the
# OpenCode sessions looked at; this leaves it room to grow.
SLOT_CTX = 32768
# The most slots kiln suggests: as far as was measured, and what
# llama.cpp opens by itself with --parallel -1. Each slot adds less
# than the one before, because one GPU writes for several conversations
# little faster in all than for one.
SLOTS_SUGGESTED = 4
# llama.cpp keeps a conversation that has lost its slot in system RAM,
# up to --cache-ram, and throws the oldest out first: the main
# conversation, while its subagents work. Its own 8192 MiB did not hold
# Muse Glimmer's 100K main conversation and four subagents of 12K: it
# was read again, 28 s of an 83 s run, where with 22006 MiB it came
# back in 1.2 s and the run took 61 s (one slot). A 380K conversation
# took 151 s to read again. The cost is system RAM, and the cache
# fills: after six minutes of that the server held 25 to 31 GB, against
# 12 GB at llama.cpp's limit. 24576 is the most kiln asks for: more has
# not been tried, and nothing here needed it.
CACHE_RAM_LLAMA = 8192
CACHE_RAM_MAX = 24576
CACHE_RAM_SPARE = 4096


def slots_for(ctx):
    """The slots kiln suggests for a window of ctx tokens: one for the
    main conversation, which keeps the window kiln sizes for (MIN_CTX),
    and one for each SLOT_CTX there is beside it, SLOTS_SUGGESTED at
    most. One when the window has no room to share.

    Shared slots that hold more than the window make llama.cpp pause a
    request and read it again later: 150K and four 25K conversations in
    Qwen4's 233K window took 190 s on four slots, and 98 s taking turns
    on one. So a small window is better left whole."""
    if ctx <= 0:
        return 1
    return max(1, min(SLOTS_SUGGESTED, 1 + (ctx - MIN_CTX) // SLOT_CTX))


def slots_wanted():
    """The most slots a start opens: what `kiln slots N` saved, or more
    where a running feature needs them (Feature.min_slots: the judge
    takes two, so a tool call it is asked about need not wait behind a
    reply), or KILN_SLOTS for one start."""
    from kiln.core import features
    return config.slots_forced() or max(config.slots(),
                                        features.min_slots())


def slots_open(whole):
    """The slots a start opens for a model whose window, opened with one
    slot, is `whole` tokens: as many as slots_wanted and no more than
    the window has room for (slots_for), so that one setting suits a
    model with a small window too. KILN_SLOTS is for one start, and is
    taken as it is."""
    return config.slots_forced() or min(slots_wanted(), slots_for(whole))


def session_ctx(ctx, slots):
    """The window a client is told one conversation has, when slots
    share ctx tokens: the whole of it less SLOT_CTX for each other slot,
    so a main conversation that fills its share leaves the subagents
    theirs. Never under half, which only a window too small to share
    comes to. With one slot it is the window."""
    if slots <= 1 or ctx <= 0:
        return ctx
    return max(ctx - (slots - 1) * SLOT_CTX, ctx // 2)


def cache_ram_mib(ram_mib=None, on_card=True):
    """What `kiln start` passes as --cache-ram, in MiB, or 0 to leave
    llama.cpp's own 8 GiB: half of system RAM less CACHE_RAM_SPARE for
    everything else, CACHE_RAM_MAX at most. It is a limit, used as
    conversations are put away, and not taken at the start.

    0 too where that is no more than llama.cpp's, where RAM cannot be
    read, and where the model's weights may live in the same memory:
    on macOS, and with on_card false, which is a start whose window
    kiln could not size for a card. KILN_CACHE_RAM sets it outright
    (0: llama.cpp's own)."""
    env = os.environ.get("KILN_CACHE_RAM", "").strip()
    if env:
        try:
            return max(0, int(env))
        except ValueError:
            pass
    if sys.platform == "darwin" or not on_card:
        return 0
    if ram_mib is None:
        ram_mib = detect_ram_mib()
    want = min(ram_mib // 2 - CACHE_RAM_SPARE, CACHE_RAM_MAX)
    return want if want > CACHE_RAM_LLAMA else 0


def gpu_mib(fam, quant, nbytes):
    """MiB of a weights file that ends up on the GPU: all of it, except
    what the family keeps in system RAM (E4B's per-layer embeddings)."""
    return mib(nbytes - fam.get("host_bytes", {}).get(quant, 0))


# A quant published in parts (llama.cpp's gguf-split) is named
# PREFIX-QUANT-00001-of-00003.gguf and so on. llama-server is given the
# first part and finds the others by that pattern, so the files in
# models/ keep exactly the names they were published under. "split"
# in a family's entry is how many parts each of its quants has.
SPLIT_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")


def split_suffix(fam):
    """What follows the quant in the name llama-server is given:
    "-00001-of-00003" for a three-part quant, "" for a single file."""
    n = fam.get("split", 1)
    return "-%05d-of-%05d" % (1, n) if n > 1 else ""


def weights_file(fam, quant):
    """The weights file llama-server is given: the only one, or part 1."""
    return "%s-%s%s.gguf" % (fam["prefix"], quant, split_suffix(fam))


def weights_files(fam, quant):
    """Every file of a quant, in the order kiln downloads them. Part 1
    comes last, because it is the one the start scripts look for: it
    holds only metadata, so with it first an interrupted download would
    look complete."""
    parts = parts_of(weights_file(fam, quant))
    return parts[1:] + parts[:1]


def parts_of(path):
    """All files of the weights at path: path itself, or every part."""
    m = SPLIT_RE.search(path)
    if not m:
        return [path]
    stem, n = path[:m.start()], int(m.group(2))
    return ["%s-%05d-of-%05d.gguf" % (stem, i, n) for i in range(1, n + 1)]


def weights_bytes(path):
    """Bytes of the weights at path, all parts together. OSError when
    a part is missing."""
    return sum(os.path.getsize(p) for p in parts_of(path))


def quant_of(fam, filename):
    """UD-Q5_K_XL out of Qwen3.8-27B-UD-Q5_K_XL.gguf, and Q4_K out of
    Qwen4-35B-A3B-Q4_K-00001-of-00003.gguf."""
    base = SPLIT_RE.sub(".gguf", os.path.basename(filename))
    return base[len(fam["prefix"]) + 1:-len(".gguf")]


def served_quant(alias, filename):
    """The quant a server serving alias was started with, from the name
    of its weights file: Q4_K out of Qwen4-35B-A3B-Q4_K-00001-of-00003.gguf
    served as qwen4-35b-a3b. "" unless the file is one of that alias's
    model's own quants."""
    filename = filename or ""
    fam = MODELS.get(family_of(filename))
    if (not fam or fam["alias"] != alias
            or not SPLIT_RE.sub(".gguf", filename).endswith(".gguf")):
        return ""
    quant = quant_of(fam, filename)
    return quant if quant in dict(fam["quants"]) else ""


def _combos(family_id):
    """Every (mtp_id, mmproj_id) worth trying for a family: each head
    and each projector the family has, best first, and going without."""
    fam = MODELS[family_id]
    return [(m, p) for m in list(fam["mtp_heads"]) + [None]
            for p in list(fam["mmproj"]) + [None]]


# Preference among configurations that all clear the bar. Higher is
# better in every field, compared left to right.
#
# The order is the repo's own reasoning, not a guess:
#
#  1. has MTP        The multi-token-prediction head is the single
#                    biggest generation speedup this architecture has
#                    (1.5-2x). A better quant that gives it up is a
#                    better model that answers more slowly, and for
#                    agentic coding that trade is not worth making.
#  2. quant rank     Below IQ4-class this model gets noticeably weaker
#                    at tool-calling, which is most of what Cursor
#                    asks it to do. See MIN_QUALITY below.
#  3. MTP precision  q8_0 head over q4_0. A real but small effect on
#                    draft acceptance -- worth less than either of the
#                    two above.
#  4. vision         Ranked below all of it. Nobody points Cursor at a
#                    vision tower; it is a bonus, not the job.
#  5. context        Tie-break. Everything here already cleared the
#                    bar, so more is nice rather than necessary.
def _score(fam, quant_idx, mtp_id, mmproj_id, ctx):
    n = len(fam["quants"])
    return (
        1 if mtp_id else 0,
        n - quant_idx,
        {"q8_0": 2, "q4_0": 1}.get(mtp_id, 0),
        # Any projector outranks none, whatever its precision is called
        # (Muse Glimmer's one is q4_1).
        {"f16": 2, "bf16": 2}.get(mmproj_id, 1 if mmproj_id else 0),
        ctx,
    )


def _flagged(plan, fam):
    """Say on the plan what it misses. below_min: its window is under the
    bar. below_quality: its quant is past the family's quality floor. A
    plan can clear the bar and still be below quality, so these are two
    flags, not one."""
    names = [q for q, _ in fam["quants"]]
    if plan["ctx"] < MIN_CTX:
        plan["below_min"] = True
    if names.index(plan["quant"]) > fam.get("min_quality", len(names) - 1):
        plan["below_quality"] = True
    return plan


def plan_for(vram_mib, family_id, quant=None, quality_floor=True):
    """Best configuration of one family on this card, or None.

    Searches every (quant x MTP x vision) combination rather than
    walking a fixed order, then ranks the ones that fit by _score.
    An ordered walk cannot express this: the first arrangement that
    happened to clear the bar won, which is how "drop MTP to afford a
    bigger quant" kept winning on a 32 GB card -- the exact opposite
    of what this repo concluded by hand.
    """
    fam = MODELS[family_id]
    floor = fam.get("min_quality", len(fam["quants"]) - 1) if quality_floor         else len(fam["quants"]) - 1

    best, best_key = None, None
    roomiest = None
    for idx, (q, qbytes) in enumerate(fam["quants"]):
        if quant and q != quant:
            continue
        for mtp_id, mmproj_id in _combos(family_id):
            mtp_mib = mib(fam["mtp_heads"][mtp_id].bytes) if mtp_id else 0
            mm_mib = mib(fam["mmproj"][mmproj_id].bytes) if mmproj_id else 0
            ctx = fam_context(fam, vram_mib, gpu_mib(fam, q, qbytes),
                              mtp_mib, mm_mib)
            if ctx == 0:
                continue
            plan = {
                "family": family_id, "quant": q, "quant_bytes": qbytes,
                "mtp": mtp_id, "mmproj": mmproj_id, "ctx": ctx,
            }
            # Anything that loads at all, for the caller that pinned a
            # quant and just wants to know what it would get.
            if roomiest is None or ctx > roomiest["ctx"]:
                roomiest = plan
            if idx > floor or ctx < MIN_CTX:
                continue
            key = _score(fam, idx, mtp_id, mmproj_id, ctx)
            if best_key is None or key > best_key:
                best, best_key = plan, key

    if best:
        return _flagged(best, fam)
    if quant and roomiest:
        # Pinned: report what that choice actually yields, even if it
        # is under the bar. Refusing to answer would be less useful.
        return _flagged(roomiest, fam)
    return None


def _roomiest(vram_mib, family_ids):
    """The configuration with the largest window across the quants of
    these families, under the bar or not, or None if nothing loads."""
    roomiest = None
    for fam_id in family_ids:
        for quant, _ in MODELS[fam_id]["quants"]:
            plan = plan_for(vram_mib, fam_id, quant=quant)
            if plan and (roomiest is None or plan["ctx"] > roomiest["ctx"]):
                roomiest = plan
    return roomiest


def recommend(vram_mib, family=None, quant=None, order=None):
    """What this machine should download and run. `order` is the
    families to choose from, best first; unless given, Qwen4 where it
    clears the bar on CUDA, then FAMILY_ORDER."""
    if family:
        # The same two fallbacks as below, within this family only.
        plan = plan_for(vram_mib, family, quant)
        if not plan:
            plan = plan_for(vram_mib, family, quant, quality_floor=False)
        # A pinned quant that loads nowhere stays unloadable: another quant
        # would not be the one that was asked for.
        if not plan and not quant:
            plan = _roomiest(vram_mib, [family])
        if plan:
            plan["forced"] = True
        return plan

    # Qwen4 only where it clears the bar at its own quality floor, so a
    # card it does not fit gets exactly the Qwen3.8 plan it got before.
    # Only on CUDA: that is where it was tuned and measured, and nobody
    # has loaded it on Metal or Vulkan for kiln yet.
    if order is None and ON_CUDA:
        for fam_id in QWEN4_ORDER:
            plan = plan_for(vram_mib, fam_id)
            if plan:
                return plan

    families = order or FAMILY_ORDER

    # Best family first. Dropping a family is the largest sacrifice
    # available, so it only happens when nothing in the current one
    # clears the bar at an acceptable quant.
    for fam_id in families:
        plan = plan_for(vram_mib, fam_id)
        if plan:
            return plan

    # Nothing cleared the bar anywhere. Relax the quality floor, then
    # the context bar, so the caller gets something to warn about
    # rather than a bare refusal.
    for fam_id in families:
        plan = plan_for(vram_mib, fam_id, quality_floor=False)
        if plan:
            return plan

    return _roomiest(vram_mib, families)


# ---------------------------------------------------------------
#  Output -- KEY=VALUE so .bat and .sh parse it identically
# ---------------------------------------------------------------

def emit(pairs):
    for k, v in pairs:
        print("%s=%s" % (k, v))


def detect_rows():
    vram, name, _ = detect_gpu()
    return [
        ("PROBED", 1 if vram else 0),
        ("VRAM_MIB", vram),
        ("GPU_NAME", name),
        ("CORES", detect_cores()),
        ("RAM_MIB", detect_ram_mib()),
        ("TIER_LABEL", tier_for(vram)[1]),
    ]


def cmd_detect(args):
    emit(detect_rows())
    return 0


def cmd_recommend(args):
    emit(recommend_rows(args))
    return 0


def recommend_rows(args):
    vram, name = (args.vram, "") if args.vram else detect_gpu()[:2]
    plan = recommend(vram, family=args.family, quant=args.quant)

    rows = [
        ("PROBED", 1 if vram else 0),
        ("VRAM_MIB", vram),
        ("TIER_LABEL", tier_for(vram)[1]),
        ("CORES", detect_cores()),
    ]
    if name:
        rows.append(("GPU_NAME", name))

    if not plan:
        # No GPU information at all, or nothing loads. Distinguish
        # them: the advice is completely different.
        rows.append(("REC_OK", 0))
        rows.append(("REC_REASON",
                     "no-gpu" if not vram else "does-not-fit"))
        return rows

    fam = MODELS[plan["family"]]
    none = Extra("", "", "", 0)
    head = fam["mtp_heads"][plan["mtp"]] if plan["mtp"] else none
    proj = fam["mmproj"][plan["mmproj"]] if plan["mmproj"] else none
    total = plan["quant_bytes"] + head.bytes + proj.bytes

    rows += [
        ("REC_OK", 1),
        ("REC_FAMILY", plan["family"]),
        ("REC_LABEL", fam["label"]),
        ("REC_REPO", fam["repo"]),
        ("REC_QUANT", plan["quant"]),
        ("REC_CTX", plan["ctx"]),
        # _FILE is the name in the repo, _LOCAL the name in models/.
        ("REC_MTP", plan["mtp"] or ""),
        ("REC_MTP_FILE", head.remote),
        ("REC_MTP_LOCAL", head.local),
        ("REC_MTP_REPO", head.repo),
        ("REC_MMPROJ", plan["mmproj"] or ""),
        ("REC_MMPROJ_FILE", proj.remote),
        ("REC_MMPROJ_LOCAL", proj.local),
        ("REC_MMPROJ_REPO", proj.repo),
        ("REC_THIRD_PARTY", 1 if fam.get("third_party") else 0),
        ("REC_TOTAL_GB", "%.1f" % (total / 1e9)),
        ("REC_BELOW_MIN", 1 if plan.get("below_min") else 0),
        ("REC_BELOW_QUALITY", 1 if plan.get("below_quality") else 0),
    ]
    return rows


# `kiln hardware`: (label, label colour, value colour, value) per key,
# in the order --detect and --recommend print them. The colours are
# lib_ui.bat's, used with --color; None is uncoloured. A note row
# shows only when its key is 1.
REPORT_ROWS = {
    "GPU_NAME": ("GPU", 90, 97, "%s"),
    "VRAM_MIB": ("VRAM", 90, None, "%s MiB"),
    "CORES": ("cores", 90, None, "%s physical"),
    "RAM_MIB": ("RAM", 90, None, "%s MiB"),
    "TIER_LABEL": ("profile", 90, 97, "%s"),
    "REC_LABEL": ("model", 90, 97, "%s"),
    "REC_QUANT": ("quant", 90, 92, "%s"),
    "REC_CTX": ("context", 90, None, "%s tokens"),
    "REC_MTP": ("MTP head", 90, None, "%s"),
    "REC_MMPROJ": ("vision", 90, None, "%s"),
    "REC_TOTAL_GB": ("download", 90, None, "~%s GB"),
    "REC_THIRD_PARTY": ("note", 93, None,
                        "third-party distill, not a Qwen release"),
    "REC_BELOW_MIN": ("note", 93, None,
                      "below the context kiln aims for; it will still load"),
    "REC_BELOW_QUALITY": ("note", 93, None, "a low-bit quant, below the "
                          "quality floor; expect weaker output"),
    "REC_REASON": ("no fit", 91, None, "%s"),
}


def draft_name(fam):
    """What a family's draft model is called for short: "MTP", or
    "DFlash" for Muse Glimmer's drafter."""
    return fam.get("draft_name", "MTP")


def draft_noun(fam):
    """The same in full: "MTP head", or "DFlash drafter"."""
    name = fam.get("draft_name")
    return "%s drafter" % name if name else "MTP head"


def cmd_report(args):
    """What `kiln hardware` prints: this machine, then what it should
    run, worded as kiln.sh (unix) or kiln.bat (windows) always has.
    kiln.sh skips an empty GPU name and says "off" for no MTP head or
    projector; kiln.bat prints them empty. A draft model that is no MTP
    head has the row "drafter"."""
    win = args.report == "windows"

    def c(code):
        return "\033[%dm" % code if args.color and code is not None else ""

    rule = " %s%s%s" % (c(90), "-" * 60, c(0))
    if not win:
        print()
    here, wanted = detect_rows(), recommend_rows(args)
    for title, rec, rows in (("This machine", False, here),
                             ("What it should run", True, wanted)):
        print(" %s%s%s" % (c(97), title, c(0)))
        print(rule)
        for k, v in rows:
            if k not in REPORT_ROWS or k.startswith("REC_") != rec:
                continue
            label, lc, vc, fmt = REPORT_ROWS[k]
            if k == "REC_MTP" and MODELS.get(
                    dict(rows).get("REC_FAMILY"), {}).get("draft_name"):
                label = "drafter"
            v = str(v)
            if label == "note":
                if v != "1":
                    continue
            elif not win and k == "GPU_NAME" and not v:
                continue
            elif not win and k in ("REC_MTP", "REC_MMPROJ"):
                v = v or "off"
            val = fmt % v if "%s" in fmt else fmt
            print("  %s%-11s%s %s%s%s" % (c(lc), label, c(0), c(vc), val,
                                         c(0) if vc else ""))
        print(rule)
        print()
    # What other machines with this GPU measured (kiln share).
    from kiln.core import community
    others = community.hardware_section(dict(here).get("GPU_NAME"),
                                        dict(here).get("VRAM_MIB"),
                                        dict(wanted).get("REC_FAMILY"))
    if others and others[1]:
        print(" %s%s%s" % (c(97), others[0], c(0)))
        print(rule)
        width = max(len(name) for name, _ in others[1])
        for name, said in others[1]:
            print("  %-*s  %s" % (width, name, said))
        print(rule)
        print()
    print(" %s%s   downloads exactly this%s"
          % (c(90), "kiln get" if win else "./kiln.sh get", c(0)))
    if others and not others[1]:
        print(" %s%s %s prepares yours.%s" % (
            c(90), others[0], "kiln share" if win else "./kiln.sh share", c(0)))
    print(" %sSet KILN_MIN_CTX to trade context against quant quality.%s"
          % (c(90), c(0)))
    print()
    return 0


def family_of(filename):
    """The family a weights file belongs to, by its name, or None.
    Longest prefix first, so "Huihui-Qwen3.8-27B-abliterated" is not
    shadowed by a shorter prefix that is a substring of it."""
    for fid in sorted(MODELS, key=lambda f: -len(MODELS[f]["prefix"])):
        if filename.startswith(MODELS[fid]["prefix"] + "-"):
            return fid
    return None


def cmd_size_model(args):
    """Context for a file already on disk. This is the path start.*
    takes: the weights are chosen, only the window is in question."""
    if not os.path.isfile(args.size_model):
        emit([("PROBED", 0), ("CTX", 0), ("ERROR", "no-such-file")])
        return 1

    base = os.path.basename(args.size_model)
    fam_id = family_of(base) or "base"
    fam = MODELS[fam_id]
    try:
        nbytes = weights_bytes(args.size_model)
    except OSError:
        # A split quant with a part missing: llama-server would refuse
        # it, and its size would be a fraction of the real one.
        emit([("PROBED", 0), ("CTX", 0), ("ERROR", "missing-part")])
        return 1
    vram = args.vram if args.vram else detect_gpu()[0]
    weights = gpu_mib(fam, quant_of(fam, base), nbytes)
    mtp_mib = mib(os.path.getsize(args.mtp)) if args.mtp and os.path.isfile(args.mtp) else 0
    mm_mib = mib(os.path.getsize(args.mmproj)) if args.mmproj and os.path.isfile(args.mmproj) else 0

    # The window with one slot, which is what says how many slots there
    # is room for, and the window this start opens: each slot past the
    # first takes its SLOT_MIB off the card first.
    whole = fam_context(fam, vram, weights, mtp_mib, mm_mib)
    slots = slots_open(whole)
    ctx = whole if slots == 1 else fam_context(
        fam, max(0, vram - SLOT_MIB * (slots - 1)), weights, mtp_mib, mm_mib)

    rows = [
        ("PROBED", 1 if vram else 0),
        ("VRAM_MIB", vram),
        ("CORES", detect_cores()),
        ("CTX", ctx),
        ("WEIGHTS_MIB", weights),
        ("FAMILY", fam_id),
        ("TIER_LABEL", tier_for(vram)[1]),
        # --parallel; what kiln slots (or KILN_SLOTS) asked for, which
        # is more where the window has no room for it; the slots kiln
        # suggests for this window; the window a client is told one
        # conversation has; and --cache-ram ("": llama.cpp's own).
        ("SLOTS", slots),
        ("SLOTS_SET", slots_wanted()),
        ("SLOTS_SUGGESTED", slots_for(whole)),
        ("SESSION_CTX", session_ctx(ctx, slots)),
        ("CACHE_RAM", cache_ram_mib(on_card=ctx > 0) or ""),
    ]

    # Would this machine have chosen a different QUANT of the same
    # family? The caller prints that as a note; it never overrides
    # what is on disk.
    #
    # Deliberately compared within the family, not across all of
    # them. Running the abliterated build instead of the stock one
    # is a choice about the model, not a mistake about the card, and
    # nagging about it every launch would train the user to ignore
    # the line that matters.
    best = plan_for(vram, fam_id) if vram else None
    # When nothing in this family clears the bar on this card, that IS
    # worth crossing families for, so point at the one that does: a
    # sibling that clears the bar, else whatever kiln would pick on its
    # own.
    alt = best or vram and (
        next((p for p in (plan_for(vram, f)
                          for f in SIBLINGS.get(fam["group"], ())) if p),
             None) or recommend(vram))
    if alt and (alt is best or alt["family"] != fam_id):
        rows += [
            # Exact, not a substring: Q6_K is inside UD-Q6_K_XL.
            ("REC_SAME", int(alt is best
                             and base == weights_file(fam, best["quant"]))),
            ("REC_FAMILY", alt["family"]),
            ("REC_QUANT", alt["quant"]),
            ("REC_CTX", alt["ctx"]),
            ("REC_MTP", alt["mtp"] or ""),
        ]
    emit(rows)
    return 0


# Older names for the Qwen3.8 variants, still taken wherever one is named.
VARIANT_ALIASES = {"stock": "base", "abliterated": "ablit",
                   "9B": "9b", "4B": "4b"}


def cmd_variant(args):
    """The fields lib_variants.bat / lib_variants.sh set, straight
    from the registry. Those two keep a hardcoded base/ablit copy as
    a no-Python fallback, but every other family is only defined
    here, so there is one place to add the next one."""
    fam_id = VARIANT_ALIASES.get(args.variant, args.variant)
    if fam_id not in MODELS:
        print("ERROR=unknown-variant", file=sys.stderr)
        return 1
    fam = MODELS[fam_id]
    emit([
        ("V_ID", fam_id),
        ("V_LABEL", fam["label"]),
        ("V_REPO", fam["repo"]),
        ("V_PREFIX", fam["prefix"]),
        ("V_ALIAS", fam["alias"]),
        ("V_UNCENSORED", 1 if fam["uncensored"] else 0),
        ("V_THIRD_PARTY", 1 if fam.get("third_party") else 0),
        ("V_MTP", 1 if fam["mtp"] else 0),
        ("V_VISION", 1 if fam["vision"] else 0),
        ("V_PARAMS", fam["params"]),
        # Best quant first -- start.* uses this to pick among the
        # files actually on disk.
        ("V_QUANTS", " ".join(q for q, _ in fam["quants"])),
        # What follows the quant in the weights file's name: empty, or
        # "-00001-of-00003" for a quant published in parts.
        ("V_SPLIT", split_suffix(fam)),
        # The same, for the MTP head and the projector: local names
        # in models/, best first.
        ("V_MTP_FILES", " ".join(h.local for h in fam["mtp_heads"].values())),
        ("V_MMPROJ_FILES", " ".join(p.local for p in fam["mmproj"].values())),
        ("V_SPEC_N", fam["spec_n_max"]),
        # --spec-draft-sampling and the n-max that goes with it, or
        # empty: the start script probes --help for the flag first.
        ("V_SPEC_SAMPLING", fam.get("spec_sampling", "")),
        ("V_SPEC_SAMPLING_N", fam.get("spec_sampling_n_max", "")
         if fam.get("spec_sampling") else ""),
        # The --spec-type the draft model runs as, and what the start
        # scripts call it: draft-mtp and MTP, or Muse Glimmer's DFlash.
        ("V_SPEC_TYPE", fam.get("spec_type", "draft-mtp")),
        ("V_DRAFT_NAME", draft_name(fam)),
        ("V_SAMPLING", fam["sampling"]),
        ("V_REASONING", fam["reasoning"]),
        ("V_MIN_BUILD", fam["min_build"]),
        # --ubatch-size, or empty for the start script's own.
        ("V_UBATCH", fam.get("ubatch") or ""),
        # --reasoning-effort, the chat template's default level, or
        # empty to leave the template's own.
        ("V_EFFORT", fam.get("effort", "")),
    ])
    return 0


def llama_build(exe):
    """The build number of a llama-server binary, or 0 if it cannot be
    read. Newer builds print "version: 0.4.0-dev (build 10901, commit
    ...)", older ones "version: 9431 (94ca829b6)". Never match a bare
    "build": the "built with Clang" line would answer -- see docs/NOTES.md."""
    # Not _run: --version prints to stderr, which that does not keep.
    try:
        proc = subprocess.run([exe, "--version"], stdin=subprocess.DEVNULL,
                              capture_output=True, text=True,
                              errors="replace", timeout=20)
    except (OSError, subprocess.SubprocessError):
        return 0
    out = proc.stdout + proc.stderr
    m = re.search(r"\(build (\d+)", out) or re.search(r"version:\s*(\d+)", out)
    return int(m.group(1)) if m else 0


def cmd_build(args):
    emit([("BUILD", llama_build(args.build))])
    return 0


def installed_quants(fam_id, models_dir):
    """Complete quants in the same preference order as kiln start."""
    fam = MODELS[fam_id]
    return (q for q, _ in fam["quants"]
            if all(os.path.isfile(os.path.join(models_dir, f))
                   for f in weights_files(fam, q)))


def on_disk(fam_id, models_dir=MODELS_DIR):
    """Best complete quant on disk, or an empty string."""
    return next(installed_quants(fam_id, models_dir), "")


def _extras(fam):
    """The local names of a family's MTP heads and projectors."""
    return [x.local for x in list(fam["mtp_heads"].values())
            + list(fam["mmproj"].values())]


def removable(fam_id, models_dir=MODELS_DIR):
    """What `kiln rm` deletes for a family, as (names, kept), both names
    in models_dir.

    names: every part of every quant of it there is, complete or not,
    part 1 of each first: kiln rm stops at the first file that will not
    go, so a model that still starts keeps every part. Then each MTP head and
    projector it lists, unless another family that lists the same file
    still has a quant on disk. kept: those, as (name, that family).

    Built from the registry's exact names, never a glob: the stock
    Qwen4 and Inkling prefixes are also the start of their abliterated
    builds' names."""
    fam = MODELS[fam_id]

    def here(name):
        path = os.path.join(models_dir, name)
        return os.path.isfile(path) or os.path.islink(path)

    names = [n for q, _ in fam["quants"]
             for n in parts_of(weights_file(fam, q)) if here(n)]
    kept = []
    for name in dict.fromkeys(_extras(fam)):
        if not here(name):
            continue
        user = next((f for f, other in MODELS.items()
                     if f != fam_id and name in _extras(other)
                     and on_disk(f, models_dir)), "")
        if user:
            kept.append((name, user))
        else:
            names.append(name)
    return names, kept


def cmd_files(args):
    """The weights files of one quant, one per line, in download order."""
    if not args.quant:
        print("ERROR=no-quant", file=sys.stderr)
        return 1
    for name in weights_files(MODELS[args.files], args.quant):
        print(name)
    return 0


def default_pick(have, saved=""):
    """The family `kiln start` runs when none is named: the user's own
    default (kiln default; config.default_model) when it is a family
    with weights on disk, and otherwise the first one on disk in
    DISK_ORDER. "" when nothing is downloaded. have(family) says
    whether a family is on disk.

    The one place this is decided: start.sh and start.bat ask it through
    --pick-on-disk, and the status board and kiln tui through
    control.first_on_disk. A default that was deleted, or that a newer
    kiln wrote and this one does not know, is passed over and not an
    error: a start still starts something."""
    if saved in MODELS and have(saved):
        return saved
    return next((f for f in DISK_ORDER if have(f)), "")


def cmd_pick_on_disk(args):
    """The family `kiln start` runs when none is named. Empty when
    nothing is downloaded, so the caller names its own default."""
    emit([("VARIANT", default_pick(lambda f: on_disk(f, args.models_dir),
                                   config.default_model()))])
    return 0


def cmd_quants(args):
    """One line per quant in a family, sized against THIS card, for
    the download menu to render:

        QUANT|GB|CTX|MTP|MMPROJ|FITS|RECOMMENDED

    The menu used to carry its own hardcoded GB column, which meant
    the sizes it showed and the sizes the free-space check used could
    drift apart. Both now come from here.
    """
    fam_id = args.quants
    if fam_id not in MODELS:
        print("ERROR=unknown-variant", file=sys.stderr)
        return 1
    fam = MODELS[fam_id]
    vram = args.vram if args.vram else detect_gpu()[0]

    rec = recommend(vram) if vram else None
    rec_quant = rec["quant"] if rec and rec["family"] == fam_id else None
    # If the best family for this card is not the one being browsed,
    # still mark the best quant WITHIN this family, so the menu always
    # has a sensible default.
    if rec_quant is None and vram:
        own = recommend(vram, family=fam_id)
        rec_quant = own["quant"] if own else None

    for quant, qbytes in fam["quants"]:
        plan = plan_for(vram, fam_id, quant=quant) if vram else None
        ctx = plan["ctx"] if plan else 0
        mtp = (plan["mtp"] or "off") if plan else "-"
        mm = (plan["mmproj"] or "off") if plan else "-"
        print("%s|%.1f|%d|%s|%s|%d|%d" % (
            quant, qbytes / 1e9, ctx, mtp, mm,
            1 if ctx else 0,
            1 if quant == rec_quant else 0))
    return 0


TABLE_CARDS = [(12288, "12 GB"), (16384, "16 GB"), (24564, "24 GB"),
               (32607, "32 GB"), (49140, "48 GB")]

# The opt-in lines --table prints: the line's name, the families that
# get a per-quant matrix, and the ones a card is shown running. That is
# only the families a Gemma user is ever pointed at: E4B is left out
# there as it is from SIBLINGS.
LINE_TABLES = {
    "gemma": ("Gemma 4", GEMMA_ORDER + ["gemma-e4b"], GEMMA_ORDER),
    "inkling": ("Inkling 2 Mini", INKLING_ORDER, INKLING_ORDER),
    "qwen4": ("Qwen4-35B-A3B", QWEN4_ORDER, QWEN4_ORDER),
    "glimmer": ("Muse Glimmer 1.5", GLIMMER_ORDER, GLIMMER_ORDER),
}


def _fmt_ctx(ctx):
    return "%dK" % (ctx // 1024) if ctx else "—"


def cmd_table(args):
    """The docs/models.md matrix, generated from the same arithmetic the
    launcher uses -- so the docs cannot drift from the code.
    --table gemma, inkling, qwen4 and glimmer print those sections
    instead."""
    if args.table in LINE_TABLES:
        return _line_table(*LINE_TABLES[args.table])
    _matrices(FAMILY_ORDER)

    # The matrix above fixes the MTP head at q8_0 and vision at f16.
    # The recommendation below is free to take the smaller q4_0 head
    # or drop vision, so it can legitimately show a larger window than
    # the cell it came from. Say so rather than leaving the reader to
    # discover the two tables disagree.
    print("\nEvery cell above assumes the q8_0 MTP head and the f16 vision")
    print("projector. The recommendation below may take the smaller q4_0")
    print("head (-1.4 GB) or drop vision, so it can show a larger window")
    print("than the matching cell above.")

    print("\n**What each card is recommended**\n")
    print("| Card | Tier | Model | Quant | MTP | Vision | Context |")
    print("|---|---|---|---|---|---|---|")
    for vram, label in TABLE_CARDS:
        plan = recommend(vram)
        tid, _ = tier_for(vram)
        if not plan:
            print("| %s | %s | — | — | — | — | does not fit |"
                  % (label, tid))
            continue
        fam = MODELS[plan["family"]]
        print("| %s | %s | %s | `%s` | %s | %s | %s |" % (
            label, tid, fam["label"], plan["quant"],
            plan["mtp"] or "off", plan["mmproj"] or "off",
            _fmt_ctx(plan["ctx"])))
    return 0


def _line_table(name, matrix_ids, order):
    """An opt-in line's per-quant matrices, then what each card runs
    if you ask for that line."""
    _matrices(matrix_ids)
    print("\n**What each card runs, if you ask for %s**\n" % name)
    print("| Card | Model | Quant | %s | Vision | Context |"
          % draft_name(MODELS[order[0]]))
    print("|---|---|---|---|---|---|")
    for vram, label in TABLE_CARDS:
        plan = next((p for p in (plan_for(vram, f) for f in order)
                     if p), None)
        # Loads, but not with the window Cursor needs: say how short.
        short = None if plan else _roomiest(vram, order)
        if short:
            plan = short
        if not plan:
            print("| %s | — | — | — | — | does not fit |" % label)
            continue
        ctx = _fmt_ctx(plan["ctx"])
        if short:
            ctx += ", under the %dK bar" % (MIN_CTX // 1024)
        print("| %s | %s | `%s` | %s | %s | %s |" % (
            label, MODELS[plan["family"]]["label"], plan["quant"],
            plan["mtp"] or "off", plan["mmproj"] or "off", ctx))
    return 0


def _matrices(fam_ids):
    for fam_id in fam_ids:
        fam = MODELS[fam_id]
        # The best head and projector: listed first in every family.
        mtp = next(iter(fam["mtp_heads"].items()), None)
        mm = next(iter(fam["mmproj"].items()), None)
        extra = []
        if mtp:
            extra.append("%s %s" % (draft_name(fam), mtp[0]))
        if mm:
            extra.append("vision %s" % mm[0])
        note = (" (with %s)" % " + ".join(extra)) if extra else " (text-only)"
        print("\n**%s**%s\n" % (fam["label"], note))
        print("| Quant | " + " | ".join(c[1] for c in TABLE_CARDS) + " |")
        print("|---|" + "---|" * len(TABLE_CARDS))
        for quant, qbytes in fam["quants"]:
            cells = []
            for vram, _ in TABLE_CARDS:
                ctx = fam_context(fam, vram, gpu_mib(fam, quant, qbytes),
                                  mib(mtp[1].bytes) if mtp else 0,
                                  mib(mm[1].bytes) if mm else 0)
                cells.append(_fmt_ctx(ctx))
            print("| `%s` | %s |" % (quant, " | ".join(cells)))


def main():
    # The tables are pasted straight into the docs, which are UTF-8.
    # A Windows console defaults to cp1252 and turns the em-dash into
    # a replacement byte, so say what we mean.
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass

    p = argparse.ArgumentParser(add_help=True, description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--detect", action="store_true")
    g.add_argument("--recommend", action="store_true")
    g.add_argument("--report", choices=["unix", "windows"],
                   help="kiln hardware's readout, worded for kiln.sh "
                        "or kiln.bat")
    g.add_argument("--size-model", metavar="PATH")
    g.add_argument("--table", nargs="?", const="qwen",
                   choices=["qwen", "gemma", "inkling", "qwen4",
                            "glimmer"],
                   help="the docs/models.md matrix for Qwen3.8; gemma, "
                        "inkling, qwen4 or glimmer for those lines")
    g.add_argument("--variant", metavar="ID",
                   help="emit V_* registry fields for one family")
    g.add_argument("--quants", metavar="ID",
                   help="per-quant sizes and contexts for one family")
    g.add_argument("--pick-on-disk", action="store_true",
                   help="the family kiln start runs when none is named")
    g.add_argument("--build", metavar="EXE",
                   help="the build number of a llama-server binary")
    g.add_argument("--files", metavar="ID", choices=list(MODELS),
                   help="the weights files of one quant (--quant), in "
                        "download order")

    p.add_argument("--vram", type=int, default=0,
                   help="override detected VRAM in MiB (for tables/testing)")
    p.add_argument("--family", choices=list(MODELS),
                   help="pin the model family instead of choosing one")
    p.add_argument("--quant", help="pin the quant instead of choosing one")
    p.add_argument("--mtp", default="", help="MTP head path, for --size-model")
    p.add_argument("--mmproj", default="", help="mmproj path, for --size-model")
    p.add_argument("--models-dir", default=MODELS_DIR,
                   help="where to look, for --pick-on-disk")
    p.add_argument("--color", action="store_true",
                   help="ANSI colour, for --report")
    args = p.parse_args()

    # A card that is not this one is an NVIDIA card; see set_backend.
    if args.vram or args.table:
        set_backend(backend_is_cuda(hypothetical=True))

    for flag, cmd in (("detect", cmd_detect),
                      ("pick_on_disk", cmd_pick_on_disk),
                      ("build", cmd_build), ("recommend", cmd_recommend),
                      ("table", cmd_table), ("variant", cmd_variant),
                      ("quants", cmd_quants), ("files", cmd_files),
                      ("report", cmd_report)):
        if getattr(args, flag):
            return cmd(args)
    return cmd_size_model(args)


if __name__ == "__main__":
    sys.exit(main())
