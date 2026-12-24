"""The model registry: every family kiln runs, and the lists that order
and rate them. Data only: nothing here looks at the machine or at the
disk, and the sizing that reads it is in hardware.py, which passes these
names on to the rest of kiln.
"""
from collections import namedtuple

# ---------------------------------------------------------------
#  Model registry
#
#  Sizes are exact byte counts from the Hugging Face file listings: the
#  download menu, the free-space check and every context come from them.
#  Quant ladders are ordered best quality first. How each entry's
#  numbers were measured, and why each publisher was chosen, is in
#  docs/NOTES.md under the model's name.
# ---------------------------------------------------------------

# A file that rides along with the weights: a draft head or a vision
# projector. `remote` is its name in the Hugging Face repo, `local` its
# name in models/: they differ where two publishers use one name.
Extra = namedtuple("Extra", "repo remote local bytes")


def _extra(repo, remote, nbytes, local=None):
    return Extra(repo, remote, local or remote, nbytes)


# 27B only, and shared by the stock and abliterated builds.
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

# min_quality, per family below: the last quant index worth serving.
# Past it the model gets weak at tool calls, most of what Cursor asks
# for, and a smaller model at a decent quant is the better answer.

# One ladder for the unsloth and the huihui-ai repo: huihui re-ablates
# unsloth's own quants. Names only one of them has are left out.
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

# Draft sampling, for the stock 27B on CUDA only: n-max 4 with sampled
# drafts beat llama.cpp's greedy n-max 3, and n-max 4 with greedy ones
# lost at depth, so the start scripts never pass 4 without the flag.
# Not measured on the abliterated build, which keeps the defaults.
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
    # Third-party distillations by Empero (Apache-2.0) of
    # Qwen3.8-2.4T-A95B into the Qwen3.5 9B and 4B architectures: Qwen
    # has no small dense 3.8. Marked third_party so every surface says
    # so. Their repos have no projector and no MTP head.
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
# From unsloth's repos. kiln never picks these for you (they are in no
# FAMILY_ORDER); they run when named: kiln start gemma-26b.
#
# Five sliding-window layers to one global one. Only the global ones
# grow with context. Per token:
#
#   KV       global layers x KV heads x 512 head-dim x 2 (K+V) x 34/32
#   scratch  one global layer's K+V again at f16 (flash attention
#            dequantises it), plus the f16 mask, 2 bytes x 1024 ubatch.
#            Against Gemma's small KV it is too much to leave to SAFETY
#   kv_bytes = KV + scratch.  The MTP head pays the scratch again:
#            draft_ctx_bytes
#   state_mib = sliding layers x KV heads x 256 x 2 x
#               (window + 1024 ubatch) x 34/32
#
#            global x heads   KV     scratch  kv_bytes  sliding   state
#   31B      10 x 4         43,520   10,240    53,760   50 x 16   850 MiB
#   26B-A4B   5 x 2         10,880    6,144    17,024   25 x 8    213 MiB
#   12B       8 x 1          8,704    4,096    12,800   40 x 8    340 MiB
#   E4B       4 x 2          8,704    6,144    14,848   20 x 2     32 MiB
#            (E4B: 512 window; its last 18 layers reuse earlier caches)
#
# E4B's per-layer embedding table stays in system RAM: host_bytes, per
# quant, from the GGUF headers.
#
# min_build: b11059 has the last of the drafter, vision and
# required-tool-call fixes.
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
# A mixture of experts, 3.4B active, with vision: kiln start
# inkling-mini. From ggml-org: unsloth's quants are in a layout upstream
# llama.cpp does not load.
#
# A looped transformer: layers 6-17 run three times per token, and each
# pass keeps its own cache. Of the 48 passes 8 are global, the rest
# sliding-window (1,024 tokens):
#
#   kv_bytes  = 8 global x 8 KV heads x 128 x 2 (K+V) x 34/32 = 17,408
#   state_mib = 40 sliding x 8 x 128 x 2 x (1024 + 1024) x 34/32
#             = 170 MiB, and 1 MiB of short-conv cache, rounded up
#
# The compute buffer grows with context as well. ubatch_ctx_bytes is
# that slope per token and ubatch row, at the ubatch the family pins:
# it is not linear in ubatch, so change neither alone. On CUDA flash
# attention reads the relative-position bias by index (#33063, b12801):
# 10 at ubatch 1024. Every other backend builds the bias in full, 200 a
# row, so "non_cuda" pins ubatch 256 to stay over MIN_CTX.
#
# No drafter: ngram-mod lost everywhere but rewrites, and DSpark's
# output could not be shown to be the model's own.
#
# Sampling: temperature 1.0 and no truncation, as the checkpoint and
# unsloth have it. effort: "medium" takes a third of the time of the
# template's "high". A request's own reasoning_effort still wins.
#
# min_build: b12942 has #33063 and skips a decode slowdown (#33424).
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

# mrfakename's abliteration: ggml-org's own two files with 34 tensors
# edited in place, so the sizes, headers and projectors are the stock
# ones and everything above applies. Whichever build is fetched second
# downloads weights only.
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
# A mixture of experts, 3B active, with an MTP head, vision and a 1M
# window. recommend() picks it first on CUDA wherever it clears the
# context bar (QWEN4_ORDER). From ggml-org, each quant in three files:
# "split".
#
# 30 of its 40 layers are Gated DeltaNet (fixed state). The other 10 are
# sparse attention and keep a cache, plus their indexer's keys (128
# wide, raw and pooled 4:1), both in the --cache-type-k type:
#
#   kv_bytes = 10 x 2 KV heads x 256 x 2 (K+V) x 34/32 = 10,880
#            + 10 x 128 x 2 (raw + pooled) x 34/32     =  2,720
#
# host_bytes: the n-gram table (per_layer_token_embd), which llama.cpp
# maps and reads row by row, so it takes no VRAM and little RAM.
#
# ubatch_ctx_bytes: the indexer's scores make the compute buffer grow
# 4,003 B a token at ubatch 512, which is 8 a row. Not linear in ubatch,
# so 512 is pinned; it costs no prefill.
#
#   draft_ctx_bytes = 2,560 (the head's own f16 cache) + 2,048 (compute)
#   draft_mib       = 52 MiB of compute and 7 of snapshots, rounded up
#
# spec_n_max: 2 was at or above llama.cpp's 3 in every block measured.
# On CUDA only, and not for the abliterated build: those keep 3.
#
# Sampling is Qwen's, as for Qwen3.8. The template takes xhigh, high
# (its default), low and off; llama-server answers 400 to others.
#
# min_build: #33702 (b13004) and #33778 (b13005) fix the MTP head.
QWEN4_REPO = "ggml-org/Qwen4-35B-A3B-GGUF"

# What both Qwen4 builds share: everything but the weights. The
# ablation leaves the MTP layer and the vision tower untouched, so both
# use ggml-org's heads and projector and download them once.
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

# OpenUncensored's abliteration, chosen because it publishes the edit
# and its evaluation. Single GGUFs, with an imatrix and a larger n-gram
# table than the stock ones (host_bytes).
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
# A dense 30B with vision, a 1M window and a DFlash-2 drafter: kiln
# start glimmer-30b. From Meta's own repo, whose one quant is the
# trained 4-bit weights as they are.
#
# Every fourth of its 52 layers is global, the other 39 sliding-window
# (2,048 tokens), 2 KV heads x 128 each:
#
#   kv_bytes  = 13 global x 2 x 128 x 2 (K+V) x 34/32 = 7,072
#   state_mib = 39 sliding x 2 x 128 x 2 x (2048 + 1024 ubatch) x 34/32
#             = 62 MiB, and 4 of rotation buffers, rounded up
#
# ubatch_ctx_bytes: the compute buffer grows 3,072 B a token at ubatch
# 1024, so that ubatch is pinned.
#
# The drafter keeps only its own layers' window, 60 MiB: draft_mib
# covers it and draft_ctx_bytes is 0. It writes blocks of 16, so n-max
# is 15, Meta's setting.
#
# The template thinks at its highest level by default, which Meta
# recommends for agents, so the effort is left alone.
#
# min_build: #35153 (b13489) added this model's projector.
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


# The CUDA values each "non_cuda" replaces, so set_backend goes both ways.
_CUDA_SIZING = {fid: {k: fam[k] for k in fam["non_cuda"]}
                for fid, fam in MODELS.items() if fam.get("non_cuda")}

# The backend MODELS is set up for: True for CUDA, None before the first
# set_backend. Kept here because hardware.py is loaded twice when it is
# run as a command, and both copies share this one registry.
ON_CUDA = None


def set_backend(cuda):
    """Set every family up for CUDA (True) or any other backend (False)."""
    global ON_CUDA
    ON_CUDA = cuda
    for fid, cuda_values in _CUDA_SIZING.items():
        MODELS[fid].update(cuda_values if cuda else MODELS[fid]["non_cuda"])


# Qwen4 leads every list kiln prints: the TUI, the status boards,
# OpenCode and pi follow the registry's order. The others keep theirs.
for _fid in [f for f in MODELS if MODELS[f]["group"] != "qwen4"]:
    MODELS[_fid] = MODELS.pop(_fid)

# Order families are tried in: best first. Only these, and Qwen4
# before them (see recommend), are ever picked for you.
FAMILY_ORDER = ["base", "9b", "4b"]

# Which families a sibling may be suggested from, for a model that
# cannot clear the bar on this card. Gemma's E4B and the abliterated
# builds are never suggested; see _gemma's entries.
GEMMA_ORDER = ["gemma-31b", "gemma-26b", "gemma-12b"]
INKLING_ORDER = ["inkling-mini"]
QWEN4_ORDER = ["qwen4-35b"]
GLIMMER_ORDER = ["glimmer-30b"]
SIBLINGS = {"qwen": FAMILY_ORDER, "gemma": GEMMA_ORDER,
            "inkling": INKLING_ORDER, "qwen4": QWEN4_ORDER,
            "glimmer": GLIMMER_ORDER}

# The family `kiln start` runs when none is named and several are on
# disk, best first. The opt-in lines run only when they are all there is.
# Also the order of the menus of kiln start and kiln get on Windows
# (menus.py), so a new model goes where its menu number should be, and
# the names kiln.sh's messages list: lib_python.sh reads them from here.
DISK_ORDER = ["qwen4-35b", "qwen4-35b-ablit",
              "base", "ablit", "9b", "4b",
              "gemma-31b", "gemma-26b", "gemma-12b", "gemma-e4b",
              "inkling-mini", "inkling-mini-ablit",
              "glimmer-30b"]

# How capable each model is, for kiln tui's Models list: Artificial
# Analysis's figures (artificialanalysis.ai/models), read 2026-12-19,
# each at its best effort level and at full precision.
#
# INTELLIGENCE_INDEX, 0 to 100, is what the list shows, where a model
# has it. PROGRESS_INDEX rates more of them on a scale of its own
# (o3-mini (high) is 220, GPT-5.5 (xhigh) 320): the list is ordered by
# it (control.ranked) and shows it, marked "PI", where there is no
# other. A few points between two models mean nothing.
#
# To update, read both tables again and change the numbers and the date
# here, in tui_app.EXPLAIN and in docs/reference.md.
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
# Nobody rates an abliterated build on its own: it is listed with the
# model it came from.
RATED_AS = {"qwen4-35b-ablit": "qwen4-35b", "ablit": "base",
            "inkling-mini-ablit": "inkling-mini"}
# On neither index: listed after the rated models. A new family goes in
# one of the three (test_hardware).
UNRATED = ("9b", "4b")


def progress_index(family):
    """The family's Progress Index (PROGRESS_INDEX), or None where
    nobody has rated it."""
    return PROGRESS_INDEX.get(RATED_AS.get(family, family))


def intelligence_index(family):
    """The family's 0-100 Intelligence Index (INTELLIGENCE_INDEX), or
    None where it has not been scored on it."""
    return INTELLIGENCE_INDEX.get(RATED_AS.get(family, family))

# Older names for the Qwen3.8 variants, still taken wherever one is named.
VARIANT_ALIASES = {"stock": "base", "abliterated": "ablit",
                   "9B": "9b", "4B": "4b"}
