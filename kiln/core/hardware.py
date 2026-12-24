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
holds a KV-cache model and a search over the registry in models.py. Two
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
entries, in models.py.

Usage:
    hardware.py --detect                 what is in this machine
    hardware.py --recommend              what to download and run on it
    hardware.py --size-model PATH [...]  context for a file already on disk
    hardware.py --table [gemma|inkling|qwen4|glimmer]  the docs/models.md matrix
"""

import argparse
import os
import re
import shutil
import subprocess  # noqa: F401 -- hardware.subprocess, for the tests
import sys

from kiln.core import config, inventory, models, probes
# The registry and the probes, under the names the rest of kiln uses.
from kiln.core.models import (  # noqa: F401
    DISK_ORDER, FAMILY_ORDER, GEMMA_ORDER, GEMMA_QUANTS, GEMMA_SAMPLING,
    GLIMMER_ORDER, GLIMMER_REPO, GLIMMER_SAMPLING, INKLING_ABLIT_REPO,
    INKLING_ORDER, INKLING_REPO, INKLING_SAMPLING, INTELLIGENCE_INDEX,
    MODELS, PROGRESS_INDEX, QUANTS_27B, QUANTS_DISTILL, QWEN4_ABLIT_REPO,
    QWEN4_ORDER, QWEN4_REPO, QWEN_MMPROJ, QWEN_MTP_HEADS, QWEN_MTP_REPO,
    QWEN_SAMPLING, RATED_AS, SIBLINGS, UNRATED, VARIANT_ALIASES, Extra,
    intelligence_index, progress_index)
from kiln.core.paths import MODELS_DIR, ROOT
from kiln.core.probes import (  # noqa: F401
    BANDWIDTH_GBS, GPU_NOW, MIB, _run, _windows_cores, _windows_ram_bytes,
    detect_free_disk_mib, gpu_now, llama_build, mib, parse_gpu_now)

# Fixed VRAM costs that do not scale with context, as measured on the
# 5090. The same allocations on any card.
COMPUTE_BUF_MIB = 2048   # at --ubatch-size 1024
DRIVER_RESERVE  = 1536   # desktop compositor / driver overhead

# The share of what is left that context may take: buffers fragment and
# the compute buffer grows, so aiming at all of it runs out of memory.
SAFETY = 0.85

# The context kiln is for: an agent sends tens of thousands of tokens
# before the model writes a line. Quality is maximised subject to this
# bar, so it decides every trade below. 96K reproduces the setup chosen
# by hand for a 32 GB card (docs/NOTES.md); 64K would take a better
# quant with a small MTP head and no vision, 128K fits nothing there.
MIN_CTX_DEFAULT = 98304


def min_ctx(text):
    """KILN_MIN_CTX as tokens: 98304 or 96K. Empty counts as not set,
    and so, after a word on stderr, does anything else: this runs on
    import, so raising here turned off every feature that sizes."""
    m = re.match(r"(\d{1,9})\s*([kK]?)\Z", (text or "").strip())
    if m:
        return int(m.group(1)) * (1024 if m.group(2) else 1)
    if (text or "").strip():
        sys.stderr.write("kiln: KILN_MIN_CTX=%s is not a number of tokens "
                         "(98304 or 96K), so kiln uses 96K.\n" % text)
        # Said once: run as a command, this file is also imported.
        os.environ.pop("KILN_MIN_CTX", None)
    return MIN_CTX_DEFAULT


# KILN_MIN_CTX=32K favours quality on short prompts, 200K favours window.
MIN_CTX = min_ctx(os.environ.get("KILN_MIN_CTX"))

# Round context down to whole blocks; llama.cpp pads to these anyway.
CTX_BLOCK = 4096


# ---------------------------------------------------------------
#  Backend
#
#  Sizing and speed settings were measured on CUDA. An entry holds the
#  CUDA values, and "non_cuda" what every other backend gets instead.
#  Decided without a subprocess, since --variant runs on every start,
#  and applied at import, so that control.py and the client configs size
#  windows as kiln start does. main() applies it again for a
#  hypothetical card (--vram, --table), which is an NVIDIA one.
# ---------------------------------------------------------------

LLAMA_BIN = os.path.join(ROOT, "llama-bin")


def installed_build_is_cuda():
    """probes.installed_build_is_cuda for llama-bin/."""
    return probes.installed_build_is_cuda(LLAMA_BIN)


def backend_is_cuda(hypothetical=False):
    """KILN_BACKEND, else a hypothetical card, else (never on macOS) the
    build in llama-bin/, else nvidia-smi on PATH, which is when the
    installers fetch the CUDA build. The build comes before nvidia-smi:
    with an old driver the Unix installer fetches Vulkan or the CPU's."""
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


def set_backend(cuda):
    """Set every family up for CUDA (True) or any other backend (False)."""
    global ON_CUDA
    ON_CUDA = cuda
    models.set_backend(cuda)


# Run as a command, this file is also imported, by community.py say. That
# second copy keeps the backend already set: main() may have set another
# one for a hypothetical card, and MODELS is the same for both.
set_backend(backend_is_cuda() if models.ON_CUDA is None else models.ON_CUDA)

# Named consumer tiers: for show, nothing branches on them.
TIERS = [
    (46000, "48GB",  "48 GB (A6000 / 6000 Ada / L40S)"),
    (30000, "32GB",  "32 GB (RTX 5090)"),
    (22000, "24GB",  "24 GB (3090 / 4090 / 7900 XTX)"),
    (15000, "16GB",  "16 GB (4060 Ti 16G / 5060 Ti 16G / 9070 XT)"),
    (11000, "12GB",  "12 GB (3060 12G / 5070)"),
    (7000,  "8GB",   "8 GB (3070 / 4060)"),
    (0,     "small", "under 8 GB"),
]


def tier_for(vram_mib):
    if not vram_mib:        # detect_gpu's "no idea"
        return "unknown", "GPU memory not readable"
    for floor, tid, label in TIERS:
        if vram_mib >= floor:
            return tid, label
    return "small", "under 8 GB"


# ---------------------------------------------------------------
#  Detection
#
#  The probes are in probes.py. The ones below are called through here
#  with this module's helpers, so a caller or a test that replaces one of
#  those on hardware changes what they find.
# ---------------------------------------------------------------

def detect_gpu():
    """(vram_mib, name, vendor). vram_mib 0 means 'no idea', which is
    a different situation from 'too small' and gets different advice."""
    return probes.detect_gpu(_run)


def memory_bandwidth(name):
    """Peak GB/s from the GPU name, or zero for an unknown configuration."""
    return probes.memory_bandwidth(name, _run)


def detect_cores():
    """Physical cores, or an estimate where the system will not say."""
    return probes.detect_cores(_run, _windows_cores)


def detect_ram_mib():
    """System RAM in MiB, or 0 when it cannot be read."""
    return probes.detect_ram_mib(_run, _windows_ram_bytes)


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
#  (docs/NOTES.md, "Slots and the RAM cache", has the measurements)
# ---------------------------------------------------------------
# One slot unless `kiln slots N` says more. With more, the start scripts
# pass --kv-unified: the slots share the one window --ctx-size opened,
# and a conversation that runs alone has all of it.
#
# The VRAM a slot past the first costs, taken off the card before the
# window is sized.
SLOT_MIB = 96
# The tokens counted for each conversation beside the main one: a
# subagent's own was 12K to 25K.
SLOT_CTX = 32768
# The most slots kiln suggests: as far as was measured.
SLOTS_SUGGESTED = 4
# A conversation that has lost its slot is kept in system RAM, up to
# --cache-ram. llama.cpp's own limit drops a long main conversation
# while its subagents work, and it is then read again from the start.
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


def slots_wanted(settings=None):
    """The most slots a start opens: what `kiln slots N` saved, or more
    where a running feature needs them (Feature.min_slots: the judge
    takes two, so a tool call it is asked about need not wait behind a
    reply), or KILN_SLOTS for one start."""
    from kiln.core import features
    forced = config.slots_forced()
    if forced:
        return forced
    if settings is None:
        settings = config.snapshot()
    return max(settings["slots"], features.min_slots(settings))


def slots_open(whole, wanted=None):
    """The slots a start opens for a model whose window, opened with one
    slot, is `whole` tokens: as many as slots_wanted and no more than
    the window has room for (slots_for), so that one setting suits a
    model with a small window too. KILN_SLOTS is for one start, and is
    taken as it is."""
    return config.slots_forced() or min(wanted or slots_wanted(), slots_for(whole))


def session_ctx(ctx, slots):
    """The window a client is told one conversation has, when slots
    share ctx tokens: the whole of it less SLOT_CTX for each other slot,
    so a main conversation that fills its share leaves the subagents
    theirs. Never under half, which only a window too small to share
    comes to. With one slot it is the window."""
    if slots <= 1 or ctx <= 0:
        return ctx
    return max(ctx - (slots - 1) * SLOT_CTX, ctx // 2)


def _cache_ram_set():
    """KILN_CACHE_RAM as MiB, or None when it is not set or no number."""
    try:
        return max(0, int(os.environ.get("KILN_CACHE_RAM", "")))
    except ValueError:
        return None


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
    forced = _cache_ram_set()
    if forced is not None:
        return forced
    if sys.platform == "darwin" or not on_card:
        return 0
    if ram_mib is None:
        ram_mib = detect_ram_mib()
    want = min(ram_mib // 2 - CACHE_RAM_SPARE, CACHE_RAM_MAX)
    return want if want > CACHE_RAM_LLAMA else 0


def window(fam, vram_mib, files_mib, slots=1):
    """The window a start opens for (weights, MTP head, projector), in
    MiB each, with that many slots sharing it: each slot past the first
    takes its SLOT_MIB off the card first."""
    return fam_context(fam, max(0, vram_mib - SLOT_MIB * (slots - 1)),
                       *files_mib)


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


def has_bytes(path):
    """Whether a model file is there. An empty one is not: it is what a
    failed download or a full disk leaves, and nothing loads it."""
    return bool(inventory.file_size(path))


def weights_bytes(path, disk=None):
    """Bytes of the weights at path, all parts together. OSError when
    a part is missing."""
    if disk is None:
        return sum(os.path.getsize(p) for p in parts_of(path))
    total = 0
    for name in parts_of(os.path.basename(path)):
        size = disk.size(name)
        if size is None:
            raise FileNotFoundError(name)
        total += size
    return total


def file_mib(path, disk=None):
    """A head's or a projector's MiB, 0 when there is none."""
    if not path:
        return 0
    size = disk.size(os.path.basename(path)) if disk else inventory.file_size(path)
    return mib(size or 0)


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


# Preference among configurations that all clear the bar, compared left
# to right, higher better:
#
#  1. has MTP        1.5-2x the generation speed, worth more to an agent
#                    than a better quant.
#  2. quant rank     Tool calls get weaker as it falls.
#  3. MTP precision  A small effect on draft acceptance.
#  4. vision         A bonus, not the job.
#  5. context        Tie-break: all of these cleared the bar.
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


def _configs(vram_mib, family_id, quant=None):
    """(quant's index, plan) for every (quant x MTP x vision) of a
    family that loads on this card, or of one quant of it."""
    fam = MODELS[family_id]
    for idx, (q, qbytes) in enumerate(fam["quants"]):
        if quant and q != quant:
            continue
        for mtp_id, mmproj_id in _combos(family_id):
            mtp_mib = mib(fam["mtp_heads"][mtp_id].bytes) if mtp_id else 0
            mm_mib = mib(fam["mmproj"][mmproj_id].bytes) if mmproj_id else 0
            ctx = fam_context(fam, vram_mib, gpu_mib(fam, q, qbytes),
                              mtp_mib, mm_mib)
            if ctx:
                yield idx, {"family": family_id, "quant": q,
                            "quant_bytes": qbytes, "mtp": mtp_id,
                            "mmproj": mmproj_id, "ctx": ctx}


def plan_for(vram_mib, family_id, quant=None, quality_floor=True):
    """Best configuration of one family on this card, or None.

    Every combination that clears the bar is ranked by _score. Walking
    them in a fixed order cannot express the trade: the first to clear
    the bar won, which dropped the MTP head to afford a bigger quant.

    The quality floor is for a quant kiln picks. One that was named is
    ranked like any other, and _flagged says it is below the floor.
    """
    fam = MODELS[family_id]
    floor = len(fam["quants"]) - 1
    if quality_floor and not quant:
        floor = fam.get("min_quality", floor)

    best, best_key = None, None
    for idx, plan in _configs(vram_mib, family_id, quant):
        if idx > floor or plan["ctx"] < MIN_CTX:
            continue
        key = _score(fam, idx, plan["mtp"], plan["mmproj"], plan["ctx"])
        if best_key is None or key > best_key:
            best, best_key = plan, key
    if best:
        return _flagged(best, fam)
    # Named: what that choice yields, even under the bar.
    return _roomiest(vram_mib, [family_id], quant) if quant else None


def _roomiest(vram_mib, family_ids, quant=None):
    """The configuration of these families with the largest window,
    under the bar or not, or None if nothing loads."""
    best = None
    for fam_id in family_ids:
        for _, plan in _configs(vram_mib, fam_id, quant):
            if best is None or plan["ctx"] > best["ctx"]:
                best = plan
    return best and _flagged(best, MODELS[best["family"]])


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
    print(" %s%s%s" % (c(90), ("kiln get" if win else "./kiln.sh get") + (
        "   downloads exactly this" if dict(wanted)["REC_OK"] else
        " NAME   downloads the model you name; kiln has no pick here"), c(0)))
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
    # Said here, once a start, and not where they are read: kiln tui asks
    # there all the time.
    if os.environ.get("KILN_SLOTS", "").strip() and not config.slots_forced():
        sys.stderr.write("kiln: KILN_SLOTS=%s is not a whole number from 1 to "
                         "%d, so it is not used.\n"
                         % (os.environ["KILN_SLOTS"], config.SLOTS_MAX))
    if os.environ.get("KILN_CACHE_RAM", "").strip() and _cache_ram_set() is None:
        sys.stderr.write("kiln: KILN_CACHE_RAM=%s is not a number of MiB, so "
                         "it is not used.\n" % os.environ["KILN_CACHE_RAM"])
    vram = args.vram if args.vram else detect_gpu()[0]
    weights = gpu_mib(fam, quant_of(fam, base), nbytes)
    files = weights, file_mib(args.mtp), file_mib(args.mmproj)

    # The window with one slot says how many slots there is room for;
    # ctx is the window this start opens with them.
    whole = window(fam, vram, files)
    wanted = slots_wanted()
    slots = slots_open(whole, wanted)
    ctx = whole if slots == 1 else window(fam, vram, files, slots)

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
        ("SLOTS_SET", wanted),
        ("SLOTS_SUGGESTED", slots_for(whole)),
        ("SESSION_CTX", session_ctx(ctx, slots)),
        ("CACHE_RAM", cache_ram_mib(on_card=ctx > 0) or ""),
        # Under this start.sh says that a window is small.
        ("MIN_CTX", MIN_CTX),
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


def cmd_build(args):
    emit([("BUILD", llama_build(args.build))])
    return 0


def complete_weights(disk, name):
    """Every part must be present and nonempty to offer a quant for use."""
    parts = parts_of(name)
    return bool(parts) and all(disk.size(p) for p in parts)


def installed_quants(fam_id, models_dir):
    """Complete quants in the same preference order as kiln start."""
    fam = MODELS[fam_id]
    disk = inventory.scan(models_dir)
    return (q for q, _ in fam["quants"]
            if complete_weights(disk, weights_file(fam, q)))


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

    disk = inventory.scan(models_dir)
    names = [n for q, _ in fam["quants"]
             for n in parts_of(weights_file(fam, q)) if disk.entry(n)]
    kept = []
    for name in dict.fromkeys(_extras(fam)):
        if not disk.entry(name):
            continue
        user = next((f for f, other in MODELS.items()
                     if f != fam_id and name in _extras(other)
                     and on_disk(f, disk)), "")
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
    disk = inventory.scan(args.models_dir)
    emit([("VARIANT", default_pick(lambda f: on_disk(f, disk),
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
