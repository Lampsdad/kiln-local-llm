"""The two model menus kiln shows on Windows: `kiln start`'s, which
launch.bat prints, and `kiln get`'s (download.py).

Choice N in both is the Nth family of models.DISK_ORDER. Its name, its
alias in Cursor and the llama.cpp build it needs come from the registry.
WORDS and GROUPS hold what else the menus say, so a new model is a line
in each. The text is ASCII: cmd prints it in the console's own code page.
"""
from collections import namedtuple

from kiln.core.models import DISK_ORDER, MODELS

# One model:
#   size    what it takes to download, for kiln start while it is not here
#   get     kiln get's few words about it
#   start   kiln start's, one or more lines
Words = namedtuple("Words", "size get start")
WORDS = {
    "qwen4-35b": Words(
        "36-52 GB", "Qwen's newest, MoE, 32 GB and up",
        "mixture of experts, 3B active; 32 GB and up"),
    "qwen4-35b-ablit": Words(
        "39-62 GB", "refusal behaviour removed",
        "OpenUncensored's ablation, with refusals removed and no\n"
        "safety evaluation"),
    "base": Words(
        "20 GB", "stock Qwen release",
        "stock Qwen release; refusal behaviour intact"),
    "ablit": Words(
        "21 GB", "refusal behaviour removed",
        "huihui-ai ablation of the same unsloth quants, with\n"
        "refusals removed and no safety evaluation"),
    "9b": Words(
        "6-10 GB", "third-party, text-only",
        "third-party distillation of Qwen3.8-2.4T into the\n"
        "Qwen3.5-9B architecture; text-only, no MTP"),
    "4b": Words(
        "3-5 GB", "third-party, text-only",
        "the same, at 4B; for 8 GB cards"),
    "gemma-31b": Words(
        "11-35 GB", "Google, dense, 32 GB and up",
        "dense; the quality pick for 32 GB and up"),
    "gemma-26b": Words(
        "10-28 GB", "Google, MoE, 3.8B active, fast",
        "mixture of experts, 3.8B active; fast, fits 24 GB"),
    "gemma-12b": Words(
        "4-14 GB", "Google, dense, 12-16 GB",
        "dense; for 12-16 GB cards"),
    "gemma-e4b": Words(
        "4-9 GB", "Google, small, weak at tool calls",
        "small and quick, but weak at tool calls"),
    "inkling-mini": Words(
        "18-29 GB", "Thinking Machines, MoE, 24 GB and up",
        "mixture of experts, 3.4B active; 24 GB and up"),
    "inkling-mini-ablit": Words(
        "18-29 GB", "refusal behaviour removed",
        "mrfakename's ablation of the same ggml-org quants, with\n"
        "refusals removed and no safety evaluation"),
    "glimmer-30b": Words(
        "16-19 GB", "Meta, dense, 24 GB and up",
        "dense, trained for 4 bits; 24 GB and up"),
}

# The models that belong together, in DISK_ORDER's order:
#   ids      all of them
#   start    what kiln start says above them
#   noted    the ones kiln get's note under its menu is about
#   get      that note. {n} is their choices, "7 to 10"
# {build} in either is the llama.cpp build the first of them needs.
Group = namedtuple("Group", "ids start noted get")
GROUPS = (
    Group(("qwen4-35b", "qwen4-35b-ablit"), """\
Qwen4 -- Qwen's newest, released 2026-12-03. Both builds
have an MTP head and vision, and need llama.cpp b{build} or
newer.""", ("qwen4-35b", "qwen4-35b-ablit"), """\
{n} are Qwen4-35B-A3B, stock and abliterated: MTP head and
vision, and they need llama.cpp b{build} or newer. The two share
the MTP head and the vision projector."""),
    Group(("base", "ablit", "9b", "4b"), """\
Qwen3.8 -- a dense 27B, and two small distills for smaller
cards.""", ("9b", "4b"), """\
{n} are Empero's distillations of Qwen3.8-2.4T-A95B into
the smaller Qwen3.5 architectures. They are NOT Qwen releases
and have no MTP head and no vision tower, but they beat a 27B
crushed into 2 bits on a small card."""),
    Group(("gemma-31b", "gemma-26b", "gemma-12b", "gemma-e4b"), """\
Gemma 4 -- Google's open models. kiln never picks these on
its own; each has its own MTP head and vision projector and
needs llama.cpp b{build} or newer.""",
          ("gemma-31b", "gemma-26b", "gemma-12b", "gemma-e4b"), """\
{n} are Gemma 4, which kiln never picks on its own. Each has
an MTP head and vision, and needs llama.cpp b{build} or newer."""),
    Group(("inkling-mini", "inkling-mini-ablit"), """\
Inkling 2 Mini -- Thinking Machines' open model, new on
2026-11-20. Also never picked on its own; it has vision, no
MTP head, and needs llama.cpp b{build} or newer.""",
          ("inkling-mini", "inkling-mini-ablit"), """\
{n} are Inkling 2 Mini, stock and abliterated, also opt-in:
vision, no MTP head, and they need llama.cpp b{build} or newer.
The two share a vision projector."""),
    Group(("glimmer-30b",), """\
Muse Glimmer 1.5 -- Meta's open model, new on 2026-12-18.
Also never picked on its own; it has vision and a DFlash
drafter in place of an MTP head, and needs llama.cpp b{build}
or newer.""", ("glimmer-30b",), """\
{n} is Muse Glimmer 1.5, also opt-in: vision, a DFlash drafter in
place of an MTP head, and it needs llama.cpp b{build} or newer."""),
)


def choice(typed):
    """The family that menu number TYPED stands for, or None."""
    return dict(zip(map(str, range(1, len(DISK_ORDER) + 1)), DISK_ORDER)).get(typed)


def choices(ids):
    """The numbers of IDS, which are next to each other in the menu."""
    first, last = DISK_ORDER.index(ids[0]) + 1, DISK_ORDER.index(ids[-1]) + 1
    if first == last:
        return str(first)
    return "%d %s %d" % (first, "and" if last == first + 1 else "to", last)


def row(fid, pick):
    """" * [1] Name", the star on the model this machine is sized for."""
    n = "[%d]" % (DISK_ORDER.index(fid) + 1)
    return " %s%4s %s" % ("*" if fid == pick else " ", n, MODELS[fid]["label"])


def about(group, text, indent):
    text = text.format(n=choices(group.noted), build=MODELS[group.ids[0]]["min_build"])
    return [indent + line for line in text.split("\n")]


def start(pick, tier, quants, shared):
    """kiln start's menu, as lines. PICK and TIER are what hardware.py
    recommends here, QUANTS the {model: quant} on disk, and SHARED whether
    the two files both 27B builds use are there: the first one fetched
    pays for them."""
    rule = "=" * 60
    out = [rule, " Which model do you want to serve?"]
    out += [" This machine: " + tier] if tier else []
    out += [rule, ""]
    for group in GROUPS:
        out += about(group, group.start, " " * 4) + [""]
        for fid in group.ids:
            size = WORDS[fid].size
            if fid in ("base", "ablit") and not shared:
                size += " + ~4 GB shared MTP/vision"
            out += [row(fid, pick)] + [" " * 7 + line for line in (
                "installed: " + quants[fid] if fid in quants else
                "not downloaded, ~" + size,
                *WORDS[fid].start.split("\n"),
                "Cursor model name: " + MODELS[fid]["alias"])] + [""]
    out += ["   [Q] quit", ""]
    out += ["   * = fits this machine best"] if pick else []
    out += [""]
    if not quants:
        out += [" Nothing downloaded yet -- picking one will fetch it.", ""]
    return out


def get(pick):
    """kiln get's menu, as lines."""
    out = [" Which build?", ""]
    for fid in DISK_ORDER:
        out.append(" %-32s%s" % (row(fid, pick) + "  ", WORDS[fid].get))
    out += ["", "     * = fits this machine best", ""]
    for group in GROUPS:
        out += about(group, group.get, "  ") + [""]
    return out
