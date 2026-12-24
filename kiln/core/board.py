"""The status board, `kiln status`.

    kiln/__main__.py board unix PLATFORM      for kiln.sh
    kiln/__main__.py board windows [--color]  for kiln.bat
    kiln/__main__.py board picker             the menu of kiln start on
                                              Windows, for launch.bat

The shell prints the banner and this the rest, worded as each of the two
always has. The slow questions (llama-server, nvidia-smi, the process
list) are asked once each and at the same time. Everything is written in
one go at the end, so a board that fails prints nothing and the shell's
own short one takes over.
"""
import argparse
import concurrent.futures
import contextlib
import fnmatch
import functools
import glob
import io
import locale
import os
import re
import shutil
import sys

from kiln.core import config, control, features, hardware, inventory, menus, server
from kiln.core.paths import ROOT

MODELS = os.path.join(ROOT, "models")
RULE = "-" * 60
SHORT_KEY = server.SHORT_KEY
# The end of a card's line from nvidia-smi: its memory.
CARD = re.compile(r",\s*(\d+) MiB\s*$")

# kiln.sh's weights rows: the file names, those of another row to leave
# out, and the label.
UNIX_ROWS = (
    ("Qwen4-35B-A3B-*", "Qwen4-35B-A3B-Uncensored-", "Qwen4-35B-A3B", "qwen4-35b"),
    ("Qwen4-35B-A3B-Uncensored-*", "", " abliterated", "qwen4-35b"),
    ("Qwen3.8-27B-*", "", "Qwen3.8-27B", ""),
    ("Huihui-Qwen3.8-27B-abliterated-*", "", " abliterated", ""),
    ("Qwen3.8-9B-*", "", " 9B distill", ""),
    ("Qwen3.8-4B-*", "", " 4B distill", ""),
    ("gemma-4-*", "", "Gemma 4", "gemma-12b"),
    ("Inkling-2-Mini-*", "Inkling-2-Mini-abliterated-", "Inkling 2 Mini", "inkling-mini"),
    ("Inkling-2-Mini-abliterated-*", "", " abliterated", "inkling-mini"),
    ("Muse-Glimmer-1.5-30B-*", "", "Muse Glimmer", "glimmer-30b"),
)
# The lines that need a newer llama.cpp than Qwen3.8 does. One build
# serves every model, so the newest need is the one that counts.
NEWER = (("gemma-12b", "Gemma 4"), ("inkling-mini", "Inkling 2 Mini"),
         ("qwen4-35b", "Qwen4-35B-A3B"), ("glimmer-30b", "Muse Glimmer 1.5"))


# ---- what both boards ask ------------------------------------

LOADING = " The model is still loading. The server refuses requests until it is up."


def installed():
    exe = control.llama_binary()
    return os.path.isfile(exe) and (control.WINDOWS or os.access(exe, os.X_OK))


def gpu_lines():
    """The name and memory of each card, as nvidia-smi prints them, and
    whether it was happy. None without an nvidia-smi. With its driver down
    it prints an error in their place, on stdout, which is no card."""
    if not shutil.which("nvidia-smi"):
        return None
    proc = control.run(["nvidia-smi", "--query-gpu=name,memory.total",
                        "--format=csv,noheader"])
    if proc is None:
        return [], False
    good = proc.returncode == 0
    return [line for line in proc.stdout.splitlines()
            if good or CARD.search(line)], good


def recommended(gpus):
    """hardware.py's REC_ and TIER_ values for the largest card."""
    vram = 0
    for line in gpus[0] if gpus and gpus[1] else ():
        m = CARD.search(line)
        vram = max(vram, int(m.group(1)) if m else 0)
    # With no size yet hardware.py looks for a card itself: one that is
    # not NVIDIA's.
    return dict(hardware.recommend_rows(argparse.Namespace(
        vram=vram, family=None, quant=None)))


def unfit(rec):
    """What follows the tier when there is no pick. Without the card's size
    nobody knows whether anything fits."""
    return "" if rec.get("REC_REASON") == "no-gpu" else "  nothing here fits"


def kiln_version():
    """(version, newer version or "")."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        features.module("selfupdate").notice(ROOT)
    pairs = dict(line.split("=", 1) for line in out.getvalue().splitlines()
                 if "=" in line)
    return pairs.get("KILN_VERSION", ""), pairs.get("KILN_UPDATE", "")


def key_shown(first_line_only):
    """The key's first characters and its last, enough to recognise it
    by, or None when there is no key yet."""
    try:
        with open(os.path.join(ROOT, "api_key.txt"), "rb") as fh:
            key = fh.read().decode("utf-8", "surrogateescape")
    except OSError:
        return None
    key = (key.split("\n")[0] if first_line_only else key.replace("\n", "")
           ).replace("\r", "")
    return (key[:6], "..." + key[-4:]) if len(key) >= SHORT_KEY else ("********", "")


def model_names(disk):
    """Visible GGUF names in shell order, shared by all the board's rows."""
    found = fnmatch.filter(disk.names or (), "*.gguf")
    return sorted(sorted(n for n in found if not n.startswith(".")),
                  key=functools.cmp_to_key(locale.strcoll))


def empty_files(names, disk):
    """Weights of no bytes, as an interrupted copy or a full disk leaves:
    they have a model's name, and llama-server cannot load them."""
    return [name for name in names if disk.size(name) == 0]


def quants_on_disk(disk=None):
    """{model: the quant kiln start would take}, for each on disk."""
    disk = disk or inventory.scan(MODELS)
    return {fid: quant for fid in hardware.MODELS
            if (quant := hardware.on_disk(fid, disk))}


def needs(fids):
    """(the oldest llama.cpp build that runs all of these models, the
    name of the line that needs it), or (0, "")."""
    return max(((hardware.MODELS[fid]["min_build"], label)
                for fid, label in NEWER if fid in fids),
               key=lambda need: need[0], default=(0, ""))


def ask(**questions):
    """The answer to each question, all asked at once."""
    with concurrent.futures.ThreadPoolExecutor(len(questions)) as pool:
        waiting = {name: pool.submit(fn) for name, fn in questions.items()}
        # Here rather than in a thread: it takes over sys.stdout.
        answers = {"kiln": kiln_version()}
        answers.update((name, f.result()) for name, f in waiting.items())
    return argparse.Namespace(**answers)


def server_state(plat, port):
    """"stopped", "loading" or "running". Only kiln's own process counts,
    never what answers on the port, and /health on this machine then says
    whether that has loaded its model. Anything but a clear "not yet",
    another program in the way included, is "running"."""
    if not control.processes(plat, port)[0]:
        return "stopped"
    if not server.listening(port):
        return "loading"
    status = control.llama_health(control.roots(plat, port)[0], server.read_key())
    return "loading" if status == 503 else "running"


def facts(plat):
    """What takes a process each, for either board."""
    exe, there = control.llama_binary(), installed()
    port = control.server_port(plat)
    said = ask(
        build=lambda: hardware.llama_build(exe) if there else 0,
        # MTP speculative decoding merged in b9180. Ask for the flag, as
        # the start scripts do, rather than compare build numbers.
        mtp=lambda: there and "draft-mtp" in control.output(
            control.run([exe, "--help"], timeout=60)),
        gpus=gpu_lines,
        server=lambda: server_state(plat, port))
    said.there, said.port = there, port
    said.rec = recommended(said.gpus)
    return said


# ---- macOS and Linux -----------------------------------------

def weights_label(path):
    """A weights file's name, or for part 1 of a quant in parts the
    quant's. None for the other parts, so each quant is one row."""
    name = os.path.basename(path)
    m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", name)
    if not m:
        return name
    return ("%s.gguf (%d parts)" % (name[:m.start()], int(m.group(2)))
            if m.group(1) == "00001" else None)


def mac_gpu():
    def sysctl(name):
        return control.output(control.run(["sysctl", "-n", name])).strip()

    # Metal is Apple Silicon only. llama.cpp's Intel build runs on the CPU.
    return "%s (%s)" % (sysctl("machdep.cpu.brand_string"),
                        "Metal" if sysctl("hw.optional.arm64") == "1" else "CPU only")


def unix(plat):
    f = facts(plat)
    out = []

    def row(label, value):
        out.append("  %-14s %s" % (label, value))

    def rule():
        out.append(" " + RULE)

    version, update = f.kiln
    rule()
    row("kiln", (version or "unknown")
        + ("  %s available  ./kiln.sh self-update" % update if update else ""))
    if f.there:
        row("llama.cpp", "installed" + ("  build %d" % f.build if f.build else ""))
        row("MTP support", "available" if f.mtp else
            "unavailable  build predates b9180")
    else:
        row("llama.cpp", "not installed    ./kiln.sh setup")
    # The tunnel's row, unless it is turned off.
    if features.is_on("tunnel"):
        row("cloudflared", "installed" if features.module("tunnel").installed(plat)
            else "not installed")
    if f.gpus is not None:
        row("GPU", (f.gpus[0] or ["nvidia-smi did not answer"])[0])
    elif plat == "mac":
        row("GPU", mac_gpu())
    rec = f.rec
    row("profile", rec["TIER_LABEL"] + ("  runs %s %s at %dK ctx" % (
        rec["REC_FAMILY"], rec["REC_QUANT"], rec["REC_CTX"] // 1024)
        if rec.get("REC_QUANT") else unfit(rec)))

    rule()
    disk = inventory.scan(MODELS)
    names = model_names(disk)
    found, newer = False, set()
    for pattern, but, label, line in UNIX_ROWS:
        for path in fnmatch.filter(names, pattern + ".gguf"):
            name = weights_label(path)
            if (name and not (but and name.startswith(but))
                    and hardware.complete_weights(disk, path)):
                row(label, name)
                found = True
                newer.add(line)
    if not found:
        row("weights", "none         ./kiln.sh get")
    empty = empty_files(names, disk)
    for name in empty:
        row("empty file", name + "  0 bytes, cannot load")

    rule()
    row("server", f.server)
    key = key_shown(first_line_only=False)
    row("API key", "".join(key) + "   ./kiln.sh key show" if key else
        "not generated yet")
    rule()
    out.append("")

    # The first unmet dependency, so following it repeatedly walks an
    # empty checkout all the way to a served model.
    need, who = needs(newer)
    if not f.there:
        out.append(" Next:  ./kiln.sh setup    install llama.cpp")
    elif not f.mtp:
        out.append(" Next:  ./kiln.sh update   upgrade llama.cpp for MTP "
                   "speculative decoding")
    elif empty:
        out += [" Next:  ./kiln.sh doctor --no-inference   models/%s is empty"
                % empty[-1],
                "        (./kiln.sh get replaces an empty file)"]
    elif not found and rec.get("REC_TOTAL_GB"):
        out += [" Next:  ./kiln.sh get      download the weights, ~%s GB"
                % rec["REC_TOTAL_GB"],
                "        (./kiln.sh get --dry-run lists the files and "
                "fetches nothing)"]
    elif not found:
        out.append(" Next:  ./kiln.sh get      download the weights")
    elif 0 < f.build < need:
        out.append(" Next:  ./kiln.sh update   %s needs llama.cpp b%d or "
                   "newer; this is b%d" % (who, need, f.build))
    elif f.server == "stopped":
        out.append(" Next:  ./kiln.sh start    start a model")
    elif f.server == "loading":
        out.append(LOADING)
    else:
        hint = next_hint("sh")
        if hint.get("NEXT_NOTE"):
            out.append(" " + hint["NEXT_NOTE"])
        if hint.get("NEXT_VERB"):
            out.append(" Next:  ./kiln.sh %-8s %s" % (
                hint["NEXT_VERB"], hint.get("NEXT_TEXT", "")))
    out.append("")
    return out


def next_hint(front):
    """The first hint a feature that is on gives for a server that is
    up: OpenCode, pi, then Cursor."""
    return dict(line.split("=", 1) for line in features.next_lines(front))


# ---- Windows -------------------------------------------------

def windows(color):
    # lib_ui.bat's palette.
    ok, warn, err, accent, high, mute, end = (
        "\033[%dm" % c if color else "" for c in (92, 93, 91, 96, 97, 90, 0))

    def c(tint, text):
        return "%s%s%s" % (tint, text, end)

    f = facts("windows")
    tunnel_on = features.is_on("tunnel")
    tunnel = features.module("tunnel")
    disk = inventory.scan(MODELS)
    names = model_names(disk)
    quants = quants_on_disk(disk)
    empty = empty_files(names, disk)
    absent = c(mute, "not downloaded")
    out = []

    def row(label, value):
        out.append("  %s %s" % (c(mute, "%-14s" % label), value))

    def rule():
        out.append(" " + c(mute, RULE))

    def there(name):
        return any(disk.size(n) for n in fnmatch.filter(names, name + ".gguf"))

    def weights(fid):
        return c(ok, quants[fid]) if fid in quants else absent

    def extras(stem, draft):
        """Which of a model's own draft model and projector are there."""
        return "   %s   %s" % (
            c(ok, draft) if there("%s-%s-*" % (
                "dflash" if draft.startswith("DFlash") else "mtp", stem))
            else c(mute, "no " + draft),
            c(ok, "vision") if there("mmproj-%s-*" % stem) else c(mute, "no vision"))

    rule()
    version, update = f.kiln
    row("kiln", (c(high, version) if version else c(mute, "unknown"))
        + ("  %s  %s" % (c(warn, update + " available"),
                         c(mute, "kiln self-update")) if update else ""))
    if f.there:
        row("llama.cpp", "%s  %s" % (c(ok, "installed"),
                                     c(mute, "build %s" % (f.build or odd_build()))))
        row("MTP support", c(ok, "available") if f.mtp else "%s  %s" % (
            c(warn, "unavailable"), c(mute, "build predates b9180")))
    else:
        row("llama.cpp", c(err, "not installed"))
        row("MTP support", c(mute, "-"))
    if tunnel_on:
        row("cloudflared", c(ok, "installed") if tunnel.installed("windows") else
            "%s  %s" % (c(warn, "missing"), c(mute, "local only, no tunnel")))
    gpus = [line for line in (f.gpus or [[]])[0] if line]
    row("GPU", c(high, gpus[-1]) if gpus else c(
        warn, "nvidia-smi not found" if f.gpus is None
        else "nvidia-smi did not answer"))
    rec = f.rec
    row("profile", c(high, rec["TIER_LABEL"]) + (c(
        mute, "  runs %s %s at %dK ctx" % (rec["REC_FAMILY"], rec["REC_QUANT"],
                                           rec["REC_CTX"] // 1024))
        if rec.get("REC_QUANT") else c(warn, unfit(rec))))
    row("disk free", disk_free(high, mute, c))

    # The two that are always listed, and the opt-in ones once they are
    # on disk. The first of a pair that is there shows what they share.
    rule()
    qwen4 = "qwen4-35b" in quants or "qwen4-35b-ablit" in quants
    shared = extras("Qwen4-35B-A3B", "MTP head") if qwen4 else ""
    row("Qwen4-35B-A3B", weights("qwen4-35b")
        + (shared if "qwen4-35b" in quants else ""))
    if "qwen4-35b-ablit" in quants:
        row(" abliterated", weights("qwen4-35b-ablit")
            + ("" if "qwen4-35b" in quants else shared))
    row("Qwen3.8-27B", weights("base"))
    row(" abliterated", weights("ablit"))
    row(" 9B distill", weights("9b"))
    row(" 4B distill", weights("4b"))
    gemma = [(name, quants[fid]) for name, fid in (
        ("31B", "gemma-31b"), ("26B-A4B", "gemma-26b"),
        ("12B", "gemma-12b"), ("E4B", "gemma-e4b")) if fid in quants]
    if gemma:
        row("Gemma 4", "".join(c(ok, "%s %s" % g) + "  " for g in gemma))
    inkling = "inkling-mini" in quants or "inkling-mini-ablit" in quants
    if inkling:
        row("Inkling 2 Mini", weights("inkling-mini"))
    if "inkling-mini-ablit" in quants:
        row(" abliterated", weights("inkling-mini-ablit"))
    glimmer = "glimmer-30b" in quants
    if glimmer:
        row("Muse Glimmer", weights("glimmer-30b")
            + extras("Muse-Glimmer-1.5-30B", "DFlash drafter"))
    # The 27B's pair. With Qwen4 on disk and no 27B, it would say "no MTP
    # head" about files Qwen4 never uses, so it goes. mmproj-F16.gguf is
    # the name unsloth gave its projector; any mmproj-* would be Gemma's.
    if not qwen4 or "base" in quants or "ablit" in quants:
        row("shared files", "%s   %s" % (
            c(ok, "MTP head") if there("mtp-Qwen3.8-27B-*") else c(mute, "no MTP head"),
            c(ok, "vision") if there("mmproj-F16") or there("mmproj-Qwen3.8-27B-*")
            else c(mute, "no vision")))
    for name in empty:
        row("empty file", c(warn, name) + "  " + c(mute, "0 bytes, cannot load"))

    rule()
    up = f.server != "stopped"
    row("server", "%s  %s" % (c(ok if f.server == "running" else warn, f.server),
                              c(mute, "port %d" % f.port))
        if up else c(mute, "stopped"))
    key = key_shown(first_line_only=True)
    row("API key", c(high, key[0]) + c(mute, key[1] + "   kiln key show") if key else
        c(mute, "not generated yet"))
    if tunnel_on:
        url = tunnel.log_url("cloudflared-err.log")[0] if up else ""
        row("tunnel", c(high, url + "/v1") if url else c(mute, "none"))
    rule()
    out.append("")

    # The one thing to do next. Ordered by dependency, first match wins,
    # so the hint is always the step that unblocks the rest.
    need, who = needs([fid for on, fid in (
        (glimmer, "glimmer-30b"), (qwen4, "qwen4-35b"),
        (inkling, "inkling-mini"), (gemma, "gemma-12b")) if on])
    if not f.there:
        hint = ("setup", 4, "install llama.cpp and cloudflared")
    elif not f.mtp:
        hint = ("update", 3, "upgrade llama.cpp for MTP speculative decoding")
    elif not quants and not empty:
        hint = ("get", 6, "download the weights kiln hardware recommends")
    elif 0 < f.build < need:
        hint = ("update", 3, "%s needs llama.cpp b%d or newer" % (who, need))
    elif empty:
        hint = ("doctor --no-inference", 4, "empty GGUF file in models")
    elif not up:
        hint = ("start", 4, "start a model")
    elif f.server == "loading":
        hint = ("", 0, "")
        out += [LOADING, ""]
    else:
        kv = next_hint("bat")
        hint = (kv.get("NEXT_VERB"), int(kv.get("NEXT_GAP", 0)) + 1,
                kv.get("NEXT_TEXT", ""))
    if hint[0]:
        out += [" %s  %s%s%s" % (c(high, "Next:"), c(accent, "kiln " + hint[0]),
                                 " " * hint[1], hint[2]), ""]
    return out


def odd_build():
    """What a build with no number calls itself after "version:"."""
    said = control.output(control.run([control.llama_binary(), "--version"]))
    lines = [line.split() for line in said.splitlines() if "version:" in line]
    return lines[-1][1] if lines and len(lines[-1]) > 1 else "0"


def disk_free(high, mute, c):
    """On the drive models are downloaded to, which is not always C:, nor
    the checkout's when models is a link."""
    path = os.path.realpath(MODELS if os.path.isdir(MODELS) else ROOT)
    drive = path[:2]
    try:
        free = shutil.disk_usage(path).free
    except OSError:
        return c(mute, "unknown")
    return "%s  %s" % (c(high, "%d GB" % round(free / 2 ** 30)),
                       c(mute, "on " + drive))


def picker():
    """launch.bat's menu: "T|" and a line to show, or "V|" and a
    NAME=VALUE to set. COUNT is the number of choices, ID1 to IDn the
    models they stand for. DEFAULT_MODEL is the user's own (kiln default),
    where one is saved."""
    rec = dict(hardware.recommend_rows(argparse.Namespace(
        vram=0, family=None, quant=None)))
    pick = rec.get("REC_FAMILY") or ""
    # Any projector counts here, as it always has: the size is a guide.
    shared = all(glob.glob(os.path.join(glob.escape(MODELS), name))
                 for name in ("mtp-Qwen3.8-27B-*.gguf", "mmproj-*.gguf"))
    out = ["T|" + line for line in menus.start(
        pick, rec.get("TIER_LABEL"), quants_on_disk(), shared)]
    saved = config.default_model()
    values = [("REC_FAMILY", pick), ("COUNT", len(menus.DISK_ORDER)),
              ("DEFAULT_MODEL", saved if saved in hardware.MODELS else "")]
    values += [("ID%d" % n, fid) for n, fid in enumerate(menus.DISK_ORDER, 1)]
    return out + ["V|%s=%s" % pair for pair in values]


def main(argv):
    if argv[1:2] == ["picker"]:
        print("\n".join(picker()))
        return 0
    try:
        locale.setlocale(locale.LC_COLLATE, "")
    except locale.Error:
        pass
    if argv[1:2] == ["windows"]:
        lines, end = windows("--color" in argv), "\r\n"
    elif argv[1:2] == ["unix"] and len(argv) == 3:
        lines, end = unix(argv[2]), "\n"
    else:
        sys.stderr.write("usage: board unix PLATFORM | windows [--color] | picker\n")
        return 2
    sys.stdout.flush()
    sys.stdout.buffer.write("".join(line + end for line in lines).encode(
        "utf-8", "surrogateescape"))
    sys.stdout.buffer.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
