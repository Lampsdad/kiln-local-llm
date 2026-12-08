#!/usr/bin/env python3
"""kiln bench, kiln quality, kiln clean and kiln rm, for both platforms:

    tools.py bench|quality unix|windows [check]
    tools.py clean unix|windows [DRIVE]
    tools.py rm unix|windows VARIANT [--yes]

Run by benchmark, quality and cleanup .sh/.bat, which stop the server
and pause where they always did. check runs only the tests made before
the server is stopped. kiln.sh and kiln.bat run rm themselves.
"""
import os
import platform
import shutil
import subprocess
import sys
import time

from kiln.core.download import ask

RULE = "=" * 60
DASH = "-" * 60
QWEN = "models/Qwen3.8-27B-%s.gguf"
CORPUS_URL = "https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip"
READ_BENCH_UNIX = """\
============================================================
 READING THESE RESULTS
  pp = prefill tok/s   tg = generation tok/s

 Section B: kiln starts Qwen3.8-27B at ub=1024 and sizes
  its context for that. If pp keeps climbing through
  ub=2048, this card would prefill faster with a larger
  ubatch. If it plateaus or OOMs at 2048, 1024 is right.

 Section C: q8_0 normally costs only a few percent vs f16
  while halving KV memory. If the gap is large, switch back
  to f16 and lower the context size instead.

 MTP speedup is NOT measured here -- llama-bench has no
  speculative-decoding path. Measure it live:
    1. ./kiln.sh start base, note tg in server.log
    2. ./kiln.sh start base --no-mtp, compare
============================================================"""
READ_BENCH_WINDOWS = """\
============================================================
 READING THESE RESULTS
  pp = prefill tok/s   tg = generation tok/s

 Section B: kiln starts Qwen3.8-27B at ub=1024 and sizes
  its context for that. If pp keeps climbing through
  ub=2048, this card would prefill faster with a larger
  ubatch. If it plateaus or OOMs at 2048, 1024 is right.

 Section C: q8_0 normally costs only a few percent vs f16
  while halving KV memory. If the gap is large, switch back
  to f16 and lower --ctx-size instead.

 MTP speedup is NOT measured here -- llama-bench has no
  speculative-decoding path. Measure it live:
    1. kiln start base, note tg in server.log
    2. kiln start base --no-mtp, compare
============================================================"""
READ_QUALITY = """
============================================================
 HOW TO READ THIS

 Look for "Mean KLD" in each block. Compare quants against
 each other, not against absolute thresholds.

 Also useful: "Same top p" -- the share of tokens where the
 quant picks the SAME most-likely token as Q8_0. For agentic
 coding this predicts tool-call reliability better than KLD,
 because a flipped argmax is what emits a broken brace.

 Decision rule: take the smallest quant whose Mean KLD is
 within ~2x of the next size up. A large jump marks the
 point where that quant stops being worth the VRAM saved.
============================================================"""
# Superseded weight files, and why each is safe to drop.
CANDIDATES = (("models/Qwen_Qwen3.6-35B-A3B-Q6_K_L.gguf", "previous default server model"),
              ("models/Qwen3.6-27B-UD-Q4_K_XL.gguf", "direct predecessor being replaced"),
              ("models/Qwen3-Coder-Next-UD-Q3_K_M.gguf", "superseded coder model"),
              ("models/Qwen3-Coder-Next-UD-TQ3_25bpw.gguf", "superseded coder model"))


class Stop(Exception):
    """Ends the tool with this exit code, as set -e ended the Unix scripts."""


def say(*text):
    for line in text:
        print(line)


def name(path):
    return path.replace("\\", "/").rsplit("/", 1)[-1]


def show(path):
    """cat / type: the file's bytes as they are."""
    sys.stdout.flush()
    with open(path, "rb") as fh:
        sys.stdout.buffer.write(fh.read())
    sys.stdout.buffer.flush()


def call(cmd, **kw):
    sys.stdout.flush()
    try:
        return subprocess.call(cmd, **kw)
    except OSError as e:
        sys.stderr.write("%s: %s\n" % (cmd[0], e.strerror))
        return 127


def captured(cmd, **kw):
    try:
        return subprocess.run(cmd, stdout=subprocess.PIPE, **kw).stdout
    except OSError:
        return b""


class Report:
    """The results file, written as each platform's script wrote it. On
    Windows a line ends in a space and CRLF: cmd's `echo text >> file`
    keeps the space before the >>."""

    def __init__(self, path, win):
        self.path, self.win = path, win
        self.eol = b"\r\n" if win else b"\n"
        open(path, "wb").close()

    def raw(self, data):
        with open(self.path, "ab") as fh:
            fh.write(data)

    def put(self, *lines):
        tail = " " if self.win else ""
        self.raw(b"".join((line + tail).encode() + self.eol for line in lines))

    def date(self):
        self.raw(time.strftime("%Y-%m-%d %H:%M").encode() + self.eol)

    def run(self, cmd):
        """cmd's output and errors go into the file. A failure ends the
        Unix tool; Windows carried on."""
        sys.stdout.flush()
        with open(self.path, "ab") as fh:
            rc = call(cmd, stdout=fh, stderr=subprocess.STDOUT)
        if rc and not self.win:
            raise Stop(rc)


def paths(win):
    """Path spelling, and the existence test each script used: Windows
    `if exist`, Unix `[ -f ]`."""
    if win:
        return (lambda p: p.replace("/", "\\")), os.path.exists
    return (lambda p: p), os.path.isfile


def found_tool(tool, win):
    if os.path.exists(tool) if win else os.access(tool, os.X_OK):
        return True
    print("ERROR: %s not found. %s" % (tool, "Run: kiln update" if win else
                                       "Run the install script for your platform."))
    return False


# ── bench ───────────────────────────────────────────────────
# The tuned values in the start scripts (-b 4096 -ub 1024, q8_0 KV) are
# reasoned from the architecture, not measured; this measures them:
# A. quant comparison, B. ubatch sweep, C. KV precision, D. depth.
# llama-bench does not exercise speculative decoding, so MTP gains do
# not appear here.
def ladder():
    """Every quant of the stock 27B, largest first, as the registry has them."""
    from kiln.core import hardware
    return [q for q, _ in hardware.MODELS["base"]["quants"]]


def bench_quant(win):
    """The quant B-D run on: the 32 GB card's pick and its neighbours
    first, as always, then any other quant of the 27B. kiln get base
    sizes the quant to the card (UD-IQ4_XS on 24 GB, UD-IQ2_S on
    16 GB), so whatever it downloaded is enough to run on."""
    fix, have = paths(win)
    order = ["UD-Q5_K_XL", "UD-Q4_K_XL", "UD-Q6_K_XL", "Q8_0"]
    order += [q for q in ladder() if q not in order]
    return next((q for q in order if have(fix(QWEN % q))), "")


def no_weights(win):
    # Named outright: since Qwen4 became the 32 GB pick, a bare kiln get
    # downloads a model this cannot measure.
    kiln = "kiln" if win else "./kiln.sh"
    say(RULE, " No Qwen3.8-27B weights in models.", "",
        " kiln bench measures Qwen3.8-27B, in whichever quant is on",
        " disk. Download the one sized to this GPU with:", "",
        "   %s get base" % kiln, "", " then run %s bench again." % kiln, RULE)


def bench(win, check):
    tool = r"llama-bin\llama-bench.exe" if win else "./llama-bin/llama-bench"
    quant = bench_quant(win)
    # Both checked before the server is stopped, so a run that cannot
    # start leaves it serving.
    if check and not found_tool(tool, win):
        return 1
    if not quant:
        no_weights(win)
        return 1
    if check:
        return 0
    fix, have = paths(win)
    model = fix(QWEN % quant)

    rep = Report("benchmark_results.txt", win)
    rep.put(RULE, " Qwen3.8-27B benchmark")
    rep.date()
    # This machine's own: users paste the report into hardware issues.
    rep.put(" Host: %s %s" % (platform.system(), platform.machine()))
    if shutil.which("nvidia-smi"):
        gpu = captured(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"])
        rep.put(" GPU: " + gpu.split(b"\n")[0].decode(errors="replace").strip())
    if win:
        out = captured([r"llama-bin\llama-server.exe", "--version"], stderr=subprocess.STDOUT)
        for line in out.decode(errors="replace").replace("\r", "").split("\n"):
            if "build" in line and not line.startswith(";"):
                rep.put(" llama.cpp: " + line)
    else:
        out = captured(["./llama-bin/llama-server", "--version"], stderr=subprocess.STDOUT)
        rep.raw(b"".join(line + b"\n" for line in out.split(b"\n") if b"build" in line.lower()))
    rep.put(" Primary model: " + model, RULE, "")

    flags = ["-ngl", "99", "-fa", "1"]
    print("[A/4] Quant comparison...")
    rep.put("--- A. QUANT COMPARISON (pp512 / tg128, q8_0 KV) ---")
    # Smallest first. The quant B-D run on joins the usual five, so a
    # 24 or 16 GB card's report compares it too.
    compared = ("UD-IQ3_XXS", "UD-Q4_K_XL", "UD-Q5_K_XL", "UD-Q6_K_XL", "Q8_0", quant)
    for q in reversed(ladder()):
        if q in compared and have(fix(QWEN % q)):
            print("  - " + name(QWEN % q))
            rep.run([tool, "-m", fix(QWEN % q)] + flags +
                    ["-ctk", "q8_0", "-ctv", "q8_0", "-p", "512", "-n", "128", "-r", "3"])
    rep.put("")

    print("[B/4] Ubatch sweep (prefill throughput)...")
    rep.put("--- B. UBATCH SWEEP (-b 4096, varying -ub) ---",
            "  Larger -ub raises prefill speed but grows the compute buffer.")
    rep.run([tool, "-m", model] + flags + ["-ctk", "q8_0", "-ctv", "q8_0", "-b", "4096",
                                           "-ub", "256,512,1024,2048", "-p", "4096", "-n", "0", "-r", "3"])
    rep.put("")

    print("[C/4] KV cache precision...")
    rep.put("--- C. KV PRECISION (speed cost of f16 vs q8_0 vs q4_0) ---",
            "  Quality is measured separately by %s quality." %
            ("kiln" if win else "./kiln.sh"))
    for kv in ("f16", "q8_0", "q4_0"):
        print("  - KV " + kv)
        rep.put("  [KV=%s]" % kv)
        rep.run([tool, "-m", model] + flags + ["-ctk", kv, "-ctv", kv, "-p", "512", "-n", "128", "-r", "3"])
    rep.put("")

    print("[D/4] Throughput at depth...")
    rep.put("--- D. THROUGHPUT AT CONTEXT DEPTH ---",
            "  Only 16 of 64 layers hold a KV cache, so decay with depth",
            "  should be far gentler than on a standard transformer.")
    rep.run([tool, "-m", model] + flags + ["-ctk", "q8_0", "-ctv", "q8_0", "-p", "0", "-n", "128",
                                           "-d", "0,8192,32768,65536", "-r", "2"])
    rep.put("")
    rep.put(*(READ_BENCH_WINDOWS if win else READ_BENCH_UNIX).split("\n"))
    say("", RULE, " Done. Results in " + rep.path, RULE)
    show(rep.path)
    return 0


# ── quality ─────────────────────────────────────────────────
# KL-divergence of each Qwen3.8-27B quant against Q8_0, on the user's
# own copies of the files: Q8_0 writes reference logits over wikitext-2,
# and each smaller quant is scored against them. It measures how far
# the whole output distribution moved, which is what breaks tool-call
# JSON. Rough reading of the mean: < 0.001 indistinguishable, ~0.005
# safe for agentic coding, ~0.02 occasional malformed tool calls, > 0.05
# visibly degraded. ~20-45 min per quant.
def quality(win, check):
    tool = r"llama-bin\llama-perplexity.exe" if win else "./llama-bin/llama-perplexity"
    fix, have = paths(win)
    ref, corpus = fix(QWEN % "Q8_0"), fix("models/wikitext-2-raw/wiki.test.raw")
    base = fix("models/kld-base-qwen3.8.dat")
    if check:
        if not found_tool(tool, win):
            return 1
        if not have(ref):
            say(RULE, " Missing reference model: " + ref, "",
                " kiln quality scores each Qwen3.8-27B quant against its",
                " Q8_0, a near-lossless baseline.")
            if win:
                say(" Download it (29 GB): run kiln get base and pick Q8_0",
                    " from its quant menu, then run kiln quality again.", RULE)
            else:
                say(" Download it (29 GB) with:", "",
                    "   VARIANT=base QUANT=Q8_0 ./kiln.sh get", "",
                    " then run ./kiln.sh quality again.", RULE)
            return 1
        return 0

    if not have(corpus):
        print("Downloading wikitext-2 evaluation corpus...")
        if win:
            os.environ["KILN_PS_FILE"] = os.environ.get("TEMP", "") + "\\wikitext2.zip"
            call("powershell -NoProfile -Command \"$ProgressPreference='SilentlyContinue'; "
                 "Invoke-WebRequest -Uri '%s' -OutFile $env:KILN_PS_FILE; Expand-Archive "
                 "-LiteralPath $env:KILN_PS_FILE -DestinationPath 'models' -Force\"" % CORPUS_URL)
        else:
            os.makedirs("models", exist_ok=True)
            for cmd in (["curl", "-fsSL", "-o", "/tmp/wikitext2.zip", CORPUS_URL],
                        ["unzip", "-oq", "/tmp/wikitext2.zip", "-d", "models"],
                        ["rm", "-f", "/tmp/wikitext2.zip"]):
                rc = call(cmd)
                if rc:
                    return rc
        if not have(corpus):
            say(" ERROR: could not obtain the corpus. Place a plain-text file at:", "   " + corpus)
            return 1

    rep = Report("quant_quality.txt", win)
    rep.put(RULE, " Qwen3.8-27B quantization quality (KL-divergence vs Q8_0)")
    rep.date()
    rep.put(" Corpus: wikitext-2 test, 100 chunks", RULE, "")
    scoring = ["-f", corpus, "--kl-divergence-base", base]
    tail = ["--chunks", "100", "-ngl", "99", "-fa", "1", "-c", "4096"]
    if have(base):
        print("[1] Reference logits already present, reusing " + base)
    else:
        print("[1] Generating reference logits from Q8_0 (this is the slow part)...")
        if call([tool, "-m", ref] + scoring + tail):
            print(" ERROR: reference pass failed.")
            return 1
    step = 2
    # IQ4_XS and Q3_K_XL are what kiln picks on a 24 GB card, so a 24 GB
    # user gets a populated report rather than an empty one.
    for q in ("UD-Q6_K_XL", "UD-Q5_K_XL", "UD-Q4_K_XL", "UD-IQ4_XS", "UD-Q3_K_XL", "UD-IQ3_XXS"):
        if have(fix(QWEN % q)):
            print("[%d] Scoring %s ..." % (step, name(QWEN % q)))
            rep.put("", DASH, " " + name(QWEN % q), DASH)
            rep.run([tool, "-m", fix(QWEN % q)] + scoring + ["--kl-divergence"] + tail)
            step += 1
    rep.put(*READ_QUALITY.split("\n"))
    say("", RULE, " Done. Results in " + rep.path, "",
        " The reference logits (%s) are large. Delete them" % base,
        " once you have decided on a quant.", RULE)
    show(rep.path)
    return 0


# ── clean ───────────────────────────────────────────────────
# Superseded GGUFs, deleted only when DELETE is typed. Every file can
# be downloaded again, but that is a multi-hour round trip.
def clean_unix():
    def free_gb(strict=False):
        # df -k: -k is POSIX; -BG and --output are GNU-only. The first
        # reading stops the clean when df fails, as set -e did.
        try:
            proc = subprocess.run(["df", "-k", "."], stdout=subprocess.PIPE,
                                  universal_newlines=True)
        except OSError:
            if strict:
                sys.exit(127)
            return ""
        if strict and proc.returncode:
            sys.exit(proc.returncode)
        out = proc.stdout.split("\n")
        if len(out) < 2 or not out[1]:
            return ""
        try:
            return "%.1f" % (float(out[1].split()[3]) / 1048576)
        except (IndexError, ValueError):
            return "0.0"

    def size_gb(path):
        try:
            # The link's own size, as stat without -L gave: deleting a
            # link frees nothing of its target.
            return "%.1f" % (os.lstat(path).st_size / 1073741824)
        except OSError:
            return "0.0"

    say(RULE, " Reclaim disk space", RULE, "")
    before = free_gb(strict=True)
    say(" Free space here: %s GB" % before, "", " Candidates for deletion (superseded by Qwen3.8-27B):", "")
    found = [(p, why) for p, why in CANDIDATES if os.path.isfile(p)]
    for i, (path, why) in enumerate(found, 1):
        print("    [%d] %s  --  %s GB  (%s)" % (i, name(path), size_gb(path), why))
    if not found:
        print(" Nothing to reclaim -- none of the listed files are present.")
        return 0
    if os.path.isfile("server.log"):
        say("", " Also reclaimable:", "    server.log  (%s GB, runaway verbose log)" % size_gb("server.log"))
    say("", DASH, " Type DELETE to permanently remove the files listed above.",
        " Anything else cancels.", DASH)
    sys.stdout.write("> ")
    sys.stdout.flush()
    line = sys.stdin.buffer.readline().decode(errors="replace")
    # `read` at the end of input failed, and set -e ended the script.
    if not line.endswith("\n"):
        return 1
    if line[:-1].strip(" \t") != "DELETE":
        say("", " Cancelled. Nothing was deleted.")
        return 0
    print()
    for path, _ in found:
        if call(["rm", "-f", path]) == 0 and not os.path.isfile(path):
            print(" [deleted] " + name(path))
        else:
            print(" [FAIL] %s is still present -- is the server running?" % name(path))
    # Truncated rather than deleted, so an open file handle keeps working.
    if os.path.isfile("server.log"):
        open("server.log", "w").close()
        print(" [truncated] server.log")
    say("", RULE, " Free space here: %s GB  (was %s GB)" % (free_gb(), before), "",
        " Next: ./kiln.sh get", RULE)
    return 0


def ps(command):
    """What a PowerShell one-liner prints, run as cleanup.bat ran it."""
    out = captured('powershell -NoProfile -Command "%s"' % command, universal_newlines=True)
    return [line for line in out.replace("\r", "").split("\n") if line]


def clean_windows(drive):
    say(RULE, " Reclaim disk space", RULE, "")
    free = (ps("[math]::Round((Get-Location).Drive.Free/1GB,1)") or [""])[-1]
    say(" Free space on %s : %s GB" % (drive, free), "",
        " Candidates for deletion (superseded by Qwen3.8-27B):", "")
    index = 0
    for path, why in CANDIDATES:
        path = path.replace("/", "\\")
        if os.path.exists(path):
            index += 1
            for size in ps('[math]::Round((Get-Item "%s").Length/1GB,1)' % path):
                print("   [%d] %s  --  %s GB  (%s)" % (index, name(path), size, why))
    if not index:
        say(" Nothing to reclaim -- none of the listed files are present.", "")
        return 0
    say("", " Also reclaimable:")
    if os.path.exists("server.log"):
        for size in ps("[math]::Round((Get-Item 'server.log').Length/1MB,1)"):
            print("   server.log  (%s MB, runaway verbose log)" % size)
    say("", DASH, " Type DELETE to permanently remove the files listed above.",
        " Anything else cancels.", DASH)
    # set /p leaves the variable as it was when nothing is typed.
    if (ask("> ") or os.environ.get("CONFIRM", "")).lower() != "delete":
        say("", " Cancelled. Nothing was deleted.")
        return 0
    print()
    for path, _ in CANDIDATES:
        path = path.replace("/", "\\")
        if os.path.exists(path):
            call('cmd /d /c del /F /Q "%s"' % path)
            print(" [FAIL] %s is still present -- is the server running?" % name(path)
                  if os.path.exists(path) else " [deleted] " + name(path))
    if os.path.exists("server.log"):
        call('cmd /d /c type nul > "server.log"')
        print(" [truncated] server.log")
    print()
    free2 = (ps("[math]::Round((Get-Location).Drive.Free/1GB,1)") or [""])[-1]
    say(RULE, " Free space on %s : %s GB  (was %s GB)" % (drive, free2, free), "",
        " Next: kiln get", RULE)
    return 0


# ── rm ──────────────────────────────────────────────────────
# One model's files, the way back from kiln get. hardware.removable
# says which: every quant of it, and its MTP head and projector unless
# another model on disk still uses them. kiln tui runs this with --yes,
# after its own dialog has asked.
def serving(fam, win):
    """Why fam's files must stay for now, or "". Asked of the server
    itself, not of a front end's last look at it: a server serving these
    files holds them open on Windows, and on Unix it would go on serving
    from files that no longer free any space until it stops."""
    from kiln.core import control
    from kiln.features import opencode
    plat = control.platform_id()
    srv = control.server_facts(plat, control.server_port(plat),
                               opencode.read_key())
    stop = "kiln stop" if win else "./kiln.sh stop"
    if srv["state"] == "ready" and srv["alias"] == fam["alias"]:
        return "%s is being served. Stop it first: %s" % (fam["label"], stop)
    if srv["state"] == "ready" and not srv["alias"]:
        return ("The server is up, and kiln cannot tell which model it "
                "serves. Stop it first: %s" % stop)
    if srv["state"] == "loading":
        return ("The server is loading a model. Wait for it to finish, or "
                "stop it (%s), then try again." % stop)
    return ""


def free_gb(path):
    try:
        return "%.1f" % (shutil.disk_usage(path).free / 1e9)
    except OSError:
        return "?"


def rm(win, args):
    from kiln.core import hardware
    kiln = "kiln" if win else "./kiln.sh"
    yes = "--yes" in args
    named = [a for a in args if a != "--yes"]
    if len(named) != 1:
        print("usage: %s rm VARIANT [--yes]" % kiln)
        held = [f for f in hardware.MODELS
                if hardware.removable(f, "models")[0]]
        if held:
            print(" On disk: " + ", ".join(held))
        return 1
    fam_id = hardware.VARIANT_ALIASES.get(named[0], named[0])
    if fam_id not in hardware.MODELS:
        print("kiln: unknown variant '%s' (use %s)"
              % (named[0], ", ".join(hardware.MODELS)))
        return 1
    fam = hardware.MODELS[fam_id]
    names, kept = hardware.removable(fam_id, "models")
    if not names:
        print(" %s has no files in models. Nothing to delete." % fam["label"])
        return 0
    why = serving(fam, win)
    if why:
        print(" " + why)
        return 1

    paths = [os.path.join("models", n) for n in names]
    sizes, linked = [], False
    for path in paths:
        try:
            st = os.lstat(path)
            sizes.append(st.st_size)
            linked = linked or st.st_nlink > 1
        except OSError:
            sizes.append(0)
    width = max(len(n) for n in names)
    say(RULE, " Delete " + fam["label"], RULE, "", " These files in models:", "")
    for n, size in zip(names, sizes):
        print("    %-*s  %5.1f GB" % (width, n, size / 1e9))
    print("    %.1f GB in %d file%s" % (sum(sizes) / 1e9, len(names),
                                        "" if len(names) == 1 else "s"))
    if linked:
        say("", " Some are hard links to a copy kept elsewhere, so deleting"
                " them frees", " less than that.")
    for n, other in kept:
        say("", " Kept: %s" % n,
            "   %s uses it too." % hardware.MODELS[other]["label"])
    before = free_gb("models")
    if not yes:
        sys.stdout.write("\n Delete them? [y/N] ")
        sys.stdout.flush()
        line = sys.stdin.buffer.readline().decode(errors="replace") \
            if sys.stdin else ""
        if not line.endswith("\n"):     # no one to answer
            say("", " Nothing was deleted.")
            return 1
        if line.strip().lower() not in ("y", "yes"):
            say("", " Cancelled. Nothing was deleted.")
            return 0
    print()
    failed = ""
    for n, path in zip(names, paths):
        try:
            os.remove(path)
        except FileNotFoundError:
            pass
        except OSError as e:
            # Stopped here: past a part 1 that would not go, deleting its
            # other parts would only break a model that still starts.
            failed = n
            print(" [FAIL] %s: %s" % (n, e.strerror or e))
            break
        print(" [deleted] " + n)
    say("", " Free space here: %s GB  (was %s GB)" % (free_gb("models"),
                                                    before))
    if failed:
        say(" Stopped at %s, and left the rest. Is something using it?"
            % failed)
        return 1
    say(" To get it back: %s get %s" % (kiln, fam_id))
    return 0


def main(argv):
    sys.stdout.reconfigure(line_buffering=True)
    tool, win = argv[1], argv[2] == "windows"
    extra = argv[3] if len(argv) > 3 else ""
    try:
        if tool == "rm":
            return rm(win, argv[3:])
        if tool == "clean":
            return clean_windows(extra) if win else clean_unix()
        return {"bench": bench, "quality": quality}[tool](win, extra == "check")
    except Stop as stop:
        return stop.args[0]
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main(sys.argv))
