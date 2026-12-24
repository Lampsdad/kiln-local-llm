#!/usr/bin/env python3
"""kiln bench and kiln quality, for both platforms:

    sweep.py bench|quality unix|windows [check]

kiln bench sweeps llama-bench over Qwen3.8-27B's quants, ubatch sizes,
KV precision and depth; kiln quality scores each quant's KL-divergence
against Q8_0 with llama-perplexity. Run by sweep.sh and sweep.bat,
which stop the server and pause where they always did. check
runs only the tests made before the server is stopped.

Part of the bench feature (bench.py declares it), so `kiln disable
bench` turns these verbs off too. The helpers shared with kiln clean
and kiln rm stay in kiln/core/tools.py.
"""
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time

from kiln.core import probes
from kiln.core.tools import DASH, RULE, Stop, call, captured, name, paths, say

QWEN = "models/Qwen3.8-27B-%s.gguf"
CORPUS_URL = "https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip"
READ_BENCH = """\
============================================================
 READING THESE RESULTS
  pp = prefill tok/s   tg = generation tok/s

 Section B: kiln starts Qwen3.8-27B at ub=1024 and sizes
  its context for that. If pp keeps climbing through
  ub=2048, this card would prefill faster with a larger
  ubatch. If it plateaus or OOMs at 2048, 1024 is right.

 Section C: q8_0 normally costs only a few percent vs f16
  while halving KV memory. If the gap is large, switch back
  to f16 and lower %(ctx)s instead.

 MTP speedup is NOT measured here -- llama-bench has no
  speculative-decoding path. Measure it live:
    1. %(kiln)s start base, note tg in server.log
    2. %(kiln)s start base --no-mtp, compare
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


def show(path):
    """cat / type: the file's bytes as they are."""
    sys.stdout.flush()
    with open(path, "rb") as fh:
        sys.stdout.buffer.write(fh.read())
    sys.stdout.buffer.flush()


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
        out = probes._run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"])
        # With its driver down nvidia-smi prints an error here instead. A
        # card with no memory of its own says [N/A].
        gpu = re.search(r"^.+, *(\d+ MiB|\[.+\])(?=\s*$)", out or "", re.M)
        rep.put(" GPU: " + (gpu.group(0).strip() if gpu else "nvidia-smi did not answer"))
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
    rep.put(*(READ_BENCH % {"kiln": "kiln" if win else "./kiln.sh",
                            "ctx": "--ctx-size" if win else "the context size"}).split("\n"))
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
        # A folder of its own: under a fixed name in /tmp, another user
        # of this machine could put a link or a zip of theirs there first.
        tmp = tempfile.mkdtemp(prefix="kiln-")
        try:
            rc = fetch_corpus(win, os.path.join(tmp, "wikitext2.zip"))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        if rc:
            return rc
        if not have(corpus):
            say(" ERROR: could not obtain the corpus. Place a plain-text file at:", "   " + corpus)
            return 1

    rep = Report("quant_quality.txt", win)
    rep.put(RULE, " Qwen3.8-27B quantization quality (KL-divergence vs Q8_0)")
    rep.date()
    rep.put(" Corpus: wikitext-2 test, 100 chunks", RULE, "")
    text = ["-f", corpus, "--kl-divergence-base"]
    tail = ["--chunks", "100", "-ngl", "99", "-fa", "1", "-c", "4096"]
    if have(base):
        print("[1] Reference logits already present, reusing " + base)
    else:
        print("[1] Generating reference logits from Q8_0 (this is the slow part)...")
        # Under another name until it is whole: a pass cut short left a
        # file that every later run scored against.
        part = base + ".part"
        try:
            if call([tool, "-m", ref] + text + [part] + tail) or not have(part):
                print(" ERROR: reference pass failed.")
                return 1
            os.replace(part, base)
        finally:
            # It is many gigabytes, and nothing can use it.
            try:
                os.remove(part)
            except OSError:
                pass
    step = 2
    # IQ4_XS and Q3_K_XL are what kiln picks on a 24 GB card, so a 24 GB
    # user gets a populated report rather than an empty one.
    for q in ("UD-Q6_K_XL", "UD-Q5_K_XL", "UD-Q4_K_XL", "UD-IQ4_XS", "UD-Q3_K_XL", "UD-IQ3_XXS"):
        if have(fix(QWEN % q)):
            print("[%d] Scoring %s ..." % (step, name(QWEN % q)))
            rep.put("", DASH, " " + name(QWEN % q), DASH)
            rep.run([tool, "-m", fix(QWEN % q)] + text + [base, "--kl-divergence"] + tail)
            step += 1
    rep.put(*READ_QUALITY.split("\n"))
    say("", RULE, " Done. Results in " + rep.path, "",
        " The reference logits (%s) are large. Delete them" % base,
        " once you have decided on a quant.", RULE)
    show(rep.path)
    return 0


def fetch_corpus(win, archive):
    """Download the corpus as archive and unpack it into models. The exit
    code of the step that failed, on Unix; Windows carried on."""
    if win:
        os.environ["KILN_PS_FILE"] = archive
        call("powershell -NoProfile -Command \"$ProgressPreference='SilentlyContinue'; "
             "Invoke-WebRequest -Uri '%s' -OutFile $env:KILN_PS_FILE; Expand-Archive "
             "-LiteralPath $env:KILN_PS_FILE -DestinationPath 'models' -Force\"" % CORPUS_URL)
        return 0
    os.makedirs("models", exist_ok=True)
    return (call(["curl", "-fsSL", "-o", archive, CORPUS_URL])
            or call(["unzip", "-oq", archive, "-d", "models"]))


def main(argv):
    sys.stdout.reconfigure(line_buffering=True)
    if len(argv) < 3 or argv[1] not in ("bench", "quality"):
        sys.stderr.write("usage: sweep.py bench|quality unix|windows "
                         "[check]\n")
        return 2
    tool, win = argv[1], argv[2] == "windows"
    extra = argv[3] if len(argv) > 3 else ""
    try:
        return {"bench": bench, "quality": quality}[tool](win, extra == "check")
    except Stop as stop:
        return stop.args[0]
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main(sys.argv))
