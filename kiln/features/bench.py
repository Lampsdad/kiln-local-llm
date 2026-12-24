#!/usr/bin/env python3
"""
Find the setup that suits this machine by measuring it.

    bench.py --list                   the setups worth comparing here
    bench.py [--fidelity] [--thorough] [ID ...]   measure them and print a table

kiln tui drives this interactively. The command line is here for
scripts, and for pasting results into a hardware report.

WHY NOT llama-bench
-------------------
`kiln bench` runs llama-bench, which has no speculative-decoding path,
so it cannot see MTP -- the largest single speed factor this model has,
and the thing the choice between setups mostly turns on. So this
measures what Cursor actually gets instead. Each setup is started with
`kiln start`, exactly as you would start it -- the same script, flags
and context sizing -- except that KILN_NO_TUNNEL keeps the Cloudflare
tunnel off, so benchmarking never opens a public URL,
KILN_NO_CLIENTS leaves OpenCode and pi on the model they were on, and
KILN_SLOTS=1 times one conversation with the whole window, whatever
`kiln slots` is set to. KILN_NO_OPTIMIZE keeps the original estimate
and leaves working windows alone. Then real requests are timed against it:

  load        seconds from `kiln start` to the server answering
  context     the window the server actually opened, from /props
  VRAM        memory in use once loaded (NVIDIA only)
  prefill     prompt tokens/s over an 8K-token prompt, the median of
              a few runs after a full-size warm-up
  generate    output tokens/s continuing code, the median of a few runs
  MTP accept  the share of drafted tokens the model kept
  deep        (thorough) prefill and generation with 32K tokens of
              context, which is closer to what an agent loop sends
  fidelity    for a model with a reference (fidelity.py): how often it
              picks the reference model's next token, and how far its
              predictions drift on the reference's short sample
  limit       the most tokens a second this card could write with this
              file and no MTP: its memory bandwidth over the bytes a
              token reads (gguf.py), for the cards kiln knows

The prompts are this repo's own source files, so they are real code in
every checkout and identical across machines. Timings come from
llama-server's own per-request `timings`, not from a stopwatch around
the HTTP call.

WHAT IT RECOMMENDS
------------------
The fastest setup that still opens at least KILN_MIN_CTX of context
(96K unless set) -- the bar hardware.py sizes everything against,
because Cursor's agent sends tens of thousands of tokens before the
model writes a line. If nothing reaches it, the setup with the most
room. Results go to kiln-benchmark.json, so the TUI can show them and
offer the pick as the default start.
"""

import argparse
import contextlib
import glob
import http.client
import json
import os
import signal
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request

sys.dont_write_bytecode = True
from kiln.backends import gguf  # noqa: E402
from kiln.core import control  # noqa: E402
from kiln.core import features  # noqa: E402
from kiln.core import hardware  # noqa: E402
from kiln.core import server  # noqa: E402
from kiln.core.paths import ROOT  # noqa: E402
from kiln.features import fidelity  # noqa: E402

RESULTS_FILE = os.path.join(ROOT, "kiln-benchmark.json")

LOAD_TIMEOUT = 600      # a 30 GB model off a slow disk
STOP_TIMEOUT = 30
REQUEST_TIMEOUT = 300

PREFILL_TOKENS = 8192
GEN_PROMPT_TOKENS = 1024
DEEP_TOKENS = 32768
DEEP_GEN = 128
SEED = 4242

# Two setups' generation speeds count as a tie when their runs overlap
# or their medians are closer than this; the verdict says so rather
# than crowning one.
NOISE = 0.10

DEPTHS = {
    # name: (prefill runs, generation runs, tokens per run, deep test)
    #
    # MTP speed swings with how predictable the text is -- 94 and 136
    # tok/s on two slices of the same files, measured on a 5090 -- so
    # generation takes an odd number of runs and reports the median.
    #
    # Prefill likewise. One or two runs after a 256-token warm-up read
    # Qwen4's 8K prefill at 4,648 tok/s and its 32K at 7,016 on the
    # same server: the first full-size prompt runs slow, and with two
    # runs the median is just their mean.
    "quick": (3, 3, 384, False),
    "thorough": (5, 5, 512, True),
}

# Rough minutes per setup, for the estimate shown before a run: load
# plus the requests. Load dominates and depends on the disk. The fidelity
# check, for a line with a reference, adds about 10 s on a desktop GPU.
MINUTES = {"quick": 1.5, "thorough": 3.0}


class Failed(Exception):
    """This setup did not get as far as being measured."""


class Cancelled(Exception):
    pass


# ---------------------------------------------------------------
#  What to compare
# ---------------------------------------------------------------

class Setup:
    """One way of starting a model that kiln start supports."""

    def __init__(self, model, mtp, has_head, ctx, primary=True):
        self.variant = model["id"]
        self.label = model["label"]
        self.quant = model["quant"]
        self.alias = model["alias"]
        self.uncensored = bool(model.get("uncensored"))
        self.line = line_of(self.variant)
        self.suggest = suggestable(self.variant)
        self.mtp = mtp
        # --no-mtp only means something when there is a head to drop.
        self.no_mtp = has_head and not mtp
        self.primary = primary
        prefix = self.variant if primary else "%s:%s" % (self.variant, self.quant)
        self.id = prefix + ("-nomtp" if self.no_mtp else "")
        self.ctx = ctx      # what kiln expects; the run reads the real one

    @property
    def title(self):
        # Worded as the report words a result: label, quant and mtp.
        return setup_title(vars(self))

    @property
    def args(self):
        return ["start", self.variant] + (["--no-mtp"] if self.no_mtp else [])


def setups(status):
    """Every setup worth comparing on this machine: each downloaded
    model, with and without the MTP head where there is one to drop.
    None at all without llama.cpp: nothing could be started."""
    if not status["llama"]["installed"]:
        return []
    mtp_ok = status["llama"]["mtp"]
    by_id = {m["id"]: m for m in status["models"]}
    out = []
    for fam_id in hardware.DISK_ORDER:
        m = by_id.get(fam_id)
        if not m or not m["quant"] or control.too_old(status["llama"], m):
            continue
        for option in m.get("quant_options") or [m]:
            model = dict(m, **option)
            primary = model["quant"] == m["quant"]
            if model["has_mtp_head"] and mtp_ok:
                out.append(Setup(model, True, True, model["ctx"], primary))
                out.append(Setup(model, False, True, model["ctx_no_mtp"], primary))
            else:
                ctx = (model["ctx_no_mtp"] if model["has_mtp_head"] and
                       status["platform"] == "windows" else model["ctx"])
                out.append(Setup(model, False, False, ctx, primary))
    return out


def runs_uncensored(status, preferred=""):
    """Whether the build the user runs is an uncensored one: the one
    named, else the one kiln start would pick, which is their default
    model when they have one (kiln default, or Use selected here)."""
    want = preferred or status.get("start_default")
    m = next((m for m in status["models"] if m["id"] == want), None)
    return bool(m and m.get("uncensored"))


def line_of(variant):
    """The model line a family belongs to: "qwen", "gemma", "inkling"
    or "qwen4"."""
    return hardware.MODELS.get(variant, {}).get("group", "qwen")


def suggestable(variant):
    """False for a family kiln offers but never recommends (Gemma 4 E4B)."""
    return hardware.MODELS.get(variant, {}).get("suggest", True)


def runs_line(status, preferred=""):
    """The model line of the build the user runs, chosen as for
    runs_uncensored."""
    return line_of(preferred or status.get("start_default") or "")


def _narrow(rows, *keeps):
    """Apply each filter in turn, skipping any that would leave none."""
    for keep in keeps:
        rows = [r for r in rows if keep(r)] or rows
    return rows


def default_setups(found, uncensored, line="qwen"):
    """What a run measures unless told otherwise: the setups of the kind
    the user runs (see recommend), or all of them if there are none."""
    return _narrow(found, lambda s: s.primary, lambda s: s.line == line,
                   lambda s: s.uncensored == uncensored,
                   lambda s: s.suggest)


def estimate_minutes(n, depth):
    return max(1, round(n * MINUTES[depth]))


# ---------------------------------------------------------------
#  Talking to llama-server
# ---------------------------------------------------------------

def _post(url, body, key, timeout=REQUEST_TIMEOUT):
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    if key:
        req.add_header("Authorization", "Bearer " + key)
    try:
        with server.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:300]
        raise Failed("%s answered %d: %s" % (url.rsplit("/", 1)[-1], e.code,
                                             detail))
    except (OSError, ValueError, http.client.HTTPException) as e:
        # HTTPException: a reply cut short, as when the server dies
        # mid-answer. Anything uncaught here would end the run.
        raise Failed("request to %s failed: %s" % (url.rsplit("/", 1)[-1], e))


# The Python half of the prompt: the modules v1.4.1 kept in scripts/, in
# the order it read them. Named, not globbed, so that new files in the
# package leave the prompt, and the speeds measured with it, as they were.
CORPUS_MODULES = ["kiln/features/bench.py", "kiln/features/clients.py",
                  "kiln/core/control.py", "kiln/features/cursor.py",
                  "kiln/core/download.py", "kiln/core/hardware.py",
                  "kiln/features/opencode.py", "kiln/features/pi_agent.py",
                  "kiln/features/selfupdate.py", "kiln/core/tools.py",
                  "kiln/features/tui.py", "kiln/features/tui_app.py"]


def corpus():
    """This repo's own source, as one long piece of real code."""
    parts = []
    for pattern in CORPUS_MODULES + ["scripts/windows/*.bat",
                                     "scripts/unix/*.sh", "README.md"]:
        for path in sorted(glob.glob(os.path.join(ROOT, pattern))):
            try:
                with open(path, encoding="utf-8", errors="replace") as fh:
                    parts.append(fh.read())
            except OSError:
                pass
    return "\n\n".join(parts)


def vram_used_mib():
    """Memory in use on the largest NVIDIA card, or 0 when there is no
    way to ask."""
    out = control.run(["nvidia-smi", "--query-gpu=memory.used,memory.total",
                       "--format=csv,noheader,nounits"])
    best_total, used = 0, 0
    for line in control.output(out).splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            if int(parts[1]) > best_total:
                best_total, used = int(parts[1]), int(parts[0])
    return used


def speed_limit(variant, quant, gpu):
    """Estimated single-token weight bandwidth ceiling on one GPU, in t/s."""
    gbs = hardware.memory_bandwidth(gpu)
    fam = hardware.MODELS.get(variant)
    if not gbs or not fam or not quant:
        return 0
    # The first shard holds the architecture and expert counts. Download
    # order puts that shard last, whereas parts_of returns model order.
    first = os.path.join(ROOT, "models", hardware.weights_file(fam, quant))
    per = gguf.bytes_per_token(hardware.parts_of(first))
    return round(gbs * 1e9 / per) if per > 0 else 0


def timings(resp):
    t = resp.get("timings") if isinstance(resp, dict) else None
    if not isinstance(t, dict):
        raise Failed("llama-server returned no timings")
    return t


def acceptance(t):
    """Accepted / drafted, or None when nothing was drafted."""
    drafted = t.get("draft_n") or 0
    if not drafted:
        return None
    return (t.get("draft_n_accepted") or 0) / drafted


def prompt_length(n):
    return "%dK" % (n // 1024) if n % 1024 == 0 else "{:,}".format(n)


def median(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 1) if xs else None


# ---------------------------------------------------------------
#  A run
# ---------------------------------------------------------------

# How each setup is started: no tunnel, no client moved onto it, and
# one slot whatever kiln slots says, so that a figure measured today
# compares with one measured before the setting was changed. Never
# shrink a benchmark's window or teach normal starts from a trial.
BENCH_ENV = {"KILN_NO_TUNNEL": "1", "KILN_NO_CLIENTS": "1",
             "KILN_SLOTS": "1", "KILN_NO_OPTIMIZE": "1", "KILN_BENCHMARK": "1"}


class Runner:
    """Measures each setup in turn. Blocking: run it in a thread, and
    hear about progress through emit(kind, *details):

        ("setup", index, total, setup)   starting the next setup
        ("step", text)                   what it is doing now
        ("log", text)                    output from kiln start
        ("result", result)               one setup measured, or failed
        ("done", document, cancelled)    finished; saved to disk, or
                                         document["save_error"] says why not
    """

    def __init__(self, ctl, chosen, depth="quick", emit=None, fidelity=False):
        self.ctl = ctl
        self.setups = list(chosen)
        self.depth = depth
        self.fidelity = fidelity
        self.emit = emit or (lambda *a: None)
        self.results = []
        self._cancel = threading.Event()
        self._job = None
        self._offset = 0
        self.key = server.read_key()
        self.base = "http://127.0.0.1:%d" % ctl.port

    def cancel(self):
        self._cancel.set()
        job = self._job
        if job is not None:
            job.cancel()

    @property
    def cancelled(self):
        return self._cancel.is_set()

    def _check(self):
        if self._cancel.is_set():
            raise Cancelled()

    def _step(self, text):
        self.emit("step", text)

    # ---- the loop ---------------------------------------------

    def run(self):
        try:
            for i, setup in enumerate(self.setups):
                self._check()
                self.emit("setup", i, len(self.setups), setup)
                result = self.measure(setup)
                self.results.append(result)
                self.emit("result", result)
        except Cancelled:
            pass
        finally:
            # Leave the GPU as free as we found it at worst. The pick is
            # started on request, with the tunnel, by the caller. Stop
            # even when nobody is left to hear about it: a front end
            # that has quit fails the step, not the stop.
            try:
                self._step("Stopping the server")
            finally:
                self._stop()
        doc = record(self.results, self.depth) if self.results else None
        self.emit("done", doc, self.cancelled)
        return doc

    def _stop(self):
        self.ctl.spawn("stop", "Benchmark: stop the server", ["stop"]).wait(
            STOP_TIMEOUT)
        # The old server must be gone before the next one is timed, or
        # its /health answers for a model that is not loaded yet.
        end = time.time() + STOP_TIMEOUT
        while time.time() < end and self._status() == 200:
            time.sleep(0.5)

    def _status(self):
        root, status = control.locate(self.ctl.plat, self.ctl.port, self.key)
        if status == 200:
            # Wherever it answered: on Windows that is the machine's own
            # name when a port forward holds 127.0.0.1 -- see control.roots.
            self.base = root
        return status

    def _forward(self):
        job = self._job
        if job is None:
            return
        view = job.view(self._offset)
        self._offset = view["offset"]
        if view["text"]:
            self.emit("log", view["text"])

    # ---- one setup --------------------------------------------

    def measure(self, setup):
        result = {"id": setup.id, "variant": setup.variant,
                  "label": setup.label, "quant": setup.quant,
                  "mtp": setup.mtp, "no_mtp": setup.no_mtp,
                  "alias": setup.alias, "uncensored": setup.uncensored,
                  "ctx_expected": setup.ctx}
        try:
            self._step("Stopping anything already running")
            self._stop()
            self._check()
            self._step("Starting %s" % setup.title)
            started = time.time()
            self._offset = 0
            self._job = self.ctl.spawn("start", "Benchmark: " + setup.title,
                                       setup.args, dict(BENCH_ENV, QUANT=setup.quant))
            self._wait_ready(started)
            result["load_s"] = round(time.time() - started, 1)
            # Read now, not when the run began: on a machine that has
            # never served, this first kiln start is what made the key.
            self.key = server.read_key()
            info = server.probe(self.base + "/v1", self.key) or {}
            # Anything on the port answers /health, and kiln stop leaves
            # a llama-server that is not kiln's alone. Its speed is not
            # this setup's.
            if info.get("alias") != setup.alias:
                raise Failed("another program answers on port %d" % self.ctl.port)
            result["ctx"] = info.get("ctx", 0)
            result["vram_used_mib"] = vram_used_mib()
            result.update(self._requests(result["ctx"]))
            if self.fidelity:
                result.update(self._fidelity(setup))
            if not setup.mtp:
                limit = speed_limit(setup.variant, setup.quant,
                                    hardware.detect_gpu()[1])
                if limit:
                    result["limit_tps"] = limit
        except Failed as e:
            # Cancelling kills the server under a load or a request in
            # progress. That is the run stopping, not this setup failing.
            self._check()
            result["error"] = str(e)
            if self._job is not None:
                tail = self._job.view(0)["text"].strip().splitlines()[-12:]
                text = "\n".join(tail)
                # start.bat prints the API key, and this report is saved to
                # disk and can be copied, so the key comes out of it here.
                key = server.read_key()
                if key:
                    text = text.replace(key, "<api key>")
                result["log_tail"] = text
        return result

    def _wait_ready(self, started):
        exited_ok = None
        while True:
            if self._cancel.is_set():
                self._job.cancel()
                raise Cancelled()
            self._forward()
            if self._status() == 200:
                self._forward()
                return
            job = self._job
            if not job.running:
                if job.code != 0:
                    raise Failed("kiln start failed (exit %s) -- usually "
                                 "out of memory" % job.code)
                # Windows: start.bat returns once the server answers. A
                # clean exit with nothing answering is not going to
                # improve with waiting.
                exited_ok = exited_ok or time.time()
                if time.time() - exited_ok > 15:
                    raise Failed("kiln start finished but llama-server "
                                 "does not answer on port %d" % self.ctl.port)
            if time.time() - started > LOAD_TIMEOUT:
                job.cancel()
                raise Failed("not serving after %d s" % LOAD_TIMEOUT)
            time.sleep(1)

    def _complete(self, tokens, n_predict, seed=SEED):
        self._check()
        # Server sampling, as Cursor gets it, but a fixed seed per run:
        # the same run on the same setup then samples the same tokens,
        # so a rerun is comparable rather than a fresh roll of the dice.
        resp = _post(self.base + "/completion",
                     {"prompt": tokens, "n_predict": n_predict,
                      "cache_prompt": False, "seed": seed}, self.key)
        self._check()
        return timings(resp)

    def _requests(self, ctx):
        prefill_runs, gen_runs, gen_tokens, deep = DEPTHS[self.depth]
        self._step("Reading the test prompt")
        toks = _post(self.base + "/tokenize", {"content": corpus()},
                     self.key).get("tokens") or []
        if len(toks) < 1024:
            raise Failed("could not tokenize the test prompt")
        while len(toks) < DEEP_TOKENS + 4096:
            toks = toks + toks

        out = {}
        # The warm-up asks for 16 tokens after the prompt, so a window of
        # 8K has no room for a whole 8K one.
        size = min(PREFILL_TOKENS, ctx - 64) if ctx else PREFILL_TOKENS
        if size < PREFILL_TOKENS:
            out["prefill_tokens"] = size
        # A full-size prompt and a few tokens, from a slice no timed run
        # uses: the first big batch after a load runs slow, and a short
        # warm-up left that cost on the first timed prefill.
        self._step("Warming up")
        self._complete(toks[-size:], 16)

        prefill = []
        for i in range(prefill_runs):
            self._step("Prefill: %s-token prompt (%d/%d)"
                       % (prompt_length(size), i + 1, prefill_runs))
            # A different slice each run, so nothing is reused.
            start = i * 997
            t = self._complete(toks[start:start + size], 1)
            prefill.append(t.get("prompt_per_second"))
        out["prefill_tps"] = median(prefill)
        out["prefill_runs"] = [round(p) for p in prefill if p is not None]

        gen, accepts = [], []
        for i in range(gen_runs):
            self._step("Generating %d tokens (%d/%d)"
                       % (gen_tokens, i + 1, gen_runs))
            start = 4096 + i * 1531
            t = self._complete(toks[start:start + GEN_PROMPT_TOKENS],
                               gen_tokens, SEED + i)
            gen.append(t.get("predicted_per_second"))
            accepts.append(acceptance(t))
        out["gen_tps"] = median(gen)
        out["gen_runs"] = [round(g, 1) for g in gen if g is not None]
        acc = median([a * 100 for a in accepts if a is not None])
        out["accept_pct"] = acc

        if deep and ctx >= DEEP_TOKENS + 2048:
            self._step("Deep context: %dK tokens, then %d more"
                       % (DEEP_TOKENS // 1024, DEEP_GEN))
            t = self._complete(toks[:DEEP_TOKENS], DEEP_GEN)
            out["deep_prefill_tps"] = median([t.get("prompt_per_second")])
            out["deep_gen_tps"] = median([t.get("predicted_per_second")])
        return out

    def _fidelity(self, setup):
        """Score local predictions and retain speed results if verification is unavailable."""
        ref = fidelity.load(fidelity.line_of(setup.variant))
        if not ref:
            return {"fidelity_error": "no reference for this model line"}

        def post(path, body):
            self._check()
            try:
                return _post(self.base + path, body, self.key)
            except Failed as e:
                raise fidelity.Unavailable(str(e))

        def step(i, n):
            if i % 16 == 0:
                self._step("Fidelity: comparing with the reference (%d/%d)"
                           % (i, n))
        try:
            got = fidelity.score(post, ref, step)
            got["reference"] = ref["label"]
            got["recorded"] = ref.get("recorded")
            entry = fidelity.expected(ref, setup.variant, setup.quant,
                                      fidelity.file_bytes(setup.variant, setup.quant))
            if entry:
                got["expected"] = entry["top1"]
                got["expected_drift"] = entry["kld"]
            return {"fidelity": got}
        except fidelity.Unavailable as e:
            return {"fidelity_error": str(e)}


# ---------------------------------------------------------------
#  Results
# ---------------------------------------------------------------

def _runs(r):
    return r.get("gen_runs") or [r["gen_tps"]]


def is_uncensored(r):
    """From the result, or the registry for files saved before results
    said."""
    if "uncensored" in r:
        return bool(r["uncensored"])
    return bool(hardware.MODELS.get(r.get("variant"), {}).get("uncensored"))


def tied(a, b):
    """True when a's and b's generation speeds are within run-to-run
    noise of each other: their runs overlap, or the medians are within
    NOISE. MTP swings far more between runs than any fixed margin."""
    ra, rb = _runs(a), _runs(b)
    if min(ra) <= max(rb) and min(rb) <= max(ra):
        return True
    lo, hi = sorted((a["gen_tps"], b["gen_tps"]))
    return lo >= hi * (1 - NOISE)


def recommend(results, min_ctx=None, uncensored=False, line="qwen"):
    """{"pick", "fastest", "roomiest", "reason", "close", "set_aside"}
    over the setups that measured cleanly, or None when none did.

    Only builds of the kind the user runs are weighed: the same model
    line (Qwen unless line names another), and stock unless uncensored is
    set. Which line, and whether abliterated, are choices about the
    model, not the hardware. E4B is not weighed while anything else
    is: it is too weak at tool calls to recommend. The others land in
    "set_aside"; when nothing of the kind measured, everything is
    weighed. "close" lists the setups that also clear the bar and tie
    with the pick on speed (see tied)."""
    floor = hardware.MIN_CTX if min_ctx is None else min_ctx
    ok = [r for r in results if not r.get("error") and r.get("gen_tps")]
    if not ok:
        return None
    pool = _narrow(ok, lambda r: line_of(r.get("variant")) == line,
                   lambda r: is_uncensored(r) == uncensored,
                   lambda r: suggestable(r.get("variant")))
    set_aside = [r for r in ok if r not in pool]
    fastest = max(pool, key=lambda r: r["gen_tps"])
    roomiest = max(pool, key=lambda r: (r.get("ctx") or 0, r["gen_tps"]))
    fits = [r for r in pool if (r.get("ctx") or 0) >= floor]
    if fits:
        pick = max(fits, key=lambda r: r["gen_tps"])
        reason = ("the fastest setup that keeps at least %dK of context, "
                  "which Cursor's agent needs" % (floor // 1024))
    else:
        pick = roomiest
        reason = ("nothing reached %dK of context, so the one with the "
                  "most room" % (floor // 1024))
    close = [r for r in fits if r is not pick and tied(r, pick)]
    return {"pick": pick, "fastest": fastest, "roomiest": roomiest,
            "reason": reason, "close": close, "set_aside": set_aside}


def set_aside_note(rec, uncensored=False, line="qwen"):
    """One sentence on the builds recommend left out, or ""."""
    if not rec["set_aside"]:
        return ""
    if any(line_of(r.get("variant")) != line for r in rec["set_aside"]):
        return ("Rows from another model line are compared but not "
                "picked: which line to run is your call, not the hardware's")
    if all(not suggestable(r.get("variant")) for r in rec["set_aside"]):
        return ("Gemma 4 E4B rows are compared but not picked: it is too "
                "weak at tool calls to recommend")
    if uncensored:
        return ("Only abliterated rows are picked from, since that is the "
                "build you run; the stock rows are there to compare")
    return ("Abliterated rows are compared but not picked: that build is "
            "the same size and speed as the stock one, so which to run is "
            "your call, not the hardware's")


def machine():
    vram, gpu, _ = hardware.detect_gpu()
    return {"gpu": gpu, "vram_mib": vram,
            "llama_build": control.llama_facts()["build"],
            "kiln": control.kiln_facts()["version"]}


# The numbers a saved row may hold. NaN and Infinity, which Python reads
# from JSON, are not numbers anything here can print.
NUMBERS = ("ctx", "ctx_expected", "load_s", "vram_used_mib", "gen_tps",
           "prefill_tps", "prefill_tokens", "deep_gen_tps", "accept_pct",
           "limit_tps")


def is_number(x):
    return (isinstance(x, (int, float)) and not isinstance(x, bool)
            and -1e12 < x < 1e12)


def _scores(f):
    return (isinstance(f, dict)
            and all(is_number(f.get(k)) for k in ("top1", "kld", "n"))
            and ("expected" not in f or
                 is_number(f["expected"]) and is_number(f.get("expected_drift")))
            and all(isinstance(f.get(k, ""), (str, type(None)))
                    for k in ("reference", "recorded")))


def _readable(r, *names):
    """Whether a saved row is one kiln wrote: these names as text, and
    its figures, where it has them, as numbers."""
    return (isinstance(r, dict)
            and all(isinstance(r.get(k), str) for k in names)
            and all(r.get(k) is None or is_number(r[k]) for k in NUMBERS)
            and (r.get("fidelity") is None or _scores(r["fidelity"]))
            and (not r.get("gen_runs") or isinstance(r["gen_runs"], list)
                 and all(is_number(x) for x in r["gen_runs"])))


def load():
    """The saved results, or None. The file can be edited by hand or come
    from another kiln: what is not as kiln writes it is left out, since
    kiln tui reads this every few seconds and would not open."""
    try:
        with open(RESULTS_FILE, encoding="utf-8") as fh:
            doc = json.load(fh)
    except (OSError, ValueError, RecursionError):
        return None
    if not isinstance(doc, dict):
        return None

    def rows(key):
        return doc[key] if isinstance(doc.get(key), list) else []
    # By id: the results table cannot show one twice.
    doc["results"] = list({
        r["id"]: r for r in rows("results")
        if _readable(r, "id", "variant", "quant", "label")}.values())
    if not doc["results"]:
        return None
    doc["quality_history"] = [
        r for r in rows("quality_history")
        if _readable(r, "variant", "quant", "when") and r.get("gen_tps")
        and r.get("fidelity")]
    if isinstance(doc.get("speeds"), dict):
        doc["speeds"] = {
            k: r for k, r in doc["speeds"].items()
            if _readable(r, "variant", "quant") and r.get("gen_tps")
            and isinstance(r.get("when"), (str, type(None)))}
    if not isinstance(doc.get("when"), str):
        doc.pop("when", None)
    if not isinstance(doc.get("machine"), dict):
        doc["machine"] = {}
    chosen = doc.get("chosen")
    if not (_readable(chosen, "id", "variant")
            and isinstance(chosen.get("quant", ""), (str, type(None)))):
        doc["chosen"] = None
    return doc


def write(doc):
    tmp = RESULTS_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2)
        fh.write("\n")
    os.replace(tmp, RESULTS_FILE)


# What the file keeps of a result for kiln tui's Estimated speed panel.
KEPT = ("variant", "quant", "mtp", "no_mtp", "ctx", "gen_tps",
        "prefill_tps", "deep_gen_tps", "accept_pct", "fidelity",
        "limit_tps")


def _stamped(results, when, build):
    return {r["id"]: dict({k: r.get(k) for k in KEPT}, when=when,
                          llama_build=build)
            for r in results if r.get("gen_tps") and not r.get("error")}


def speeds(doc):
    """The latest clean measurement of each setup, by setup id, with the
    date and llama.cpp build it was taken on. A file from before these
    were kept gives its one run's results."""
    if not doc:
        return {}
    if isinstance(doc.get("speeds"), dict):
        return doc["speeds"]
    return _stamped(doc.get("results") or [], doc.get("when"),
                    (doc.get("machine") or {}).get("llama_build"))


def fidelity_key(r):
    score = r["fidelity"]
    return (r["variant"], r["quant"], bool(r.get("mtp")), r.get("ctx"),
            score.get("reference"), score.get("recorded"))


def previous_fidelity(doc, results):
    """Earlier checks on this GPU for variants in the current run."""
    variants = {r.get("variant") for r in results}
    current = {fidelity_key(r) for r in results if r.get("fidelity")}
    lines = []
    # "quality_history" is the file's key from before the check was
    # called fidelity; kept, so the checks already saved still show.
    for r in (doc or {}).get("quality_history", []):
        if r["variant"] not in variants or fidelity_key(r) in current:
            continue
        lines.append("%s · %s %s · %s %s · %s context · %.1f t/s · "
                     "%.1f%% agreement with %s" % (
                         r["when"], r["variant"], r["quant"], draft_of(r),
                         "on" if r.get("mtp") else "off", kctx(r.get("ctx", 0)),
                         r["gen_tps"], r["fidelity"]["top1"],
                         r["fidelity"].get("reference", "stock Q8_0")))
    return lines


def document(results, depth):
    """The file's contents for a run. Built before anything is written,
    so the results survive when writing them fails."""
    old = load() or {}
    when = time.strftime("%Y-%m-%d %H:%M")
    here = machine()
    # A run replaces `results`, which the verdict compares within one
    # run. Speeds measured earlier on this GPU stay for the setups it
    # did not measure; a setup that now fails loses its old numbers.
    kept = {}
    history = {}
    if (old.get("machine") or {}).get("gpu") == here.get("gpu"):
        kept = dict(speeds(old))
        history = {fidelity_key(r): r for r in old.get("quality_history", [])}
    for r in _stamped(results, when, here.get("llama_build")).values():
        if r.get("fidelity"):
            key = fidelity_key(r)
            history.pop(key, None)
            history[key] = r
    # The same file can come back under another id: a setup's id names
    # its quant once a different quant of the model is the one installed.
    # Either way it is the same setup, and its new numbers replace the old.
    ids = {r["id"] for r in results}
    ran = {(r.get("variant"), r.get("quant"), bool(r.get("no_mtp"))) for r in results}
    kept = {k: e for k, e in kept.items() if k not in ids
            and (e.get("variant"), e.get("quant"), bool(e.get("no_mtp"))) not in ran}
    kept.update(_stamped(results, when, here.get("llama_build")))
    # A choice is lost only when this run tried that setup and it failed.
    chosen = old.get("chosen")
    if chosen and any(r.get("error") and r.get("variant") == chosen["variant"]
                      and r.get("quant") == (chosen.get("quant") or r.get("quant"))
                      and bool(r.get("no_mtp")) == bool(chosen.get("no_mtp"))
                      for r in results):
        chosen = None
    return {"version": 1, "when": when,
            "depth": depth, "machine": here, "results": results,
            "speeds": kept, "quality_history": list(history.values())[-32:],
            "chosen": chosen}


def record(results, depth):
    """Save a run's results. A file that cannot be written (locked,
    read-only, full disk) is reported in the document's save_error, not
    raised: the minutes already measured are still shown."""
    doc = document(results, depth)
    try:
        write(doc)
    except OSError as e:
        doc["save_error"] = "could not save %s: %s" % (
            os.path.basename(RESULTS_FILE), e)
    return doc


def choose(setup_id):
    """Remember the setup the user picked: the quant and draft model
    kiln tui starts their default model with. The model itself is
    saved by the caller as the default (control.set_default), and this
    holds only while it still is."""
    doc = load()
    if not doc:
        return None
    r = next((r for r in doc["results"] if r["id"] == setup_id), None)
    if r is None:
        return None
    doc["chosen"] = {"id": r["id"], "variant": r["variant"], "quant": r.get("quant"),
                     "no_mtp": bool(r.get("no_mtp"))}
    write(doc)
    return doc


def _num(x, fmt="%.0f"):
    return fmt % x if isinstance(x, (int, float)) else "-"


def kctx(n):
    return "%dK" % (n // 1024) if n else "-"


def draft_of(r):
    """What a result's draft model is called: "MTP", or "DFlash" for Muse
    Glimmer. Read from the registry by the result's family, so a saved
    result needs no new field."""
    return hardware.draft_name(hardware.MODELS.get(r.get("variant")) or {})


def accept_header(results):
    """The acceptance column's header: the draft model's name where every
    row has the same one, as every run did before Muse Glimmer."""
    names = {draft_of(r) for r in results} or {"MTP"}
    return "%s accept" % (names.pop() if len(names) == 1 else "Draft")


def setup_title(r):
    draft = draft_of(r)
    return "%s %s, %s" % (r["label"], r["quant"],
                          draft if r.get("mtp") else "no " + draft)


def fidelity_text(r):
    """'91.2%' top-token agreement with the reference, or "" when unscored."""
    f = r.get("fidelity") or {}
    return "%.1f%%" % f["top1"] if f.get("top1") is not None else ""


def limit_pct(r):
    """Generation speed as a share of the card's limit, or None."""
    if not r.get("mtp") and r.get("gen_tps") and r.get("limit_tps"):
        return 100.0 * r["gen_tps"] / r["limit_tps"]
    return None


def fidelity_notes(results):
    """What the agreement and limit columns are measured against, for the
    lines and cards in these results."""
    notes = []
    for r in results:
        f = r.get("fidelity")
        if f:
            note = ("Agreement counts matching top tokens across %d short prefixes. "
                    "Drift approximates KL divergence on the top predictions. "
                    "Reference: %s" % (f["n"], f.get("reference", "stock Q8_0")))
            if note not in notes:
                notes.append(note)
            if "expected" in f:
                notes.append("%s catalog baseline: %.1f%% agreement, drift %.4f"
                             % (setup_title(r), f["expected"], f["expected_drift"]))
        elif r.get("fidelity_error"):
            notes.append("%s: fidelity unavailable (%s)" % (setup_title(r),
                                                          r["fidelity_error"]))
    if any(limit_pct(r) is not None for r in results):
        notes.append("Bandwidth estimate uses peak GPU bandwidth divided by active weight "
                     "bytes per token. It assumes GPU-resident weights and omits KV traffic")
    return notes


def report(doc, uncensored=False, line="qwen"):
    """A markdown table for a hardware report or an issue."""
    m = doc.get("machine", {})
    lines = [
        "**kiln benchmark** (%s): %s, %s MiB, llama.cpp build %s, kiln %s"
        % (doc.get("depth", "quick"), m.get("gpu") or "unknown GPU",
           m.get("vram_mib", "?"), m.get("llama_build") or "?",
           m.get("kiln") or "?"),
        "",
        "| Setup | Context | Load | Prefill t/s | Generate t/s | Of bandwidth estimate"
        " | %s | Agreement | Deep gen t/s | VRAM used |"
        % accept_header(doc["results"]),
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in doc["results"]:
        if r.get("error"):
            lines.append("| %s | %s | failed: %s | | | | | | | |"
                         % (setup_title(r), kctx(r.get("ctx_expected", 0)),
                            r["error"]))
            continue
        f = r.get("fidelity") or {}
        lines.append("| %s | %s | %s s | %s | %s | %s | %s | %s | %s | %s |" % (
            setup_title(r), kctx(r.get("ctx", 0)), _num(r.get("load_s")),
            _num(r.get("prefill_tps")), _num(r.get("gen_tps"), "%.1f"),
            _num(limit_pct(r), "%.0f%%"),
            _num(r.get("accept_pct"), "%.0f%%"),
            "%s, drift %.4f" % (fidelity_text(r), f["kld"]) if f else "-",
            _num(r.get("deep_gen_tps"), "%.1f"),
            _num((r.get("vram_used_mib") or 0) / 1024 or None, "%.1f GB")))
    notes = ["%s: prefill timed on a %s-token prompt, the most its window holds"
             % (setup_title(r), prompt_length(r["prefill_tokens"]))
             for r in doc["results"] if r.get("prefill_tokens")]
    notes += fidelity_notes(doc["results"])
    if notes:
        lines += [""] + [n + "." for n in notes]
    previous = previous_fidelity(doc, doc["results"])
    if previous:
        lines += ["", "Earlier fidelity checks on this GPU", ""] + previous
    rec = recommend(doc["results"], uncensored=uncensored, line=line)
    if rec:
        lines += ["", "Pick: %s -- %s." % (setup_title(rec["pick"]),
                                           rec["reason"])]
        if rec["close"]:
            lines.append("Within run-to-run noise of it: %s."
                         % ", ".join(setup_title(r) for r in rec["close"]))
        if rec["set_aside"]:
            lines.append(set_aside_note(rec, uncensored, line) + ".")
    return "\n".join(lines)


# ---------------------------------------------------------------
#  Command line
# ---------------------------------------------------------------

def nothing_to_measure(status):
    """Why setups() found none, and the command that changes it."""
    if not status["llama"]["installed"]:
        return "llama.cpp is not installed. Run: kiln setup"
    if any(m["quant"] for m in status["models"]):
        return ("the models on disk need a newer llama.cpp. "
                "Run: kiln update")
    return "no weights downloaded. Run: kiln get"


@contextlib.contextmanager
def closing_interrupts():
    """A closed terminal (SIGHUP) or a kill (SIGTERM) ends the run as
    Ctrl+C does. Python would die at once instead, and leave the server
    being measured on the GPU and on the network."""
    # Under nohup SIGHUP is ignored, and stays so.
    caught = {s: signal.getsignal(s)
              for s in (getattr(signal, n, None) for n in ("SIGHUP", "SIGTERM"))
              if s and signal.getsignal(s) not in (signal.SIG_IGN, None)}
    terminal = sys.stdout.isatty()

    def end(signum, frame):
        # Once: a shell passes the hangup on as well, and a second one
        # would cut short the stop this one began. Not SIG_IGN, which
        # kiln stop would inherit.
        for s in caught:
            signal.signal(s, lambda *a: None)
        if terminal and signum != signal.SIGTERM:
            # Printing to a terminal that has gone fails.
            sys.stdout = open(os.devnull, "w")
        raise KeyboardInterrupt

    for s in caught:
        signal.signal(s, end)
    try:
        yield
    finally:
        for s, was in caught.items():
            signal.signal(s, was)


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="bench.py",
        description="Measure each way of starting the downloaded models "
                    "and recommend one.")
    p.add_argument("ids", nargs="*",
                   help="setups to measure (default: those of the build you "
                        "run; --list marks them)")
    p.add_argument("--list", action="store_true",
                   help="show the setups and measure nothing")
    p.add_argument("--thorough", action="store_true",
                   help="more runs, plus a 32K-token deep-context test")
    p.add_argument("--report", action="store_true",
                   help="print the last results as markdown")
    p.add_argument("--fidelity", action="store_true",
                   help="also compare supported setups with their recorded reference")
    args = p.parse_args(argv)

    ctl = control.Control()
    status = ctl.status()
    uncensored = runs_uncensored(status)
    line = runs_line(status)
    if args.report:
        doc = load()
        if not doc:
            print("No benchmark results yet.")
            return 1
        print(report(doc, uncensored, line))
        return 0

    found = setups(status)
    if not found:
        print("Nothing to measure: " + nothing_to_measure(status))
        return 1
    usual = default_setups(found, uncensored, line)
    if args.list:
        width = max(len(s.id) for s in found)
        for s in found:
            print("%s %-*s %s  (%s context)" % ("*" if s in usual else " ",
                                                width, s.id, s.title,
                                                kctx(s.ctx)))
        print("\n* measured when no setups are named")
        return 0
    chosen = [s for s in found if s.id in args.ids] if args.ids else usual
    unknown = set(args.ids) - {s.id for s in found}
    if unknown:
        print("Unknown setup: %s. Try --list." % ", ".join(sorted(unknown)))
        return 1

    depth = "thorough" if args.thorough else "quick"
    print("Measuring %d setup(s), about %d min. The server is stopped first "
          "and the tunnel stays off." % (len(chosen),
                                         estimate_minutes(len(chosen), depth)))

    def emit(kind, *a):
        if kind == "setup":
            print("\n[%d/%d] %s" % (a[0] + 1, a[1], a[2].title))
        elif kind == "step":
            print("  " + a[0])
        elif kind == "result" and a[0].get("error"):
            print("  failed: " + a[0]["error"])

    runner = Runner(ctl, chosen, depth, emit, fidelity=args.fidelity)
    interrupted = False
    with closing_interrupts():
        try:
            doc = runner.run()
        except KeyboardInterrupt:
            # run() has stopped the server on the way out. Keep the setups
            # that finished, as cancelling in kiln tui does.
            runner.cancel()
            interrupted = True
            doc = record(runner.results, depth) if runner.results else None
    if doc:
        print()
        print(report(doc, uncensored, line))
        if "save_error" in doc:
            print("\n" + doc["save_error"])
        else:
            print("\nSaved to %s" % os.path.basename(RESULTS_FILE))
    if interrupted:
        return 130
    return 0 if doc and "save_error" not in doc else 1


# kiln bench and kiln quality are this feature's too (sweep.py).
FEATURE = features.Feature(
    "bench",
    "kiln bench, kiln quality, and the benchmark and Speed panel in kiln tui",
    verbs=("bench", "quality"),
    tui_keys=("benchmark",))


if __name__ == "__main__":
    sys.exit(main())
