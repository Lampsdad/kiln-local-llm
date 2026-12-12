"""llama-server's log, read as it is written: what each request cost,
for kiln tui's Activity dashboard.

kiln starts llama-server with --log-file server.log at the root of the
checkout (start.sh, start.bat). Reader takes what was added since its
last read and turns it into usage events (kiln/core/usage.py), the
shape any engine can produce, plus, for each line, the readable form
the dashboard shows of it, or None for the verbose lines it skips.

THE LINES (llama.cpp b13019, the default verbosity)
---------------------------------------------------
Each line starts with the time since the server started, minutes,
seconds, milliseconds and microseconds, and a level (I, W, E). For one
request, task 110, with the MTP draft head:

    I slot launch_slot_: id  0 | task 110 | processing task, is_child = 0
    I slot print_timing: id  0 | task 110 | n_gen =    760, tg = 252.63 t/s, tg_3s = 252.96 t/s
    I slot print_timing: id  0 | task 110 | prompt eval time =    1144.24 ms /  3233 tokens (...)
    I slot print_timing: id  0 | task 110 |        eval time =    4175.92 ms /  1042 tokens (...)
    I slot print_timing: id  0 | task 110 |       total time =    5320.16 ms /  4275 tokens
    I slot print_timing: id  0 | task 110 | draft acceptance = 0.79800 (  640 accepted /   802 generated), mean len =  2.60
    I slot      release: id  0 | task 110 | stop processing: n_tokens = 8896, truncated = 0

The n_gen line comes every 3 s while it writes, and a long prompt has
"prompt processing, n_tokens = ..., progress = 0.79" lines while it is
read. Without a draft model there is no draft acceptance line. A
request that fails has an E send_error line and no timings. Nothing at
this verbosity names the HTTP request itself, and no line here holds
prompt or reply text.

READING A LOG ANOTHER PROGRAM WRITES
------------------------------------
Tail opens the file for each read and closes it again: on Windows a
handle held open would stop start.bat deleting the old log. It reads
from where it stopped, by byte offset, and keeps that offset at the
start of a line, so a line still being written is read whole next time.
It knows the file is no longer the one it was reading by its inode, by
its size falling below the offset, or by its first HEAD bytes changing:
a restart truncates the log (llama.cpp opens it with "w"), start.bat
deletes it first, and `kiln clean` truncates it, while a server that
goes on writing leaves a run of NUL bytes where the old text was. A new
file starts over from its first byte. Only a new server run (its
"initializing" line) starts a new session.
"""
import hashlib
import os
import re

from kiln.core import usage
from kiln.core.paths import ROOT

LOG = os.path.join(ROOT, "server.log")

# Bytes read at a time. A reader catching up on a long log calls read()
# again while Batch.more says there is more.
CHUNK = 1 << 20
# The bytes that tell one log file from the next: the first lines, whose
# timestamps run to the microsecond.
HEAD = 256

STAMP = re.compile(r"(\d+)\.(\d\d)\.(\d{3})\.(\d{3}) ([A-Z]) ")
LAUNCH = re.compile(r"launch_slot_: id +\d+ \| task (\d+) \| processing task")
GEN_LIVE = re.compile(r"\| task (\d+) \| n_gen = *(\d+), tg = *([\d.]+) t/s, "
                      r"tg_3s = *([\d.]+) t/s")
PROMPT_LIVE = re.compile(r"\| task (\d+) \| prompt processing, n_tokens = *(\d+), "
                         r"progress = *([\d.]+), t = *[\d.]+ s / *([\d.]+) "
                         r"tokens per second")
PROMPT_EVAL = re.compile(r"\| task (\d+) \| prompt eval time = *([\d.]+) ms / "
                         r"*(\d+) tokens \(.*?([\d.]+) tokens per second\)")
EVAL = re.compile(r"\| task (\d+) \| +eval time = *([\d.]+) ms / *(\d+) tokens "
                  r"\(.*?([\d.]+) tokens per second\)")
DRAFT = re.compile(r"\| task (\d+) \| draft acceptance = *[\d.]+ \( *(\d+) "
                   r"accepted / *(\d+) generated\), mean len = *([\d.]+)")
RELEASE = re.compile(r"release: id +\d+ \| task (\d+) \| stop processing: "
                     r"n_tokens = *(\d+)")
SLOT_CTX = re.compile(r"n_ctx_slot = *(\d+)")
SEND_ERROR = re.compile(r"send_error: task id = (\d+), error: (.*)")
TOO_LONG = re.compile(r"request \((\d+) tokens\) exceeds the available "
                      r"context size \((\d+) tokens\)")
CANCEL = re.compile(r"stop: cancel task, id_task = (\d+)")
LISTENING = re.compile(r"listening on (https?://[0-9A-Za-z.\-\[\]:]+)")

# Requests still open, and failed ones remembered, at most this many:
# one whose release line never comes must not be kept for ever.
OPEN_MAX = 64


def tokens(n):
    return "{:,}".format(n)


def speed(tps):
    return "%.1f" % tps if tps < 1000 else "{:,.0f}".format(tps)


# ---------------------------------------------------------------
#  Reading the file
# ---------------------------------------------------------------

class Tail:
    """The lines added to path since the last read, a CHUNK at a time.
    See READING A LOG ANOTHER PROGRAM WRITES above."""

    def __init__(self, path, chunk=CHUNK):
        self.path = path
        self.chunk = chunk
        self.offset = 0
        self.ino = None
        self.head = b""
        self.size = 0
        self.mtime = 0.0
        self.skipping = False   # inside a line longer than a chunk

    def source(self):
        """The identity of the file being read, for counting what is in
        it once: None until it holds HEAD bytes, which come before any
        request does."""
        if self.ino is None or len(self.head) < HEAD:
            return None
        return "%d:%s" % (self.ino, hashlib.sha1(self.head).hexdigest())

    def _same(self, st, head):
        if self.ino is None or st.st_ino != self.ino:
            return False
        if st.st_size < self.offset:
            return False
        # A head read while the file was shorter grows with it.
        if len(self.head) < HEAD:
            return head.startswith(self.head)
        return head == self.head

    def read(self):
        """(fresh, lines, more): fresh when this is a file not read
        before (or the file is gone), lines as (text, offset just past
        the line), and more when a chunk was not all the file held. A
        line still being written is not more: it waits for a later
        read, once it is whole."""
        try:
            fh = open(self.path, "rb")
        except OSError:
            gone = self.ino is not None
            self.__init__(self.path, self.chunk)
            return gone, [], False
        with fh:
            st = os.fstat(fh.fileno())
            head = fh.read(HEAD)
            fresh = not self._same(st, head)
            if fresh:
                self.offset, self.skipping = 0, False
                self.ino = st.st_ino
            self.head, self.size, self.mtime = head, st.st_size, st.st_mtime
            if st.st_size <= self.offset:
                return fresh, [], False
            start = self.offset
            fh.seek(start)
            data = fh.read(min(self.chunk, st.st_size - start))
        return fresh, self._lines(data), start + len(data) < st.st_size

    def _lines(self, data):
        end = data.rfind(b"\n")
        if end < 0:
            # No whole line. NULs are where a truncated log's old text
            # was, and hold nothing; a line longer than a chunk is not
            # one this reader wants, so the rest of it is skipped too.
            if not data.strip(b"\0"):
                self.offset += len(data)
            elif len(data) >= self.chunk:
                self.offset += len(data)
                self.skipping = True
            return []
        out = []
        pos = self.offset
        for raw in data[:end].split(b"\n"):
            pos += len(raw) + 1
            if self.skipping:
                self.skipping = False
                continue
            text = raw.replace(b"\0", b"").decode("utf-8", "replace")
            text = text.rstrip("\r")
            if text:
                out.append((text, pos))
        self.offset = pos
        return out


# ---------------------------------------------------------------
#  Reading the lines
# ---------------------------------------------------------------

class Parser:
    """Lines in, (usage events, readable line or None) out. Keeps what
    it has read of each request until the request's release line."""

    def __init__(self):
        self.tasks = {}
        self.failed = []
        self.elapsed = None     # seconds since the server started

    def new_file(self):
        # A request half-read in the old file never ends in this one.
        self.tasks = {}

    def feed(self, text, at):
        m = STAMP.match(text)
        level, body = "", text
        if m:
            mins, secs, ms, us, level = m.groups()
            self.elapsed = (int(mins) * 60 + int(secs) + int(ms) / 1e3
                            + int(us) / 1e6)
            body = text[m.end():]
        if "print_timing" in body:
            return self._timing(body, at)
        m = LAUNCH.search(body)
        if m:
            task = m.group(1)
            self.tasks[task] = {}
            while len(self.tasks) > OPEN_MAX:
                self.tasks.pop(next(iter(self.tasks)))
            return [usage.event("start", at, task=task)], "request  task " + task
        m = RELEASE.search(body)
        if m:
            return self._release(m.group(1), int(m.group(2)), at)
        m = SEND_ERROR.search(body)
        if m:
            return self._error(m.group(1), m.group(2), at)
        m = CANCEL.search(body)
        if m:
            if m.group(1) in self.failed:
                return [], None     # said already, by its error
            return [], "    cancelled"
        if "llama_server: initializing" in body:
            self.tasks = {}
            return [usage.event("run", at)], "server starting"
        m = SLOT_CTX.search(body)
        if m:
            ctx = int(m.group(1))
            return ([usage.event("context", at, ctx=ctx)],
                    "context window " + tokens(ctx) + " tokens")
        if "unauthorized" in body and "API Key" in body:
            return [], "refused a request: wrong or missing API key"
        if "load_model: loading model" in body:
            return [], "loading the model"
        if "loading draft model" in body:
            return [], "loading the MTP draft head"
        if "server_run_i: model loaded" in body:
            return [], "model loaded"
        m = LISTENING.search(body)
        if m:
            return [], "listening on " + m.group(1)
        if "cleaning up before exit" in body:
            return [], "server stopping"
        if level == "E":
            return [], "an error: v shows the raw log"
        return [], None

    def _timing(self, body, at):
        m = GEN_LIVE.search(body)
        if m:
            return [usage.event("progress", at, task=m.group(1), phase="gen",
                                tokens=int(m.group(2)),
                                tps=float(m.group(4)))], None
        m = PROMPT_LIVE.search(body)
        if m:
            return [usage.event("progress", at, task=m.group(1),
                                phase="prompt", tokens=int(m.group(2)),
                                done=float(m.group(3)),
                                tps=float(m.group(4)))], None
        m = PROMPT_EVAL.search(body)
        if m:
            t = self.tasks.setdefault(m.group(1), {})
            t["prompt_ms"], t["prompt_tokens"] = float(m.group(2)), int(m.group(3))
            t["prompt_tps"] = float(m.group(4))
            return [], "    prompt   %s tok  %s t/s  %.2f s" % (
                tokens(t["prompt_tokens"]), speed(t["prompt_tps"]),
                t["prompt_ms"] / 1000)
        m = EVAL.search(body)
        if m:
            t = self.tasks.setdefault(m.group(1), {})
            t["gen_ms"], t["gen_tokens"] = float(m.group(2)), int(m.group(3))
            t["gen_tps"] = float(m.group(4))
            return [], "    output   %s tok  %s t/s  %.2f s" % (
                tokens(t["gen_tokens"]), speed(t["gen_tps"]),
                t["gen_ms"] / 1000)
        m = DRAFT.search(body)
        if m:
            t = self.tasks.setdefault(m.group(1), {})
            t["draft_accepted"] = int(m.group(2))
            t["draft_generated"] = int(m.group(3))
            t["draft_len"] = float(m.group(4))
            if not t["draft_generated"]:
                return [], None
            return [], "    MTP      %.0f%% accepted, mean length %.2f" % (
                100.0 * t["draft_accepted"] / t["draft_generated"],
                t["draft_len"])
        return [], None

    def _release(self, task, n_tokens, at):
        t = self.tasks.pop(task, None)
        events = []
        if t and ("gen_tokens" in t or "prompt_tokens" in t):
            events.append(usage.event(
                "reply", at, task=task,
                prompt_tokens=t.get("prompt_tokens", 0),
                prompt_ms=t.get("prompt_ms", 0.0),
                gen_tokens=t.get("gen_tokens", 0),
                gen_ms=t.get("gen_ms", 0.0),
                prompt_tps=t.get("prompt_tps"),
                gen_tps=t.get("gen_tps"),
                draft_accepted=t.get("draft_accepted"),
                draft_generated=t.get("draft_generated"),
                draft_len=t.get("draft_len"),
                ctx_used=n_tokens))
        events.append(usage.event("done", at, task=task, ctx_used=n_tokens))
        return events, "    done     context %s tok" % tokens(n_tokens)

    def _error(self, task, message, at):
        self.failed = (self.failed + [task])[-OPEN_MAX:]
        m = TOO_LONG.search(message)
        too_long = int(m.group(1)) if m else None
        if m:
            text = "    error    the prompt is %s tokens, the window %s" % (
                tokens(too_long), tokens(int(m.group(2))))
        else:
            # Other errors can quote what was sent; v shows them.
            text = "    error    v shows the raw log"
        return [usage.event("error", at, task=task, too_long=too_long)], text


# ---------------------------------------------------------------
#  Both together
# ---------------------------------------------------------------

class Batch:
    """What one read() found."""

    def __init__(self):
        self.fresh = False       # a log file not read before
        self.source = None       # the file's identity (Tail.source)
        self.lines = []          # (raw line, readable line or None)
        self.events = []         # usage events
        self.more = False        # more to read: call read() again
        self.offset = 0          # bytes of the file read so far
        self.size = 0            # its size


class Reader:
    """server.log, read as it grows. read() returns a Batch; started
    is when this server run began, by the clock (None until known)."""

    def __init__(self, path=None, chunk=CHUNK):
        self.tail = Tail(path or LOG, chunk)
        self.parser = Parser()
        self.started = None

    def read(self):
        out = Batch()
        out.fresh, lines, out.more = self.tail.read()
        if out.fresh:
            self.parser.new_file()
        for text, at in lines:
            events, clean = self.parser.feed(text, at)
            if any(e["kind"] == "run" for e in events):
                self.started = None
            out.lines.append((text, clean))
            out.events.extend(events)
        out.source = self.tail.source()
        out.offset, out.size = self.tail.offset, self.tail.size
        # Caught up, the last line read is the last one written, at
        # about the file's mtime. Each later estimate can only be as
        # late or later than the truth, so the earliest is kept.
        if not out.more and self.parser.elapsed is not None and lines:
            guess = self.tail.mtime - self.parser.elapsed
            self.started = guess if self.started is None else min(
                self.started, guess)
        return out
