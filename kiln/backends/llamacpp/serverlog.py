"""llama-server's log, read as it is written: what each request cost,
for kiln tui's Activity dashboard.

kiln starts llama-server with --log-file server.log at the root of the
checkout (start.sh, start.bat). Reader takes what was added since its
last read and turns it into usage events (kiln/core/usage.py), the
shape any engine can produce, plus, for each line, the readable form
the dashboard shows of it, or None for the lines it skips: the verbose
ones, and every line of a request that went well. What a request cost
is in the usage events, which the dashboard's numbers are made from,
and the log beside them does not say it a second time. The readable
log is what happened to the server: it started, loaded, is listening,
refused a key, failed a request or had one cancelled. A readable line
names no request: a line that says the same thing as the one before it
is the same line again, which the dashboard counts rather than repeats
(clock() gives it the time to show).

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
request that fails has an E send_error line and no timings. Nor has one
the client gave up on (Cursor's stop button, an agent cancelling): its
slot is released as it stands, so what it cost is taken from its last
n_gen and prompt processing lines. Nothing at this verbosity names the
HTTP request itself, and no line here holds prompt or reply text.

SEVERAL CONVERSATIONS, ONE SLOT
-------------------------------
kiln starts the server with one slot unless `kiln slots` says more, so
an agent and its subagents, or two clients, take turns on it. Before
each launch_slot_ line the server says how it chose the slot (b13494;
older builds log it from get_availabl and without n_tokens):

    I slot select: id  0 | task -1 | selected slot by LCP similarity, f_sim_best = 0.992 (> 0.100 thold), f_keep = 1.000
    I slot select: id  0 | task -1 | selected slot by LRU, n_tokens = 57796, t_last = 46199235004

f_keep is the share of what the slot held that the new prompt keeps,
and n_tokens what it held. Under half kept, or a slot taken by LRU that
held something, means the request belongs to another conversation than
the last one: the server puts the old one's state away in memory and
brings this one's back if it has it, which is the time between this
line and launch_slot_ (a millisecond when nothing is swapped; 0.2 s
to several when something is, more the more tokens are put away and
brought back: 4 s at 440K). A request that was waiting for the slot is
chosen within a millisecond of the release before it, where one that
found the server idle comes 100 ms or more after. Neither is said
outright at this verbosity (the "defer task" lines are debug), and
nothing says which client or subagent a request is from, so these are
counted as what they are: requests that waited, and switches between
conversations.

With more slots, sharing one window (--kv-unified), a request waits
only when every slot is busy, so one chosen right after a release
counts as having waited only if every slot was busy until that
release: the line that gives the window gives the slots too
("n_slots = 4, n_ctx_slot = 983040"). Without that, a client quick
enough to send its next request within milliseconds of its last
reply would count as waiting on a server with slots to spare. The
server empties an idle slot into its RAM cache before it takes one,
so the line says n_tokens = 0 whichever conversation comes next, and
the time to launch_slot_ tells them apart: a millisecond for a
conversation begun, 40 ms and up for one brought back (SWAP).

How much of a prompt the server already had is not printed either, but
follows from what is: the prompt was release's n_tokens less the tokens
written plus one, and "prompt eval time ... / N tokens" counts only
those it had to read.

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
file starts over from its first byte.

A NEW RUN
---------
Only a new server run starts a new session, and a new file is not
always one: `kiln clean` empties the log under a server that carries
on. What tells them apart is the clock each line starts with, which is
the server's own and starts from zero with it. A new file whose clock
is behind where the last file's had got to was written by another run.
b13019 also says so in its first line ("llama_server: initializing");
older builds do not, and `kiln update` changes the build, so the clock
is what is relied on.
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
LAUNCH = re.compile(r"launch_slot_: id +(\d+) \| task (\d+) \| processing task")
# How the slot was chosen, on the line before its launch. Not by the
# function it is logged from, which has changed between builds.
SELECT = re.compile(r": id +(\d+) \| task -?\d+ \| selected slot by (LRU|LCP)")
KEPT = re.compile(r"f_keep = *([\d.]+)")
HELD = re.compile(r"n_tokens = *(\d+)")
GEN_LIVE = re.compile(r"\| task (\d+) \| n_gen = *(\d+), tg = *([\d.]+) t/s, "
                      r"tg_3s = *([\d.]+) t/s")
PROMPT_LIVE = re.compile(r"\| task (\d+) \| prompt processing, n_tokens = *(\d+), "
                         r"progress = *([\d.]+), t = *([\d.]+) s / *([\d.]+) "
                         r"tokens per second")
# The rate is a division llama.cpp prints as it comes: inf or nan when
# there was no time or no token to divide by.
RATE = r"(-?[\d.]+|-?inf|-?nan(?:\(\w+\))?)"
PROMPT_EVAL = re.compile(r"\| task (\d+) \| prompt eval time = *([\d.]+) ms / "
                         r"*(\d+) tokens \(.*?" + RATE + r" tokens per second\)")
EVAL = re.compile(r"\| task (\d+) \| +eval time = *([\d.]+) ms / *(\d+) tokens "
                  r"\(.*?" + RATE + r" tokens per second\)")
DRAFT = re.compile(r"\| task (\d+) \| draft acceptance = *[\d.]+ \( *(\d+) "
                   r"accepted / *(\d+) generated\), mean len = *([\d.]+)")
# A draft model's file that is a DFlash drafter, in the line that loads it.
DFLASH = re.compile(r"[/\\']dflash-[^/\\']*\.gguf")
RELEASE = re.compile(r"release: id +\d+ \| task (\d+) \| stop processing: "
                     r"n_tokens = *(\d+)")
SLOT_CTX = re.compile(r"n_ctx_slot = *(\d+)")
N_SLOTS = re.compile(r"n_slots = *(\d+)")
SEND_ERROR = re.compile(r"send_error: task id = (\d+), error: (.*)")
TOO_LONG = re.compile(r"request \((\d+) tokens\) exceeds the available "
                      r"context size \((\d+) tokens\)")
CANCEL = re.compile(r"stop: cancel task, id_task = (\d+)")
LISTENING = re.compile(r"listening on (https?://[0-9A-Za-z.\-\[\]:]+)")

# Requests still open, and failed ones remembered, at most this many:
# one whose release line never comes must not be kept for ever.
OPEN_MAX = 64

# A slot chosen this soon after the last release was chosen for a
# request that had been waiting for it (see SEVERAL CONVERSATIONS).
QUEUED = 0.005
# A slot taken by LRU whose line does not say what it held (older
# builds): this long from the choice to the launch is a swap.
SWAP = 0.05

# How far behind the last file's clock a new file's has to be for it to
# be another run's (see A NEW RUN). Lines written at the same moment can
# be out of order by most of a second.
BEHIND = 2.0


def tokens(n):
    return "{:,}".format(n)


def clock(text):
    """Seconds since the server started, by the clock a log line begins
    with, or None for a line that has none (the rest of another line)."""
    m = STAMP.match(text)
    if not m:
        return None
    mins, secs, ms, us = (int(x) for x in m.groups()[:4])
    return mins * 60 + secs + ms / 1e3 + us / 1e6


def rate(text):
    """A printed rate as a number, or None for inf and nan."""
    try:
        tps = float(text)
    except ValueError:      # -nan(ind), as Windows spells it
        return None
    return tps if 0 <= tps < float("inf") else None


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
        # A log emptied under its writer starts with NULs, as the next
        # one emptied does. Where its text starts, and HEAD bytes of
        # that, tell the two apart.
        self.text_at = None
        self.text = b""
        self.nuls = 0           # NULs and nothing else, up to here

    def source(self):
        """The identity of the file being read, for counting what is in
        it once: None until it holds HEAD bytes, which come before any
        request does."""
        if self.ino is None or len(self.head) < HEAD:
            return None
        mark = self.head
        if not mark.strip(b"\0"):
            if len(self.text) < HEAD:
                return None
            mark = b"%d:" % self.text_at + self.text
        return "%d:%s" % (self.ino, hashlib.sha1(mark).hexdigest())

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
            if not fresh and self.text_at is not None:
                # Emptied again, it starts with NULs as before, but its
                # text no longer starts where it did.
                fh.seek(self.text_at)
                fresh = not fh.read(HEAD).startswith(self.text)
            if fresh:
                self.offset, self.skipping = 0, False
                self.ino = st.st_ino
                self.text_at, self.text, self.nuls = None, b"", 0
            self.head, self.size, self.mtime = head, st.st_size, st.st_mtime
            if (len(head) >= HEAD and not head.strip(b"\0")
                    and len(self.text) < HEAD):
                self._find_text(fh, st.st_size)
            if st.st_size <= self.offset:
                return fresh, [], False
            start = self.offset
            fh.seek(start)
            data = fh.read(min(self.chunk, st.st_size - start))
        return fresh, self._lines(data), start + len(data) < st.st_size

    def _find_text(self, fh, size):
        """Where the text of a log that starts with NULs begins, and
        its first HEAD bytes. The same answer whoever reads the file,
        and however much of it at a time."""
        if self.text_at is None:
            pos = self.nuls
            while pos < size:
                fh.seek(pos)
                data = fh.read(min(self.chunk, size - pos))
                if not data:
                    break
                rest = data.lstrip(b"\0")
                if rest:
                    self.text_at = pos + len(data) - len(rest)
                    break
                pos += len(data)
            self.nuls = pos
        if self.text_at is not None:
            fh.seek(self.text_at)
            self.text = fh.read(HEAD)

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
        self.before = None      # where the last file's clock had got to
        self.first = False      # this file's first timed line is to come
        self.chosen = {}        # slot: how it was last chosen (_select)
        self.released = None    # the clock at the last release
        self.slots = 1          # the server's slots, as its log says
        self.full = False       # every slot was busy until that release

    def new_file(self):
        # A request half-read in the old file never ends in this one.
        self.tasks = {}
        self.chosen, self.released, self.full = {}, None, False
        self.before, self.first = self.elapsed, True

    def feed(self, text, at):
        m = STAMP.match(text)
        level, body = "", text
        run = False
        if m:
            level = m.group(5)
            elapsed = clock(text)
            # See A NEW RUN above. The first file read has no clock
            # before it, and no session before it to end either.
            if self.first:
                self.first = False
                run = (self.before is not None
                       and elapsed < self.before - BEHIND)
            self.elapsed = elapsed
            body = text[m.end():]
        events, clean = self._line(level, body, at)
        if run and "run" not in [e["kind"] for e in events]:
            self.tasks = {}
            self.chosen, self.released, self.full = {}, None, False
            events = [usage.event("run", at)] + events
            clean = "server starting" if clean is None else clean
        return events, clean

    def _line(self, level, body, at):
        # By level first. An error or a warning can quote what was sent,
        # and a line with no clock is the rest of some other line: neither
        # is read for what the server says of itself at level I.
        if level == "E":
            m = SEND_ERROR.search(body)
            if m:
                return self._error(m.group(1), m.group(2), at)
            # llama.cpp's own word for it: fitting a model to the card
            # tries contexts that fail (a DFlash drafter's, every start).
            if "this warning is normal" in body:
                return [], None
            return [], "an error: v shows the raw log"
        if level == "W":
            m = CANCEL.search(body)
            if m:
                if m.group(1) in self.failed:
                    return [], None     # said already, by its error
                return [], "a request was cancelled by its client"
            if "unauthorized" in body and "API Key" in body:
                return [], "refused a request: wrong or no API key"
            return [], None
        if level != "I":
            return [], None
        if "print_timing" in body:
            return self._timing(body, at)
        m = SELECT.search(body)
        if m:
            self._select(m.group(1), m.group(2), body)
            return [], None
        m = LAUNCH.search(body)
        if m:
            task = m.group(2)
            self.tasks[task] = {}
            while len(self.tasks) > OPEN_MAX:
                self.tasks.pop(next(iter(self.tasks)))
            return [usage.event("start", at, task=task,
                                **self._chosen(m.group(1)))], None
        m = RELEASE.search(body)
        if m:
            self.released = self.elapsed
            # The request being released is one of the busy slots, also
            # where its launch came before what was read of the log.
            self.full = (len(self.tasks) + (m.group(1) not in self.tasks)
                         >= self.slots)
            return self._release(m.group(1), int(m.group(2)), at)
        if "llama_server: initializing" in body:
            self.tasks = {}
            self.chosen, self.released, self.full = {}, None, False
            self.slots = 1
            return [usage.event("run", at)], "server starting"
        m = SLOT_CTX.search(body)
        if m:
            ctx = int(m.group(1))
            n = N_SLOTS.search(body)
            self.slots = max(1, int(n.group(1))) if n else 1
            return ([usage.event("context", at, ctx=ctx)],
                    "context window " + tokens(ctx) + " tokens")
        if "load_model: loading model" in body:
            return [], "loading the model"
        if "loading draft model" in body:
            # Muse Glimmer's draft model is a DFlash drafter, and its
            # file is named for it (dflash-*.gguf).
            if DFLASH.search(body):
                return [], "loading the DFlash drafter"
            return [], "loading the MTP draft head"
        # Not by the function it is logged from: that name has changed
        # between builds (llama_server, server_run_i).
        if body.rstrip().endswith(": model loaded"):
            return [], "model loaded"
        m = LISTENING.search(body)
        if m:
            return [], "listening on " + m.group(1)
        if "cleaning up before exit" in body:
            return [], "server stopping"
        return [], None

    def _select(self, slot, how, body):
        """Keep how a slot was chosen until the launch that follows."""
        kept, held = KEPT.search(body), HELD.search(body)
        self.chosen[slot] = {
            "at": self.elapsed,
            "waited": (self.full and self.released is not None
                       and self.elapsed is not None
                       and self.elapsed - self.released <= QUEUED),
            # None: the line does not say, and the time to launch will.
            # An empty slot is one of those: a first request, or with
            # several slots one the server emptied into its RAM cache,
            # which the conversation may now be brought back from.
            "switched": (float(kept.group(1)) < 0.5 if how == "LCP" and kept
                         else True if how == "LRU" and held
                         and int(held.group(1)) > 0
                         else None if how == "LRU" else False)}

    def _chosen(self, slot):
        """What a start event says of the wait for its slot: waited,
        switched (to another conversation than the slot's last) and
        switch_s, the seconds that took. None each where the log does
        not say how the slot was chosen."""
        c = self.chosen.pop(slot, None)
        if c is None or c["at"] is None or self.elapsed is None:
            return {"waited": None, "switched": None, "switch_s": None}
        took = max(0.0, self.elapsed - c["at"])
        switched = took >= SWAP if c["switched"] is None else c["switched"]
        return {"waited": c["waited"], "switched": switched,
                "switch_s": took if switched else 0.0}

    def _timing(self, body, at):
        m = GEN_LIVE.search(body)
        if m:
            # Kept as well as passed on: all there is to say what a
            # request the client gave up on had written (_release).
            t = self.tasks.setdefault(m.group(1), {})
            t["live_gen"] = (int(m.group(2)), float(m.group(3)))
            return [usage.event("progress", at, task=m.group(1), phase="gen",
                                tokens=int(m.group(2)),
                                tps=float(m.group(4)))], None
        m = PROMPT_LIVE.search(body)
        if m:
            t = self.tasks.setdefault(m.group(1), {})
            t["live_prompt"] = (int(m.group(2)), float(m.group(4)) * 1000,
                                float(m.group(5)))
            return [usage.event("progress", at, task=m.group(1),
                                phase="prompt", tokens=int(m.group(2)),
                                done=float(m.group(3)),
                                tps=float(m.group(5)))], None
        m = PROMPT_EVAL.search(body)
        if m:
            t = self.tasks.setdefault(m.group(1), {})
            t["prompt_ms"], t["prompt_tokens"] = float(m.group(2)), int(m.group(3))
            t["prompt_tps"] = rate(m.group(4))
            return [], None
        m = EVAL.search(body)
        if m:
            t = self.tasks.setdefault(m.group(1), {})
            t["gen_ms"], t["gen_tokens"] = float(m.group(2)), int(m.group(3))
            t["gen_tps"] = rate(m.group(4))
            return [], None
        m = DRAFT.search(body)
        if m:
            t = self.tasks.setdefault(m.group(1), {})
            t["draft_accepted"] = int(m.group(2))
            t["draft_generated"] = int(m.group(3))
            t["draft_len"] = float(m.group(4))
        return [], None

    def _release(self, task, n_tokens, at):
        t = self.tasks.pop(task, None)
        events = []
        cut_short = False
        if (t and "gen_tokens" not in t and "prompt_tokens" not in t
                and task not in self.failed
                and ("live_gen" in t or "live_prompt" in t)):
            # Given up on by the client: no timings, so its last live
            # lines stand for them. One that wrote under 100 tokens, or
            # read its prompt in under 3 s, had none and is not counted.
            cut_short = True
            n, ms, tps = t.get("live_prompt", (0, 0.0, None))
            t["prompt_tokens"], t["prompt_ms"], t["prompt_tps"] = n, ms, tps
            n, tps = t.get("live_gen", (0, 0.0))
            t["gen_tokens"], t["gen_tps"] = n, tps or None
            t["gen_ms"] = n * 1000.0 / tps if tps > 0 else 0.0
        if t and ("gen_tokens" in t or "prompt_tokens" in t):
            # What the server already had of the prompt (see SEVERAL
            # CONVERSATIONS): only where the log gave every figure.
            cached = None
            if (not cut_short and "gen_tokens" in t and "prompt_tokens" in t):
                cached = max(0, n_tokens - t["gen_tokens"] + 1
                             - t["prompt_tokens"])
            events.append(usage.event(
                "reply", at, task=task, prompt_cached=cached,
                prompt_tokens=t.get("prompt_tokens", 0),
                prompt_ms=t.get("prompt_ms", 0.0),
                gen_tokens=t.get("gen_tokens", 0),
                gen_ms=t.get("gen_ms", 0.0),
                prompt_tps=t.get("prompt_tps"),
                gen_tps=t.get("gen_tps"),
                draft_accepted=t.get("draft_accepted"),
                draft_generated=t.get("draft_generated"),
                draft_len=t.get("draft_len"),
                ctx_used=n_tokens, cut_short=cut_short))
        events.append(usage.event("done", at, task=task, ctx_used=n_tokens))
        return events, None

    def _error(self, task, message, at):
        self.failed = (self.failed + [task])[-OPEN_MAX:]
        m = TOO_LONG.search(message)
        too_long = int(m.group(1)) if m else None
        if m:
            text = "a request failed: its prompt is %s tokens, the window %s" % (
                tokens(too_long), tokens(int(m.group(2))))
        else:
            # Other errors can quote what was sent; v shows them.
            text = "a request failed: v shows the raw log"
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
