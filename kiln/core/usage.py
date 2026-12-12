"""What the model served, in a shape any engine can produce: the
numbers behind kiln tui's Activity dashboard, for the session and for
all time.

USAGE EVENTS
------------
A backend reads its server's own record -- for llama.cpp, server.log
(kiln/backends/llamacpp/serverlog.py) -- and turns it into usage
events: plain dicts with a "kind", an "at" and the fields below. "at"
is where in the record the event ends (for a log, the byte offset just
past its line), so a reader can tell what it has already counted.

    run       a new server run began: the session starts again
    context   ctx: the context window the server opened, in tokens
    start     task: a request began
    progress  task, phase "prompt" (done: 0..1, tokens, tps) or
              "gen" (tokens, tps over the last few seconds)
    reply     task, prompt_tokens, prompt_ms, gen_tokens, gen_ms,
              prompt_tps and gen_tps (the engine's own figures, or
              None: rate() works them out), draft_accepted,
              draft_generated, draft_len (all three None without a
              draft model), ctx_used (None if unknown)
    error     task, too_long (the prompt's tokens when it did not fit
              the window, else None)
    done      task, ctx_used: the request let go of the server

Numbers only: no event carries prompt or reply text, so what is built
from them is safe to have on a shared screen.

ALL TIME
--------
.kiln/usage.json keeps the all-time totals, and where in which log they
were counted to:

    {"totals": {"requests": 1204, "errors": 2, "prompt_tokens": ...,
                "gen_tokens": ...},
     "log": {"source": "<the log's identity>", "at": 8123456},
     "since": "2026-12-11"}

The dashboard reads the current log from its start, which gives the
session, and adds to all time only what lies past "at" in the same log.
Requests served while no kiln tui was open are counted the next time
one opens, and a second kiln tui, or the same one reading the log
again, counts nothing twice: each save reads the file again and merges
into it. What is lost is a log replaced before any kiln tui read it to
the end (a restart truncates server.log).

The file is read with the rules of .kiln/config.json (config.py): no
file or an empty one is a fresh start, one that cannot be read is named
once (AllTime.warning) and replaced on the next save, keys this kiln
does not know are kept. It is written whole, then renamed into place.
"""
import datetime
import json
import os
import time
from collections import deque

from kiln.core import config
from kiln.core.paths import STATE_DIR

PATH = os.path.join(STATE_DIR, "usage.json")

KINDS = ("run", "context", "start", "progress", "reply", "error", "done")

# What all time adds up. A reply is one request; an error is one too.
COUNTED = ("requests", "errors", "prompt_tokens", "gen_tokens")

# The replies the sparkline shows.
RECENT = 20

# Seconds between saves of the all-time totals while replies come in.
SAVE_EVERY = 10.0


def event(kind, at, **fields):
    if kind not in KINDS:
        raise ValueError("not a usage event: %s" % kind)
    out = {"kind": kind, "at": at}
    out.update(fields)
    return out


def rate(tokens, ms):
    """Tokens per second, or 0 when there is no time to divide by."""
    return tokens * 1000.0 / ms if tokens and ms and ms > 0 else 0.0


def gen_tps(reply):
    """A reply's writing speed: the engine's figure, as its log shows
    it, or worked out."""
    return reply.get("gen_tps") or rate(reply["gen_tokens"], reply["gen_ms"])


# ---------------------------------------------------------------
#  The session: since the server started
# ---------------------------------------------------------------

class Session:
    """The dashboard's numbers for the server run being read, folded
    from usage events. view() hands them over as plain values."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.requests = 0
        self.errors = 0
        self.prompt_tokens = 0
        self.gen_tokens = 0
        self.ctx_max = 0
        self.ctx_used = 0
        self.recent = deque(maxlen=RECENT)
        self.last = None          # the last reply
        self.last_draft = None    # the last reply with draft figures
        self.live = None          # the request running now, if any

    def add(self, e):
        kind = e["kind"]
        if kind == "run":
            self.reset()
        elif kind == "context":
            self.ctx_max = e["ctx"]
        elif kind == "start":
            self.live = {"task": e["task"], "phase": "prompt", "done": 0.0,
                         "tokens": 0, "tps": 0.0}
        elif kind == "progress":
            self.live = {k: v for k, v in e.items() if k not in ("kind", "at")}
        elif kind == "reply":
            self.requests += 1
            self.prompt_tokens += e["prompt_tokens"]
            self.gen_tokens += e["gen_tokens"]
            self.last = e
            # A reply that wrote nothing has no speed to plot.
            if e["gen_tokens"]:
                self.recent.append(gen_tps(e))
            if e.get("draft_generated"):
                self.last_draft = e
        elif kind == "error":
            # A request too, as all time counts it (fold).
            self.requests += 1
            self.errors += 1
        elif kind == "done":
            self.live = None
            if e.get("ctx_used") is not None:
                self.ctx_used = e["ctx_used"]

    def view(self):
        last, draft = self.last, self.last_draft
        out = {"requests": self.requests, "errors": self.errors,
               "prompt_tokens": self.prompt_tokens,
               "gen_tokens": self.gen_tokens,
               "ctx_max": self.ctx_max, "ctx_used": self.ctx_used,
               "recent": list(self.recent),
               "live": dict(self.live) if self.live else None,
               "last": None, "draft": None}
        if last:
            out["last"] = {
                "gen_tps": gen_tps(last),
                "prompt_tps": last.get("prompt_tps") or rate(
                    last["prompt_tokens"], last["prompt_ms"]),
                # Until the first token, the server reads the prompt.
                "first_token_s": (last["prompt_ms"] or 0) / 1000.0}
        if draft:
            out["draft"] = {
                "accepted": draft["draft_accepted"] * 1.0
                / draft["draft_generated"],
                "mean_len": draft["draft_len"]}
        return out


# ---------------------------------------------------------------
#  All time: .kiln/usage.json
# ---------------------------------------------------------------

def read(path=None):
    """(doc, why): the file as a dict, and "" or why it cannot be used.
    config.read's rules, but the reason is handed back instead of
    printed: inside kiln tui nobody would see stderr."""
    path = path or PATH
    try:
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
    except FileNotFoundError:
        return {}, ""
    except (OSError, ValueError) as e:  # ValueError: not UTF-8
        return {}, getattr(e, "strerror", None) or str(e)
    if not text.strip():
        return {}, ""
    try:
        doc = json.loads(text)
    except ValueError as e:
        return {}, "not valid JSON: %s" % e
    if not isinstance(doc, dict):
        return {}, "not a JSON object"
    return doc, ""


def totals_of(doc):
    """The counts in doc. One that is not a whole number of zero or
    more counts as zero, and is written back as the real count."""
    got = doc.get("totals")
    got = got if isinstance(got, dict) else {}
    out = {}
    for name in COUNTED:
        v = got.get(name)
        ok = isinstance(v, int) and not isinstance(v, bool) and v >= 0
        out[name] = v if ok else 0
    return out


def log_of(doc):
    """Where in which log the totals were counted to, or None."""
    log = doc.get("log")
    if (isinstance(log, dict) and isinstance(log.get("source"), str)
            and isinstance(log.get("at"), int)
            and not isinstance(log.get("at"), bool) and log["at"] >= 0):
        return {"source": log["source"], "at": log["at"]}
    return None


def counted(log, source, at):
    return bool(log) and log["source"] == source and at <= log["at"]


def fold(totals, e):
    if e["kind"] == "reply":
        totals["requests"] += 1
        totals["prompt_tokens"] += e["prompt_tokens"]
        totals["gen_tokens"] += e["gen_tokens"]
    elif e["kind"] == "error":
        totals["requests"] += 1
        totals["errors"] += 1


class AllTime:
    """The all-time totals: what the file held when read, plus what has
    been added since. add() takes each event with its log's identity;
    save() merges what is new into the file."""

    def __init__(self, path=None, clock=time.monotonic):
        self.path = path or PATH
        self.clock = clock
        doc, why = read(self.path)
        # Said once by the front end; the file is replaced on the next
        # save, as config.set_enabled replaces an unreadable config.
        self.warning = ("%s cannot be used (%s), so the all-time totals "
                        "start again from zero." % (config.shown(self.path),
                                                    why)) if why else ""
        self.write_error = ""
        self.totals = totals_of(doc)
        self.log = log_of(doc)
        self.pending = []
        self.saved_at = clock()

    def add(self, source, e):
        """Count e, which ends at e["at"] in the log named source,
        unless the totals already include it. A log with no identity
        yet (shorter than serverlog.HEAD) has no requests in it."""
        if source is None or e["kind"] not in ("reply", "error"):
            return False
        if counted(self.log, source, e["at"]):
            return False
        fold(self.totals, e)
        self.log = {"source": source, "at": e["at"]}
        self.pending.append((source, e))
        return True

    def due(self):
        return bool(self.pending) and (
            self.clock() - self.saved_at >= SAVE_EVERY)

    def save(self):
        """Merge what was added since the last save into the file as it
        is now, which another kiln tui may have moved on. False when it
        could not be written; it is tried again on the next save."""
        if not self.pending:
            return True
        doc, why = read(self.path)
        totals, log = totals_of(doc), log_of(doc)
        for source, e in self.pending:
            if not counted(log, source, e["at"]):
                fold(totals, e)
                log = {"source": source, "at": e["at"]}
        kept = doc.get("totals")
        kept = dict(kept) if isinstance(kept, dict) else {}
        kept.update(totals)
        doc["totals"] = kept
        doc["log"] = log
        if not isinstance(doc.get("since"), str):
            doc["since"] = datetime.date.today().isoformat()
        self.saved_at = self.clock()
        try:
            config.write(doc, self.path)
        except OSError as e:
            self.write_error = "could not save %s: %s" % (
                config.shown(self.path), e)
            return False
        self.write_error = ""
        self.totals, self.log, self.pending = totals, log, []
        return True
