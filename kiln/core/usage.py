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
    start     task: a request began. waited (it had been waiting for
              the server to finish another), switched (it belongs to
              another conversation than the one the server had last)
              and switch_s (the seconds changing over took): None
              each where the engine does not say
    progress  task, phase "prompt" (done: 0..1, tokens, tps) or
              "gen" (tokens, tps over the last few seconds)
    reply     task, prompt_tokens, prompt_ms, gen_tokens, gen_ms,
              prompt_tps and gen_tps (the engine's own figures, or
              None: rate() works them out), draft_accepted,
              draft_generated, draft_len (all three None without a
              draft model), ctx_used (None if unknown), cut_short (the
              client gave up on it: the figures are as far as it got),
              prompt_cached (tokens of the prompt the engine already
              had and did not read again, so the prompt was
              prompt_tokens + prompt_cached long; None if unknown)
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
     "logs": [{"source": "<the log before it>", "at": 5120033},
              {"source": "<the log's identity>", "at": 8123456}],
     "since": "2026-12-11"}

The dashboard reads the current log from its start, which gives the
session, and adds to all time only what lies past "at" in the same log.
Requests served while no kiln tui was open are counted the next time
one opens, and a second kiln tui, or the same one reading the log
again, counts nothing twice: each save reads the file again and merges
into it. What is lost is a log replaced before any kiln tui read it to
the end (a restart truncates server.log).

"logs" is the last LOGS logs counted from, oldest first, and "log" the
newest of them. More than one is kept for two kiln tuis open across a
server restart: the one still to save what it read in the old log has
to be able to tell that the other counted it already.

The file is read with the rules of .kiln/config.json (config.py): no
file or an empty one is a fresh start, one that cannot be read is named
once (AllTime.warning) and replaced on the next save, keys this kiln
does not know are kept. It is written whole, then renamed into place.
"""
import datetime
import json
import os
import statistics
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

# How many logs all time remembers its place in (see ALL TIME above).
LOGS = 8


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


def memory_slowdown(session, gpu):
    """A sustained drop on a nearly full card can mean memory spilling.
    Compare only substantial, non-overlapping replies in this run."""
    total = (gpu or {}).get("total_mib", 0)
    speeds = session.get("speeds", [])
    if not total or not total * 0.97 <= gpu.get("used_mib", 0) <= total:
        return False
    return len(speeds) >= 8 and max(speeds[-3:]) * 4 < statistics.median(speeds[:-3])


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
        self.speeds = deque(maxlen=RECENT)
        self.last = None          # the last reply
        self.last_draft = None    # the last reply with draft figures
        # The requests running now, as view()'s "live", by task: the one
        # that said something last is at the end, and is the one shown.
        self.lives = {}
        # Several conversations taking turns. Of the requests whose
        # start said so (turns), how many had waited and how many were
        # another conversation's, and the time the changes took; of the
        # prompts whose reply said so, the tokens there were and the
        # tokens the engine already had. For this run only: all time
        # (COUNTED) does not keep them.
        self.turns = 0
        self.waited = 0
        self.switches = 0
        self.switch_s = 0.0
        self.prompt_seen = 0
        self.prompt_cached = 0
        # The requests in a slot now, and the most there have been at
        # once: one, unless the server has several slots (kiln slots).
        self.running = set()
        self.at_once = 0

    def add(self, e):
        kind = e["kind"]
        if kind == "run":
            self.reset()
        elif kind == "context":
            self.ctx_max = e["ctx"]
        elif kind == "start":
            self._live({"task": e["task"], "phase": "prompt", "done": 0.0,
                        "tokens": 0, "tps": 0.0})
            self.running.add(e["task"])
            self.at_once = max(self.at_once, len(self.running))
            if len(self.running) > 1:
                self.speeds.clear()
            if e.get("waited") is not None:
                self.turns += 1
                self.waited += bool(e["waited"])
                self.switches += bool(e.get("switched"))
                self.switch_s += e.get("switch_s") or 0.0
        elif kind == "progress":
            self._live({k: v for k, v in e.items() if k not in ("kind", "at")})
        elif kind == "reply":
            self.requests += 1
            self.prompt_tokens += e["prompt_tokens"]
            self.gen_tokens += e["gen_tokens"]
            if e.get("prompt_cached") is not None:
                self.prompt_seen += e["prompt_tokens"] + e["prompt_cached"]
                self.prompt_cached += e["prompt_cached"]
            # Counted, but not the last reply: one cut short has no
            # first-token time, and its speeds are its last live line's.
            if e.get("cut_short"):
                return
            self.last = e
            # A reply that wrote nothing has no speed to plot.
            if e["gen_tokens"]:
                speed = gen_tps(e)
                self.recent.append(speed)
                if e["gen_tokens"] >= 32 and speed > 0 and len(self.running) <= 1:
                    self.speeds.append(speed)
            if e.get("draft_generated"):
                self.last_draft = e
        elif kind == "error":
            # A request too, as all time counts it (fold).
            self.requests += 1
            self.errors += 1
        elif kind == "done":
            self.lives.pop(e.get("task"), None)
            self.running.discard(e.get("task"))
            if e.get("ctx_used") is not None:
                self.ctx_used = e["ctx_used"]

    def _live(self, now):
        self.lives.pop(now["task"], None)
        self.lives[now["task"]] = now

    def view(self):
        last, draft = self.last, self.last_draft
        live = list(self.lives.values())[-1:]
        out = {"requests": self.requests, "errors": self.errors,
               "prompt_tokens": self.prompt_tokens,
               "gen_tokens": self.gen_tokens,
               "ctx_max": self.ctx_max, "ctx_used": self.ctx_used,
               "recent": list(self.recent),
               "speeds": list(self.speeds),
               "live": dict(live[0]) if live else None,
               "last": None, "draft": None,
               # None where the engine's record does not say (turns).
               "turns": None, "cache": None}
        if self.turns:
            out["turns"] = {"of": self.turns, "waited": self.waited,
                            "switches": self.switches,
                            "switch_s": self.switch_s,
                            "at_once": self.at_once}
        if self.prompt_seen:
            out["cache"] = self.prompt_cached * 1.0 / self.prompt_seen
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
    printed: inside kiln tui nobody would see stderr.

    doc is None, not {}, for a file that is there and could not be read
    just now (held by another program, no permission). That is not a
    file to start again from: what it holds is still in it."""
    path = path or PATH
    try:
        with open(path, encoding="utf-8-sig") as fh:
            text = fh.read()
    except FileNotFoundError:
        return {}, ""
    except OSError as e:
        return None, e.strerror or str(e)
    except ValueError as e:  # not UTF-8
        return {}, str(e)
    if not text.strip():
        return {}, ""
    try:
        doc = json.loads(text)
    except (ValueError, RecursionError) as e:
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


def logs_of(doc):
    """Where the totals were counted to in each log remembered, as
    {source: at}, oldest first. "log" is read as well as "logs": a file
    from before "logs" has only that."""
    listed = doc.get("logs")
    out = {}
    for log in (listed if isinstance(listed, list) else []) + [doc.get("log")]:
        if (isinstance(log, dict) and isinstance(log.get("source"), str)
                and isinstance(log.get("at"), int)
                and not isinstance(log.get("at"), bool) and log["at"] >= 0):
            note(out, log["source"], log["at"])
    return out


def counted(logs, source, at):
    return at <= logs.get(source, -1)


def note(logs, source, at):
    """The totals now include source up to at. A log not seen before
    is the newest. One seen before keeps its place: a kiln tui saving
    what it read in an older log does not make that the newest again."""
    logs[source] = max(at, logs.get(source, 0))
    while len(logs) > LOGS:
        del logs[next(iter(logs))]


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
        # Said once by the front end. A file that makes no sense is
        # replaced on the next save, as config.set_enabled replaces an
        # unreadable config; one that could not be opened is left alone,
        # and what is counted meanwhile is merged in once it can be.
        self.warning = ""
        if doc is None:
            doc = {}
            self.warning = ("%s cannot be read (%s). The all-time totals "
                            "show only what is counted from now until it "
                            "can be." % (config.shown(self.path), why))
        elif why:
            self.warning = ("%s cannot be used (%s), so the all-time totals "
                            "start again from zero." % (config.shown(self.path),
                                                        why))
        self.write_error = ""
        self.totals = totals_of(doc)
        self.logs = logs_of(doc)
        self.pending = []
        self.saved_at = clock()

    @property
    def log(self):
        """The newest log counted from and where to, or None."""
        for source in reversed(list(self.logs)):
            return {"source": source, "at": self.logs[source]}
        return None

    def add(self, source, e):
        """Count e, which ends at e["at"] in the log named source,
        unless the totals already include it. A log with no identity
        yet (shorter than serverlog.HEAD) has no requests in it."""
        if source is None or e["kind"] not in ("reply", "error"):
            return False
        if counted(self.logs, source, e["at"]):
            return False
        fold(self.totals, e)
        note(self.logs, source, e["at"])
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
        if doc is None:
            # Written now, this would put what was just counted in place
            # of every total the file holds.
            self.saved_at = self.clock()
            self.write_error = "could not save %s: it cannot be read (%s)" % (
                config.shown(self.path), why)
            return False
        totals, logs = totals_of(doc), logs_of(doc)
        for source, e in self.pending:
            if not counted(logs, source, e["at"]):
                fold(totals, e)
                note(logs, source, e["at"])
        kept = doc.get("totals")
        kept = dict(kept) if isinstance(kept, dict) else {}
        kept.update(totals)
        doc["totals"] = kept
        # Never empty: each pending event's log is in it by now.
        doc["logs"] = [{"source": s, "at": at} for s, at in logs.items()]
        doc["log"] = dict(doc["logs"][-1])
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
        self.totals, self.logs, self.pending = totals, logs, []
        return True
