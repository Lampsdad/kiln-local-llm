"""
The Activity dashboard's reading of server.log, for kiln tui: Watch reads
it through the llama.cpp backend (backends/llamacpp/serverlog.py), adds it
up with core/usage.py and keeps its last lines. What the numbers look
like, and when they are read, is tui_app.py's.
"""

import sys
import threading
import time
from collections import deque

sys.dont_write_bytecode = True
from kiln.backends.llamacpp import serverlog  # noqa: E402
from kiln.core import usage  # noqa: E402

# Lines the log side keeps, of the readable log and of the raw one.
LOG_TAIL = 500


def feed_line(entry, started):
    """One line of the readable log: when it happened, what happened
    and, for a thing that happened several times running, how many.
    entry is Watch's (stamp, seconds into the run, text, count)."""
    stamp, elapsed, text, count = entry
    if count > 1:
        text += "  ×%d" % count
    if stamp is None and started is not None and elapsed is not None:
        stamp = clock_time(started + elapsed)
    return "%s  %s" % (stamp, text) if stamp else text


def clock_time(when):
    return time.strftime("%H:%M", time.localtime(when))


class Watch:
    """The dashboard's reading of server.log: the llama.cpp reader, the
    session and all-time totals it adds up, and the last LOG_TAIL lines
    of the log, readable and raw. step() runs in a worker thread; the
    lock keeps quitting's stop() from landing in the middle of one.

    A readable line is kept as [stamp, seconds into the run, text,
    count] (feed_line draws it). The same text again is the same line
    once more, counted: a client with the wrong key asks every few
    seconds, and its refusals are one line, not a screenful. The time
    of day is worked out when the line is drawn, from when the run
    began, which is only known once the log has been read to its end;
    a run that is over keeps the times it was given (stamp)."""

    def __init__(self, log_path, usage_path):
        self.reader = serverlog.Reader(log_path)
        self.session = usage.Session()
        self.alltime = usage.AllTime(usage_path)
        self.clean = deque(maxlen=LOG_TAIL)
        self.raw = deque(maxlen=LOG_TAIL)
        self.lock = threading.Lock()
        self.stopped = False
        self.caught_up = False
        self.offset = self.size = 0

    def step(self):
        """Read one chunk: (readable lines added, whether one already
        kept was counted again, new raw lines, more)."""
        with self.lock:
            if self.stopped:
                return 0, False, [], False
            before = self.reader.started
            b = self.reader.read()
            for e in b.events:
                self.session.add(e)
                self.alltime.add(b.source, e)
            if any(e["kind"] == "run" for e in b.events):
                # The lines above are another run's: their clock is not
                # this one's, so they keep the times they had.
                for entry in self.clean:
                    if entry[0] is None and entry[1] is not None:
                        entry[0] = (clock_time(before + entry[1])
                                    if before is not None else "")
                    entry[1] = None
            added, again, raw = 0, False, []
            for line, readable in b.lines:
                raw.append(line)
                if readable is None:
                    continue
                at = serverlog.clock(line)
                last = self.clean[-1] if self.clean else None
                if last and last[2] == readable and last[1] is not None:
                    last[1], last[3] = at, last[3] + 1
                    again = again or not added
                else:
                    self.clean.append([None, at, readable, 1])
                    added += 1
            self.raw.extend(raw)
            self.caught_up = not b.more
            self.offset, self.size = b.offset, b.size
            if self.alltime.due():
                self.alltime.save()
            return added, again, raw, b.more

    def snapshot(self):
        with self.lock:
            return {"session": self.session.view(),
                    "alltime": dict(self.alltime.totals),
                    "started": self.reader.started,
                    "mtime": self.reader.tail.mtime,
                    "caught_up": self.caught_up,
                    "read": self.offset * 1.0 / self.size if self.size else 1.0}

    def lines(self):
        """The log's tail as llama-server wrote it."""
        with self.lock:
            return list(self.raw)

    def feed(self):
        """The log's tail, readable, and whether this run's lines have
        their time of day yet."""
        with self.lock:
            started = self.reader.started
            return ([feed_line(entry, started) for entry in self.clean],
                    started is not None)

    def notes(self):
        """What the front end should say once: the file could not be
        read, or written."""
        with self.lock:
            return [n for n in (self.alltime.warning, self.alltime.write_error)
                    if n]

    def stop(self):
        """No more reading; what was counted is saved."""
        with self.lock:
            self.stopped = True
            self.alltime.save()
