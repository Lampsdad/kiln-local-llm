"""
The Textual app behind `kiln tui`, started by tui.py once Textual is
importable.

Everything it shows comes from control.py, and everything it runs is a
kiln verb through control.Control, so this file is layout, keys and
wording. The benchmark is bench.py; BenchScreen is its interactive face.
The Activity dashboard, shown while a model serves, reads server.log
through the llama.cpp backend (backends/llamacpp/serverlog.py) and adds
it up with core/usage.py; Watch below ties them together.

Job output and anything read from the machine is shown as plain text,
never parsed as markup: a model name or a log line with brackets in it
must not restyle, or hide, what is on screen.
"""

import asyncio
import atexit
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import deque

from rich.console import Group
from rich.table import Table
from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.content import Content
from textual.css.query import NoMatches
from textual.screen import ModalScreen, Screen
from textual.theme import Theme
from textual.widgets import (Button, DataTable, Footer, Header, Label,
                             ProgressBar, RichLog, SelectionList, Static)
from textual.widgets.selection_list import Selection

sys.dont_write_bytecode = True
from kiln.backends.llamacpp import serverlog  # noqa: E402
from kiln.features import bench  # noqa: E402
from kiln.core import community  # noqa: E402
from kiln.core import control  # noqa: E402
from kiln.core import hardware  # noqa: E402
from kiln.core import links  # noqa: E402
from kiln.core import server  # noqa: E402
from kiln.core import usage  # noqa: E402
from kiln.features import fidelity  # noqa: E402
# Windows and figures read as they do in the benchmark's report.
from kiln.features.bench import _num, kctx  # noqa: E402

KILN_THEME = Theme(
    name="kiln",
    primary="#ff8a3d", secondary="#c27a4a", accent="#ffb36b",
    warning="#f0c04d", error="#ff6b6b", success="#5cd08a",
    foreground="#ede7e0", background="#12100f", surface="#1a1816",
    panel="#221f1c", dark=True,
)

POLL_STATUS = 3.0
POLL_JOB = 0.4

# Starting a model nothing has measured on this machine, kiln tui offers
# once to benchmark it first. STATE_FILE remembers which models it has
# offered. Tests turn the offer off.
OFFER_BENCH = True
STATE_FILE = os.path.join(control.ROOT, ".kiln", "tui.json")

# The Models list's height: MODELS_ROWS (as #models' max-height) when
# the terminal has room, down to MODELS_MIN, one model row, when it has
# not; the list scrolls. A short terminal takes its rows from Activity
# first, down to Activity's min-height, then from Models. Estimated
# speed always keeps its place. While a model serves, Activity keeps
# DASH_LINES lines of Run statistics before Models keeps more than
# MODELS_MIN: the numbers are what is watched then, and the list is for
# the next start. At 120x30, the usual window, it had two lines.
MODELS_ROWS = 9
MODELS_MIN = 4
DASH_LINES = 6

# The Server panel's label column: its widest label ("Clients",
# "Machine", "Tunnel") and the gap after it.
SERVER_LABELS = 8

# Seconds after the terminal is resized to size the Models list again.
# Textual lays the screen out after a short wait of its own, and the
# app's resize handler runs before that, when every size is the old one.
RESIZE_SETTLE = 0.1

# Columns below this: the machine panel folds into one line of the
# server panel, and tables drop their least useful columns.
NARROW = 100

# The Activity dashboard. While a model serves, Activity splits into a
# readable tail of server.log and the numbers (Watch, stats_view); on a
# narrow terminal a shows one or the other. Module names, so the tests
# can point them elsewhere. GPU_NOW None leaves the GPU line out.
SERVER_LOG = serverlog.LOG
USAGE_FILE = usage.PATH
GPU_NOW = hardware.gpu_now
POLL_LOG = 1.0
POLL_GPU = 2.0
# Lines the log side keeps, of the readable log and of the raw one.
LOG_TAIL = 500
# Chunks read between updates of the screen, catching up on a long log.
CHUNKS_PER_UPDATE = 8
# A request whose log has been quiet this long is no longer running:
# the server was stopped between its lines, say.
LIVE_STALE = 15.0
# While it reads a prompt the server says how far it has got once a
# batch, 4,096 tokens as kiln starts it, so a slow reader's log is quiet
# for longer than that and it is still at work. It gets three batches
# at its last speed, or PROMPT_QUIET before it has said one, and never
# more than PROMPT_QUIET_MOST.
PROMPT_STEP = 4096
PROMPT_QUIET = 120.0
PROMPT_QUIET_MOST = 300.0
# Under Run statistics, beside Activity: what the numbers are of, and
# the key that says what each means.
STATS_NOTE = "since the server started  ·  e explains"
# The views of Activity while a model serves, and what a hint calls them.
DASH_VIEWS = ("dash", "stats", "srvlog")
VIEW_NAMES = {"dash": "dashboard", "stats": "stats", "srvlog": "server log",
              "job": "job output"}


def gib(mib):
    return ("%.0f GB" if mib >= 10240 else "%.1f GB") % (mib / 1024)


def plain(text):
    """Text shown exactly as given -- no markup."""
    return Content(text)


def cell(text):
    """The same, for DataTable, which parses a str as markup and can
    only measure Rich text for its column widths."""
    return Text(text)


def sentence(text):
    """First letter up, the rest as written (str.capitalize lowercases
    it: "cursor's", "96k"), and a full stop."""
    return text[:1].upper() + text[1:] + ("" if text.endswith(".") else ".")


def facts(rows):
    """Label and value columns, for the side panels: a value too long
    for the panel wraps inside its column, not back under the labels."""
    grid = Table.grid(padding=(0, 1))
    grid.add_column(no_wrap=True)
    grid.add_column()
    for label, value in rows:
        grid.add_row(label, value if isinstance(value, Text) else Text(value))
    return grid


def judge_line(srv):
    """The Server panel's Judge row: "" while the judge feature is off,
    so there is no row."""
    judge = srv.get("judge")
    if judge is None:
        return ""
    if judge.get("up"):
        text = "on  ·  %d allowed, %d asked, %d denied" % (
            judge.get("allow", 0), judge.get("ask", 0), judge.get("deny", 0))
        if judge.get("error"):
            text += "  ·  %d with no answer" % judge["error"]
        return text
    if srv["state"] == "stopped":
        return "starts with the server"
    return "not running  ·  kiln judge start"


def offered():
    """The models kiln tui has already offered to benchmark."""
    try:
        with open(STATE_FILE, encoding="utf-8") as fh:
            doc = json.load(fh)
    except (OSError, ValueError, RecursionError):
        return set()
    got = doc.get("bench_offered") if isinstance(doc, dict) else None
    return {v for v in got if isinstance(v, str)} if isinstance(got, list) else set()


def remember_offer(variant):
    """Never offer this model again. A file that cannot be written only
    means the offer comes back next time."""
    try:
        os.makedirs(os.path.dirname(STATE_FILE), exist_ok=True)
        tmp = STATE_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({"bench_offered": sorted(offered() | {variant})}, fh)
        os.replace(tmp, STATE_FILE)
    except OSError:
        pass


def at_quant(model, quant):
    """The installed quant's row with its own context estimates."""
    if not model or not quant or quant == model["quant"]:
        return model
    return next((dict(model, **q) for q in model.get("quant_options", ())
                 if q["quant"] == quant), None)


def measured(m, s):
    """The speeds kiln measured for this model's file on this machine,
    MTP on first. A different quant of it is a different file."""
    if not m or not m["quant"]:
        return []
    return sorted((e for e in bench.speeds(s.get("benchmark")).values()
                   if e.get("variant") == m["id"]
                   and e.get("quant") == m["quant"]),
                  key=lambda e: bool(e.get("no_mtp")))


def fidelity_view(m, found):
    """Model reference, local checks and the catalog baseline if available."""
    ref = fidelity.load(fidelity.line_of(m["id"]))
    if not ref:
        return []
    quant = m["quant"] or (m.get("get") or {}).get("quant")
    size = fidelity.file_bytes(m["id"], quant) if m["quant"] else None
    catalog = ref
    entry = fidelity.expected(catalog, m["id"], quant, size)
    if not entry and ref.get("catalog_reference"):
        catalog = fidelity.load(ref["catalog_reference"])
        entry = fidelity.expected(catalog, m["id"], quant, size)
    lines = ["Fidelity reference: " + ref["label"]]
    if entry:
        lines.append("Catalog %s: %.1f%% top-token agreement with %s (drift %.4f)"
                     % (quant, entry["top1"], catalog["label"], entry["kld"]))
    for e in found:
        f = e.get("fidelity")
        if f:
            lines.append("Measured here, %s %s: %.1f%% agreement with %s (drift %.4f)"
                         % (m.get("draft", "MTP"),
                            "on" if e.get("mtp") else "off", f["top1"],
                            f.get("reference", "stock Q8_0"), f["kld"]))
    if m["quant"] and not any(e.get("fidelity") for e in found):
        lines.append("Press b, then v to include a local fidelity check.")
    return lines


def others_line(m, s):
    """What other machines with this GPU measured for the quant this row
    has, or would download (kiln share's table): one line, or none."""
    if not (s.get("switches") or {}).get("community"):
        return []
    quant = m["quant"] or (m.get("get") or {}).get("quant")
    here = s.get("machine") or {}
    line = community.speed_line(here.get("gpu"), here.get("vram_mib"), m["id"], quant)
    return [line] if line else []


UNCENSORED = ("This build has had its refusal behaviour removed and has had "
              "no safety evaluation.")


def speed_view(m, s, brief=False):
    """The Estimated speed panel for one model row: its title, what the
    model measured on this machine or how to measure it, and when it was
    measured (the bottom border, which costs no row). brief leaves the
    fidelity lines out (fit_models)."""
    if not m:
        return "Estimated speed", "", ""
    title = "Estimated speed  ·  " + m["label"]
    found = measured(m, s)
    fidelity = [] if brief else fidelity_view(m, found)
    if found:
        lines = []
        for e in found:
            # "MTP on    " and "MTP off   ": the two rows line up, for
            # a longer name too ("DFlash on  ", "DFlash off ").
            draft = m.get("draft", "MTP")
            head = ("%s on" % draft if e.get("mtp") else
                    "%s off" % draft if e.get("no_mtp") else "")
            if head:
                head = head.ljust(max(9, len(draft) + 4)) + " "
            parts = ["%.0f t/s generating" % e["gen_tps"]]
            # Against the no-MTP limit only without MTP: MTP passes it.
            if e.get("limit_tps") and not e.get("mtp"):
                parts[0] += " (%.0f%% of the %d t/s bandwidth estimate)" % (
                    bench.limit_pct(e), e["limit_tps"])
            if e.get("prefill_tps"):
                parts.append("{:,.0f} t/s prefill".format(e["prefill_tps"]))
            if e.get("deep_gen_tps"):
                parts.append("%.0f t/s at 32K deep" % e["deep_gen_tps"])
            lines.append(head + "  ·  ".join(parts))
        lines += fidelity
        # The oldest figure says how stale the set is.
        e = min(found, key=lambda e: e.get("when") or "")
        meta = "measured"
        if e.get("when"):
            meta += " " + e["when"].split()[0]
        then, now = e.get("llama_build"), s["llama"].get("build")
        if then:
            meta += " on llama.cpp b%s" % then
        if then and now and str(then) != str(now):
            meta += ", now b%s" % now
        return title, "\n".join(lines), meta + "  ·  b re-measures"
    others = others_line(m, s)
    if not m["quant"]:
        return title, "\n".join(["Some of its files are missing or empty: d "
                                 "gets them, D deletes the rest."
                                 if m.get("disk") else
                                 "Not downloaded. Once it is (d), b measures "
                                 "how fast it runs here."] + others
                                + fidelity), ""
    n = sum(1 for x in bench.setups(s) if x.variant == m["id"] and x.quant == m["quant"])
    if n:
        return title, "\n".join(["Not measured here yet. b times it with "
                                 "real requests, about %d min."
                                 % bench.estimate_minutes(n, "quick")]
                                + others + fidelity), ""
    if not s["llama"]["installed"]:
        return title, "\n".join(["Not measured. Install llama.cpp (i), then b "
                                 "measures it."] + others), ""
    return title, "\n".join(["Not measured: it needs a newer llama.cpp "
                             "first."] + others), ""


class ServerPanel(Static):
    """The Server panel. Its first line and Start row are fitted to its
    width (show_server), so they are drawn again when that changes: a
    timer after a resize could run before the new width was laid out."""

    _width = 0

    def on_resize(self, event):
        if event.size.width != self._width:
            self._width = event.size.width
            if self.app.status:
                try:
                    self.app.show_server(self.app.status)
                except NoMatches:   # quitting, or another screen on top
                    pass


class Bottom(Horizontal):
    """The row under the Models list: Activity and, while a model
    serves, Run statistics beside it. Textual resizes it, after layout,
    when a panel above it changes height: the moment to size the Models
    list again. A terminal resize that leaves it at its min-height does
    not, so the app's resize handler asks too (RESIZE_SETTLE)."""

    def on_resize(self, event):
        self.app.fit_models()
        self.app.show_stats()       # as many of its lines as now fit


# The Models list's columns. The last is the notes again, without those
# a mark or the label already makes (model_columns).
MODEL_COLUMNS = ("", "Model", "On disk", "Context", "Intelligence", "Notes",
                 "Notes")

# Under the Models list: what its order is and whose the Intelligence
# column's numbers are (hardware.INTELLIGENCE_INDEX has the source and
# the day it was read; EXPLAIN says it in the app).
MODELS_SCORED = "Artificial Analysis Intelligence Index, 0\u2013100"


def intelligence_cell(m):
    """What the Intelligence column says of a model row: its 0-100
    Intelligence Index where it has one. Where it has only a Progress
    Index, that, marked as the other scale it is: a bare 298 under a
    bare 31 would read as ten times the model. Else "unrated"."""
    if m.get("intelligence_index") is not None:
        return str(m["intelligence_index"])
    if m.get("progress_index") is not None:
        return "PI %d" % m["progress_index"]
    return "unrated"
MODELS_EXPLAIN = "e explains"


def models_note(fitted, scored, room):
    """The Models list's subtitle, in room cells: the most of the order
    ("what this machine runs, smartest first"; without a card to fit
    them to, "smartest first"), what the Intelligence column is, where
    it is drawn, and the key that explains both."""
    order = ["what this machine runs, smartest first"] if fitted else []
    order.append("smartest first")
    whose = [MODELS_SCORED] if scored else []
    for first in order:
        for parts in ([first] + whose + [MODELS_EXPLAIN],
                      [first] + whose, [first, MODELS_EXPLAIN]):
            text = "  \u00b7  ".join(parts)
            if len(text) <= room:
                return text
    return order[-1]


def model_columns(rows, width, narrow):
    """Which of the Models list's columns to draw in a terminal `width`
    cells wide, as indexes into MODEL_COLUMNS. The first six where they
    fit. Where they do not, the notes lose what the row says anyway
    (column 6: "best fit" has its star, "your default" its diamond,
    "abliterated" is in the label) before Intelligence gives way: it is
    what the list is in order of. Where even those do not fit,
    Intelligence goes and the notes stay whole: the order still says
    it, and they say what nothing else does. On a narrow terminal, the
    first four, as before there was an Intelligence column."""
    if narrow:
        return [0, 1, 2, 3]

    def need(cols):
        # A column is its widest cell and a space each side.
        return sum(max([len(MODEL_COLUMNS[i])] + [len(r[i]) for r in rows])
                   + 2 for i in cols)
    # The panel's margin and border, and the scrollbar a long list has.
    room = width - 6
    for cols in ([0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 6]):
        if need(cols) <= room:
            return cols
    return [0, 1, 2, 3, 5]


class ModelTable(DataTable):
    """The Models list, which keeps the chosen model in view when a
    short terminal makes it smaller."""

    def on_resize(self, event):
        if self.row_count:
            self.move_cursor(row=self.cursor_row)


def log_view(**kw):
    # Wrapped, so a long download line is readable without scrolling
    # sideways; never markup, since it shows whatever a script printed.
    return RichLog(wrap=True, markup=False, highlight=False, min_width=20,
                   **kw)


def say(log, line):
    log.write(Text(line))


def redact(text, key):
    """text with the API key masked as the server panel shows it. A
    start's output prints the whole key for pasting into Cursor, and the
    Activity pane is on screen for anyone looking or sharing it; k still
    copies the key."""
    # Each line: llama-server takes one key a line from the file. A key
    # of your own (kiln key set) can be short, and shows none of itself,
    # or have spaces in it.
    for one in (key or "").splitlines():
        one = one.strip()
        if len(one) >= server.SHORT_KEY:
            text = text.replace(one, one[:6] + "\u2026" + one[-4:])
        elif len(one) >= 4:
            text = text.replace(one, "********")
    return text


def visible(line):
    """What a terminal would show for a line with carriage returns in
    it: the last thing written over the start of the line."""
    line = line.rstrip("\r")
    return line.rsplit("\r", 1)[-1]


def latest_redraw(partial):
    """An unfinished line cut to its last redraw, which is all visible()
    shows of it. A download's progress bar redraws one line for as long
    as the download runs, so kept whole it grew without end."""
    cut = partial.rstrip("\r").rfind("\r")
    return partial[cut + 1:] if cut >= 0 else partial


def copy_native(text):
    """The platform's own clipboard tool. Textual's copy uses OSC 52,
    which the classic Windows console and some Linux terminals ignore,
    so this runs as well where a tool exists."""
    if control.WINDOWS:
        cmd = ["clip"]
    elif sys.platform == "darwin":
        cmd = ["pbcopy"]
    else:
        cmd = None
        for tool, args in (("wl-copy", []),
                           ("xclip", ["-selection", "clipboard"]),
                           ("xsel", ["--clipboard", "--input"]),
                           ("clip.exe", [])):          # WSL
            if shutil.which(tool):
                cmd = [tool] + args
                break
    if not cmd:
        return False
    try:
        return subprocess.run(cmd, input=text.encode("utf-8"), timeout=5,
                              stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL,
                              **control.quiet()).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


# ---------------------------------------------------------------
#  The Activity dashboard
# ---------------------------------------------------------------

SPARK = "▁▂▃▄▅▆▇█"


def compact(n):
    """1,046 as 1.0k, 61,154 as 61k, 1,204,000 as 1.2M."""
    n = float(n or 0)
    for div, unit in ((1e9, "G"), (1e6, "M"), (1e3, "k")):
        # From 999,500 on it is 1.0M, not 1000k: never more than four
        # characters below a trillion, which the numbers side counts on.
        if n >= div * 0.9995:
            v = n / div
            return ("%.1f%s" if v < 9.95 else "%.0f%s") % (v, unit)
    return "%d" % n


def speed(tps):
    return "%.1f" % tps if tps < 100 else "%.0f" % tps


def sparkline(values):
    """One block per value, from zero to the largest: the same speed
    reads the same height whatever else is in the window."""
    top = max(values) if values else 0
    if top <= 0:
        return ""
    steps = len(SPARK) - 1
    return "".join(SPARK[int(max(0.0, v) / top * steps + 0.5)] for v in values)


def meter(used, top, width=12):
    filled = int(round(width * min(1.0, used * 1.0 / top))) if top else 0
    return "█" * filled + "░" * (width - filled)


def uptime(seconds):
    s = int(max(0, seconds))
    if s >= 3600:
        return "%d h %d m" % (s // 3600, s % 3600 // 60)
    if s >= 60:
        return "%d m" % (s // 60)
    return "%d s" % s


def gpu_parts(g):
    """What the GPU line says, from hardware.gpu_now's dict, with only
    what the card reported: its load, the memory in use (of how much),
    its power and its temperature. [] when there is nothing."""
    if not g:
        return []
    parts = []
    if "util" in g:
        parts.append("%.0f%%" % g["util"])
    if "used_mib" in g:
        vram = "%.1f" % (g["used_mib"] / 1024)
        if "total_mib" in g:
            vram += "/%.0f" % (g["total_mib"] / 1024)
        parts.append(vram + " GB")
    if "watts" in g:
        parts.append("%.0f W" % g["watts"])
    if "temp" in g:
        parts.append("%.0f°C" % g["temp"])
    return parts


def joined(parts, room=None):
    """parts with " · " between them. In room cells, where a room is
    given: the last of them are left out until the rest fit, so a line
    says what matters most first."""
    parts = [p for p in parts if p]
    while room is not None and len(parts) > 1 \
            and len(" · ".join(parts)) > room:
        parts.pop()
    return " · ".join(parts)


def seconds(s):
    """"0.5 s" and "9.9 s", then as uptime says it: "57 s", "2 m"."""
    return "%.1f s" % s if s < 9.95 else uptime(s)


def count(n, what):
    """"1 request", "41 requests", "1.2k requests"."""
    return "%s %s%s" % (compact(n), what, "" if n == 1 else "s")


def spark_text(recent, room=None):
    """What the Speed line says: a bar for each of the last replies,
    oldest first, then the slowest and the fastest of them and how many
    they are, in room cells where a room is given. The bars alone were
    read as noise: the figures are what say they are speeds, and the
    count that each is a reply. Short of room it shows fewer replies
    before it drops the count, and drops the count before it shows
    fewer than SPARK_MIN."""
    def text(values, counted):
        low, high = speed(min(values)), speed(max(values))
        out = "%s  %s t/s" % (sparkline(values),
                              low if low == high else low + "–" + high)
        if counted:
            out += " · last %s" % ("reply" if len(values) == 1
                                   else "%d replies" % len(values))
        return out
    if room is None or len(text(recent, True)) <= room:
        return text(recent, True)
    for counted, least in ((True, SPARK_MIN), (False, 1)):
        for n in range(len(recent), least - 1, -1):
            if len(text(recent[-n:], counted)) <= room:
                return text(recent[-n:], counted)
    return text(recent[-1:], False)


def live_now(snap, now):
    """The request running now, or None: one whose log went quiet for
    LIVE_STALE has stopped, whatever its last line said."""
    live = snap["session"]["live"]
    if not live:
        return None
    quiet = LIVE_STALE
    if live["phase"] == "prompt":
        tps = live.get("tps") or 0
        quiet = (min(max(quiet, 3 * PROMPT_STEP / tps), PROMPT_QUIET_MOST)
                 if tps > 0 else PROMPT_QUIET)
    return None if now - snap["mtime"] > quiet else live


def live_text(snap, now=None):
    """The log side's last line, redrawn in place while a request runs."""
    live = live_now(snap, time.time() if now is None else now)
    if not live:
        return ""
    if live["phase"] == "gen":
        return "    writing  %s tok  %s t/s" % ("{:,}".format(live["tokens"]),
                                                speed(live["tps"]))
    text = "    reading the prompt"
    if live.get("done"):
        text += "  %.0f%%" % (100 * live["done"])
    if live.get("tokens"):
        text += "  %s tok" % "{:,}".format(live["tokens"])
    return text


# Run statistics' label column: its longest label and a space.
LABEL = len("All time") + 1
# The fewest replies the Speed line shows before it gives up saying how
# many they are (spark_text).
SPARK_MIN = 8

# What gives way first when Run statistics is too short for every line:
# the lowest of these. The all-time line goes first, then the GPU's, so
# the speeds stay. What the server is doing now, and the session's
# counts and context, go last. The Agents line says how many slots the
# server has and how conversations shared them, which is what is
# watched while agents run, so it outlasts the token counts and the
# speeds. So does the Window line when the window is smaller than kiln
# planned (the optimizer gave way to other apps or to an out-of-memory
# start) or under 96K; when it has nothing to explain ("window_plain")
# it goes before the speeds.
KEEP = {"reading": 15, "now": 14, "session": 13, "context": 12,
        "agents": 11, "window": 10, "tokens": 9, "spark": 8, "prompt": 7,
        "cache": 6, "window_plain": 5, "mtp": 4, "gpu": 3, "alltime": 2}


def agents_parts(turns, slots=1, suggest=1):
    """What the Agents line says. How many slots the server has (kiln
    slots), and the most requests that have run in them at once. Then,
    from the session's turns, how conversations shared it: with one
    slot and nothing shared yet, that it runs one at a time, since one
    switch is a new conversation begun and says nothing of sharing. A
    second is one coming back, and a request that waited had another
    in its way. Last, with one slot, requests that waited and a window
    that has room for `suggest`, the setting that would let them run at
    once: taking turns with nobody waiting gains nothing from it."""
    said = ["%d slot%s" % (slots, "s"[:slots > 1])]
    # Never more than the slots: a request the log lost the end of
    # would otherwise count for good.
    most = min((turns or {}).get("at_once", 0), slots)
    if most > 1:
        said.append("up to %d at once" % most)
    if not turns or not (turns["switches"] > 1 or turns["waited"]):
        if slots == 1:
            said.append("one conversation at a time")
        return said
    if turns["switches"]:
        said.append("%s %s, %s" % (
            compact(turns["switches"]),
            "switch" if turns["switches"] == 1 else "switches",
            seconds(turns["switch_s"])))
    if turns["waited"]:
        said.append("%s waited" % compact(turns["waited"]))
    if slots == 1 and suggest > 1 and turns["waited"]:
        said.append("try kiln slots %d" % suggest)
    return said


def window_parts(srv):
    """The Window line, as (parts, style, notable), or None before the
    server has said its window: the window it opened, and what the
    optimizer did to it at the start (kiln optimize, its LAST): the
    full estimate, less for VRAM other apps held, one that worked
    before, or less after running out of memory. Under MIN_CTX, which
    kiln sizes models for, it says so in yellow. notable: smaller than
    planned, or under MIN_CTX (KEEP)."""
    ctx = srv.get("ctx") or 0
    if not ctx:
        return None
    notable = False
    opt = srv.get("optimize")
    size = kctx(ctx)
    if opt is None:
        parts = [size, "optimizer off: no VRAM check"]
    elif opt.get("env_off"):
        parts = [size, "optimizer off here (KILN_NO_OPTIMIZE)"]
    else:
        last = opt.get("last") or {}
        # From a file (kiln optimize's LAST), so checked for numbers.
        planned, used = (x if bench.is_number(x) else 0 for x in
                         (last.get("planned"), last.get("used_mib")))
        if last.get("window") != ctx:
            # Started by an older kiln, or by hand: nothing to explain.
            parts = [size, "optimizer on"]
        else:
            why = last.get("why")
            notable = planned > ctx
            parts = ["%s of %s" % (size, kctx(planned))
                     if planned > ctx else size]
            if why == "busy":
                parts.append("%.1f GB in use by other apps"
                             % (used / 1024.0))
            elif why == "remembered":
                parts.append("a window that worked before")
            elif why == "retry":
                parts.append("after running out of memory")
            else:
                parts.append("the full estimate")
    short = ctx < hardware.MIN_CTX
    if short:
        parts.append("under %s" % kctx(hardware.MIN_CTX))
    return parts, "bold yellow" if short else "", notable or short


def stats_view(snap, gpu=None, ctx_max=0, now=None, rows=None, draft="MTP",
               width=None, slots=1, suggest=1, window=None):
    """Run statistics, as lines of text: what each line is of, then
    what it says, as the side panels lay out theirs. At most rows of
    them (see KEEP), each fitted to width cells where a width is given
    (joined, spark_text): the panel is as narrow as 42. Numbers only:
    nothing from a prompt or a reply, so the screen can be shared.
    ctx_max is the window the Server panel shows; the log's own figure
    stands in when the server has not said. draft is what the served
    model's draft model is called. slots is how many conversations the
    server runs at once, and suggest how many its window has room for
    (agents_parts). window is window_parts': the Window line. EXPLAIN
    says what each line means, in the app (e)."""
    now = time.time() if now is None else now
    s = snap["session"]
    lines = []
    room = None if width is None else width - LABEL

    def line(what, label, *parts):
        t = Text(no_wrap=True, overflow="ellipsis")
        t.append(label.ljust(LABEL))
        for text, style in parts:
            t.append(text, style)
        lines.append((KEEP[what], t))

    if not snap["caught_up"]:
        line("reading", "Log", ("reading server.log  %.0f%%"
                                % (100 * snap["read"]), "bold"))
    live, last = live_now(snap, now), s["last"]
    if live and live["phase"] == "gen":
        line("now", "Now", ("writing a reply  ▶ %s t/s"
                            % speed(live["tps"]), "bold"))
    elif live:
        pct = "  %.0f%%" % (100 * live["done"]) if live.get("done") else ""
        line("now", "Now", ("reading the prompt" + pct, "bold"))
    elif last:
        line("now", "Now", ("idle", "bold"),
             (" · last reply %s t/s" % speed(last["gen_tps"]), ""))
    else:
        line("now", "Now", ("waiting for a request", "bold"))
    if s["recent"]:
        line("spark", "Speed", (spark_text(s["recent"], room), ""))
    if last:
        line("prompt", "Prompt", (joined(
            ["%s t/s" % compact(last["prompt_tps"]),
             "first token %.1f s" % last["first_token_s"]], room), ""))
    if s.get("cache") is not None:
        line("cache", "Cache", ("%.0f%% of prompt tokens reused"
                                % (100 * s["cache"]), ""))
    if s["draft"]:
        line("mtp", draft, (joined(
            ["%.0f%% kept" % (100 * s["draft"]["accepted"]),
             "avg %.1f tokens" % s["draft"]["mean_len"]], room), ""))
    agents = agents_parts(s.get("turns"), slots, suggest)
    if agents:
        line("agents", "Agents", (joined(agents, room), ""))
    # The time it has been up goes first when the line is too long.
    line("session", "Session", (joined(
        [count(s["requests"], "request"),
         "%s failed" % compact(s["errors"]) if s["errors"] else "",
         "up " + uptime(now - snap["started"]) if snap["started"] else ""],
        room), ""))
    line("tokens", "Tokens", ("%s in · %s out" % (
        compact(s["prompt_tokens"]), compact(s["gen_tokens"])), ""))
    top = ctx_max or s["ctx_max"]
    if top:
        line("context", "Context", (meter(s["ctx_used"], top), ""),
             ("  %s of %s" % (compact(s["ctx_used"]), compact(top)), ""))
    elif s["ctx_used"]:
        line("context", "Context", ("%s used" % compact(s["ctx_used"]), ""))
    if window:
        parts, style, notable = window
        line("window" if notable else "window_plain", "Window",
             (joined(parts, room), style))
    g = gpu_parts(gpu)
    if g:
        line("gpu", "GPU", (joined(g, room), ""))
    a = snap["alltime"]
    line("alltime", "All time", (joined(
        [count(a["requests"], "request"),
         "%s in" % compact(a["prompt_tokens"]),
         "%s out" % compact(a["gen_tokens"])], room), "dim"))
    if rows is not None and len(lines) > rows:
        cut = sorted(range(len(lines)), key=lambda i: lines[i][0])
        gone = set(cut[:len(lines) - max(rows, 0)])
        lines = [x for i, x in enumerate(lines) if i not in gone]
    return [t for _, t in lines]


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


# ---------------------------------------------------------------
#  Dialogs
# ---------------------------------------------------------------

class Confirm(ModalScreen):
    """Yes / no. Dismisses with True or False. With danger, for what
    cannot be undone, Enter answers no: Yes must be chosen."""

    DEFAULT_CSS = """
    Confirm { align: center middle; }
    #dialog {
        width: 70; max-width: 90%; height: auto;
        border: thick $primary; background: $surface; padding: 1 2;
    }
    #dialog-title { text-style: bold; margin-bottom: 1; }
    #dialog-buttons { height: auto; margin-top: 1; align-horizontal: right; }
    #dialog-buttons Button { margin-left: 2; }
    """
    BINDINGS = [Binding("y", "answer(True)", "Yes"),
                Binding("n,escape", "answer(False)", "No")]

    def __init__(self, heading, body, yes="Yes", no="Cancel", danger=False):
        super().__init__()
        self.heading, self.body, self.yes, self.no = heading, body, yes, no
        self.danger = danger

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog"):
            yield Label(plain(self.heading), id="dialog-title")
            yield Static(plain(self.body))
            with Horizontal(id="dialog-buttons"):
                yield Button(self.no + "  (n)", id="no")
                yield Button(self.yes + "  (y)", id="yes",
                             variant="error" if self.danger else "primary")

    def on_mount(self):
        self.query_one("#no" if self.danger else "#yes", Button).focus()

    def on_button_pressed(self, event):
        self.dismiss(event.button.id == "yes")

    def action_answer(self, value):
        self.dismiss(value)


def short_home(path):
    """path with the home folder as ~, to fit a dialog."""
    home = os.path.expanduser("~")
    if home and path.startswith(home.rstrip(os.sep) + os.sep):
        return "~" + path[len(home.rstrip(os.sep)):]
    return path


HELP = """\
On the main screen
  n        do the next step the status suggests
  up/down  choose a model
  s        start the chosen model. While another serves, switch
             to it: kiln checks it, lets replies in progress
             finish, then replaces the model on the same address
  f        make the chosen model your default: the one n and
             kiln start run, and the row this list opens on.
             On your default, f goes back to kiln's own order
  d        download the chosen model
  D / del  delete the chosen model's files (asks first)
  x        stop the server and the tunnel (and the judge)
  m        start with or without the draft model (MTP head,
             DFlash): without, a larger window at roughly half
             the speed
  l        start with or without the Cloudflare tunnel
  b        benchmark: measure each setup and pick one.
             Estimated speed, under Models, shows what
             the chosen model measured on this machine,
             and with v, how often it picks the same next
             token as the full model
  k / u / t  copy the API key / local URL / tunnel URL
  o        connect OpenCode: once, and every start then
             makes the model served its default (from WSL,
             the Windows OpenCode too)
  p        the same for pi
  C        connect Cursor, and keep it on the tunnel
  i        install llama.cpp, or re-run setup
  h        run kiln doctor (includes two local test requests)
  j        turn the judge on or off: a local check on each
             tool call OpenCode, pi or Cursor makes. On, kiln
             start opens two slots for it
  w        turn the window optimizer on or off: on, kiln start
             sizes the window for the VRAM other apps leave
             and retries smaller after running out of memory
  g        upgrade llama.cpp (d does it first for a model
             that needs a newer build)
  U        update kiln itself
  R        rotate the API key
  c        cancel what is running. A switch is asked to stop
             first; c again ends it at once
  r        refresh now
  a        while a model serves, what Activity shows: the
             dashboard (its log or its numbers on a narrow
             terminal), or the last job's output
  v        the dashboard's server log as written, or cleaned up
  e        explain every line of Run statistics (Agents,
             Window), the Models list's Intelligence column,
             the Server panel's slots, Judge and Switch, and
             others' speeds
  q        quit -- a running model keeps serving, and a start
             or switch under way finishes

In the Models list
  ●  served    ◆  your default    ★  kiln's pick for this card

On the benchmark screen
  space    include or leave out a setup
  t        quick or thorough
  v        include an on-device fidelity check
  r        run
  c        cancel the run
  a        start the selected result and make it the default
  p        copy the results as a markdown table
  escape   back
"""


# What the Models list and Run statistics say, line by line (e). %s is
# what the served model's draft model is called: its line is labelled
# with it.
EXPLAIN = """\
Run statistics
  Counted from llama.cpp's own log since the server started.
  Numbers only: nothing from a prompt or a reply is shown.

  Now       what the server is doing: reading a prompt, writing
              a reply (and how fast so far), or idle. With
              several slots, the request that last reported
  Speed     one bar for each of the last replies, oldest on the
              left, as tall as its speed beside the fastest.
              Then the slowest and the fastest of them, in
              tokens a second
  Prompt    the last request: how fast the part of its prompt
              the server had to read was read, in tokens a
              second, and how long before the reply's first
              token. The speed is small when nearly all of the
              prompt came from the cache: there was little to
              read
  Cache     how much of every prompt the server still had from
              the request before and did not read again. Low
              means conversations keep pushing each other out
  %-8s  the last reply: how many of the draft model's
              guessed tokens the model kept, and how many at a
              time. It moves a lot from one reply to the next.
              More kept is faster; the reply is the same
  Agents    how many conversations the server runs at once
              (slots). With one it runs one at a time, so an
              agent and its subagents, or two apps, take turns.
              switches: requests from another conversation than
              the one before, and the time changing over took
              in all (more the longer the conversations are).
              waited: requests that arrived while every slot
              was taken. The log does not say which app or
              subagent a request is from, so this is all that
              can be counted, once two conversations have
              shared the server.
              "try kiln slots 4": requests have waited, and
              this window has room for four conversations at
              once (Subagents, below).
              "4 slots": the server runs four at once.
              "up to 3 at once": the most requests that have
              been running at the same moment. Under the slots,
              fewer would do; equal and with requests that
              waited, more may help
  Window    the window the server opened, and why it is that
              size. With the optimizer on (w), kiln start first
              checks the VRAM other apps hold:
              "the full estimate": they left enough
              "954K of 983K: 1.9 GB in use by other apps": the
              window kiln sizes for the card, cut to fit
              "a window that worked before": a smaller one that
              loaded under the same pressure
              "after running out of memory": the server failed
              to load and kiln retried smaller, up to twice
              "under 96K": less than kiln sizes models for;
              close other GPU apps, or pick a smaller quant
              "optimizer off": the full estimate whatever else
              runs, and no retry; w turns it on. Each takes
              effect at the next start
  Session   requests answered since the server started, any
              that failed, and how long it has been up
  Tokens    read (in) and written (out) since the server started
  Context   the conversation the server holds now, against the
              model's window. With several slots, the one whose
              request finished last, against the window they
              share
  GPU       the card now: load, memory in use, power,
              temperature
  All time  every run on this machine

Models
  \u25cf  being served    \u25c6  your default
  \u2605  kiln's pick for this card
  On disk   the quant that is downloaded, or "no"
  Context   the window this machine can give the model. On a
              busy NVIDIA card a start can open a smaller one
              (kiln optimize): the Server line says what it got
  Intelligence
            the model's score on the Artificial Analysis
              Intelligence Index v5.1 (artificialanalysis.ai,
              read 2026-12-19): 0 to 100, a weighted average of
              nine evaluations of knowledge work, coding,
              science and general knowledge. Higher is smarter.
              It is the full model at its best-scoring setting:
              a smaller quant loses a little that the number
              does not show. An abliterated build shows its base
              model's score.
              "PI 298": they have not scored that model from 0
              to 100, so this is its score on their Progress
              Index v1 instead, which is another scale: o3-mini
              (high) is 220 and GPT-5.5 (xhigh) is 320. Do not
              compare it with the 0-100 numbers.
              "unrated": on neither index.
              The list is in order of the Progress Index, which
              has a score for every rated model here, among the
              models this machine runs. Both indexes put the
              models they share in the same order

Server
  N slots   the server runs N conversations at once (kiln slots,
              Subagents below)
  Judge     with the judge on (j, or kiln enable judge):
              OpenCode, pi and Cursor ask a small local judge
              about each tool call that could change something.
              How many it allowed, asked you about and denied
              since it started. "with no answer": of those asked
              about, how many because the model gave no usable
              answer in time
  Switch    in place of Start, for a model other than the one
              serving: s replaces it on the same address and
              key (kiln switch)

Estimated speed
  Reported for the RTX 5090 32 GB
            what other machines with this GPU measured for the
              model (kiln share), until the benchmark (b) has
              measured it here
"""


# What kiln slots is, under EXPLAIN. Then a line for each model on
# disk: the slots kiln suggests for its window on this machine.
SUBAGENTS = """\

Subagents
  kiln slots N has the server run N conversations at once, in
  one shared window: the main one and N-1 subagents, which
  then do not wait their turn. The next start uses it.
  One GPU writes for several conversations little faster
  than for one, so the gain is the waiting, not the speed:
  on a 5090 four subagents finished in about three quarters
  of the time, and a short request beside them was answered
  in 2 to 3 s instead of 6.
  A client is told the window less 32K for each other slot,
  so that the others fit beside the main conversation. More
  conversations than fit make llama.cpp stop one and read it
  again, which is slower than taking turns: so a model starts
  with as many slots as kiln slots allows and its window has
  room for. On this machine there is room for:
"""


def explain_text(draft="MTP", models=(), slots=1, wanted=0):
    """EXPLAIN, with what the served model's draft model is called,
    then SUBAGENTS for the model rows that are on disk and what kiln
    slots is set to (slots), with the slots the next start opens where
    the judge asks for more (wanted)."""
    text = EXPLAIN % draft + SUBAGENTS
    held = [m for m in models if m.get("quant") and m.get("ctx")]
    wide = max([len(m["label"]) for m in held] + [0])
    for m in held:
        n = m.get("slots_suggested", 1)
        text += "    %s  %5s  %s\n" % (
            m["label"].ljust(wide), kctx(m["ctx"]),
            "one at a time" if n < 2 else
            "kiln slots %d  (%d subagent%s)" % (n, n - 1, "s"[:n > 2]))
    if not held:
        text += "    (no model is downloaded)\n"
    if wanted > slots:
        return text + ("  Set now: kiln slots %d (%d while the judge is "
                       "on)\n" % (slots, wanted))
    return text + "  Set now: kiln slots %d\n" % slots


# The main screen's entries for each feature's keys (features.py
# tui_keys): a feature that is off has no lines in the help either.
HELP_KEYS = {"o": "simple:opencode", "p": "simple:pi", "C": "simple:cursor",
             "U": "simple:self-update", "l": "toggle_local",
             "b": "benchmark", "h": "simple:doctor"}


def help_text(hidden=()):
    """HELP without the main-screen entries of the keys in hidden. An
    entry is its line ("  o  ...") and the lines indented under it.
    Without b there is no benchmark screen to describe."""
    text = HELP
    if "benchmark" in hidden:
        text = text[:text.index("\nOn the benchmark screen") + 1]
    out, skip, main = [], False, True
    for line in text.splitlines(keepends=True):
        if not line.startswith(" "):
            main = main and not line.startswith("On the benchmark screen")
            skip = False
        elif main and not line.startswith("   "):
            skip = HELP_KEYS.get(line.split()[0]) in hidden
        if not skip:
            out.append(line)
    return "".join(out)


class Help(ModalScreen):
    DEFAULT_CSS = """
    Help { align: center middle; }
    #help {
        width: 72; max-width: 95%; height: auto; max-height: 90%;
        border: thick $primary; background: $surface; padding: 1 2;
        scrollbar-size-vertical: 1;
    }
    #help-text { height: auto; }
    """
    BINDINGS = [Binding("escape,q,question_mark,e", "close", "Close")]

    def __init__(self, text=HELP):
        super().__init__()
        self.text = text

    def compose(self) -> ComposeResult:
        # It scrolls (arrows, page up and down, the wheel): on a short
        # terminal the text is longer than the screen.
        with VerticalScroll(id="help"):
            yield Static(plain(self.text), id="help-text")

    def action_close(self):
        self.dismiss(None)


# ---------------------------------------------------------------
#  Benchmark
# ---------------------------------------------------------------

BENCH_INTRO = (
    "Starts each setup exactly as `kiln start` would and times real "
    "requests against it, so you can see what each one gets you on this "
    "machine. The tunnel stays off while measuring. Running this stops "
    "the server; start the one you want afterwards with a.")

# (id, header). Deep only appears for a thorough run, the one that
# measures it; Load and VRAM give way on a narrow terminal.
RESULT_COLUMNS = (("setup", "Setup"), ("ctx", "Context"), ("load", "Load"),
                  ("prefill", "Prefill t/s"), ("gen", "Gen t/s"),
                  ("accept", "MTP accept"), ("fidelity", "Agreement"),
                  ("deep", "Deep t/s"), ("vram", "VRAM"))


def result_columns(deep, narrow, accept="MTP accept"):
    """accept: the acceptance column's header, which names the draft
    model the rows have (bench.accept_header)."""
    return [(k, ("Accept" if narrow else accept) if k == "accept" else h)
            for k, h in RESULT_COLUMNS
            if (deep or k != "deep")
            and not (narrow and k in ("load", "vram"))]


def result_cells(r, pick_id=None, state=None):
    """Cells for one measured or pending setup, including its quant."""
    failed = bool(r.get("error")) and not state
    mark = "✗" if failed else "★" if r.get("id") == pick_id else " "
    draft = bench.draft_of(r)
    title = "%s %s %s, %s" % (mark, r["label"], r.get("quant", ""),
                           draft if r.get("mtp") else "no " + draft)
    if state or failed:
        return {"setup": title, "ctx": kctx(r.get("ctx_expected", 0)),
                "gen": state or "failed"}
    vram = r.get("vram_used_mib") or 0
    generation = _num(r.get("gen_tps"), "%.1f")
    pct = bench.limit_pct(r)
    if pct is not None:
        generation += " (%.0f%% BW est.)" % pct
    return {"setup": title, "ctx": kctx(r.get("ctx", 0)),
            "load": _num(r.get("load_s"), "%.0f s"),
            "prefill": _num(r.get("prefill_tps")),
            "gen": generation,
            "accept": _num(r.get("accept_pct"), "%.0f%%"),
            "fidelity": bench.fidelity_text(r) or "-",
            "deep": _num(r.get("deep_gen_tps"), "%.1f"),
            "vram": gib(vram) if vram else "-"}


class BenchScreen(Screen):
    BINDINGS = [
        Binding("escape", "back", "Back"),
        Binding("r", "run", "Run"),
        Binding("t", "depth", "Quick/thorough"),
        Binding("v", "fidelity", "Verify fidelity"),
        Binding("c", "cancel", "Cancel run"),
        Binding("a", "use", "Use selected"),
        Binding("p", "copy_report", "Copy report"),
    ]

    def __init__(self, ctl, status, preferred="", only="", then_start=None):
        super().__init__()
        self.ctl = ctl
        self.status = status
        self.setups = bench.setups(status)
        # The kind of build the user runs: the pick comes from those,
        # and only those are ticked to start with (see bench.recommend).
        # `only` ticks one model's setups instead. With then_start, a
        # start request, they are measured straight away and the model
        # is then started: the benchmark offered on a model's first start.
        self.uncensored = bench.runs_uncensored(status, preferred)
        self.line = bench.runs_line(status, preferred)
        if only:
            quant = (then_start or {}).get("quant")
            selected = [s for s in self.setups if s.variant == only and
                        (s.quant == quant if quant else s.primary)]
        else:
            selected = bench.default_setups(self.setups, self.uncensored, self.line)
        self.ticked = {s.id for s in selected}
        self.then_start = then_start
        self.depth = "quick"
        self.fidelity = False
        self.runner = None
        self.doc = bench.load()
        self.partial = ""
        self.row_ids = []
        self.results = {}
        self.states = {}       # id -> "waiting" / "measuring", mid-run
        self.pick_id = None
        self.deep = False
        self.narrow = None
        self.verdict = []

    def compose(self) -> ComposeResult:
        yield Header()
        # Scrolls, so 24 rows still reach the verdict.
        with VerticalScroll(id="bench"):
            yield Static(plain(BENCH_INTRO), id="bench-intro")
            with Vertical(id="bench-pick"):
                yield SelectionList(*[
                    Selection(plain("%s  ·  %s context"
                                    % (s.title, kctx(s.ctx))), s.id,
                              s.id in self.ticked)
                    for s in self.setups], id="setups")
                yield Static(id="bench-depth")
            with Vertical(id="bench-out"):
                yield DataTable(id="results", cursor_type="row",
                                classes="empty")
                yield Static(plain("No results yet. Choose the setups to "
                                   "compare and press r."), id="verdict")
            yield ProgressBar(id="progress", show_eta=False)
            yield Static(id="step")
            yield log_view(id="bench-log", max_lines=2000)
        yield Footer()

    def on_mount(self):
        self.sub_title = "benchmark"
        self.query_one("#bench-pick").border_title = "Setups to compare"
        self.query_one("#bench-out").border_title = "Results"
        self.query_one("#bench-log").border_title = "kiln start output"
        self.show_depth()
        if not self.setups:
            self.query_one("#step", Static).update(plain(
                "Nothing to measure: no weights are downloaded yet. "
                "Press escape, then d to download a model."))
        if self.doc:
            self.show_results(self.doc["results"])
            self.query_one("#step", Static).update(plain(
                "Last run: %s (%s). Press r to measure again."
                % (self.doc.get("when", "?"), self.doc.get("depth", "quick"))))
        self.query_one("#setups").focus()
        if self.then_start and self.setups:
            self.call_after_refresh(self.action_run)

    # ---- display ----------------------------------------------

    def show_depth(self):
        n = len(self.query_one("#setups", SelectionList).selected)
        what = ("Quick: three prefill and three generation runs per setup"
                if self.depth == "quick" else
                "Thorough: more runs, plus generation with 32K tokens of "
                "context already loaded")
        self.query_one("#bench-depth", Static).update(plain(
            "%s.  %d selected, about %d min for speed.  Fidelity check %s (v)."
            % (what, n, bench.estimate_minutes(max(n, 1), self.depth),
               "on" if self.fidelity else "off")))

    def show_results(self, results):
        rec = bench.recommend(results, uncensored=self.uncensored,
                              line=self.line)
        self.pick_id = rec["pick"]["id"] if rec else None
        self.row_ids = [r["id"] for r in results]
        self.results = {r["id"]: r for r in results}
        self.states = {}
        self.deep = any(r.get("deep_gen_tps") for r in results)
        self.fill_table()
        if self.pick_id in self.row_ids:
            self.query_one("#results", DataTable).move_cursor(
                row=self.row_ids.index(self.pick_id))
        self.show_verdict(results, rec)

    def fill_table(self, width=None):
        """The results table from row_ids and results, with the columns
        that fit the terminal."""
        table = self.query_one("#results", DataTable)
        row = table.cursor_row
        self.narrow = (width or self.app.size.width) < NARROW
        cols = result_columns(self.deep, self.narrow,
                              bench.accept_header(self.results.values()))
        table.clear(columns=True)
        for key, header in cols:
            table.add_column(header, key=key)
        for sid in self.row_ids:
            cells = result_cells(self.results[sid], self.pick_id,
                                 self.states.get(sid))
            table.add_row(*[cell(cells.get(k, "")) for k, _ in cols],
                          key=sid)
        table.set_class(not self.row_ids, "empty")
        if row is not None and row < len(self.row_ids):
            table.move_cursor(row=row)

    def on_resize(self, event):
        if self.narrow is not None and \
                (event.size.width < NARROW) != self.narrow:
            self.fill_table(event.size.width)

    def show_verdict(self, results, rec):
        rows = []      # (mark, sentence): the grid keeps wrapped lines
        if rec:        # indented under their sentence, not at column 0
            p = rec["pick"]
            rows.append(("★", "Pick: %s  —  %.1f tok/s at %s context"
                         % (bench.setup_title(p), p["gen_tps"],
                            kctx(p.get("ctx", 0)))))
            rows.append(("", sentence(rec["reason"])))
            if rec["close"]:
                rows.append(("", "Within run-to-run noise of it, so as good "
                             "a choice: %s." % ", ".join(
                                 bench.setup_title(r) for r in rec["close"])))
            if rec["fastest"]["id"] != p["id"]:
                f = rec["fastest"]
                rows.append(("", "Fastest: %s, %.1f tok/s at %s." % (
                    bench.setup_title(f), f["gen_tps"],
                    kctx(f.get("ctx", 0)))))
            if rec["roomiest"]["id"] != p["id"]:
                f = rec["roomiest"]
                rows.append(("", "Most context: %s, %s at %.1f tok/s." % (
                    bench.setup_title(f), kctx(f.get("ctx", 0)),
                    f["gen_tps"])))
            if rec["set_aside"]:
                rows.append(("", sentence(bench.set_aside_note(
                    rec, self.uncensored, self.line))))
            rows.append(("", "a starts the selected row and makes it the "
                         "default. p copies a report."))
        for r in results:
            if r.get("error"):
                rows.append(("✗", "%s: %s" % (bench.setup_title(r),
                                              r["error"])))
            elif r.get("fidelity_error"):
                rows.append(("", "%s: fidelity unavailable (%s)." % (
                    bench.setup_title(r), r["fidelity_error"])))
            elif r.get("fidelity"):
                f = r["fidelity"]
                desc = "%s: %.1f%% agreement with %s across %d positions, drift %.4f." % (
                    bench.setup_title(r), f["top1"], f.get("reference", "stock Q8_0"),
                    f["n"], f["kld"])
                if "expected" in f:
                    desc += " Catalog baseline %.1f%% (difference %+.1f points)." % (
                        f["expected"], f["top1"] - f["expected"])
                rows.append(("", desc))
        previous = bench.previous_fidelity(self.doc, results)
        if previous:
            rows.append(("", "Earlier fidelity checks on this GPU"))
            rows.extend(("", line) for line in previous)
        self.verdict = rows
        grid = Table.grid(padding=(0, 1))
        grid.add_column(no_wrap=True, width=1)
        grid.add_column()
        for mark, text in rows:
            grid.add_row(mark, Text(text))
        self.query_one("#verdict", Static).update(grid)

    def feed(self, text):
        log = self.query_one("#bench-log", RichLog)
        lines = (self.partial + text).split("\n")
        self.partial = lines.pop()
        # With no tunnel a start prints the whole key.
        key = server.read_key()
        for line in lines:
            say(log, visible(redact(line, key)))

    # ---- actions ----------------------------------------------

    def check_action(self, action, parameters):
        running = self.runner is not None
        if action == "run":
            return None if running or not self.setups else True
        if action in ("depth", "fidelity"):
            return None if running else True
        if action == "cancel":
            return True if running else None
        if action in ("use", "copy_report"):
            return True if self.doc and not running else None
        return True

    def on_selection_list_selected_changed(self, event):
        self.show_depth()

    def action_depth(self):
        self.depth = "thorough" if self.depth == "quick" else "quick"
        self.show_depth()

    def action_fidelity(self):
        self.fidelity = not self.fidelity
        self.show_depth()

    def action_back(self):
        if self.runner is not None:
            self.notify("Cancel the run first (c).", severity="warning")
            return
        self.app.pop_screen()

    def action_run(self):
        ids = set(self.query_one("#setups", SelectionList).selected)
        chosen = [s for s in self.setups if s.id in ids]
        if not chosen:
            self.notify("Choose at least one setup (space).",
                        severity="warning")
            return
        busy = self.ctl.blocking()
        if busy:
            self.notify("Wait for “%s” to finish first."
                        % busy.title, severity="warning")
            return
        state = self.app.status["server"]["state"] if self.app.status else ""
        # A start led here, and it already said the model serving now
        # is stopped.
        if state in ("ready", "loading") and not self.then_start:
            self.app.push_screen(Confirm(
                "Stop the server and benchmark?",
                "The model serving now is stopped while each setup is "
                "measured. Cursor loses its connection until you start one "
                "again.", yes="Benchmark"),
                lambda ok: ok and self.start_run(chosen))
        else:
            self.start_run(chosen)

    def start_run(self, chosen):
        self.query_one("#progress").add_class("running")
        self.row_ids = [s.id for s in chosen]
        self.results = {s.id: {"id": s.id, "label": s.label,
                               "variant": s.variant,
                               "quant": s.quant, "mtp": s.mtp,
                               "ctx_expected": s.ctx} for s in chosen}
        self.states = {s.id: "waiting" for s in chosen}
        self.pick_id = None
        self.deep = self.depth == "thorough"
        self.fill_table()
        self.verdict = []
        self.query_one("#verdict", Static).update("")
        self.query_one("#bench-log", RichLog).clear()
        self.query_one("#progress", ProgressBar).update(total=len(chosen),
                                                        progress=0)
        self.runner = bench.Runner(
            self.ctl, chosen, self.depth, fidelity=self.fidelity,
            emit=lambda *a: self.app.call_from_thread(self.on_bench, *a))
        self.refresh_bindings()
        self.measure()

    @work(thread=True, group="bench", exit_on_error=False)
    def measure(self):
        try:
            self.runner.run()
        except Exception as e:
            # Whatever was measured stays in the table, and the app stays
            # up to show why the run stopped.
            self.app.call_from_thread(self.run_failed, e)

    def run_failed(self, e):
        self.runner = None
        self.then_start = None
        self.states = {}
        self.fill_table()
        self.query_one("#progress").remove_class("running")
        self.query_one("#step", Static).update(plain(
            "The run stopped early. Press r to measure again."))
        self.notify("Benchmark stopped: %s" % e, severity="error",
                    timeout=15, markup=False)
        self.refresh_bindings()
        self.app.refresh_status()

    def set_row(self, sid):
        table = self.query_one("#results", DataTable)
        cells = result_cells(self.results[sid], self.pick_id,
                             self.states.get(sid))
        for key in table.columns:
            table.update_cell(sid, key, cell(cells.get(key.value, "")),
                              update_width=True)

    def on_bench(self, kind, *a):
        if kind == "setup":
            index, total, setup = a
            self.query_one("#progress", ProgressBar).update(progress=index)
            self.states[setup.id] = "measuring"
            self.set_row(setup.id)
            self.query_one("#results", DataTable).move_cursor(
                row=self.row_ids.index(setup.id))
            say(self.query_one("#bench-log", RichLog),
                "--- %s ---" % setup.title)
        elif kind == "step":
            self.query_one("#step", Static).update(plain(a[0]))
        elif kind == "log":
            self.feed(a[0])
        elif kind == "result":
            r = a[0]
            self.results[r["id"]] = r
            self.states.pop(r["id"], None)
            self.set_row(r["id"])
        elif kind == "done":
            doc, cancelled = a
            self.runner = None
            self.query_one("#progress").remove_class("running")
            if doc:
                self.doc = doc
                self.show_results(doc["results"])
            self.query_one("#step", Static).update(plain(
                "Cancelled. The server is stopped." if cancelled else
                "Done. The server is stopped; press a to start a setup."))
            self.notify("Benchmark cancelled" if cancelled else
                        "Benchmark finished")
            if doc and doc.get("save_error"):
                self.notify(doc["save_error"], severity="error", timeout=15,
                            markup=False)
            self.refresh_bindings()
            self.app.refresh_status()
            # Measured for a start: start it, as asked. Not after a
            # cancel, or when it did not start here (the error says why).
            req, self.then_start = self.then_start, None
            if req and not cancelled and doc and any(
                    r.get("variant") == req["variant"] and not r.get("error")
                    for r in doc["results"]):
                # Help may be open on top of this one.
                while self in self.app.screen_stack:
                    self.app.pop_screen()
                self.app.run_request(req)

    def action_cancel(self):
        if self.runner is not None:
            self.runner.cancel()
            self.query_one("#step", Static).update(plain(
                "Cancelling, then stopping the server..."))

    def selected_result(self):
        table = self.query_one("#results", DataTable)
        if not self.row_ids or table.cursor_row is None:
            return None
        return self.results.get(self.row_ids[table.cursor_row])

    def action_use(self):
        r = self.selected_result()
        if not r or "gen_tps" not in r and not r.get("error"):
            self.notify("Choose a measured row first.", severity="warning")
            return
        if r.get("error"):
            self.notify("That setup did not start on this machine.",
                        severity="error")
            return
        cli = "kiln start %s%s" % (r["variant"],
                                   " --no-mtp" if r.get("no_mtp") else "")
        m = next((x for x in self.app.status["models"]
                  if x["id"] == r["variant"]), None)
        selected = at_quant(m, r.get("quant"))
        if not selected or not selected["quant"]:
            self.notify("The measured quant is no longer installed.", severity="warning")
            return
        if r.get("quant") and r["quant"] != m["quant"]:
            if self.ctl.plat == "windows":
                # In its own cmd: a set typed into the window would stay
                # for every later start there, and PowerShell has no set.
                cli = 'cmd /c "set QUANT=%s&& %s"' % (r["quant"], cli)
            else:
                cli = "QUANT=%s %s" % (r["quant"], cli)
        notes = self.app.start_notes(selected, bool(r.get("no_mtp")))
        self.app.push_screen(Confirm(
            "Start %s?" % bench.setup_title(r),
            "\n\n".join(["It becomes your default: the model kiln start "
                         "runs when you name none, and the setup kiln tui "
                         "opens on. From the command line, this setup is:  "
                         + cli] + notes),
            yes="Start"),
            lambda ok: ok and self.use(r))

    def use(self, r):
        # One choice, kept in two places: the model in kiln's settings,
        # where the start scripts read it, and its quant and draft
        # model here, for kiln tui.
        try:
            bench.choose(r["id"])
            self.ctl.set_default(r["variant"])
        except (OSError, ValueError) as e:
            # The start goes ahead: it names its model.
            self.app.notify("The default was not saved: %s" % e,
                            severity="warning")
        self.app.prefer(r["variant"], bool(r.get("no_mtp")), r.get("quant"))
        self.app.pop_screen()
        self.app.start_model(r["variant"], confirm=False)

    def action_copy_report(self):
        if self.doc:
            self.app.copy_text(bench.report(self.doc, self.uncensored,
                                            self.line),
                               "Benchmark report")

    def on_unmount(self):
        if self.runner is not None:
            self.runner.cancel()


# ---------------------------------------------------------------
#  Main screen
# ---------------------------------------------------------------

SHADOWED = {
    # Windows lets that program's 127.0.0.1 bind sit in front of
    # llama-server's 0.0.0.0 one; the URL above goes by machine name.
    "windows": ("Another program answers on 127.0.0.1:%d, usually a WSL or "
                "Docker port forward. Cursor pointed at localhost, and the "
                "tunnel, would reach it instead of the model. Use the URL "
                "above, or move that program off port %d."),
    # Elsewhere the two binds clash, so the model cannot start at all.
    "other": ("Another program is using port %d, so llama-server cannot "
              "start there. Stop it, or move it off port %d."),
}

SERVER_STATES = {
    "stopped": ("○ stopped", "muted"),
    "loading": ("◔ loading the model", "warning"),
    "ready": ("● serving", "success"),
    "foreign": ("✗ port taken by another program", "error"),
}

# Console events that mean the window is going rather than a key being
# pressed: its close button, logoff, and shutdown. Windows gives the
# process about five seconds after each.
CLOSING_EVENTS = (2, 5, 6)


def closing_event(event, stop):
    """The body of a Windows console control handler: runs stop for the
    events that close the window, and says whether it handled the event."""
    if event not in CLOSING_EVENTS:
        return False
    stop()
    return True


def console_close_hook(stop):
    """Registers closing_event with Windows. The caller must keep the
    returned callback, or ctypes frees it and Windows calls nothing."""
    import ctypes
    from ctypes import wintypes
    handler = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)(
        lambda event: closing_event(event, stop))
    ctypes.windll.kernel32.SetConsoleCtrlHandler(handler, True)
    return handler


class KilnApp(App):
    TITLE = "kiln"
    # Classes on every screen, for the CSS below and NARROW in code.
    HORIZONTAL_BREAKPOINTS = [(0, "-narrow"), (NARROW, "-wide")]
    # Gaps between panels from 34 rows: with them, 32 and 33 ran a row
    # or two off the bottom on wide terminals.
    VERTICAL_BREAKPOINTS = [(0, "-short"), (34, "-tall")]
    CSS = """
    /* The panels' frame. First, so that a rule below can change it. */
    #server, #machine, #models, #speed, #activity, #stats, #bench-pick,
    #bench-out, #bench-log {
        border: round $secondary; border-title-color: $primary;
    }
    Screen { background: $background; }
    #next {
        height: auto; margin: 1 1 0 1; padding: 0 1;
        border: round $primary; background: $primary 12%;
        display: none;
    }
    #next.shown { display: block; }
    #top { height: auto; }
    #server, #machine {
        height: auto; padding: 0 1; margin: 1 0 0 1;
    }
    #server { width: 3fr; }
    /* Whole margins only: margin-right alone zeroes the other sides. */
    #machine { width: 2fr; margin: 1 1 0 1; }
    #models {
        height: auto; max-height: 9; margin: 1 1 0 1;
    }
    #models:focus { border: round $primary; }
    #speed { height: auto; padding: 0 1; margin: 1 1 0 1; }
    #bottom { height: 1fr; min-height: 6; }
    #activity { width: 1fr; height: 1fr; margin: 1 1 0 1; }
    #log { height: 1fr; background: $surface; overflow-x: hidden; }
    #live { height: 1; color: $text-muted; }
    /* The dashboard, while a model serves: Activity holds the server's
       log and Run statistics, a panel of its own beside it, the
       numbers; on a narrow terminal, one of the two. Half each. The log
       says what happened to the server and the numbers say what its
       requests cost, neither repeating the other. */
    #srv { display: none; height: 1fr; }
    #srvlog { height: 1fr; background: $surface; overflow-x: hidden; }
    #srvlive { height: 1; color: $text-muted; }
    #stats {
        display: none; width: 1fr; height: 1fr; padding: 0 1;
        margin: 1 1 0 0;
    }
    #bottom.-dash #srv, #bottom.-dash #stats { display: block; }
    #bottom.-dash #log, #bottom.-dash #live { display: none; }
    #bottom.-stats #activity { display: none; }
    /* Whole margins only: margin-left alone zeroes the other sides. */
    #bottom.-stats #stats { margin: 1 1 0 1; }
    #bottom.-srvlog #stats { display: none; }
    Screen.-narrow #machine { display: none; }
    Screen.-narrow #server { margin: 1 1 0 1; }
    /* 24 rows has no room for gaps between panels. */
    Screen.-short #next, Screen.-short #machine, Screen.-short #models,
    Screen.-short #activity, Screen.-short #bench-pick,
    Screen.-short #bench-out, Screen.-short #bench-log,
    Screen.-short #bottom.-stats #stats { margin: 0 1; }
    Screen.-short #stats { margin: 0 1 0 0; }
    Screen.-short #server { margin: 0 0 0 1; }
    Screen.-short.-narrow #server { margin: 0 1; }
    Screen.-short #step, Screen.-short #progress { margin: 0 2; }
    Screen.-short #bottom { min-height: 4; }

    #bench { height: 1fr; scrollbar-size-vertical: 1; }
    #bench-intro { margin: 1 2 0 2; color: $text-muted; }
    #bench-pick, #bench-out {
        height: auto; margin: 1 1 0 1;
    }
    #setups { height: auto; max-height: 10; border: none; }
    #bench-depth { color: $text-muted; padding: 0 1; }
    #results { height: auto; max-height: 10; }
    #results.empty { display: none; }
    #verdict { padding: 0 1; height: auto; }
    #progress { display: none; margin: 1 2 0 2; }
    #progress.running { display: block; }
    #progress Bar > .bar--bar, #progress Bar > .bar--indeterminate {
        color: $primary;
    }
    #step { margin: 1 2 0 2; height: auto; color: $accent; }
    RichLog {
        scrollbar-background: $surface; scrollbar-color: $secondary;
        scrollbar-color-hover: $primary; scrollbar-color-active: $primary;
    }
    #bench-log {
        height: 1fr; min-height: 4; margin: 1 1 0 1;
        background: $surface;
    }
    """

    BINDINGS = [
        Binding("n", "next_step", "Next step"),
        Binding("s", "start", "Start"),
        # Not on the footer, which is full at 120 columns: the Models
        # panel's own title names it.
        Binding("f", "set_default", "Make default", show=False),
        Binding("x", "stop", "Stop"),
        # d and D share a place on the footer: Download while the chosen
        # model is not on disk, Delete while it has files (both, for a
        # download that stopped partway).
        Binding("d", "download", "Download"),
        Binding("D,delete", "delete_model", "Delete"),
        Binding("b", "benchmark", "Benchmark"),
        Binding("k", "copy('key')", "Copy key"),
        Binding("u", "copy('url')", "Copy URL", show=False),
        Binding("t", "copy('tunnel')", "Copy tunnel", show=False),
        Binding("m", "toggle_mtp", "MTP on/off", show=False),
        Binding("l", "toggle_local", "Tunnel on/off", show=False),
        # On the footer: a user of OpenCode or pi never sees Cursor's
        # name and would not think to open help for these.
        Binding("o", "simple('opencode')", "OpenCode"),
        Binding("p", "simple('pi')", "pi"),
        Binding("C", "simple('cursor')", "Cursor"),
        Binding("i", "simple('setup')", "Setup", show=False),
        Binding("h", "simple('doctor')", "Doctor", show=False),
        Binding("j", "toggle_feature('judge')", "Judge on/off", show=False),
        Binding("w", "toggle_feature('optimize')", "Optimizer on/off",
                show=False),
        Binding("g", "simple('update')", "Upgrade llama.cpp", show=False),
        Binding("U", "simple('self-update')", "Update kiln", show=False),
        Binding("R", "simple('key-rotate')", "Rotate key", show=False),
        Binding("c", "cancel_job", "Cancel", show=False),
        Binding("r", "refresh", "Refresh", show=False),
        # While a model serves; Activity's bottom edge names them.
        Binding("a", "activity_view", "Activity view", show=False),
        Binding("v", "raw_log", "Raw log", show=False),
        Binding("e", "explain", "Explain", show=False),
        Binding("question_mark", "help", "Help"),
        Binding("q", "quit", "Quit"),
    ]

    def __init__(self, ctl=None):
        super().__init__()
        self.ctl = ctl or control.Control()
        self.status = None
        self.no_mtp = False
        # Tunnel or not, until l is pressed: on when Cursor is on this
        # machine (it is the one client that needs a public URL), off
        # otherwise, so an OpenCode or pi user does not publish a model
        # they only use locally. See follow_cursor().
        self.local = False
        self._local_chosen = False
        # KILN_NO_TUNNEL in this shell reaches every start, so the board
        # must not promise a tunnel, and l cannot turn one on.
        self.no_tunnel_env = bool(os.environ.get("KILN_NO_TUNNEL"))
        if self.no_tunnel_env:
            self.local = self._local_chosen = True
        self.preferred = ""
        self.preferred_quant = None
        self._prefs_applied = False
        self._refreshing = False
        # D is finding a model's other names (hard links).
        self._looking = False
        self.row_ids = []
        self._rows_sig = None
        self.job_id = None
        # Switch jobs already asked to cancel themselves (c, once).
        self.switch_cancels = set()
        self.job_offset = 0
        self.partial = ""
        self.job_reported = True    # its end has been said (finished)
        self.narrow = False
        self.term_width = 120
        self._models_rows = MODELS_ROWS
        self._speed_brief = False
        self._jobs_stopped = False
        self._jobs_lock = threading.Lock()
        self._close_hook = None
        # The job's title and state, for Activity's edges.
        self.job_title = ""
        self.job_state = ""
        # The dashboard (see Watch). activity: the view asked for, None
        # for the first one there is; shown: the one on screen.
        self.watch = None
        self.usage = None
        self.gpu = None
        self.gpu_gone = False
        self.raw_log = False
        self.activity = None
        self.shown = "job"
        self._serving = False
        self._reading = False
        self._gpu_busy = False
        self._usage_said = set()
        self._feed_timed = False    # the readable log has its times

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static(id="next")
        with Horizontal(id="top"):
            yield ServerPanel(plain("Reading this machine..."), id="server")
            yield Static(id="machine")
        yield ModelTable(id="models", cursor_type="row")
        yield Static(id="speed")
        with Bottom(id="bottom"):
            with Vertical(id="activity"):
                yield log_view(id="log", max_lines=5000)
                yield Static(id="live")
                with Vertical(id="srv"):
                    yield log_view(id="srvlog", max_lines=LOG_TAIL)
                    yield Static(id="srvlive")
            yield Static(id="stats")
        yield Footer()

    def on_mount(self):
        self.register_theme(KILN_THEME)
        self.theme = "kiln"
        self.query_one("#server").border_title = "Server"
        self.query_one("#machine").border_title = "This machine"
        self.query_one("#models").border_title = (
            "Models  \u00b7  f makes one your default")
        self.query_one("#speed").border_title = "Estimated speed"
        self.query_one("#activity").border_title = "Activity"
        self.query_one("#stats").border_title = "Run statistics"
        self.term_width = self.size.width
        self.narrow = self.term_width < NARROW
        self.query_one("#models", DataTable).focus()
        say(self.query_one("#log", RichLog),
            "Output from each action appears here. Press ? for every key.")
        # Closing the terminal, or a kill, must not leave a download or a
        # setup running where nobody can see it or cancel it.
        if control.WINDOWS:
            self._close_hook = console_close_hook(self.stop_jobs)
        else:
            loop = asyncio.get_running_loop()
            # The terminal has gone (SIGHUP), or something asked for a
            # stop (SIGTERM). Leave the way q does, so nothing is left
            # running.
            for sig in (signal.SIGHUP, signal.SIGTERM):
                loop.add_signal_handler(sig, self.quit_now)
        self.refresh_status()
        self.set_interval(POLL_STATUS, self.refresh_status)
        self.set_interval(POLL_JOB, self.poll_job)
        # The log is read whatever is on screen: requests served while
        # no kiln tui was open count towards all time once one is.
        self.watch = Watch(SERVER_LOG, USAGE_FILE)
        self.poll_usage()
        self.set_interval(POLL_LOG, self.poll_usage)
        self.set_interval(POLL_GPU, self.poll_gpu)

    def notify(self, message, **kw):
        """Never markup, whoever asks (a Screen passes markup=True): a
        notice can hold a path, and one with [/x] in it ended the app."""
        super().notify(message, **dict(kw, markup=False))

    # ---- state ------------------------------------------------

    @work(thread=True, group="status")
    def refresh_status(self):
        if self._refreshing:
            return
        self._refreshing = True
        try:
            s = self.ctl.status()
            s["benchmark"] = bench.load()
        except Exception as e:  # keep the app alive; say what broke
            self.call_from_thread(self.notify, "Could not read status: %s"
                                  % e, severity="error", markup=False)
            return
        finally:
            self._refreshing = False
        self.call_from_thread(self.show_status, s)

    def is_busy(self):
        if self.status and self.status.get("busy"):
            return True
        job = self.ctl.jobs.get(self.job_id) if self.job_id else None
        return bool(job and job.running and job.action != "start")

    def selected(self):
        table = self.query_one("#models", DataTable)
        if not self.status or not self.row_ids or table.cursor_row is None:
            return None
        mid = self.row_ids[min(table.cursor_row, len(self.row_ids) - 1)]
        model = next((m for m in self.status["models"] if m["id"] == mid), None)
        return self.configured(model)

    def configured(self, model):
        if model and self.preferred == model["id"]:
            return at_quant(model, self.preferred_quant) or model
        return model

    def prefer(self, variant, no_mtp, quant=None):
        self.preferred = variant
        self.preferred_quant = quant
        self.no_mtp = no_mtp
        if variant in self.row_ids:
            self.query_one("#models", DataTable).move_cursor(
                row=self.row_ids.index(variant))

    @staticmethod
    def default_setup(s):
        """The setup taken from the benchmark (Use selected), while it
        is for the user's default model and that model is on disk: the
        quant and draft model to start it with. None otherwise. The
        default is the one choice; this is a detail of it, so a pick
        for some other model marks no row and starts nothing."""
        chosen = (s.get("benchmark") or {}).get("chosen")
        if (chosen and chosen.get("variant") == s.get("default_model")
                and any(m["quant"] for m in s["models"]
                        if m["id"] == chosen["variant"])):
            return chosen
        return None

    def show_status(self, s):
        # The worker that read this can finish after quitting has begun
        # taking the widgets down. A status with nowhere to go is dropped.
        try:
            self.query_one("#next", Static)
        except NoMatches:
            return
        first = self.status is None
        self.status = s
        if not self._prefs_applied:
            self._prefs_applied = True
            chosen = self.default_setup(s)
            if chosen:
                self.preferred = chosen["variant"]
                self.preferred_quant = chosen.get("quant")
                self.no_mtp = bool(chosen.get("no_mtp"))
            else:
                self.preferred = s["start_default"]
        kiln = s["kiln"]
        self.sub_title = (kiln["version"] or "") + (
            "  ·  %s available, U to update" % kiln["update"]
            if kiln["update"] else "")
        self.follow_cursor(s)
        self.show_next(s)
        self.show_models(s, first)
        self.show_speed(s)
        self.show_server(s)
        self.show_machine(s)
        # A model has come up: the dashboard, unless a download or the
        # like is running, whose log stays until it is done.
        serving = s["server"]["state"] == "ready"
        if serving and not self._serving:
            job = self.ctl.jobs.get(self.job_id) if self.job_id else None
            if not (job and job.running and job.action != "start"):
                self.activity = None
        self._serving = serving
        self.show_activity()
        self.show_stats()
        self.refresh_bindings()
        # Whatever changed above may change what Models can have.
        self.call_after_refresh(self.fit_models)

    def show_next(self, s):
        box = self.query_one("#next", Static)
        n = s["next"]
        box.set_class(bool(n), "shown")
        if n:
            box.update(plain("Next:  %s    press n" % n["text"]))

    def show_models(self, s, first):
        live = s["server"]["alias"] if s["server"]["state"] == "ready" else ""
        # ◆ is the user's default (f, kiln default, or Use selected in
        # the benchmark), and nothing else draws it: undo one and the
        # mark goes.
        own = s.get("default_model")
        rows = []
        # What this machine runs first, the smartest of those at the
        # top (control.ranked), so the first row is the best model the
        # card can run and an abliterated build sits under its base.
        # The cursor still starts on the model kiln start would run,
        # which is how a model already on disk is found: a simulated
        # user once scrolled nine rows down a six-row list to reach
        # the one she had.
        for m in control.ranked(s["models"]):
            m = self.configured(m)
            marks = []
            if live and live == m["alias"]:
                marks.append("●")
            if own == m["id"]:
                marks.append("◆")
            if m["recommended"]:
                marks.append("★")
            if m["quant"]:
                disk = m["quant"]
                ctx = kctx(m["ctx"])
                if m["has_mtp_head"] and m["ctx_no_mtp"]:
                    ctx += " / %s without %s" % (kctx(m["ctx_no_mtp"]),
                                                 m.get("draft", "MTP"))
            else:
                # Files but no quant to start: a split quant that
                # stopped between parts, or a head or projector left
                # without its weights. D clears them.
                disk = "partial" if m.get("disk") else "no"
                if m["get"]:
                    ctx = "%s, ~%s GB" % (kctx(m["get"]["ctx"]),
                                          m["get"]["gb"])
                else:
                    ctx = ("does not fit" if s["machine"]["vram_mib"]
                           else "-")
            # Each note, and whether the row says it in no other way.
            notes = []
            if m["uncensored"]:
                notes.append(("abliterated",
                              "abliterated" not in m["label"].lower()))
            if m["third_party"]:
                # Its label says distill; Intelligence has to fit.
                notes.append(("third-party", True))
            if not m["vision"]:
                notes.append(("text only", True))
            # "unrated" is why a model sits under ones it may well be
            # better than: nobody has scored it.
            # Said of a model still to download as well: it can be the
            # top row, and this install cannot start it as it is.
            if (m["quant"] or m["get"]) and control.too_old(s["llama"], m):
                notes.append(("needs llama.cpp b%d+" % m["min_build"], True))
            if not m["quant"] and m["get"]:
                if m["get"].get("below_min"):
                    notes.append(("short window", True))
                if m["get"].get("below_quality"):
                    notes.append(("low-bit quant", True))
            if m["recommended"]:
                notes.append(("best fit", False))       # its star says so
            if own == m["id"]:
                notes.append(("your default", False))   # and its diamond
            cells = (" ".join(marks), m["label"], disk, ctx,
                     intelligence_cell(m),
                     ", ".join(n for n, _ in notes),
                     ", ".join(n for n, only in notes if only))
            rows.append((m["id"], cells))
        cols = model_columns([c for _, c in rows], self.term_width,
                             self.narrow)
        rows = [(mid, tuple(c[i] for i in cols)) for mid, c in rows]
        sig = repr((cols, rows))
        if sig == self._rows_sig:
            return
        self._rows_sig = sig
        table = self.query_one("#models", DataTable)
        keep = self.row_ids[table.cursor_row] if (
            self.row_ids and table.cursor_row is not None
            and table.cursor_row < len(self.row_ids)) else None
        table.clear(columns=True)
        table.add_columns(*[MODEL_COLUMNS[i] for i in cols])
        # The border's corners and a cell each side of the text.
        table.border_subtitle = models_note(
            bool(s["machine"]["vram_mib"]), 4 in cols, self.term_width - 8)
        self.row_ids = []
        for mid, cells in rows:
            table.add_row(*[cell(c) for c in cells], key=mid)
            self.row_ids.append(mid)
        target = self.preferred if first else keep
        if target in self.row_ids:
            table.move_cursor(row=self.row_ids.index(target))

    def show_speed(self, s):
        title, text, when = speed_view(self.selected(), s, self._speed_brief)
        box = self.query_one("#speed", Static)
        box.border_title = Text(title)
        box.border_subtitle = when
        box.update(plain(text))

    def bottom_floor(self):
        """The rows Activity keeps before Models gives any up: its
        min-height, and while a model serves, room for DASH_LINES of Run
        statistics inside the panel's border (and its gap above, but in
        a short terminal). Past MODELS_MIN the panel is what gives way."""
        act = self.query_one("#bottom")
        floor = act.styles.min_height
        rows = int(floor.value if floor else 0)
        if self.shown in DASH_VIEWS:
            gap = 0 if act.screen.has_class("-short") else 1
            rows = max(rows, DASH_LINES + 2 + gap)
        return rows

    def fit_models(self):
        """Size the Models list to what the terminal can spare, so that
        Estimated speed and Activity keep their rows. Activity gives up
        its rows first, down to its min-height, then Models, down to
        MODELS_MIN. Whatever the list's height when it is asked, the
        answer is the same, so it settles in one step."""
        try:
            table = self.query_one("#models", DataTable)
            act = self.query_one("#bottom")
        except NoMatches:   # quitting
            return
        if not act.outer_size.height:
            return          # not laid out yet
        # While a model serves, the fidelity lines go before Run statistics
        # loses any of its own: worked out for the whole panel, whatever
        # is on screen, so that this settles in one step too.
        speed = self.query_one("#speed")
        width = speed.content_size.width
        brief = False
        if self.shown in DASH_VIEWS and self.status and width:
            text = speed_view(self.selected(), self.status)[1]
            whole = len(plain(text).wrap(width)) + 2        # and its border
            brief = (whole + MODELS_MIN + self.bottom_floor() >
                     speed.outer_size.height + table.outer_size.height
                     + act.outer_size.height - act.screen.max_scroll_y)
        if brief != self._speed_brief:
            self._speed_brief = brief
            # Later, not now: new text given to the panel while Textual is
            # still laying a resize out can keep the old text's height.
            self.call_later(self.show_speed, self.status)
            self.call_after_refresh(self.fit_models)
            return
        # Rows Activity has above its floor, less any that run off the
        # bottom of the screen: what Models may take, or must give back.
        spare = (act.outer_size.height - self.bottom_floor()
                 - act.screen.max_scroll_y)
        rows = max(MODELS_MIN,
                   min(MODELS_ROWS, table.outer_size.height + spare))
        if rows != self._models_rows:
            self._models_rows = rows
            table.styles.max_height = rows

    def show_server(self, s):
        srv = s["server"]
        theme = self.current_theme
        color = {"warning": theme.warning or "yellow",
                 "success": theme.success or "green",
                 "error": theme.error or "red"}
        label, style = SERVER_STATES.get(srv["state"], (srv["state"], ""))
        head = Text(label, style=color.get(style, "dim"))
        width = self.server_width()
        if srv["state"] == "ready" and srv["alias"]:
            # One line: what does not fit goes, the last first. A word
            # wrapped alone under the panel's edge said nothing.
            said = [srv["alias"], "%s context" % kctx(srv["ctx"])]
            if srv.get("slots", 1) > 1:
                said.append("%d slots" % srv["slots"])
            if srv["vision"]:
                said.append("vision")
            room = width - len(label) - 2 if width else None
            while (room is not None and len(said) > 1
                   and len("  ·  ".join(said)) > room):
                said.pop()
            head.append("  " + "  ·  ".join(said))
        # Off (kiln disable tunnel), the tunnel has no rows and no keys.
        has_tunnel = self.on("tunnel")
        tunnel = srv["tunnel"] or srv.get("tunnel_error") or (
            "cloudflared not installed, so no public URL"
            if not s["cloudflared"] else
            "none" if srv["state"] != "stopped" else
            "off for the next start" if self.local else "opens with the server")
        key = s["key"]["masked"] or "made on the first start"
        m = self.selected()
        switching = self.switching_to(m)
        start = "-"
        if m and m["quant"]:
            draft = m.get("draft", "MTP")
            mtp = ("no %s" % m.get("draft_noun", "MTP head")
                   if not m["has_mtp_head"] else
                   "%s off" % draft if self.no_mtp else "%s on" % draft)
            start = "%s %s  ·  %s" % (m["label"], m["quant"], mtp)
            # As many as kiln slots allows and its window has room for.
            if m.get("slots", 1) > 1:
                start += "  ·  %d slots" % m["slots"]
            if has_tunnel:
                public = bool(srv["tunnel"]) if switching and not self._local_chosen else not self.local
                tunnel_said = "tunnel %s" % ("on" if public else "off")
                # On a line of its own when the row is too long for the
                # value column (the panel less the labels and the hint),
                # rather than broken wherever the panel's edge falls.
                room = (width - SERVER_LABELS - len("   m/l")
                        if width else None)
                one_line = start + "  ·  " + tunnel_said
                if room is not None and len(one_line) > room:
                    start += "\n" + tunnel_said
                else:
                    start = one_line
        rows = []
        for name, value, hint in (
                ("URL", srv["local_url"], "u copy"),
                ("Tunnel", tunnel, "t copy" if srv["tunnel"] else ""),
                ("Key", key, "k copy" if s["key"]["present"] else ""),
                ("Judge", judge_line(srv), ""),
                ("Switch" if switching else "Start", start, "m/l" if has_tunnel else "m")):
            if name == "Tunnel" and not has_tunnel:
                continue
            if name == "Judge" and not value:
                continue
            value = Text(value)
            if hint:
                value.append("   " + hint, style="dim")
            rows.append((name, value))
        clients = self.clients_line(s, color)
        if clients is not None:
            rows.append(("Clients", clients))
        if self.narrow:
            rows.append(("Machine", self.machine_line(s)))
        parts = [head, facts(rows)]
        if srv["state"] == "ready" and srv["auth"] is False:
            parts.append(Text("The server holds an older key. Restart it to "
                              "load the current one.", style=color["warning"]))
        if srv.get("shadowed"):
            text = SHADOWED.get(self.ctl.plat, SHADOWED["other"])
            parts.append(Text(text % (srv["port"], srv["port"]),
                              style=color["error"]))
        self.query_one("#server", Static).update(Group(*parts))

    def server_width(self):
        """The Server panel's text width once it is laid out, else None:
        before that its lines are not fitted to it."""
        try:
            return self.query_one("#server", Static).content_size.width or None
        except NoMatches:
            return None

    def on(self, name):
        """Whether feature name is on, as the last status read it. Before
        the first read, or from a kiln without switches, it is."""
        return ((self.status or {}).get("switches") or {}).get(name, True)

    def clients_line(self, s, color):
        """One line on the coding tools found here: which are wired to
        kiln, and whether each starts on the model being served. None
        when none of them is on this machine."""
        clients = s.get("clients") or {}
        srv = s["server"]
        live = srv["alias"] if srv["state"] == "ready" else ""
        line = Text()
        # In the registry's order; a client that is off is not here at all.
        for cid, c in clients.items():
            if not c["here"]:
                continue
            if len(line):
                line.append("  ·  ")
            line.append(c["label"] + " ")
            if not c["wired"]:
                line.append("not connected, %s" % c["key"], style="dim")
            elif c.get("waiting"):
                line.append("quit Cursor to finish", style=color["warning"])
            elif not live or cid == "cursor":
                line.append("✓", style=color["success"])
            elif c["starts_on"] == "kiln/" + live:
                line.append("✓ " + live, style=color["success"])
            else:
                # kiln start moves it; this one was started outside kiln,
                # or by a kiln without that.
                line.append("starts on %s, %s to fix"
                            % (c["starts_on"] or "its own default",
                               c["key"]),
                            style=color["warning"])
        return line if len(line) else None

    def machine_line(self, s):
        """The machine panel in one line, for a narrow terminal."""
        mc, ll = s["machine"], s["llama"]
        out = ["%s  ·  %s" % (mc["gpu"], gib(mc["vram_mib"]))
               if mc["gpu"] else "GPU not detected"]
        out.append("llama.cpp %s" % (ll["build"] or "?")
                   if ll["installed"] else "llama.cpp not installed")
        return "  ·  ".join(out)

    def show_machine(self, s):
        mc, ll, rec = s["machine"], s["llama"], s["recommend"]
        gpu = ("%s  ·  %s" % (mc["gpu"], gib(mc["vram_mib"]))
               if mc["gpu"] else "not detected")
        rows = [("GPU", gpu), ("Profile", mc["tier"] or "unknown")]
        if rec:
            rows.append(("", "runs %s %s at %s" % (rec["label"], rec["quant"],
                                                   kctx(rec["ctx"]))))
        if ll["installed"]:
            llama = "build %s  ·  MTP %s" % (
                ll["build"] or "?",
                "available" if ll["mtp"] else "unavailable, needs b9180+")
        else:
            llama = "not installed  (i to install)"
        rows.append(("llama", llama))
        if self.on("tunnel"):
            rows.append(("Tunnel", "cloudflared installed" if s["cloudflared"]
                         else "cloudflared missing, no public URL"))
        rows += [
            ("CPU/RAM", "%s cores  ·  %s" % (mc["cores"], gib(mc["ram_mib"]))),
            ("Disk", "%s GB free" % s["disk_free_gb"]),
        ]
        self.query_one("#machine", Static).update(facts(rows))

    def on_resize(self, event):
        # event.size: self.size has not caught up yet.
        narrow = event.size.width < NARROW
        was, self.term_width = self.term_width, event.size.width
        if narrow != self.narrow:
            self.narrow = narrow
            if self.status:
                self.show_models(self.status, False)
                self.show_server(self.status)
                self.show_activity()
        elif was != self.term_width and self.status:
            # Its columns are fitted to the width (model_columns).
            self.show_models(self.status, False)
        self.set_timer(RESIZE_SETTLE, self.fit_models)

    def on_data_table_row_highlighted(self, event):
        if self.status and event.data_table.id == "models":
            self.show_server(self.status)
            self.show_speed(self.status)
            self.refresh_bindings()     # Download and Delete follow the row

    # ---- jobs -------------------------------------------------

    def run_request(self, req):
        try:
            job = self.ctl.run(req)
        except control.Busy as e:
            self.notify("Wait for “%s” to finish first."
                        % e.job.title, severity="warning")
            return None
        except ValueError as e:
            self.notify(str(e), severity="error")
            return None
        self.attach(job)
        self.refresh_status()
        return job

    def attach(self, job):
        self.job_id = job.id
        self.job_offset = 0
        self.partial = ""
        self.job_reported = False
        self.query_one("#log", RichLog).clear()
        self.query_one("#live", Static).update("")
        self.job_title, self.job_state = job.title, "running"
        # Its output takes Activity, a start's included, until the
        # server it starts is serving (show_status).
        self.activity = "job"
        self.show_activity()
        self.refresh_bindings()

    def poll_job(self):
        # Every 0.4 s, so it can fire while quitting takes the widgets
        # down: then there is nowhere to show the output.
        try:
            live = self.query_one("#live", Static)
            log = self.query_one("#log", RichLog)
        except NoMatches:
            return
        job = self.ctl.jobs.get(self.job_id) if self.job_id else None
        if job is None:
            return
        v = job.view(self.job_offset)
        if v["truncated"]:
            say(log, "[earlier output trimmed]")
        if v["text"]:
            lines = (self.partial + v["text"]).split("\n")
            self.partial = latest_redraw(lines.pop())
            key = server.read_key()
            for line in lines:
                say(log, visible(redact(line, key)))
            live.update(plain(visible(redact(self.partial, key))))
        self.job_offset = v["offset"]
        if v["running"]:
            state = ("serving" if job.action == "start" and self.status and
                     self.status["server"]["state"] == "ready" else "running")
        else:
            state = ("cancelled" if v["cancelled"] else
                     "done" if v["code"] == 0 else
                     "failed, exit %s" % v["code"])
        if state != self.job_state:
            self.job_state = state
            self.label_activity()
        # Also for one that was over before it was ever seen running, as
        # when kiln could not be started at all.
        if not v["running"] and not self.job_reported:
            self.job_reported = True
            self.finished(v)

    def finished(self, v):
        # Done while a model serves: back to the dashboard (a shows the
        # output again). Failed or cancelled: the output stays, as the
        # notice below says.
        if v["code"] == 0 and not v["cancelled"] and v["action"] != "doctor":
            self.activity = None
            self.show_activity()
        self.refresh_bindings()
        self.refresh_status()
        if v["cancelled"]:
            self.notify("Cancelled: " + v["title"])
        elif v["action"] == "doctor":
            self.notify("Doctor finished. See Activity for the report.")
        elif v["code"] == 0:
            if v["action"] == "self-update":
                self.notify("kiln is updated. Quit and run kiln tui again "
                            "to load the new version.", timeout=15)
            else:
                self.notify("Done: " + v["title"])
        else:
            self.notify("%s failed (exit %s). The output is under Activity."
                        % (v["title"], v["code"]), severity="error",
                        timeout=10)

    # ---- the dashboard ----------------------------------------

    def activity_views(self):
        """What a cycles through while a model serves, the dashboard
        first; nothing when none serves, and Activity is the job's log."""
        s = self.status
        if not s or s["server"]["state"] != "ready":
            return []
        views = ["stats", "srvlog"] if self.narrow else ["dash"]
        if self.job_id and self.job_id in self.ctl.jobs:
            views.append("job")
        return views

    def show_activity(self):
        """Lay the bottom row out for the view asked for, or the nearest
        one there is: the job's log, the dashboard's two panels, or on a
        narrow terminal its numbers or its log."""
        try:
            box = self.query_one("#bottom")
        except NoMatches:
            return
        views = self.activity_views()
        want = self.activity
        if want == "dash" and self.narrow:
            want = "stats"
        elif want in ("stats", "srvlog") and not self.narrow:
            want = "dash"
        shown = want if want in views else (views[0] if views else "job")
        changed = shown != self.shown
        self.shown = shown
        box.set_class(shown in DASH_VIEWS, "-dash")
        box.set_class(shown == "stats", "-stats")
        box.set_class(shown == "srvlog", "-srvlog")
        self.label_activity()
        if changed:
            self.show_stats()
            # Again once laid out: a pane that was hidden had no height
            # to fit its lines to. The dashboard keeps more rows than a
            # job's log does (bottom_floor), so Models is sized again.
            self.call_after_refresh(self.fit_models)
            self.call_after_refresh(self.show_stats)
            self.refresh_bindings()

    def label_activity(self):
        """Activity's edges: what it shows on top, its state and the
        keys that change it underneath. Run statistics has the same
        underneath when it is shown alone, and beside Activity says
        what its numbers are of."""
        try:
            box = self.query_one("#activity")
            stats = self.query_one("#stats")
        except NoMatches:
            return
        views = self.activity_views()
        hints = []
        if len(views) > 1 and self.shown in views:
            nxt = views[(views.index(self.shown) + 1) % len(views)]
            hints.append("a " + VIEW_NAMES[nxt])
        if self.shown in ("dash", "srvlog"):
            hints.append("v " + ("readable log" if self.raw_log else "raw log"))
        if self.shown in DASH_VIEWS:
            box.border_title = Text("Activity  ·  " + self.serving_label())
            state = "serving"
        else:
            box.border_title = Text("Activity  ·  " + self.job_title
                                    if self.job_title else "Activity")
            state = self.job_state
        under = Text("  ·  ".join([x for x in [state] + hints if x]))
        box.border_subtitle = under
        stats.border_subtitle = under if self.shown == "stats" else STATS_NOTE

    def serving_label(self):
        """What serves, for Activity's title: "Qwen4-35B-A3B Q4_K", or
        the label alone when the server's file does not say its quant."""
        srv = self.status["server"]
        m = next((x for x in self.status["models"]
                  if srv["alias"] and x["alias"] == srv["alias"]), None)
        label = m["label"] if m else srv["alias"] or "the model"
        quant = srv.get("quant")
        return "%s %s" % (label, quant) if m and quant else label

    def poll_usage(self):
        if self._reading or self.watch is None:
            return
        self._reading = True
        self.read_usage()

    @work(thread=True, group="usage", exit_on_error=False)
    def read_usage(self):
        """What the server wrote since the last poll, all of it: a long
        log is caught up on here, a few chunks per screen update."""
        try:
            more = True
            while more and not self.watch.stopped:
                got = {"added": 0, "again": False,
                       "raw": deque(maxlen=LOG_TAIL), "n_raw": 0}
                for _ in range(CHUNKS_PER_UPDATE):
                    added, again, raw, more = self.watch.step()
                    # A line counted again is one on screen only if it
                    # was there before this update began.
                    got["again"] = got["again"] or (again and not got["added"])
                    got["added"] += added
                    got["raw"].extend(raw)
                    got["n_raw"] += len(raw)
                    if not more:
                        break
                got["snap"] = self.watch.snapshot()
                got["feed"], got["timed"] = self.watch.feed()
                got["notes"] = self.watch.notes()
                try:
                    self.call_from_thread(self.show_usage, got)
                except RuntimeError:     # the app has gone
                    return
        finally:
            self._reading = False

    def show_usage(self, got):
        try:
            log = self.query_one("#srvlog", RichLog)
        except NoMatches:
            return      # quitting
        self.usage = got["snap"]
        if self.raw_log:
            new = got["raw"]
            if got["n_raw"] > len(new):
                log.clear()     # more than the log keeps: the last of it
        else:
            # The readable log is written again from its first line when
            # one already on screen has changed: counted once more, or
            # given its time of day now that the run's start is known.
            feed, timed = got["feed"], got["timed"]
            new = feed[len(feed) - got["added"]:] if got["added"] else []
            if (got["again"] or got["added"] > len(feed)
                    or (timed and not self._feed_timed and feed)):
                log.clear()
                new = feed
            self._feed_timed = timed
        key = server.read_key() if new else ""
        for line in new:
            say(log, redact(line, key))
        self.show_stats()
        if (self.on("optimize") and not os.environ.get("KILN_NO_OPTIMIZE")
                and ((self.status or {}).get("server") or {}).get("state") == "ready"
                and usage.memory_slowdown(self.usage["session"], self.gpu)):
            got["notes"].append(
                "Generation slowed to under a quarter of its earlier speed. "
                "VRAM is nearly full. Close other GPU apps or restart with a smaller quant.")
        for note in got["notes"]:
            if note not in self._usage_said:
                self._usage_said.add(note)
                self.notify(note, severity="warning", timeout=10,
                            markup=False)

    def show_stats(self):
        if self.usage is None or self.shown not in DASH_VIEWS:
            return
        try:
            stats = self.query_one("#stats", Static)
            live = self.query_one("#srvlive", Static)
        except NoMatches:
            return
        srv = (self.status or {}).get("server") or {}
        # Before its first layout it has no size: show every line, whole.
        rows = stats.content_size.height or None
        width = stats.content_size.width or None
        stats.update(Group(*stats_view(
            self.usage, self.gpu, srv.get("ctx") or 0, rows=rows,
            draft=self.draft_name(), width=width,
            slots=srv.get("slots", 1),
            suggest=srv.get("slots_suggested", 1),
            window=window_parts(srv))))
        # The running request's line belongs to the log shown alone, on
        # a narrow terminal. Beside the numbers it would say what their
        # first line says.
        text = live_text(self.usage) if self.shown == "srvlog" else ""
        live.update(plain(text))
        # Idle, the log gets the row back.
        live.display = bool(text)

    def poll_gpu(self):
        if (self._gpu_busy or self.gpu_gone or GPU_NOW is None
                or self.shown not in ("dash", "stats")):
            return
        self._gpu_busy = True
        self.read_gpu()

    @work(thread=True, group="gpu", exit_on_error=False)
    def read_gpu(self):
        try:
            got = GPU_NOW()
        except Exception:
            got = {}
        try:
            self.call_from_thread(self.show_gpu, got)
        except RuntimeError:
            pass
        finally:
            # A timer tick must not start another probe while the UI is
            # still processing "no nvidia-smi" from this one.
            self._gpu_busy = False

    def show_gpu(self, got):
        # None: no nvidia-smi here, so never ask again. {}: no answer
        # this time, so no line until there is one.
        if got is None:
            self.gpu_gone = True
        self.gpu = got or None
        self.show_stats()

    def action_activity_view(self):
        views = self.activity_views()
        if len(views) < 2:
            return
        now = self.shown if self.shown in views else views[0]
        self.activity = views[(views.index(now) + 1) % len(views)]
        self.show_activity()

    def action_raw_log(self):
        if self.watch is None:
            return
        self.raw_log = not self.raw_log
        log = self.query_one("#srvlog", RichLog)
        log.clear()
        key = server.read_key()
        if self.raw_log:
            lines = self.watch.lines()
        else:
            lines, self._feed_timed = self.watch.feed()
        for line in lines:
            say(log, redact(line, key))
        self.label_activity()

    # ---- actions ----------------------------------------------

    # App bindings stay live under every screen. These belong to the
    # main one: "s" on the benchmark screen must not start a model.
    MAIN_ONLY = {"next_step", "start", "set_default", "stop", "download",
                 "delete_model", "benchmark", "copy", "toggle_mtp",
                 "toggle_local", "toggle_feature", "simple",
                 "cancel_job", "refresh",
                 "activity_view", "raw_log", "explain"}

    def check_action(self, action, parameters):
        if action in self.MAIN_ONLY and len(self.screen_stack) > 1:
            return False
        s = self.status
        if s is None:
            return True if action in ("help", "quit", "refresh") else None
        # The keys of a feature that is off (features.py tui_keys).
        if ("%s:%s" % (action, parameters[0]) if parameters
                else action) in s.get("hidden_keys", ()):
            return False
        # The dashboard's keys, while there is something to switch.
        if action == "activity_view":
            return len(self.activity_views()) > 1
        if action == "raw_log":
            return self.shown in ("dash", "srvlog")
        busy = self.is_busy()
        if action == "download":
            m = self.selected()
            if m and m["quant"]:
                return False
            return None if busy else True
        if action == "delete_model":
            m = self.selected()
            if not (m and m.get("disk")):
                return False
            return None if busy else True
        if action in ("start", "next_step", "benchmark", "simple",
                      "toggle_feature"):
            return None if busy else True
        if action == "stop":
            return True if s["server"]["state"] != "stopped" else None
        if action == "cancel_job":
            job = self.ctl.jobs.get(self.job_id) if self.job_id else None
            return True if job and job.running else None
        return True

    def ask(self, heading, body, then, yes="Yes"):
        self.push_screen(Confirm(heading, body, yes),
                         lambda ok: ok and then())

    def action_next_step(self):
        n = self.status and self.status["next"]
        if not n:
            self.notify("Nothing to do: the server is up.")
        elif n["action"] == "start":
            # A quant chosen in the benchmark stays with its model.
            self.prefer(n["variant"], self.no_mtp,
                        self.preferred_quant if n["variant"] == self.preferred else None)
            self.start_model(n["variant"])
        elif n["action"] == "get":
            self.download(n.get("variant") or "")
        else:
            self.action_simple(n["action"])

    def action_start(self):
        m = self.selected()
        if not m:
            return
        if not m["quant"]:
            self.notify("%s is not downloaded. Press d to get it."
                        % m["label"], severity="warning")
            return
        self.start_model(m["id"])

    def action_set_default(self):
        """f: the chosen model becomes the one a start with none named
        runs. On the default itself, f takes the setting out."""
        m, s = self.selected(), self.status
        if not m or not s:
            return
        clear = s.get("default_model") == m["id"]
        try:
            self.ctl.set_default("" if clear else m["id"])
        except (OSError, ValueError) as e:
            self.notify("The default was not saved: %s" % e,
                        severity="error")
            return
        if clear:
            self.notify("No default model now. kiln start runs the first "
                        "model on disk in kiln's own order.")
        elif m["quant"]:
            self.notify("%s is your default: kiln start runs it when you "
                        "name no model." % m["label"])
        else:
            self.notify("%s is your default once it is downloaded (d). "
                        "Until then kiln start runs what is on disk."
                        % m["label"])
        # The mark moves now; the next status says what n would start.
        s["default_model"] = "" if clear else m["id"]
        if m["quant"] and not clear:
            # s starts the chosen row either way; this is for n and
            # for kiln start. A quant taken from the benchmark for
            # this model comes back with it, as when kiln tui opens.
            setup = self.default_setup(s) or {}
            self.preferred = m["id"]
            self.preferred_quant = setup.get("quant")
        self.show_models(s, False)
        self.refresh_status()

    def switching_to(self, m):
        """A different model or quant on a running server. An explicit
        request to open a new public URL still goes through Start."""
        if not m or not m["quant"] or not self.status or not self.on("switch"):
            return False
        srv = self.status["server"]
        if srv["state"] != "ready":
            return False
        if self._local_chosen and not self.local and not srv["tunnel"] and self.on("tunnel"):
            return False
        return srv["alias"] != m["alias"] or bool(
            srv.get("quant") and srv["quant"] != m["quant"])

    def start_model(self, variant, confirm=True):
        s = self.status
        m = self.configured(next(x for x in s["models"] if x["id"] == variant))
        no_mtp = self.no_mtp and m["has_mtp_head"]
        # With the tunnel off the start skips it itself, and says why.
        req = {"action": "start", "variant": variant, "no_mtp": no_mtp,
               "local": self.local and self.on("tunnel")}
        if m["quant"]:
            req["quant"] = m["quant"]
        if control.too_old(s["llama"], m):
            # Said before the confirm dialog: the start script refuses it
            # anyway, after the user has said yes to a start.
            self.notify("%s needs llama.cpp b%d or newer, and this is b%s. "
                        "Press g to upgrade it, then start again."
                        % (m["label"], m["min_build"],
                           s["llama"]["build"] or "?"),
                        severity="warning", timeout=12)
            return
        if confirm and self.switching_to(m):
            start_req = dict(req)
            req["action"] = "switch"
            req["local"] = self._local_chosen and self.local and self.on("tunnel")
            public = bool(s["server"]["tunnel"])
            parts = ["Wait for active replies, then replace %s. The API pauses while "
                     "the new model loads. If loading fails, kiln tries to restore "
                     "the previous model." % s["server"]["alias"]]
            if public and not req["local"] and self.on("tunnel"):
                parts.append("The public tunnel stays open at the same URL.")
            elif public:
                parts.append("The public tunnel will close.")
            else:
                parts.append("No public tunnel will open.")
            if m["uncensored"]:
                parts.append(UNCENSORED)
            if no_mtp:
                parts.append("The draft model will stay off for a larger window.")
            # The server can stop while the dialog is open: then it is a
            # start, which the busy check knows how to wait for.
            self.ask("Switch to %s %s?" % (m["label"], m["quant"]),
                     "\n\n".join(parts), yes="Switch",
                     then=lambda: self.run_request(
                         req if self.switching_to(m) else start_req))
            return
        if not confirm:
            self.run_request(req)
            return
        parts = self.start_notes(m, no_mtp)
        self.ask("Start %s %s?" % (m["label"], m["quant"]),
                 "\n\n".join(parts) or "Serves it to Cursor on this machine.",
                 lambda: self.first_start(m, req), yes="Start")

    def first_start(self, m, req):
        """Start, or, once per model, offer to benchmark it first when
        nothing has measured it on this machine. Yes measures that model
        alone, then starts it."""
        s = self.status
        n = sum(1 for x in bench.setups(s) if x.variant == m["id"] and x.quant == m["quant"])
        if (not OFFER_BENCH or not n or measured(m, s) or self.is_busy()
                or m["id"] in offered()):
            self.run_request(req)
            return
        self.push_screen(Confirm(
            "Benchmark %s before starting it?" % m["label"],
            "kiln has not timed it on this machine yet. A quick benchmark "
            "measures it%s with real requests, about %d min, then starts "
            "it. The numbers show in Estimated speed, under Models.\n\n"
            "Asked once per model. b benchmarks any time."
            % (" with and without its %s" % m.get("draft_noun", "MTP head")
               if n > 1 else "",
               bench.estimate_minutes(n, "quick")),
            yes="Benchmark first", no="Just start"),
            lambda ok: self.offer_answered(m["id"], req, ok))

    def offer_answered(self, variant, req, ok):
        remember_offer(variant)
        if ok:
            self.push_screen(BenchScreen(self.ctl, self.status, variant,
                                         only=variant, then_start=req))
        else:
            self.run_request(req)

    def start_notes(self, m, no_mtp):
        """What to say before starting m: shared by the Start key and the
        benchmark's "use this setup", so neither skips a warning."""
        s = self.status
        tunnel = self.on("tunnel") and s["cloudflared"] and not self.local
        parts = []
        if s["server"].get("shadowed") and tunnel:
            parts.append("WARNING: another program answers on "
                         "127.0.0.1:%d. The tunnel forwards to localhost, so "
                         "it would publish that program, not the model. "
                         "Say no, then press l to start without the tunnel."
                         % s["server"]["port"])
        if s["server"]["state"] in ("ready", "loading"):
            parts.append("The model running now is stopped first.")
        if tunnel:
            parts.append("This opens a public Cloudflare tunnel. The API key "
                         "is what keeps strangers out. Press l first to "
                         "skip the tunnel.")
        if m["uncensored"]:
            parts.append(UNCENSORED)
        if no_mtp:
            parts.append("Without the %s, generation is roughly half "
                         "as fast; the window grows to %s."
                         % (m.get("draft_noun", "MTP head"),
                            kctx(m["ctx_no_mtp"])))
        return parts

    def action_download(self):
        m = self.selected()
        if m and not m["quant"]:
            self.download(m["id"])

    def download(self, variant):
        m = next((x for x in self.status["models"] if x["id"] == variant),
                 None)
        if m and m["get"]:
            body = "%s, about %s GB, opening %s of context on this GPU." % (
                m["get"]["quant"], m["get"]["gb"], kctx(m["get"]["ctx"]))
            if m["get"].get("below_min"):
                body += (" That is less than agentic coding wants; a smaller"
                         " model would open a larger window.")
            if m["get"].get("below_quality"):
                body += " It is a low-bit quant, so expect weaker output."
        elif m and self.status["machine"]["vram_mib"]:
            body = "kiln does not expect it to fit this GPU."
        else:
            body = "kiln picks the quant this machine is sized for."
        if m and control.too_old(self.status["llama"], m):
            body += ("\n\nIt needs llama.cpp b%d or newer and this is b%s, so "
                     "llama.cpp is upgraded first, for every model. This "
                     "build is kept in llama-bin-b%s, to go back to if a "
                     "model runs slower on the new one."
                     % (m["min_build"], self.status["llama"]["build"],
                        self.status["llama"]["build"]))
            if (self.status["platform"] == "windows"
                    and self.status["server"]["state"] != "stopped"):
                body += (" Windows will not replace it while the server runs "
                         "from it, so stop the server first (x).")
        self.ask("Download %s?" % (m["label"] if m else
                                   "the recommended build"), body,
                 lambda: self.run_request({"action": "get",
                                           "variant": variant}),
                 yes="Download")

    # A dialog this tall still fits a 24-row terminal: six files, or
    # three and three of their other names, which can each take two
    # rows (tried at 80x24 with seven files and three long names).
    DELETE_LIST = 6
    LINKS_LIST = 3

    def action_delete_model(self):
        m = self.selected()
        if not (m and m.get("disk")) or self._looking:
            return
        srv = self.status["server"]
        if srv["state"] == "ready" and srv["alias"] == m["alias"]:
            self.notify("%s is being served. Stop it first (x), then "
                        "delete it." % m["label"], severity="warning")
            return
        if srv["state"] == "loading":
            self.notify("The server is loading a model. Wait for it, or "
                        "stop it (x), then delete.", severity="warning")
            return
        if not m["disk"].get("linked"):
            self.confirm_delete(m, None)
            return
        # A hard link: the space is only freed once the file's other
        # names go too, so find them first, to list them in the dialog.
        self._looking = True
        self.notify("Some of its files have other names (hard links). "
                    "Looking for them, %d s at most." % links.LOOK_S,
                    timeout=4)
        self.find_other_names(m)

    @work(thread=True, group="links", exit_on_error=False)
    def find_other_names(self, m):
        try:
            found = self.ctl.other_names(m["id"])
        except Exception as e:  # keep the app alive; say what broke
            found = {"delete": [], "kept": [], "missing": 0, "frees": 0,
                     "error": str(e)}
        try:
            self.call_from_thread(self.confirm_delete, m, found)
        except RuntimeError:     # the app has gone
            pass

    def confirm_delete(self, m, found):
        self._looking = False
        if found and len(found["delete"]) > self.LINKS_LIST:
            # Too many to list here, and none is deleted unseen. Deleting
            # only some would strand the rest: once the name in models
            # goes, nothing leads kiln to them any more.
            self.notify("The files of %s have %d other names (hard links), "
                        "too many to list here. Nothing was deleted. Run "
                        "kiln rm %s in a terminal: it lists every one, then "
                        "asks." % (m["label"], len(found["delete"]), m["id"]),
                        severity="warning", timeout=20, markup=False)
            return
        disk = m["disk"]
        files = disk["files"]
        room = self.DELETE_LIST if not (found and found["delete"]) else 3
        shown = files[:room]
        if len(files) > len(shown):
            shown = files[:room - 1] + [
                "and %d more" % (len(files) - room + 1)]
        body = ["%s GB in %d file%s, from models:" % (
            disk["gb"], len(files), "" if len(files) == 1 else "s")]
        body += ["  " + f for f in shown]
        req = {"action": "rm", "variant": m["id"]}
        if found:
            req["links"] = found["delete"]
            if found["delete"]:
                body.append("Also their other names, so the space is "
                            "freed:")
                body += ["  " + short_home(p) for p in found["delete"]]
            for path in found["kept"]:
                body.append("Keeps %s: another name of the same file, "
                            "in models." % os.path.basename(path))
            if found.get("error"):
                body.append("Could not look for their other names (%s), "
                            "so this frees less than that."
                            % found["error"])
            elif found["missing"]:
                n = found["missing"]
                body.append("%d other name%s not found in %d s of "
                            "looking, so this frees %.1f GB." % (
                                n, " was" if n == 1 else "s were",
                                links.LOOK_S, found["frees"] / 1e9))
        for name, label in disk["kept"]:
            body.append("Keeps %s: %s uses it too." % (name, label))
        body.append("Getting it back means downloading it again (d).")
        self.push_screen(
            Confirm("Delete %s?" % m["label"], "\n".join(body),
                    yes="Delete", danger=True),
            lambda ok: ok and self.run_request(req))

    def action_stop(self):
        self.ask("Stop the server?", "Stops llama-server and the Cloudflare "
                 "tunnel. Cursor loses its connection.",
                 lambda: self.run_request({"action": "stop"}), yes="Stop")

    SIMPLE = {
        "setup": ("Run kiln setup?", "Installs llama.cpp and cloudflared."),
        "update": ("Upgrade llama.cpp?", "Fetches the newest build and keeps "
                   "the current one as a backup."),
        "self-update": ("Update kiln?", "Moves to the newest release. Your "
                        "models, llama.cpp and API key are not touched."),
        "key-rotate": ("Rotate the API key?", "Cursor stops working until you "
                       "paste in the new key, and the server only loads it "
                       "on its next start."),
        "opencode": None,
        "pi": None,
        "cursor": None,
        "doctor": None,
    }

    def action_simple(self, action):
        if action not in self.SIMPLE:
            return
        req = {"action": action}
        text = self.SIMPLE[action]
        if text is None:
            self.run_request(req)
        else:
            self.ask(text[0], text[1], lambda: self.run_request(req))

    # j and w: what turning each feature on or off does, asked first.
    TOGGLES = {
        ("judge", True): (
            "Turn the judge on?",
            "OpenCode, pi and Cursor, where kiln has connected them, "
            "then ask a local judge about each tool call that could "
            "change something: it runs it, asks you, or blocks it. It "
            "asks the model you serve. kiln start opens two slots while "
            "it is on, so a tool call need not wait behind a reply, and "
            "tells OpenCode and pi a window 32K smaller. A model serving "
            "now gets the judge at once, on the slots it already has."),
        ("judge", False): (
            "Turn the judge off?",
            "It stops, and kiln takes its plugin and hooks out of "
            "OpenCode, pi and Cursor: tool calls go back to their own "
            "approval rules. Restart them to drop it."),
        ("optimize", True): (
            "Turn the window optimizer on?",
            "From the next start, kiln checks the VRAM other apps hold "
            "and opens a window that fits what they leave, and retries "
            "a smaller one, up to twice, when the model runs out of "
            "memory loading. The Window line says what it did."),
        ("optimize", False): (
            "Turn the window optimizer off?",
            "From the next start, kiln opens the full window it sizes "
            "for the card whatever other apps use, and does not retry "
            "when the model runs out of memory loading."),
    }

    def action_toggle_feature(self, name):
        on = self.on(name)
        heading, body = self.TOGGLES[(name, not on)]
        req = {"action": "%s-%s" % (name, "off" if on else "on")}
        self.ask(heading, body, lambda: self.run_request(req),
                 yes="Turn it off" if on else "Turn it on")

    def action_toggle_mtp(self):
        m = self.selected()
        if m and not m["has_mtp_head"]:
            self.notify("%s has no %s to drop."
                        % (m["label"], m.get("draft_noun", "MTP head")))
            return
        self.no_mtp = not self.no_mtp
        self.notify("Next start: %s %s" % (
            m.get("draft", "MTP") if m else "MTP",
            "off, larger window" if self.no_mtp else "on, faster"))
        self.show_server(self.status)

    def follow_cursor(self, s):
        """The tunnel default, until the user picks with l."""
        if self._local_chosen:
            return
        # The clients that reach the model only through a public URL:
        # Cursor's needs_tunnel.
        if s.get("clients") is None:
            return
        remote = [c for c in s["clients"].values() if c.get("needs_tunnel")]
        # None of them, with Cursor turned off: nothing here needs a
        # public URL.
        self.local = not any(c["here"] or c["wired"] for c in remote)

    def action_toggle_local(self):
        if self.no_tunnel_env:
            self.notify("KILN_NO_TUNNEL is set in this shell, so starts "
                        "have no tunnel. Unset it to allow one.",
                        severity="warning")
            return
        self._local_chosen = True
        self.local = not self.local
        self.notify("Next start: %s" % ("no tunnel, so no public URL"
                                        if self.local else
                                        "with the Cloudflare tunnel"))
        self.show_server(self.status)

    def copy_text(self, text, what):
        self.copy_to_clipboard(text)
        copy_native(text)
        self.notify("%s copied" % what)

    def action_copy(self, what):
        srv = self.status["server"]
        if what == "key":
            key = server.read_key()
            if not key:
                self.notify("No key yet: one is made on the first start.",
                            severity="warning")
                return
            self.copy_text(key, "API key")
        elif what == "url":
            self.copy_text(srv["local_url"], "Local URL")
        elif srv["tunnel"]:
            self.copy_text(srv["tunnel"], "Tunnel URL")
        else:
            self.notify("No tunnel is open.", severity="warning")

    def action_cancel_job(self):
        job = self.ctl.jobs.get(self.job_id) if self.job_id else None
        if not (job and job.running):
            return
        if job.action == "switch" and job.id not in self.switch_cancels:
            # Asked, not killed: the switch then ends its own load and
            # says what serves. Killed, on Windows, it can leave the
            # tunnel open to an empty port.
            self.switch_cancels.add(job.id)
            self.ctl.spawn("switch-cancel", "Cancel the switch", ["switch", "--cancel"])
            self.notify("Cancelling the switch. Press c again to end it at once.")
            return
        if job.action == "start" and self.serves(job):
            # On macOS and Linux the start script runs for as long as
            # its server does: ending it is stopping the model.
            self.action_stop()
            return
        job.cancel()

    def serves(self, job):
        """Whether the model this start job began is the one serving. A
        server that does not name its model counts: it may be."""
        srv = (self.status or {}).get("server") or {}
        fam = hardware.MODELS.get((job.args + ["", ""])[1], {})
        return srv.get("state") == "ready" and srv.get("alias") in (
            "", fam.get("alias"))

    def action_refresh(self):
        self.ctl.invalidate()
        self.refresh_status()

    def action_benchmark(self):
        if not self.status["llama"]["installed"]:
            self.notify("Install llama.cpp first (i), then benchmark.",
                        severity="warning")
            return
        if not bench.setups(self.status):
            old = any(m["quant"] for m in self.status["models"])
            self.notify("The models on disk need a newer llama.cpp. Press g to "
                        "upgrade it, then benchmark." if old else
                        "Download a model first (d), then benchmark it.",
                        severity="warning")
            return
        self.push_screen(BenchScreen(self.ctl, self.status, self.preferred))

    def action_help(self):
        hidden = (self.status or {}).get("hidden_keys", ())
        self.push_screen(Help(help_text(hidden)))

    def draft_name(self):
        """What the served model's draft model is called, by its
        alias; MTP when nothing serves."""
        s = self.status or {}
        alias = (s.get("server") or {}).get("alias")
        return next((m.get("draft", "MTP") for m in s.get("models") or []
                     if m["alias"] == alias), "MTP")

    def action_explain(self):
        s = self.status or {}
        self.push_screen(Help(explain_text(
            self.draft_name(), s.get("models") or (),
            s.get("slots_saved", s.get("slots", 1)), s.get("slots", 1))))

    async def action_quit(self):
        # Anywhere in the stack: ctrl+q still quits from the help
        # screen or the command palette opened over a run.
        if any(isinstance(s, BenchScreen) and s.runner
               for s in self.screen_stack):
            self.notify("Cancel the benchmark first (c).", severity="warning")
            return
        running = [j for j in self.ctl.jobs.values()
                   if j.running and j.action not in control.OUTLIVE_THE_APP]
        if running:
            self.ask("Quit?", "“%s” is still running and will be "
                     "cancelled. A model that is serving keeps serving."
                     % running[0].title, self.quit_now, yes="Quit")
        else:
            self.quit_now()

    def stop_jobs(self):
        """Cancel what nobody will be able to watch. Runs once: quitting
        does it, and so does every other way out of the app. A model that
        is serving keeps serving."""
        with self._jobs_lock:
            if self._jobs_stopped:
                return []
            self._jobs_stopped = True
        try:
            return self.ctl.shutdown()
        finally:
            # What the dashboard counted since its last save. A save
            # that fails loses nothing: the next kiln tui counts it from
            # the log, if the log is still there.
            if self.watch is not None:
                try:
                    self.watch.stop()
                except Exception:
                    pass

    def quit_now(self):
        self.stop_jobs()
        self.exit()


def main(argv=None):
    app = KilnApp()
    # However the app ends, an uncaught error included, the jobs stop.
    atexit.register(app.stop_jobs)
    app.run()
    note = still_serving(app.status)
    if note:
        print(note)
    return 0


def still_serving(s):
    """What q leaves behind, said once the screen is back: quitting the
    app never stops the model, and a lazy user would not guess that a
    public tunnel is still open."""
    srv = (s or {}).get("server") or {}
    if srv.get("state") != "ready":
        return ""
    where = "with its public tunnel open" if srv.get("tunnel") else (
        "on %s" % srv.get("local_url") if srv.get("local_url") else "")
    return (" kiln: %s is still serving%s. `kiln stop` stops it."
            % (srv.get("alias") or "the model",
               " " + where if where else ""))
