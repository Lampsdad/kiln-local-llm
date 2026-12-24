"""
kiln tui's benchmark screen (b): the interactive face of bench.py, which
does the measuring. BenchScreen reaches the app it runs in through
self.app (status, start_model and the like), so this file does not import
tui_app.py, which opens it.
"""

import sys

from rich.table import Table
from rich.text import Text
from textual import work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.screen import Screen
from textual.widgets import (DataTable, Footer, Header, ProgressBar, RichLog,
                             SelectionList, Static)
from textual.widgets.selection_list import Selection

sys.dont_write_bytecode = True
from kiln.core import server  # noqa: E402
from kiln.features import bench  # noqa: E402
# Windows and figures read as they do in the benchmark's report.
from kiln.features.bench import _num, kctx  # noqa: E402
from kiln.features.tui_widgets import (  # noqa: E402
    NARROW, Confirm, at_quant, cell, gib, log_view, plain, redact, say,
    sentence, visible)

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
