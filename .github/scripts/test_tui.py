#!/usr/bin/env python3
"""Tests for kiln tui: kiln/features/tui.py (the bootstrap) and
kiln/features/tui_app.py (the Textual app).

The bootstrap tests run anywhere. The app tests need Textual and are
skipped without it; CI installs it.

What is pinned: keys reach the right kiln verb with the right options,
keys meant for the main screen do nothing under another one, output
from a script is shown as text and never as markup, and the benchmark
screen turns a run into a pick the user can start.

Hermetic: the controller is a fake with a canned status, jobs run a
Python one-liner, and the benchmark runner is replaced by one that
reports made-up results straight away.
"""
import hermetic  # noqa: F401  (first: moves this to a private copy)
import asyncio
import contextlib
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True
# One slot, whatever `kiln slots` saved in this checkout: the windows
# these tests expect are a whole one (config.slots).
os.environ["KILN_SLOTS"] = "1"
from kiln.core import control  # noqa: E402
from kiln.features import tui  # noqa: E402

try:
    import textual  # noqa: F401
    HAVE_TEXTUAL = True
except ImportError:
    HAVE_TEXTUAL = False

# CI sets this wherever it installs Textual. Then a Textual that will not
# import fails the run, rather than quietly skipping the app tests.
REQUIRE_TEXTUAL = os.environ.get("KILN_REQUIRE_TEXTUAL") == "1"


class Textual(unittest.TestCase):
    @unittest.skipUnless(REQUIRE_TEXTUAL, "KILN_REQUIRE_TEXTUAL is not 1")
    def test_textual_imports_when_it_is_required(self):
        try:
            import textual  # noqa: F401,F811
        except ImportError as err:
            self.fail("KILN_REQUIRE_TEXTUAL=1, but Textual will not import: %s" % err)


class Terminal(io.StringIO):
    def isatty(self):
        return True


class Bootstrap(unittest.TestCase):
    def test_one_venv_per_platform_inside_the_checkout(self):
        self.assertTrue(tui.VENV.startswith(os.path.join(tui.ROOT, ".kiln")))
        self.assertTrue(tui.VENV.endswith("venv-" + sys.platform))
        self.assertTrue(tui.venv_python().startswith(tui.VENV))

    def test_help_is_printed_on_any_python_with_nothing_installed(self):
        out = io.StringIO()
        with mock.patch.object(sys, "version_info", (3, 8, 0, "final", 0)), \
                mock.patch.object(tui, "usable_here") as looked, \
                mock.patch.object(tui, "install") as installed, \
                contextlib.redirect_stdout(out), \
                self.assertRaises(SystemExit) as end:
            tui.main(["--help"])
        self.assertEqual(end.exception.code, 0)
        self.assertIn("usage: kiln tui", out.getvalue())
        looked.assert_not_called()
        installed.assert_not_called()

    @mock.patch.object(sys, "version_info", (3, 9, 0, "final", 0))
    def test_without_a_terminal_it_says_so_and_does_not_open(self):
        for stdin, stdout in ((io.StringIO(), Terminal()), (Terminal(), io.StringIO())):
            with self.subTest(stdin=stdin.isatty()), \
                    mock.patch.object(sys, "stdin", stdin), \
                    mock.patch.object(tui, "usable_here") as looked, \
                    contextlib.redirect_stdout(stdout):
                self.assertEqual(tui.main([]), 1)
            looked.assert_not_called()
            self.assertIn("needs a terminal", stdout.getvalue())
            self.assertEqual(len(stdout.getvalue().splitlines()), 1)

    def test_old_python_is_told_rather_than_crashing(self):
        saved = sys.version_info
        out = io.StringIO()
        try:
            sys.version_info = (3, 8, 0, "final", 0)
            with contextlib.redirect_stdout(out):
                self.assertEqual(tui.main([]), 1)
        finally:
            sys.version_info = saved
        self.assertIn("needs Python 3.9", out.getvalue())

    def test_a_venv_that_failed_halfway_is_made_again_next_time(self):
        # Debian without python3-venv: venv makes bin/python, then
        # fails at ensurepip. Left behind, the next run, after the
        # apt install it advises, would go straight to a missing pip.
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)

        def call(argv, **kw):
            os.makedirs(os.path.dirname(tui.venv_python()))
            open(tui.venv_python(), "w").close()
            return 1

        # ROOT moves with VENV: install() prints one relative to the
        # other, which fails across drives (the checkout is on D: on
        # GitHub's Windows runners, the temp folder on C:).
        with mock.patch.object(tui, "VENV", os.path.join(tmp.name, "v")), \
                mock.patch.object(tui, "ROOT", tmp.name), \
                mock.patch.object(tui.subprocess, "call", call), \
                mock.patch.object(sys, "stdin", Terminal()), \
                mock.patch("builtins.input", return_value=""), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertFalse(tui.install())
            self.assertFalse(os.path.exists(tui.VENV))

    def venv_on_disk(self, marker):
        """A venv folder with a placeholder interpreter and a marker file,
        so a test can tell whether it was removed. Returns its path."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        venv = os.path.join(tmp.name, "v")
        with mock.patch.object(tui, "VENV", venv):
            os.makedirs(os.path.dirname(tui.venv_python()))
            open(tui.venv_python(), "w").close()
        open(os.path.join(venv, marker), "w").close()
        return venv

    def test_a_venv_whose_python_no_longer_runs_is_made_again(self):
        # Its base Python was upgraded or removed, so the venv's pip can
        # never run. Reused, that fails on every run; made again, it works.
        venv = self.venv_on_disk("old")
        calls = []
        new_python = os.path.join(venv, "new")

        def call(argv, **kw):
            calls.append(list(argv))
            if "--version" in argv:
                return 1
            if "venv" in argv:
                os.makedirs(os.path.dirname(tui.venv_python()))
                open(tui.venv_python(), "w").close()
                open(new_python, "w").close()
            return 0

        out = io.StringIO()
        with mock.patch.object(tui, "VENV", venv), \
                mock.patch.object(tui, "ROOT", os.path.dirname(venv)), \
                mock.patch.object(tui.subprocess, "call", call), \
                mock.patch.object(sys, "stdin", Terminal()), \
                mock.patch("builtins.input", return_value="y"), \
                contextlib.redirect_stdout(out):
            self.assertTrue(tui.install())
        self.assertFalse(os.path.exists(os.path.join(venv, "old")))
        self.assertTrue(os.path.exists(new_python))
        # Checked, then made again, then pip installs into the new one.
        self.assertEqual([c[2] for c in calls], ["pip", "venv", "pip"])
        self.assertIn("is broken, so it is being rebuilt", out.getvalue())

    def test_a_venv_that_works_is_kept(self):
        venv = self.venv_on_disk("kept")
        calls = []

        def call(argv, **kw):
            calls.append(list(argv))
            return 0

        with mock.patch.object(tui, "VENV", venv), \
                mock.patch.object(tui, "ROOT", os.path.dirname(venv)), \
                mock.patch.object(tui.subprocess, "call", call), \
                mock.patch.object(sys, "stdin", Terminal()), \
                mock.patch("builtins.input", return_value="y"), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(tui.install())
        self.assertTrue(os.path.exists(os.path.join(venv, "kept")))
        # Probed, then pip installs into it; nothing is created again.
        self.assertIn("--version", calls[0])
        self.assertEqual([c[2] for c in calls], ["pip", "pip"])

    def test_a_python_that_cannot_start_is_not_ready(self):
        # A file that is not a program, as a half-written venv can leave.
        venv = self.venv_on_disk("x")
        with mock.patch.object(tui, "VENV", venv):
            self.assertFalse(tui.venv_ready())

    def test_requirement_matches_the_major_it_checks(self):
        self.assertIn(">=%d." % tui.MAJOR, tui.REQUIREMENT)
        self.assertIn("<%d" % (tui.MAJOR + 1), tui.REQUIREMENT)

    def test_kiln_venv_is_ignored_by_git(self):
        with open(os.path.join(ROOT, ".gitignore")) as fh:
            ignored = fh.read().split()
        self.assertIn(".kiln/", ignored)
        self.assertIn("kiln-benchmark.json", ignored)


def canned_status(state="stopped", bench_doc=None):
    def model(fam, label, quant, head, ctx, no_mtp_ctx, **kw):
        m = {"id": fam, "label": label, "alias": "alias-" + fam,
             "group": "qwen", "params": "27B", "uncensored": fam == "ablit",
             "third_party": False, "mtp": head, "vision": head,
             "quant": quant, "ctx": ctx, "ctx_no_mtp": no_mtp_ctx,
             "has_mtp_head": head, "get": None, "recommended": fam == "base",
             "fits": "yes",
             "progress_index": {"base": 298, "ablit": 298}.get(fam),
             "intelligence_index": None,
             "disk": {"files": ["%s-%s.gguf" % (label, quant)], "gb": 21.4,
                      "kept": []} if quant else None}
        m.update(kw)
        return m
    return {
        "kiln": {"version": "v9.9.9", "update": ""},
        "llama": {"installed": True, "build": "10901", "mtp": True},
        "cloudflared": True,
        "machine": {"gpu": "Test GPU", "vendor": "nvidia", "vram_mib": 32607,
                    "tier": "32 GB", "cores": 12, "ram_mib": 65536},
        "recommend": {"family": "base", "label": "Qwen3.8-27B",
                      "quant": "UD-Q5_K_XL", "ctx": 114688},
        "platform": "linux", "disk_free_gb": 300,
        "models": [
            model("base", "Qwen3.8-27B", "UD-Q5_K_XL", True, 114688, 204800),
            model("ablit", "Qwen3.8-27B abliterated", "UD-Q5_K_XL", True,
                  118784, 208896),
            model("9b", "Qwen3.8-9B distill [b]x[/b]", "", False, 0, 0,
                  get={"quant": "Q8_0", "ctx": 262144, "gb": 9.8}),
        ],
        "server": {"state": state, "port": 8081,
                   "local_url": "http://127.0.0.1:8081/v1",
                   "alias": "alias-base" if state == "ready" else "",
                   "ctx": 114688, "vision": True, "auth": True, "tunnel": ""},
        "key": {"present": True, "masked": "abcdef…wxyz"},
        "next": {"action": "start", "variant": "base", "label": "Start",
                 "text": "Serve a model to Cursor"},
        "start_default": "base", "default_model": "", "busy": None,
    }


class FakeControl:
    plat = "linux"
    port = 8081

    def __init__(self, status=None, output="[red]boom[/red] done"):
        self._status = status or canned_status()
        self.jobs = {}
        self.requests = []
        self.defaults = []
        self.output = output
        # What other_names finds for a hard-linked model (D).
        self.found = {"delete": [], "kept": [], "missing": 0, "frees": 0}
        self.looked = []

    def status(self):
        return self._status

    def other_names(self, fam_id):
        self.looked.append(fam_id)
        if isinstance(self.found, Exception):
            raise self.found
        return self.found

    def set_default(self, variant):
        # As the real one: saved at once, and in the next status.
        self.defaults.append(variant)
        self._status["default_model"] = variant
        on_disk = [m["id"] for m in self._status["models"] if m["quant"]]
        self._status["start_default"] = (
            variant if variant in on_disk else on_disk[0] if on_disk else "")

    def blocking(self, state=None):
        return None

    def invalidate(self):
        pass

    def shutdown(self):
        return []

    def run(self, req):
        control.build_args(req)        # the real table, so typos fail
        self.requests.append(req)
        job = control.Job(str(len(self.jobs) + 1), req["action"],
                          control.title_for(req), ["x"])
        self.jobs[job.id] = job
        job.start([sys.executable, "-c", "print(%r)" % self.output],
                  lambda: None)
        return job


class CountingControl(FakeControl):
    def __init__(self):
        FakeControl.__init__(self)
        self.shutdowns = 0

    def shutdown(self):
        self.shutdowns += 1
        return []


# Run in a child process: starts the app headless with one fake download
# running, and says "ready" once the app has started watching for signals.
# Textual swallows print() while an app runs, so the harness writes to the
# descriptor itself.
HANGUP_HARNESS = """
import os
import sys
sys.path[:0] = %r
from kiln.core import control
import test_tui
from kiln.features import tui_app

def say(text):
    os.write(1, (text + "\\n").encode())

class Job:
    action = "get"
    title = "Download"
    running = True
    log_path = ""

    def cancel(self):
        say("cancelled")

class Ctl(test_tui.FakeControl):
    shutdown = control.Control.shutdown

    def status(self):
        say("ready")
        return test_tui.FakeControl.status(self)

ctl = Ctl()
ctl.jobs["1"] = Job()
tui_app.OFFER_BENCH = False     # whatever this checkout has measured
# The dashboard reads and writes nothing of this checkout's, and runs no
# nvidia-smi.
import shutil, tempfile
tmp = tempfile.mkdtemp()
tui_app.SERVER_LOG = os.path.join(tmp, "server.log")
tui_app.USAGE_FILE = os.path.join(tmp, "usage.json")
tui_app.GPU_NOW = None
tui_app.KilnApp(ctl).run(headless=True)
shutil.rmtree(tmp, ignore_errors=True)
say("exited")
"""


def dashboard_on_scratch(case, tui_app, gpu=None):
    """Point the Activity dashboard at a server.log and a usage.json in
    a temporary folder, and its GPU line at gpu (a function standing in
    for hardware.gpu_now, or None for no line), until the test ends.
    Without this an app test would read this checkout's server.log,
    write its .kiln/usage.json and run nvidia-smi. Returns the folder."""
    tmp = tempfile.TemporaryDirectory()
    case.addCleanup(tmp.cleanup)
    saved = (tui_app.SERVER_LOG, tui_app.USAGE_FILE, tui_app.GPU_NOW,
             tui_app.POLL_LOG, tui_app.POLL_GPU)

    def restore():
        (tui_app.SERVER_LOG, tui_app.USAGE_FILE, tui_app.GPU_NOW,
         tui_app.POLL_LOG, tui_app.POLL_GPU) = saved
    case.addCleanup(restore)
    tui_app.SERVER_LOG = os.path.join(tmp.name, "server.log")
    tui_app.USAGE_FILE = os.path.join(tmp.name, ".kiln", "usage.json")
    tui_app.GPU_NOW = gpu
    tui_app.POLL_LOG = 0.1
    tui_app.POLL_GPU = 0.1
    return tmp.name


@unittest.skipUnless(HAVE_TEXTUAL, "Textual is not installed")
class App(unittest.TestCase):
    def setUp(self):
        from kiln.features import bench
        from kiln.features import tui_app
        self.bench = bench
        self.tui_app = tui_app
        self.saved = (bench.load, bench.choose, bench.Runner)
        self.saved_offer = (tui_app.OFFER_BENCH, tui_app.STATE_FILE)
        bench.load = lambda: None
        self.chosen = []
        bench.choose = lambda sid: self.chosen.append(sid)
        # The one-time offer would cover the screen in every test; the
        # tests of it turn it back on.
        self.tmp = tempfile.TemporaryDirectory()
        tui_app.OFFER_BENCH = False
        tui_app.STATE_FILE = os.path.join(self.tmp.name, "tui.json")
        self.scratch = dashboard_on_scratch(self, tui_app)

    def tearDown(self):
        self.bench.load, self.bench.choose, self.bench.Runner = self.saved
        self.tui_app.OFFER_BENCH, self.tui_app.STATE_FILE = self.saved_offer
        self.tmp.cleanup()

    def drive(self, coro_fn, ctl=None, size=(120, 40)):
        ctl = ctl or FakeControl()
        app = self.tui_app.KilnApp(ctl)

        async def go():
            # With notices, which a test run leaves out unless asked: drawing
            # one is what a bad notice breaks.
            async with app.run_test(size=size, notifications=True) as pilot:
                for _ in range(50):
                    await pilot.pause(0.05)
                    if app.status:
                        break
                await coro_fn(app, pilot)
        asyncio.run(go())
        # A job still printing when the test ends holds its log open,
        # and on Windows the runner then cannot remove its temp folder.
        for job in list(getattr(ctl, "jobs", {}).values()):
            if isinstance(job, control.Job):
                job.wait(20)
        return app, ctl

    def test_status_is_shown(self):
        async def check(app, pilot):
            self.assertEqual(app.row_ids, ["base", "ablit", "9b"])
            self.assertIn("v9.9.9", app.sub_title)
        self.drive(check)

    def test_a_status_that_arrives_while_quitting_is_dropped(self):
        # The status worker can finish after quitting has begun taking the
        # widgets down; what it read then must not crash the app.
        async def go(app, pilot):
            s = app.status
            await app.query_one("#next").remove()
            app.show_status(s)
        self.drive(go)

    def test_job_output_that_arrives_while_quitting_is_dropped(self):
        # poll_job runs every 0.4 s and can fire after quitting has begun
        # taking the widgets down; a job's output then must not crash
        # the app (NoMatches '#log' once failed CI).
        async def go(app, pilot):
            await pilot.press("o")
            for _ in range(40):
                await pilot.pause(0.05)
                if app.job_id:
                    break
            self.assertTrue(app.job_id)
            await app.query_one("#log").remove()
            app.job_offset = 0
            app.poll_job()
            await pilot.pause(0.5)
        self.drive(go)

    def test_a_job_that_ends_wakes_the_app(self):
        # Its end shows at once, once, with no poll to find it.
        ended = []

        async def go(app, pilot):
            real = app.finished
            app.finished = lambda v: (ended.append(v["code"]), real(v))
            # Not by its key, which does nothing until a status is in.
            job = app.run_request({"action": "opencode"})
            for _ in range(1200):       # however slow the child is
                await pilot.pause(0.05)
                if not job.running:
                    break
            for _ in range(100):
                await pilot.pause(0.05)
                if ended:
                    break
            await pilot.pause(0.2)
            self.assertEqual(ended, [0])
            lines = [line.text for line in app.query_one("#log").lines]
            self.assertIn("[red]boom[/red] done", lines)
        with mock.patch.object(self.tui_app, "POLL_JOB", 3600):
            self.drive(go)

    def test_a_job_that_ends_after_the_app_is_harmless(self):
        errors = []

        async def go(app, pilot):
            pass
        app, _ = self.drive(go)
        job = control.Job("1", "opencode", "t", ["opencode"])
        job.when_finished(app.wake_for_job)
        done = threading.Event()
        job.when_finished(done.set)     # after it, so it must not raise
        with mock.patch.object(threading, "excepthook", errors.append):
            job.start([sys.executable, "-c", ""], lambda: None)
            self.assertTrue(done.wait(20))
        self.assertEqual(errors, [])

    def test_a_job_ending_during_a_refresh_still_gets_fresh_status(self):
        async def go(app, pilot):
            called = threading.Event()
            original = app.ctl.status

            def status():
                called.set()
                return original()

            with mock.patch.object(app.ctl, "status", status):
                with app._refresh_lock:
                    app.finished({"action": "get", "title": "download",
                                  "code": 0, "cancelled": False})
                    await pilot.pause(0.1)
                    self.assertFalse(called.is_set())
                for _ in range(100):
                    if called.is_set():
                        break
                    await pilot.pause(0.05)
                self.assertTrue(called.is_set())

        with mock.patch.object(self.tui_app, "POLL_STATUS", 3600):
            self.drive(go)

    def test_a_dflash_drafter_is_called_that(self):
        # Muse Glimmer's draft model is no MTP head. Its row and the
        # Server panel say what it is, where the 27B's say MTP; m still
        # turns it off, as --no-mtp does.
        import re
        st = canned_status()
        st["models"][0].update(
            id="glimmer-30b", label="Muse Glimmer 1.5 30B", group="glimmer",
            quant="Q4_K", ctx=983040, ctx_no_mtp=1048576,
            draft="DFlash", draft_noun="DFlash drafter")
        st["start_default"] = "glimmer-30b"

        def screen(app):
            return re.sub(r"<[^>]+>", "\n", app.export_screenshot()).replace(
                "&#160;", " ")

        async def go(app, pilot):
            await pilot.pause(0.1)
            text = screen(app)
            self.assertIn("Muse Glimmer 1.5 30B Q4_K  ·  DFlash on", text)
            self.assertIn("960K / 1024K without DFlash", text)
            await pilot.press("m")
            await pilot.pause(0.1)
            text = screen(app)
            self.assertIn("Muse Glimmer 1.5 30B Q4_K  ·  DFlash off", text)
            self.assertNotIn("MTP off", text)
            self.assertEqual(
                app.start_notes(app.selected(), True)[-1],
                "Without the DFlash drafter, generation is roughly half as "
                "fast; the window grows to 1024K.")
            # The 27B under it keeps its wording.
            await pilot.press("m", "down")
            await pilot.pause(0.1)
            self.assertIn("abliterated UD-Q5_K_XL  ·  MTP on", screen(app))
        self.drive(go, FakeControl(st))

    def test_start_carries_the_chosen_options(self):
        async def go(app, pilot):
            await pilot.press("down")          # the abliterated build
            await pilot.press("m", "l", "s")
            await pilot.pause(0.1)
            self.assertIsInstance(app.screen, self.tui_app.Confirm)
            await pilot.press("y")
            await pilot.pause(0.2)
        _, ctl = self.drive(go)
        self.assertEqual(ctl.requests, [{"action": "start", "variant": "ablit",
                                         "quant": "UD-Q5_K_XL", "no_mtp": True, "local": True}])

    def test_switch_waits_and_preserves_current_tunnel_without_benchmark_offer(self):
        state = canned_status("ready")
        state["server"]["tunnel"] = "https://keep.trycloudflare.com/v1"

        async def go(app, pilot):
            await pilot.press("down", "m", "s")
            self.assertIsInstance(app.screen, self.tui_app.Confirm)
            self.assertIn("active replies", app.screen.body)
            self.assertIn("same URL", app.screen.body)
            self.assertIn("refusal behaviour", app.screen.body)
            await pilot.press("y")
            await pilot.pause(0.2)
        _, ctl = self.drive(go, FakeControl(state))
        self.assertEqual(ctl.requests, [{"action": "switch", "variant": "ablit",
                                         "quant": "UD-Q5_K_XL", "no_mtp": True, "local": False}])

    def test_a_server_that_stops_under_the_switch_dialog_gets_a_start(self):
        # A switch with nothing to replace runs as a start, and on Linux
        # stays in the foreground: as a start job the busy check knows it.
        state = canned_status("ready")

        async def go(app, pilot):
            await pilot.press("down", "m", "s")
            self.assertIn("active replies", app.screen.body)
            app.status["server"]["state"] = "stopped"
            await pilot.press("y")
            await pilot.pause(0.2)
        _, ctl = self.drive(go, FakeControl(state))
        self.assertEqual([r["action"] for r in ctl.requests], ["start"])

    def test_cancel_asks_a_switch_to_stop_itself_before_killing_it(self):
        # Killed at once, a switch can leave a load running (POSIX) or a
        # tunnel open to an empty port (Windows): c asks it first.
        class SlowControl(FakeControl):
            def __init__(self, status):
                FakeControl.__init__(self, status)
                self.spawned = []

            def run(self, req):
                control.build_args(req)
                self.requests.append(req)
                job = control.Job("1", req["action"], control.title_for(req), ["x"])
                self.jobs[job.id] = job
                # Still switching until c ends it.
                job.start([sys.executable, "-c", "import time; time.sleep(60)"],
                          lambda: None)
                return job

            def spawn(self, action, title, args, env=None):
                self.spawned.append(args)

        state = canned_status("ready")

        async def go(app, pilot):
            await pilot.press("down", "m", "s")
            await pilot.press("y")
            await pilot.pause(0.2)
            job = app.ctl.jobs[app.job_id]
            await pilot.press("c")
            self.assertEqual(app.ctl.spawned, [["switch", "--cancel"]])
            self.assertFalse(job.cancelled)
            await pilot.press("c")
            self.assertTrue(job.cancelled)
            self.assertEqual(len(app.ctl.spawned), 1)
            self.assertIsNotNone(job.wait(20))
        _, ctl = self.drive(go, SlowControl(state))
        self.assertEqual(ctl.requests[0]["action"], "switch")

    @staticmethod
    def with_clients(cursor_here, cursor_wired=False, opencode_wired=False):
        st = canned_status()
        st["clients"] = {
            "opencode": {"label": "OpenCode", "key": "o", "here": True,
                         "wired": opencode_wired,
                         "starts_on": "kiln/alias-base" if opencode_wired
                         else ""},
            "pi": {"label": "pi", "key": "p", "here": False, "wired": False,
                   "starts_on": ""},
            "cursor": {"label": "Cursor", "key": "C", "here": cursor_here,
                       "wired": cursor_wired, "starts_on": "",
                       "waiting": False, "needs_tunnel": True}}
        return st

    @staticmethod
    def switched_off(st, *names):
        """st as control.status gives it with features names turned off:
        their switches false and their keys hidden (features.py)."""
        keys = {"cursor": ["simple:cursor"], "tunnel": ["toggle_local",
                                                        "copy:tunnel"],
                "bench": ["benchmark"], "selfupdate": ["simple:self-update"],
                "doctor": ["simple:doctor"]}
        st["switches"] = {n: n not in names for n in
                          ("opencode", "pi", "tunnel", "cursor", "bench",
                           "selfupdate", "tui", "doctor")}
        st["hidden_keys"] = sorted(k for n in names for k in keys.get(n, []))
        for n in names:
            (st.get("clients") or {}).pop(n, None)
        return st

    def test_a_feature_that_is_off_has_no_keys(self):
        st = self.switched_off(self.with_clients(cursor_here=True),
                               "cursor", "bench", "doctor")

        async def go(app, pilot):
            self.assertFalse(app.check_action("simple", ("cursor",)))
            self.assertFalse(app.check_action("simple", ("doctor",)))
            self.assertFalse(app.check_action("benchmark", ()))
            self.assertTrue(app.check_action("simple", ("opencode",)))
            help_text = self.tui_app.help_text(app.status["hidden_keys"])
            self.assertNotIn("connect Cursor", help_text)
            self.assertNotIn("kiln doctor", help_text)
            self.assertNotIn("On the benchmark screen", help_text)
            self.assertIn("connect OpenCode", help_text)
            await pilot.press("b")
            await pilot.pause(0.1)
            self.assertNotIsInstance(app.screen, self.tui_app.BenchScreen)
        self.drive(go, FakeControl(st))

    def test_doctor_leaves_its_report_in_activity(self):
        async def go(app, pilot):
            self.assertIn("kiln doctor", self.tui_app.help_text())
            await pilot.press("h")
            # A real child process: give it as long as a busy CI runner
            # needs to start Python, not just a quiet machine.
            for _ in range(400):
                await pilot.pause(0.05)
                if app.job_state == "done":
                    break
            self.assertEqual(app.job_state, "done")
            self.assertEqual(app.shown, "job")
            await pilot.press("a")
            self.assertEqual(app.shown, "dash")
        _, ctl = self.drive(go, FakeControl(canned_status("ready")))
        self.assertEqual(ctl.requests, [{"action": "doctor"}])

    def test_with_the_tunnel_off_a_start_does_not_ask_for_one(self):
        st = self.switched_off(self.with_clients(cursor_here=True), "tunnel")

        async def go(app, pilot):
            self.assertFalse(app.check_action("toggle_local", ()))
            await pilot.press("s")
            await pilot.pause(0.1)
            self.assertIsInstance(app.screen, self.tui_app.Confirm)
            self.assertNotIn("public Cloudflare tunnel", app.screen.body)
            await pilot.press("y")
            await pilot.pause(0.2)
        _, ctl = self.drive(go, FakeControl(st))
        # Not asked to skip it: start.sh skips it, and says why.
        self.assertEqual([r["local"] for r in ctl.requests], [False])

    def test_no_cursor_here_means_no_tunnel_until_asked(self):
        async def go(app, pilot):
            self.assertTrue(app.local)
            await pilot.press("s")
            await pilot.pause(0.1)
            self.assertNotIn("public Cloudflare tunnel", app.screen.body)
            await pilot.press("n", "l")
            await pilot.pause(0.1)
            # Chosen with l, so the next status read keeps it.
            app.show_status(app.status)
            self.assertFalse(app.local)
        self.drive(go, FakeControl(self.with_clients(cursor_here=False)))

    def test_cursor_here_keeps_the_tunnel(self):
        async def go(app, pilot):
            self.assertFalse(app.local)
        self.drive(go, FakeControl(self.with_clients(cursor_here=True)))

    def test_cursor_turned_off_means_no_tunnel_until_asked(self):
        # Nothing left that needs a public URL, so a start opens none.
        st = self.switched_off(self.with_clients(cursor_here=True), "cursor")

        async def go(app, pilot):
            self.assertTrue(app.local)
            await pilot.press("s")
            await pilot.pause(0.1)
            self.assertNotIn("public Cloudflare tunnel", app.screen.body)
            await pilot.press("y")
            await pilot.pause(0.2)
        _, ctl = self.drive(go, FakeControl(st))
        self.assertEqual([r["local"] for r in ctl.requests], [True])

    def test_clients_row_names_what_is_wired(self):
        st = self.with_clients(cursor_here=True, opencode_wired=True)
        st["server"]["state"] = "ready"
        st["server"]["alias"] = "alias-base"

        async def go(app, pilot):
            color = {"success": "green", "warning": "yellow", "error": "red"}
            line = app.clients_line(app.status, color).plain
            self.assertIn("OpenCode ✓ alias-base", line)
            self.assertIn("Cursor not connected, C", line)
            self.assertNotIn("pi", line)          # not on this machine
        self.drive(go, FakeControl(st))

    def test_the_judge_row_is_there_only_while_the_feature_is_on(self):
        line = self.tui_app.judge_line
        # Off: the status has no judge row, so the panel has none.
        self.assertEqual(line({"state": "ready"}), "")
        self.assertEqual(line({"state": "ready", "judge": None}), "")
        up = {"up": True, "port": 8081, "allow": 12, "ask": 3, "deny": 1,
              "error": 0}
        self.assertEqual(line({"state": "ready", "judge": up}),
                         "on  ·  12 allowed, 3 asked, 1 denied")
        self.assertEqual(
            line({"state": "ready", "judge": dict(up, error=2)}),
            "on  ·  12 allowed, 3 asked, 1 denied  ·  2 with no answer")
        self.assertEqual(line({"state": "stopped", "judge": {"up": False}}),
                         "starts with the server")
        self.assertEqual(line({"state": "ready", "judge": {"up": False}}),
                         "not running  ·  kiln judge start")

    def test_the_key_is_masked_in_activity(self):
        key = "sk-" + "a" * 40 + "WXYZ"
        out = self.tui_app.redact("    %s" % key, key)
        self.assertNotIn(key, out)
        self.assertIn("sk-aaa", out)
        self.assertTrue(out.endswith("WXYZ"))
        self.assertEqual(self.tui_app.redact("no key here", key),
                         "no key here")
        self.assertEqual(self.tui_app.redact("x", ""), "x")
        # A short key of your own, and a key file with a key a line.
        self.assertEqual(self.tui_app.redact("key: mysecret", "mysecret"),
                         "key: ********")
        both = self.tui_app.redact("%s or hunter22" % key, key + "\nhunter22\n")
        self.assertNotIn(key, both)
        self.assertTrue(both.endswith("WXYZ or ********"))
        # Too short to tell from ordinary text.
        self.assertEqual(self.tui_app.redact("a1b a1b", "a1b"), "a1b a1b")
        # kiln key set takes any one line, spaces and all: masked whole,
        # not word by word, which would show every short word of it.
        spaced = "ab cd ef gh ij kl"
        self.assertEqual(self.tui_app.redact("Bearer %s." % spaced, spaced),
                         "Bearer ab cd \u2026j kl.")

    def test_a_build_too_old_is_said_before_any_dialog(self):
        st = canned_status()
        st["llama"]["build"] = "11669"
        st["models"][0]["min_build"] = 12600

        async def go(app, pilot):
            await pilot.press("s")
            await pilot.pause(0.1)
            self.assertNotIsInstance(app.screen, self.tui_app.Confirm)
            # Nor is b told to download what is there.
            st["models"][1]["min_build"] = 12600
            await pilot.press("b")
            await pilot.pause(0.1)
            self.assertIn("need a newer llama.cpp", self.notices(app)[-1])
        _, ctl = self.drive(go, FakeControl(st))
        self.assertEqual(ctl.requests, [])

    @staticmethod
    def notices(app):
        """What the app has said in notices that still show."""
        return [n.message for n in app._notifications]

    def test_a_notice_is_shown_as_it_is_written(self):
        # A path can hold brackets, and [/x] ends a tag that never began.
        ctl = FakeControl()

        def refused(variant):
            raise PermissionError(13, "Permission denied", "/home/a [/x] [dev]/config.json")
        ctl.set_default = refused

        async def go(app, pilot):
            from textual.widgets._toast import Toast
            await pilot.press("f")
            await pilot.pause(0.3)
            self.assertTrue(app.is_running)
            self.assertIn("[/x] [dev]", self.notices(app)[-1])
            toast = list(app.screen.query(Toast))[-1]
            self.assertIn("[/x] [dev]", str(toast.render()))
            # The benchmark screen's own notices take another way there.
            await pilot.press("b")
            await pilot.pause(0.1)
            app.screen.notify("in [/y] too")
            await pilot.pause(0.3)
            self.assertIn("in [/y] too", self.notices(app))
        self.drive(go, ctl)

    def panel(self, app, name):
        """A side panel's text, as it is drawn."""
        box = app.query_one(name)
        return "\n".join("".join(s.text for s in box.render_line(y)).rstrip()
                         for y in range(box.outer_size.height))

    def test_a_start_without_the_tunnel_is_not_said_to_open_one(self):
        async def go(app, pilot):
            await pilot.pause(0.2)
            self.assertIn("opens with the server", self.panel(app, "#server"))
            await pilot.press("l")
            await pilot.pause(0.2)
            said = self.panel(app, "#server")
            self.assertNotIn("opens with the server", said)
            self.assertIn("off for the next start", said)
            self.assertIn("tunnel off", said)
        self.drive(go)

    def test_kiln_no_tunnel_in_the_shell_is_shown_and_kept(self):
        with mock.patch.dict(os.environ, {"KILN_NO_TUNNEL": "1"}):
            async def go(app, pilot):
                self.assertTrue(app.local)
                await pilot.press("l")
                self.assertTrue(app.local)
            self.drive(go, FakeControl(self.with_clients(cursor_here=True)))

    def test_the_smartest_model_this_machine_runs_is_listed_first(self):
        # Whatever is on disk: Muse Glimmer is not, and outranks the
        # two that are. The one the card cannot hold is last, however
        # it scores, and the one nobody rated after the rated ones.
        st = canned_status()
        base, ablit, small = st["models"]
        glim = dict(small, id="glimmer-30b", group="glimmer",
                    label="Muse Glimmer 1.5", progress_index=324,
                    intelligence_index=31, min_build=13489)
        gemma = dict(small, id="gemma-31b", group="gemma",
                     progress_index=253)
        big = dict(small, id="qwen4-35b", group="qwen4", progress_index=305,
                   intelligence_index=24, get=None, fits="no",
                   min_build=13489)
        tight = dict(small, id="inkling-mini", group="inkling",
                     progress_index=300, intelligence_index=19,
                     fits="tight", get=dict(small["get"], below_min=True))
        st["models"] = [base, ablit, small, gemma, tight, big, glim]

        async def go(app, pilot):
            self.assertEqual(app.row_ids, ["glimmer-30b", "base", "ablit",
                                           "gemma-31b", "9b", "inkling-mini",
                                           "qwen4-35b"])
            # The cursor still starts on the model `kiln start` runs.
            self.assertEqual(app.selected()["id"], "base")
            table = app.query_one("#models")
            self.assertEqual([str(c.label) for c in table.columns.values()],
                             ["", "Model", "On disk", "Context",
                              "Intelligence", "Notes"])
            # The 0-100 index where a model has one. Where it has only
            # the Progress Index the list is ordered by, that, marked:
            # a bare 298 under a bare 31 would read as ten times it.
            self.assertEqual([str(table.get_row(k)[4]) for k in app.row_ids],
                             ["31", "PI 298", "PI 298", "PI 253", "unrated",
                              "19", "24"])
            # The top row is not on disk and this llama.cpp (b10901)
            # is too old for it: it says so. A row that does not fit
            # has said enough.
            self.assertEqual(str(table.get_row("glimmer-30b")[5]),
                             "text only, needs llama.cpp b13489+")
            self.assertNotIn("llama.cpp", str(table.get_row("qwen4-35b")[5]))
            # Whose the numbers are, and the key that says more.
            self.assertEqual(str(table.border_subtitle),
                             "what this machine runs, smartest first  "
                             "\u00b7  Artificial Analysis Intelligence "
                             "Index, 0\u2013100  \u00b7  e explains")
        # Wide enough for the top row's notes beside Intelligence: at
        # 120 columns the column would give way to them.
        self.drive(go, FakeControl(st), size=(140, 40))

    def test_an_abliterated_build_stays_under_its_model(self):
        # Qwen4 is on disk and its abliterated build is not; the
        # abliterated row still sits under it, not at the bottom.
        st = canned_status()
        base, ablit, small = st["models"]
        q4 = dict(base, id="qwen4-35b", group="qwen4", progress_index=305)
        q4a = dict(small, id="qwen4-35b-ablit", group="qwen4",
                   uncensored=True, progress_index=305)
        ink = dict(base, id="inkling-mini", group="inkling",
                   progress_index=300)
        st["models"] = [ink, small, ablit, base, q4a, q4]

        async def go(app, pilot):
            self.assertEqual(app.row_ids, ["qwen4-35b", "qwen4-35b-ablit",
                                           "inkling-mini", "base", "ablit",
                                           "9b"])
        self.drive(go, FakeControl(st))

    def test_a_narrow_models_list_keeps_its_order_and_says_it(self):
        async def go(app, pilot):
            table = app.query_one("#models")
            self.assertEqual([str(c.label) for c in table.columns.values()],
                             ["", "Model", "On disk", "Context"])
            self.assertEqual(str(table.border_subtitle),
                             "what this machine runs, smartest first  "
                             "\u00b7  e explains")
            self.assertEqual(str(table.border_title),
                             "Models  \u00b7  f makes one your default")
        self.drive(go, FakeControl(), size=(80, 40))

    def test_intelligence_gives_way_only_to_a_note_nothing_else_makes(self):
        # Beside a window with and without its draft model, not every
        # column fits. Once the column was the first to go, at 120
        # columns for some lists: now what the notes repeat goes first.
        cols = self.tui_app.model_columns
        rows = [("\u25c6", "Qwen4-35B-A3B abliterated", "Q4_K_M",
                 "208K / 364K without MTP", "305",
                 "abliterated, your default", "")]
        self.assertEqual(cols(rows, 120, False), [0, 1, 2, 3, 4, 5])
        self.assertEqual(cols(rows, 99, True), [0, 1, 2, 3])
        self.assertEqual(cols([], 120, False), [0, 1, 2, 3, 4, 5])
        # Between the two the notes lose what the row says anyway (its
        # label, its diamond) before Intelligence goes.
        self.assertEqual(cols(rows, 111, False), [0, 1, 2, 3, 4, 5])
        self.assertEqual(cols(rows, 110, False), [0, 1, 2, 3, 4, 6])
        self.assertEqual(cols(rows, 91, False), [0, 1, 2, 3, 4, 6])
        self.assertEqual(cols(rows, 90, False), [0, 1, 2, 3, 5])
        # A note nothing else makes is never the one to go: without
        # room for it beside Intelligence, Intelligence goes.
        needs = [rows[0][:5] + ("abliterated, needs llama.cpp b13489+",
                                "needs llama.cpp b13489+")]
        self.assertEqual(cols(needs, 109, False), [0, 1, 2, 3, 4, 6])
        self.assertEqual(cols(needs, 108, False), [0, 1, 2, 3, 5])

        st = canned_status()
        st["models"][1]["label"] = "Qwen4-35B-A3B abliterated build"
        st["default_model"] = "ablit"

        async def go(app, pilot):
            table = app.query_one("#models")
            self.assertEqual([str(c.label) for c in table.columns.values()],
                             ["", "Model", "On disk", "Context", "Notes"])
            self.assertEqual(str(table.border_subtitle),
                             "what this machine runs, smartest first  "
                             "\u00b7  e explains")
            await pilot.resize_terminal(130, 40)
            await pilot.pause(0.3)
            self.assertEqual([str(c.label) for c in table.columns.values()],
                             ["", "Model", "On disk", "Context",
                              "Intelligence", "Notes"])
        self.drive(go, FakeControl(st), size=(100, 40))

    def test_with_no_gpu_read_the_list_does_not_speak_for_the_machine(self):
        st = canned_status()
        st["machine"]["vram_mib"] = 0

        async def go(app, pilot):
            self.assertEqual(str(app.query_one("#models").border_subtitle),
                             "smartest first  \u00b7  Artificial Analysis "
                             "Intelligence Index, 0\u2013100  \u00b7  "
                             "e explains")
        self.drive(go, FakeControl(st))

    SPEEDS = {"when": "2026-10-15 18:36", "machine": {"llama_build": "10901"},
              "results": [{"id": "base", "variant": "base",
                           "quant": "UD-Q5_K_XL", "mtp": True,
                           "no_mtp": False, "gen_tps": 116.9,
                           "prefill_tps": 3123.5, "deep_gen_tps": 60.6},
                          {"id": "ablit", "variant": "ablit",
                           "quant": "Q4_K", "mtp": True, "no_mtp": False,
                           "gen_tps": 120.0}]}

    def speed_text(self, app):
        box = app.query_one("#speed")
        return (str(box.border_title), str(box.render()),
                str(box.border_subtitle))

    def test_estimated_speed_shows_what_the_model_measured_here(self):
        self.bench.load = lambda: self.SPEEDS

        async def go(app, pilot):
            title, text, when = self.speed_text(app)
            self.assertIn("Qwen3.8-27B", title)
            self.assertIn("MTP on    117 t/s generating", text)
            self.assertIn("3,124 t/s prefill", text)
            self.assertIn("61 t/s at 32K deep", text)
            self.assertEqual("measured 2026-10-15 on llama.cpp b10901  ·  "
                             "b re-measures", when)
            # Measured at another quant: a different file, so no figure.
            await pilot.press("down")
            await pilot.pause(0.05)
            title, text, when = self.speed_text(app)
            self.assertIn("abliterated", title)
            self.assertIn("Not measured here yet", text)
            self.assertIn("about 3 min", text)
            self.assertEqual("", when)
            await pilot.press("down")
            await pilot.pause(0.05)
            self.assertIn("Not downloaded", self.speed_text(app)[1])
        self.drive(go)

    # ---- fidelity, against a reference -----------------------------

    REF = {"label": "the full test model", "floor": {"top1": 97.7, "kld": 0.02},
           "positions": [10], "top": [[[1, -0.1]]],
           "files": {"base:UD-Q5_K_XL": {"top1": 92.2, "kld": 0.069,
                                         "bytes": 1000},
                     "9b:Q8_0": {"top1": 95.5, "kld": 0.03, "bytes": 5}}}

    def with_reference(self, size=1000):
        """base and 9b scored against REF, base's file 'size' bytes."""
        fid = self.tui_app.fidelity
        saved = (fid.line_of, fid.load, fid.file_bytes)
        self.addCleanup(lambda: setattr(fid, "line_of", saved[0]) or setattr(
            fid, "load", saved[1]) or setattr(fid, "file_bytes", saved[2]))
        fid.line_of = lambda v: "t" if v in ("base", "9b") else ""
        fid.load = lambda line: self.REF if line == "t" else None
        fid.file_bytes = lambda v, q: size if v == "base" else 0

    def fidelity_doc(self, top1=92.0, kld=0.07):
        return {"when": "2026-12-10 11:00", "machine": {"llama_build": "13145"},
                "results": [
                    {"id": "base", "variant": "base", "quant": "UD-Q5_K_XL",
                     "mtp": True, "no_mtp": False, "gen_tps": 240.0,
                     "fidelity": {"top1": top1, "kld": kld, "n": 128}},
                    {"id": "base-nomtp", "variant": "base",
                     "quant": "UD-Q5_K_XL", "mtp": False, "no_mtp": True,
                     "gen_tps": 193.0, "limit_tps": 655,
                     "fidelity": {"top1": top1, "kld": kld, "n": 128}}]}

    def test_estimated_speed_says_how_close_it_is_to_the_full_model(self):
        self.with_reference()
        self.bench.load = lambda: self.fidelity_doc()

        async def go(app, pilot):
            text = self.speed_text(app)[1]
            self.assertIn("MTP off   193 t/s generating (29% of the 655 t/s "
                          "bandwidth estimate)", text)
            self.assertNotIn("240 t/s generating (", text)
            self.assertIn("Fidelity reference: the full test model", text)
            self.assertIn("Measured here, MTP on: 92.0% agreement", text)
            self.assertIn("Catalog UD-Q5_K_XL: 92.2%", text)
        self.drive(go)

    def test_another_file_size_has_no_catalog_baseline(self):
        self.with_reference(size=999)
        self.bench.load = lambda: self.fidelity_doc(top1=60.0, kld=0.4)

        async def go(app, pilot):
            text = self.speed_text(app)[1]
            self.assertNotIn("Catalog", text)
            self.assertIn("60.0% agreement", text)
        self.drive(go)

    def test_fidelity_is_optional_in_the_benchmark(self):
        self.with_reference()

        async def go(app, pilot):
            text = self.speed_text(app)[1]
            self.assertIn("Catalog UD-Q5_K_XL: 92.2%", text)
            self.assertIn("Press b, then v to include a local fidelity check.",
                          text)
            await pilot.press("b")
            self.assertFalse(app.screen.fidelity)
            depth = app.screen.query_one("#bench-depth")
            self.assertIn("Fidelity check off (v).", str(depth.render()))
            await pilot.press("v")
            self.assertTrue(app.screen.fidelity)
            self.assertIn("Fidelity check on (v).", str(depth.render()))
            await pilot.press("v")
            self.assertFalse(app.screen.fidelity)
            # Named fidelity, not quality: kiln quality is the KL check.
            self.assertEqual([b.description for b in app.screen.BINDINGS
                              if b.key == "v"], ["Verify fidelity"])
        self.drive(go)

    def test_using_another_quant_starts_that_file_and_updates_the_selected_row(self):
        st = canned_status()
        base = st["models"][0]
        base["quant_options"] = [
            {k: base[k] for k in ("quant", "ctx", "ctx_no_mtp")},
            {"quant": "UD-Q4_K_XL", "ctx": 131072, "ctx_no_mtp": 233472}]
        async def go(app, pilot):
            await pilot.press("b")
            # Let the screen settle first, as a person would: closed
            # while it mounts, Textual's Header can still update its
            # title afterwards and fail (NoMatches, once on CI).
            await pilot.pause(0.1)
            choice = next(s for s in app.screen.setups if s.id == "base:UD-Q4_K_XL")
            app.screen.use(vars(choice))
            await pilot.pause()
            self.assertEqual(app.selected()["quant"], "UD-Q4_K_XL")
            self.assertEqual(app.selected()["ctx"], 131072)
        _, ctl = self.drive(go, FakeControl(st))
        self.assertEqual(ctl.requests[-1]["quant"], "UD-Q4_K_XL")
        # The benchmark's pick and the default are one choice: its
        # model is what kiln start runs from now on.
        self.assertEqual(ctl.defaults, ["base"])

    def test_f_makes_the_chosen_model_the_default_and_f_again_undoes_it(self):
        async def go(app, pilot):
            table = app.query_one("#models")
            self.assertEqual(str(table.get_row("base")[0]), "\u2605")
            await pilot.press("down")              # the abliterated build
            await pilot.press("f")
            await pilot.pause(0.2)
            self.assertEqual(str(table.get_row("ablit")[0]), "\u25c6")
            self.assertIn("your default", str(table.get_row("ablit")[5]))
            # kiln's own pick keeps its star: it is advice, not a setting.
            self.assertEqual(str(table.get_row("base")[0]), "\u2605")
            self.assertEqual(app.preferred, "ablit")
            self.assertEqual(app.selected()["id"], "ablit")
            await pilot.press("f")
            await pilot.pause(0.2)
            self.assertEqual(str(table.get_row("ablit")[0]), "")
            self.assertNotIn("your default", str(table.get_row("ablit")[5]))
            # Under another screen the key is not the list's.
            await pilot.press("question_mark")
            await pilot.pause(0.1)
            await pilot.press("f")
            await pilot.pause(0.1)
            self.assertIn("  f        make the chosen model your default",
                          self.tui_app.help_text(()))
        _, ctl = self.drive(go)
        self.assertEqual(ctl.defaults, ["ablit", ""])
        self.assertEqual(ctl.requests, [])         # no job: it is one file

    def test_a_default_still_to_download_is_marked_and_does_not_start(self):
        async def go(app, pilot):
            await pilot.press("down", "down")      # the 9B distill, not here
            self.assertEqual(app.selected()["id"], "9b")
            await pilot.press("f")
            await pilot.pause(0.2)
            table = app.query_one("#models")
            self.assertEqual(str(table.get_row("9b")[0]), "\u25c6")
            self.assertEqual(app.preferred, "base")
        _, ctl = self.drive(go)
        self.assertEqual(ctl.defaults, ["9b"])

    def pick_of(self, variant):
        """A benchmark file with a setup taken from it (Use selected)."""
        doc = {"when": "2026-10-15 18:36", "results": [],
               "chosen": {"id": variant, "variant": variant,
                          "quant": "UD-Q5_K_XL", "no_mtp": True}}
        self.bench.load = lambda: doc

    def test_the_benchmarks_pick_goes_with_the_default_and_not_alone(self):
        self.pick_of("ablit")

        # It is for the default model: the list opens on that setup.
        async def with_it(app, pilot):
            self.assertEqual(app.selected()["id"], "ablit")
            self.assertTrue(app.no_mtp)
            table = app.query_one("#models")
            self.assertEqual(str(table.get_row("ablit")[0]), "\u25c6")
        st = canned_status()
        st["default_model"] = st["start_default"] = "ablit"
        self.drive(with_it, FakeControl(st))

        # The default is another model: that one, as kiln start runs it.
        async def another(app, pilot):
            self.assertEqual(app.selected()["id"], "base")
            self.assertFalse(app.no_mtp)
            table = app.query_one("#models")
            self.assertIn("\u25c6", str(table.get_row("base")[0]))
            self.assertEqual(str(table.get_row("ablit")[0]), "")
        st = canned_status()
        st["default_model"] = "base"
        self.drive(another, FakeControl(st))

        # No default at all: the pick marks no row and opens nothing.
        async def none(app, pilot):
            self.assertEqual(app.selected()["id"], "base")
            self.assertFalse(app.no_mtp)
            self.assertEqual(str(app.query_one("#models").get_row("ablit")[0]),
                             "")
        self.drive(none)

    def test_undoing_a_default_taken_from_the_benchmark_clears_its_mark(self):
        # Use selected made the abliterated build the default. f on it
        # takes that back: no mark is left for the pick to draw.
        self.pick_of("ablit")
        st = canned_status()
        st["default_model"] = st["start_default"] = "ablit"

        async def go(app, pilot):
            table = app.query_one("#models")
            self.assertEqual(app.selected()["id"], "ablit")
            self.assertEqual(str(table.get_row("ablit")[0]), "\u25c6")
            await pilot.press("f")
            await pilot.pause(0.3)
            self.assertEqual(str(table.get_row("ablit")[0]), "")
            self.assertNotIn("your default", str(table.get_row("ablit")[5]))
            # And made the default again, its quant comes back with it.
            await pilot.press("f")
            await pilot.pause(0.3)
            self.assertEqual(str(table.get_row("ablit")[0]), "\u25c6")
            self.assertEqual(app.preferred_quant, "UD-Q5_K_XL")
        _, ctl = self.drive(go, FakeControl(st))
        self.assertEqual(ctl.defaults, ["", "ablit"])

    def test_a_quant_picked_on_windows_starts_from_any_shell(self):
        # set "QUANT=..." typed into cmd stays for every later start in
        # that window, and PowerShell has no set at all.
        st = canned_status()
        base = st["models"][0]
        base["quant_options"] = [
            {k: base[k] for k in ("quant", "ctx", "ctx_no_mtp")},
            {"quant": "UD-Q4_K_XL", "ctx": 131072, "ctx_no_mtp": 233472}]
        ctl = FakeControl(st)
        ctl.plat = "windows"

        async def go(app, pilot):
            await pilot.press("b")
            await pilot.pause(0.1)
            app.screen.selected_result = lambda: {
                "id": "base:UD-Q4_K_XL", "variant": "base", "label": "Qwen3.8-27B",
                "quant": "UD-Q4_K_XL", "mtp": True, "gen_tps": 80.0}
            app.screen.action_use()
            await pilot.pause()
            self.assertIn('cmd /c "set QUANT=UD-Q4_K_XL&& kiln start base"',
                          app.screen.body)
        self.drive(go, ctl)

    def test_next_step_starts_the_quant_the_benchmark_picked(self):
        st = canned_status()
        base = st["models"][0]
        base["quant_options"] = [
            {k: base[k] for k in ("quant", "ctx", "ctx_no_mtp")},
            {"quant": "UD-Q4_K_XL", "ctx": 131072, "ctx_no_mtp": 233472}]

        async def go(app, pilot):
            await pilot.pause()
            app.prefer("base", False, "UD-Q4_K_XL")
            await pilot.press("n")
            await pilot.pause(0.1)
            self.assertIn("UD-Q4_K_XL", app.screen.heading)
            await pilot.press("y")
            await pilot.pause(0.2)
        _, ctl = self.drive(go, FakeControl(st))
        self.assertEqual(ctl.requests[-1]["quant"], "UD-Q4_K_XL")

    def test_a_model_with_no_reference_says_nothing_of_fidelity(self):
        self.assertEqual(self.tui_app.fidelity_view({"id": "9b"}, []), [])

    def test_qwen4_catalog_and_older_local_scores_name_their_own_reference(self):
        model = {"id": "qwen4-35b", "quant": "", "get": {"quant": "Q4_K"}}
        found = [{"mtp": True, "fidelity": {"top1": 88.0, "kld": 0.03,
                                             "reference": "previous reference"}}]
        lines = self.tui_app.fidelity_view(model, found)
        self.assertIn("BF16", lines[0])
        self.assertIn("Q8_0", lines[1])
        self.assertIn("previous reference", lines[2])

    def test_the_results_table_has_an_agreement_column(self):
        cells = self.tui_app.result_cells(
            {"id": "base", "label": "L", "mtp": True, "ctx": 114688,
             "gen_tps": 90.0, "fidelity": {"top1": 93.04, "kld": 0.05}})
        self.assertEqual(cells["fidelity"], "93.0%")
        self.assertEqual(self.tui_app.result_cells(
            {"id": "x", "label": "L", "gen_tps": 1.0})["fidelity"], "-")
        self.assertIn(("fidelity", "Agreement"),
                      self.tui_app.result_columns(False, True))

    def test_the_results_table_names_the_draft_model_of_its_rows(self):
        cols = self.tui_app.result_columns
        self.assertIn(("accept", "MTP accept"), cols(False, False))
        self.assertIn(("accept", "DFlash accept"),
                      cols(False, False, "DFlash accept"))
        self.assertIn(("accept", "Accept"), cols(False, True, "DFlash accept"))
        cells = self.tui_app.result_cells
        self.assertEqual(cells({"id": "x", "variant": "glimmer-30b",
                                "label": "L", "quant": "Q", "mtp": True,
                                "gen_tps": 1.0})["setup"], "  L Q, DFlash")
        self.assertEqual(cells({"id": "x", "variant": "glimmer-30b",
                                "label": "L", "quant": "Q", "mtp": False,
                                "gen_tps": 1.0})["setup"], "  L Q, no DFlash")
        self.assertEqual(cells({"id": "x", "variant": "base", "label": "L",
                                "quant": "Q", "mtp": True,
                                "gen_tps": 1.0})["setup"], "  L Q, MTP")

    def test_estimated_speed_keeps_its_place_as_the_terminal_shrinks(self):
        self.check_resize(on_disk=True)

    def test_estimated_speed_keeps_its_place_before_download(self):
        self.check_resize(on_disk=False)

    def test_estimated_speed_keeps_its_place_with_others_speeds(self):
        # kiln share's table adds a line, two where 80 columns wrap it.
        line = ("Reported for the RTX 5090 32 GB: 192 t/s MTP on (2 machines, "
                "failed on 1 more); 170 t/s MTP off (1 machine)")
        with mock.patch.object(self.tui_app.community, "speed_line",
                               lambda *a: line):
            self.check_resize(on_disk=False, others=True)

    def check_resize(self, on_disk, others=False):
        # Reported twice: in a short terminal the panel folded into the
        # Models border (WSL, models on disk) or vanished (Windows, none
        # downloaded). One app, resized a row at a time as a window is
        # dragged, both ways. Activity gives up rows first, then Models;
        # the panel never does, and the chosen model stays in view.
        ui = self.tui_app

        def status(on_disk):
            st = canned_status()
            fill = {} if on_disk else {
                "quant": "", "disk": None,
                "get": {"quant": "Q4_K", "ctx": 131072, "gb": 21.4}}
            st["models"] = [dict(st["models"][0], id="m%d" % i,
                                 group="g%d" % (i // 2), **fill)
                            for i in range(12)]
            st["start_default"] = "m0"
            st["switches"] = {"community": others}
            return st

        def check(app, width, height):
            box = app.query_one("#speed")
            table = app.query_one("#models")
            act = app.query_one("#bottom")
            where = "%dx%d" % (width, height)
            self.assertTrue(box.display, where)
            self.assertGreaterEqual(box.outer_size.height, 3, where)
            # Above the footer, whole.
            self.assertLessEqual(box.region.bottom, height - 1, where)
            self.assertGreaterEqual(table.outer_size.height, ui.MODELS_MIN,
                                    where)
            if height >= 28:
                self.assertEqual(app.screen.max_scroll_y, 0, where)
            # Models is full size unless Activity is down to its floor.
            floor = int(act.styles.min_height.value)
            if act.outer_size.height > floor:
                self.assertEqual(table.outer_size.height, ui.MODELS_ROWS,
                                 where)
            seen = table.scrollable_content_region.height - 1
            self.assertTrue(table.scroll_y <= table.cursor_row
                            < table.scroll_y + max(seen, 1), where)
            if others:
                self.assertIn("Reported for", self.speed_text(app)[1], where)

        async def go(app, pilot):
            await pilot.press(*["down"] * 10)
            for width in (80, 120):
                for height in (list(range(40, 23, -1))
                               + [30, 36, 40]):
                    await pilot.resize_terminal(width, height)
                    await pilot.pause(0.2)
                    check(app, width, height)
        self.drive(go, FakeControl(status(on_disk)), size=(80, 40))

    def test_estimated_speed_says_when_llama_cpp_has_moved_on(self):
        st = canned_status()
        st["llama"]["build"] = "13019"
        self.bench.load = lambda: self.SPEEDS

        async def go(app, pilot):
            self.assertIn("b10901, now b13019", self.speed_text(app)[2])
        self.drive(go, FakeControl(st))

    async def start(self, app, pilot):
        """s, then yes to the start dialog."""
        await pilot.press("s")
        await pilot.pause(0.1)
        self.assertIsInstance(app.screen, self.tui_app.Confirm)
        self.assertTrue(app.screen.heading.startswith("Start "))
        await pilot.press("y")
        await pilot.pause(0.1)

    def test_a_first_start_offers_a_benchmark_once(self):
        self.tui_app.OFFER_BENCH = True

        async def go(app, pilot):
            # Nothing is offered when the app opens.
            await pilot.pause(0.1)
            self.assertNotIsInstance(app.screen, self.tui_app.Confirm)
            await self.start(app, pilot)
            self.assertIsInstance(app.screen, self.tui_app.Confirm)
            self.assertEqual(app.screen.heading,
                             "Benchmark Qwen3.8-27B before starting it?")
            await pilot.press("n")             # just start
            await pilot.pause(0.2)
            self.assertNotIsInstance(app.screen, self.tui_app.Confirm)
            # The second start of it is not asked again.
            await self.start(app, pilot)
            self.assertNotIsInstance(app.screen, self.tui_app.Confirm)
        _, ctl = self.drive(go)
        start = {"action": "start", "variant": "base", "quant": "UD-Q5_K_XL", "no_mtp": False,
                 "local": False}
        self.assertEqual(ctl.requests, [start, start])
        self.assertEqual(self.tui_app.offered(), {"base"})

    def test_a_measured_model_starts_without_an_offer(self):
        self.tui_app.OFFER_BENCH = True
        self.bench.load = lambda: self.SPEEDS

        async def go(app, pilot):
            await self.start(app, pilot)
            self.assertNotIsInstance(app.screen, self.tui_app.Confirm)
        _, ctl = self.drive(go)
        self.assertEqual([r["variant"] for r in ctl.requests], ["base"])
        self.assertEqual(self.tui_app.offered(), set())

    def test_a_state_file_of_the_wrong_shape_offers_again(self):
        for text in ('{"bench_offered": [{}]}', '{"bench_offered": [1, "a"]}',
                     '{"bench_offered": 5}', "[]", "[" * 100000):
            with self.subTest(text[:30]):
                with open(self.tui_app.STATE_FILE, "w") as fh:
                    fh.write(text)
                self.tui_app.remember_offer("base")
                self.assertIn("base", self.tui_app.offered())

    def test_a_benchmark_file_of_the_wrong_shape_does_not_stop_the_app(self):
        bench = self.bench
        bench.load = self.saved[0]
        path = os.path.join(self.tmp.name, "b.json")
        good = {"id": "base", "variant": "base", "label": "Qwen3.8-27B",
                "quant": "UD-Q5_K_XL", "mtp": True, "ctx": 114688,
                "gen_tps": 85.0, "when": "2026-12-01 10:00"}
        docs = [
            {"results": [good], "speeds": {"base": dict(good, gen_tps=None)}},
            {"results": [good], "speeds": {"base": 7}},
            {"results": [good], "speeds": {"base": dict(good, when=20261201)}},
            {"results": [good], "speeds": {}, "chosen": "base"},
            {"results": [good, dict(good, gen_tps=[1]), 5], "machine": [],
             "quality_history": [3, {"variant": "base"}]},
            {"results": [{"gen_tps": 85.0}]},
            {"results": [good, good], "when": 5}]

        async def go(app, pilot):
            self.assertIsNotNone(app.status)
            await pilot.press("b")
            await pilot.pause(0.1)
            self.assertIsInstance(app.screen, self.tui_app.BenchScreen)
            await pilot.press("p")
            await pilot.pause(0.1)
            self.assertTrue(app.is_running)
        with mock.patch.object(bench, "RESULTS_FILE", path), \
                mock.patch.object(self.tui_app, "copy_native"):
            for doc in docs:
                with self.subTest(json.dumps(doc)[:200]):
                    with open(path, "w") as fh:
                        json.dump(doc, fh)
                    self.drive(go)

    def run_offer(self, st, error=None, press=None):
        """Start the 27B from st, say yes to benchmarking it first, and
        let a fake run finish. What was measured, and the controller."""
        self.tui_app.OFFER_BENCH = True
        ran = []
        pressed = threading.Event()

        class FakeRunner:
            def __init__(self, ctl, chosen, depth, emit, fidelity=False):
                ran.append([c.id for c in chosen])
                self.chosen, self.emit = chosen, emit

            def cancel(self):
                pass

            def run(self):
                if press:
                    pressed.wait(20)
                results = [{"id": c.id, "variant": c.variant,
                            "label": c.label, "quant": c.quant,
                            "mtp": c.mtp, "no_mtp": c.no_mtp, "ctx": c.ctx,
                            "gen_tps": None if error else 85.0,
                            "error": error} for c in self.chosen]
                self.emit("done", {"when": "now", "depth": "quick",
                                   "machine": {}, "results": results}, False)

        self.bench.Runner = FakeRunner

        async def go(app, pilot):
            await self.start(app, pilot)
            self.assertIsInstance(app.screen, self.tui_app.Confirm)
            await pilot.press("y")             # benchmark first
            for _ in range(20):
                await pilot.pause(0.05)
                if ran:
                    break
            if press:
                await pilot.press(press)
                await pilot.pause(0.1)
                self.assertIsInstance(app.screen, self.tui_app.Help)
                pressed.set()
            await pilot.pause(0.2)
            self.screen_after = app.screen
        _, ctl = self.drive(go, FakeControl(st))
        return ran, ctl

    def test_benchmark_first_measures_that_model_alone_then_starts_it(self):
        st = canned_status("ready")
        # The 9B is on disk too, and of the kind the user runs, so a
        # plain b would tick it; this is about the 27B only. A model is
        # serving, and the start already said it is stopped, so the run
        # does not ask again.
        st["models"][2].update(quant="Q8_0", ctx=262144)
        ran, ctl = self.run_offer(st)
        self.assertEqual(ran, [["base", "base-nomtp"]])
        self.assertNotIsInstance(self.screen_after, self.tui_app.BenchScreen)
        self.assertEqual(ctl.requests, [{"action": "start", "variant": "base",
                                         "quant": "UD-Q5_K_XL", "no_mtp": False, "local": False}])
        self.assertEqual(self.tui_app.offered(), {"base"})

    def test_help_open_when_the_benchmark_ends_does_not_keep_its_screen(self):
        ran, ctl = self.run_offer(canned_status(), press="question_mark")
        self.assertEqual(ran, [["base", "base-nomtp"]])
        self.assertNotIsInstance(self.screen_after, self.tui_app.Help)
        self.assertNotIsInstance(self.screen_after, self.tui_app.BenchScreen)
        self.assertEqual([r["action"] for r in ctl.requests], ["start"])

    def test_a_model_that_fails_its_benchmark_is_not_started(self):
        ran, ctl = self.run_offer(canned_status(), error="out of memory")
        self.assertEqual(ran, [["base", "base-nomtp"]])
        self.assertIsInstance(self.screen_after, self.tui_app.BenchScreen)
        self.assertEqual(ctl.requests, [])

    def test_quitting_says_what_is_still_serving(self):
        st = canned_status("ready")
        self.assertIn("alias-base is still serving",
                      self.tui_app.still_serving(st))
        st["server"]["tunnel"] = "https://x.trycloudflare.com"
        self.assertIn("public tunnel", self.tui_app.still_serving(st))
        self.assertEqual(self.tui_app.still_serving(canned_status()), "")
        self.assertEqual(self.tui_app.still_serving(None), "")

    def test_a_shadowed_port_is_called_out_before_a_tunnel_opens(self):
        st = canned_status()
        st["server"]["shadowed"] = True

        async def go(app, pilot):
            await pilot.press("s")
            await pilot.pause(0.1)
            self.assertIn("would publish that program", app.screen.body)
            await pilot.press("n", "l", "s")
            await pilot.pause(0.1)
            # Without the tunnel there is nothing to publish.
            self.assertNotIn("would publish", app.screen.body)
        self.drive(go, FakeControl(st))

    def test_saying_no_runs_nothing(self):
        async def go(app, pilot):
            await pilot.press("x")
            await pilot.pause(0.1)
            self.assertIsInstance(app.screen, self.tui_app.Confirm)
            await pilot.press("n")
            await pilot.pause(0.1)
            self.assertNotIsInstance(app.screen, self.tui_app.Confirm)
        _, ctl = self.drive(go, FakeControl(canned_status("ready")))
        self.assertEqual(ctl.requests, [])

    def test_stop_is_disabled_when_nothing_runs(self):
        async def go(app, pilot):
            await pilot.press("x")
            await pilot.pause(0.1)
            self.assertNotIsInstance(app.screen, self.tui_app.Confirm)
        _, ctl = self.drive(go)
        self.assertEqual(ctl.requests, [])

    def test_download_goes_to_the_selected_model(self):
        async def go(app, pilot):
            await pilot.press("down", "down", "d")
            await pilot.pause(0.1)
            await pilot.press("y")
            await pilot.pause(0.2)
        _, ctl = self.drive(go)
        self.assertEqual(ctl.requests, [{"action": "get", "variant": "9b"}])

    def test_a_download_too_new_for_llama_cpp_says_it_upgrades_first(self):
        # kiln get upgrades llama.cpp itself, on every platform, so the
        # download is still the one request.
        st = canned_status()
        st["llama"]["build"] = "11355"
        st["models"][2]["min_build"] = 13005

        async def go(app, pilot):
            await pilot.press("down", "down", "d")
            await pilot.pause(0.1)
            self.assertIsInstance(app.screen, self.tui_app.Confirm)
            self.assertIn("needs llama.cpp b13005 or newer and this is b11355",
                          app.screen.body)
            self.assertIn("kept in llama-bin-b11355", app.screen.body)
            self.assertNotIn("stop the server first", app.screen.body)
            await pilot.press("y")
            await pilot.pause(0.2)
        _, ctl = self.drive(go, FakeControl(st))
        self.assertEqual(ctl.requests, [{"action": "get", "variant": "9b"}])

    def test_windows_says_to_stop_the_server_before_it_upgrades(self):
        st = canned_status(state="ready")
        st["platform"] = "windows"
        st["llama"]["build"] = "11355"
        st["models"][2]["min_build"] = 13005

        async def go(app, pilot):
            await pilot.press("down", "down", "d")
            await pilot.pause(0.1)
            self.assertIn("stop the server first (x)", app.screen.body)
        self.drive(go, FakeControl(st))

    def test_a_download_llama_cpp_can_run_does_not_mention_it(self):
        st = canned_status()
        st["models"][2]["min_build"] = 10000

        async def go(app, pilot):
            await pilot.press("down", "down", "d")
            await pilot.pause(0.1)
            self.assertNotIn("upgraded first", app.screen.body)
        self.drive(go, FakeControl(st))

    def test_g_upgrades_llama_cpp_on_every_platform(self):
        for plat in ("linux", "mac", "windows"):
            with self.subTest(plat=plat):
                st = canned_status()
                st["platform"] = plat

                async def go(app, pilot):
                    await pilot.press("g")
                    await pilot.pause(0.1)
                    self.assertIsInstance(app.screen, self.tui_app.Confirm)
                    await pilot.press("y")
                    await pilot.pause(0.2)
                _, ctl = self.drive(go, FakeControl(st))
                self.assertEqual(ctl.requests, [{"action": "update"}])

    def test_delete_asks_and_enter_answers_no(self):
        async def go(app, pilot):
            await pilot.press("D")
            await pilot.pause(0.1)
            self.assertIsInstance(app.screen, self.tui_app.Confirm)
            self.assertIn("21.4 GB in 1 file", app.screen.body)
            self.assertIn("Qwen3.8-27B-UD-Q5_K_XL.gguf", app.screen.body)
            self.assertNotIn("other names", app.screen.body)
            await pilot.press("enter")
            await pilot.pause(0.1)
            self.assertNotIsInstance(app.screen, self.tui_app.Confirm)
            self.assertEqual(ctl.requests, [])
            await pilot.press("delete")
            await pilot.pause(0.1)
            await pilot.press("y")
            await pilot.pause(0.2)
        ctl = FakeControl()
        self.drive(go, ctl)
        self.assertEqual(ctl.requests, [{"action": "rm", "variant": "base"}])
        # One name per file: nothing to look for.
        self.assertEqual(ctl.looked, [])

    def test_the_model_being_served_is_not_deleted(self):
        async def go(app, pilot):
            await pilot.press("D")
            await pilot.pause(0.1)
            self.assertNotIsInstance(app.screen, self.tui_app.Confirm)
            # Another model on disk can go while this one serves.
            await pilot.press("down", "D")
            await pilot.pause(0.1)
            self.assertIsInstance(app.screen, self.tui_app.Confirm)
            self.assertEqual(app.screen.heading,
                             "Delete Qwen3.8-27B abliterated?")
        _, ctl = self.drive(go, FakeControl(canned_status("ready")))
        self.assertEqual(ctl.requests, [])

    def test_delete_lists_a_hard_links_other_names_and_deletes_them(self):
        st = canned_status()
        st["models"][0]["disk"]["linked"] = True
        ctl = FakeControl(st)
        copy = os.path.join(os.path.abspath(os.sep), "srv", "copy.gguf")
        ctl.found = {"delete": [copy], "kept": [], "missing": 0,
                     "frees": 21400000000}

        async def go(app, pilot):
            await pilot.press("D")
            for _ in range(20):
                await pilot.pause(0.05)
                if isinstance(app.screen, self.tui_app.Confirm):
                    break
            self.assertIn("Also their other names, so the space is freed:",
                          app.screen.body)
            self.assertIn(copy, app.screen.body)
            await pilot.press("y")
            await pilot.pause(0.2)
        self.drive(go, ctl)
        self.assertEqual(ctl.looked, ["base"])
        self.assertEqual(ctl.requests, [{"action": "rm", "variant": "base",
                                         "links": [copy]}])

    def test_delete_says_what_it_could_not_find(self):
        st = canned_status()
        st["models"][0]["disk"]["linked"] = True
        ctl = FakeControl(st)
        ctl.found = {"delete": [], "kept": [], "missing": 2, "frees": 0}

        async def go(app, pilot):
            await pilot.press("D")
            for _ in range(20):
                await pilot.pause(0.05)
                if isinstance(app.screen, self.tui_app.Confirm):
                    break
            self.assertIn("2 other names were not found in 30 s of "
                          "looking, so this frees 0.0 GB.", app.screen.body)
            await pilot.press("y")
            await pilot.pause(0.2)
        self.drive(go, ctl)
        # It looked: kiln rm then says what is left, not how to look.
        self.assertEqual(ctl.requests, [{"action": "rm", "variant": "base",
                                         "links": []}])

    def test_delete_with_more_links_than_fit_deletes_nothing(self):
        # It once deleted the model and three of them, and left the rest
        # holding the space where nothing would find them again.
        st = canned_status()
        st["models"][0]["disk"]["linked"] = True
        ctl = FakeControl(st)
        ctl.found = {"delete": [os.path.abspath("copy-%d.gguf" % i)
                                for i in range(4)],
                     "kept": [], "missing": 0, "frees": 0}
        said = []

        async def go(app, pilot):
            app.notify = lambda text, **kw: said.append(text)
            await pilot.press("D")
            await self.until(pilot, lambda: len(said) > 1)
            self.assertNotIsInstance(app.screen, self.tui_app.Confirm)
        self.drive(go, ctl, size=(80, 24))
        self.assertIn("4 other names", said[-1])
        self.assertIn("kiln rm base in a terminal", said[-1])
        self.assertEqual(ctl.requests, [])

    def test_delete_lists_the_other_names_it_deletes(self):
        # Six files and three long names still fit 80x24, buttons too.
        st = canned_status()
        disk = st["models"][0]["disk"]
        disk["linked"] = True
        disk["files"] = ["Qwen4-35B-A3B-Q4_K-%05d-of-00007.gguf" % i
                         for i in range(1, 8)]
        ctl = FakeControl(st)
        far = os.path.join(os.path.abspath(os.sep), "srv", "shared-models",
                           "a-folder-name-long-enough-to-wrap", "x" * 30)
        names = [os.path.join(far, "copy-%d.gguf" % i) for i in range(3)]
        ctl.found = {"delete": names, "kept": [], "missing": 0, "frees": 0}

        async def go(app, pilot):
            await pilot.press("D")
            for _ in range(20):
                await pilot.pause(0.05)
                if isinstance(app.screen, self.tui_app.Confirm):
                    break
            body = app.screen.body
            for path in names:
                self.assertIn(path, body)
            # Room for the names: three lines of the files in models.
            self.assertIn("and 5 more\n", body)
            # The heading, every line of the body and both buttons are
            # on screen.
            for part in ("#dialog-title", "#dialog Static", "#yes", "#no"):
                region = app.screen.query_one(part).region
                self.assertGreaterEqual(region.y, 0, part)
                self.assertLessEqual(region.bottom, 24, part)
            await pilot.press("y")
            await pilot.pause(0.2)
        self.drive(go, ctl, size=(80, 24))
        self.assertEqual(ctl.requests, [{"action": "rm", "variant": "base",
                                         "links": names}])

    def test_delete_shows_the_home_folder_as_a_tilde(self):
        self.assertEqual(
            self.tui_app.short_home(os.path.join(os.path.expanduser("~"),
                                                 "scratch", "a.gguf")),
            os.path.join("~", "scratch", "a.gguf"))
        self.assertEqual(self.tui_app.short_home(os.sep + "srv"),
                         os.sep + "srv")

    def test_delete_still_asks_when_looking_fails(self):
        st = canned_status()
        st["models"][0]["disk"]["linked"] = True
        ctl = FakeControl(st)
        ctl.found = OSError("Permission denied")

        async def go(app, pilot):
            await pilot.press("D")
            for _ in range(20):
                await pilot.pause(0.05)
                if isinstance(app.screen, self.tui_app.Confirm):
                    break
            self.assertIn("Could not look for their other names "
                          "(Permission denied)", app.screen.body)
        self.drive(go, ctl)

    def test_delete_follows_the_row(self):
        st = canned_status()
        # A download that stopped partway: files, but nothing to start.
        st["models"][2]["disk"] = {"files": ["Qwen3.8-9B-Q8_0.gguf"],
                                   "gb": 3.1, "kept": []}
        st["models"].append(dict(st["models"][2], id="4b", disk=None))

        def keys(app):
            return (app.check_action("download", ()),
                    app.check_action("delete_model", ()))

        async def go(app, pilot):
            table = app.query_one("#models")
            # On disk: Delete takes Download's place on the footer.
            self.assertEqual(keys(app), (False, True))
            await pilot.press("down", "down")
            await pilot.pause(0.1)
            self.assertEqual(str(table.get_row_at(2)[2]), "partial")
            self.assertEqual(keys(app), (True, True))
            await pilot.press("down")
            await pilot.pause(0.1)
            self.assertEqual(str(table.get_row_at(3)[2]), "no")
            self.assertEqual(keys(app), (True, False))
            await pilot.press("D")
            await pilot.pause(0.1)
            self.assertNotIsInstance(app.screen, self.tui_app.Confirm)
        _, ctl = self.drive(go, FakeControl(st))
        self.assertEqual(ctl.requests, [])

    def test_main_screen_keys_do_nothing_under_another_screen(self):
        async def go(app, pilot):
            await pilot.press("b")
            await pilot.pause(0.1)
            self.assertIsInstance(app.screen, self.tui_app.BenchScreen)
            await pilot.press("s", "x", "d", "D", "n")
            await pilot.pause(0.2)
            self.assertIsInstance(app.screen, self.tui_app.BenchScreen)
        _, ctl = self.drive(go)
        self.assertEqual(ctl.requests, [])

    def test_pi_runs_without_asking(self):
        async def go(app, pilot):
            await pilot.press("p")
            await pilot.pause(0.2)
            self.assertNotIsInstance(app.screen, self.tui_app.Confirm)
        _, ctl = self.drive(go)
        self.assertEqual(ctl.requests, [{"action": "pi"}])

    def test_script_output_is_text_not_markup(self):
        async def go(app, pilot):
            await pilot.press("o")             # OpenCode: no confirmation
            for _ in range(40):
                await pilot.pause(0.1)
                job = app.ctl.jobs.get(app.job_id)
                if job and not job.running:
                    break
            await pilot.pause(0.6)
            log = app.query_one("#log")
            text = "\n".join(line.text for line in log.lines)
            self.assertIn("[red]boom[/red] done", text)
        self.drive(go)

    def test_a_progress_bar_leaves_one_line_at_its_end(self):
        # huggingface_hub redraws its bar with CRs; Activity keeps what a
        # terminal would show of it once the file is done.
        bar = ("w.gguf:  10%|#         | 1.0G/10G\r"
               "w.gguf:  60%|######    | 6.0G/10G\r"
               "w.gguf: 100%|##########| 10G/10G\n    saved: models/w.gguf")

        async def go(app, pilot):
            await pilot.press("o")
            for _ in range(40):
                await pilot.pause(0.1)
                job = app.ctl.jobs.get(app.job_id)
                if job and not job.running:
                    break
            await pilot.pause(0.6)
            lines = [line.text for line in app.query_one("#log").lines]
            self.assertIn("w.gguf: 100%|##########| 10G/10G", lines)
            self.assertIn("    saved: models/w.gguf", lines)
            self.assertFalse([l for l in lines if "60%" in l or "10%|" in l], lines)
        self.drive(go, FakeControl(output=bar))

    def test_an_unfinished_line_keeps_only_its_latest_redraw(self):
        latest = self.tui_app.latest_redraw
        self.assertEqual(latest("a: 10%\ra: 20%\ra: 30%"), "a: 30%")
        self.assertEqual(latest("\ra: 30%"), "a: 30%")
        # A CR at the very end has not been written over yet.
        self.assertEqual(latest("a: 10%\ra: 30%\r"), "a: 30%\r")
        self.assertEqual(self.tui_app.visible(latest("a: 10%\ra: 30%\r")), "a: 30%")
        self.assertEqual(latest("no redraw"), "no redraw")
        # Thousands of redraws stay one redraw long.
        self.assertEqual(latest("\rx: 1%" * 5000), "x: 1%")

    def test_benchmark_run_ends_in_a_pick_that_starts(self):
        bench = self.bench

        class FakeRunner:
            def __init__(self, ctl, chosen, depth, emit, fidelity=False):
                self.chosen, self.depth, self.emit = chosen, depth, emit

            def cancel(self):
                pass

            def run(self):
                results = []
                for i, s in enumerate(self.chosen):
                    self.emit("setup", i, len(self.chosen), s)
                    self.emit("step", "Generating")
                    self.emit("log", "starting [b]%s[/b]\n" % s.id)
                    r = {"id": s.id, "variant": s.variant, "label": s.label,
                         "quant": s.quant, "mtp": s.mtp, "no_mtp": s.no_mtp,
                         "ctx_expected": s.ctx, "ctx": s.ctx, "load_s": 30.0,
                         "prefill_tps": 3000.0, "accept_pct": 70.0,
                         "gen_tps": 45.0 if s.no_mtp else 85.0}
                    results.append(r)
                    self.emit("result", r)
                doc = {"when": "now", "depth": self.depth, "machine": {},
                       "results": results}
                self.emit("done", doc, False)
                return doc

        bench.Runner = FakeRunner

        async def go(app, pilot):
            await pilot.press("b")
            await pilot.pause(0.1)
            screen = app.screen
            # The stock build is what this user runs, so only its two
            # setups start ticked; the abliterated pair is there to add.
            self.assertEqual(
                screen.query_one("#setups").selected, ["base", "base-nomtp"])
            await pilot.press("r")
            for _ in range(40):
                await pilot.pause(0.1)
                if screen.doc:
                    break
            self.assertEqual(screen.row_ids, ["base", "base-nomtp"])
            verdict = "\n".join(text for _, text in screen.verdict)
            self.assertIn("Pick: Qwen3.8-27B UD-Q5_K_XL, MTP", verdict)
            # Capitalised by hand: str.capitalize would print "cursor's".
            self.assertIn("which Cursor's agent needs.", verdict)
            # Pick the larger window instead, and start it.
            await pilot.press("tab", "down", "a")
            await pilot.pause(0.1)
            self.assertIsInstance(app.screen, self.tui_app.Confirm)
            await pilot.press("y")
            await pilot.pause(0.3)
            self.assertNotIsInstance(app.screen, self.tui_app.BenchScreen)
        _, ctl = self.drive(go)
        self.assertEqual(self.chosen, ["base-nomtp"])
        self.assertEqual(ctl.requests, [{"action": "start", "variant": "base",
                                         "quant": "UD-Q5_K_XL", "no_mtp": True, "local": False}])

    def test_a_choice_that_cannot_be_saved_still_starts(self):
        doc = {"when": "2026-12-01 10:00", "depth": "quick", "machine": {}, "results": [
            {"id": "base", "variant": "base", "label": "Qwen3.8-27B",
             "quant": "UD-Q5_K_XL", "mtp": True, "no_mtp": False,
             "ctx": 114688, "gen_tps": 85.0}]}
        self.bench.load = lambda: doc

        def refused(sid):
            raise PermissionError(13, "Permission denied", "kiln-benchmark.json")
        self.bench.choose = refused

        async def go(app, pilot):
            await pilot.press("b")
            await pilot.pause(0.1)
            await pilot.press("a")
            await pilot.pause(0.1)
            await pilot.press("y")
            await pilot.pause(0.3)
            self.assertTrue(app.is_running)
            self.assertTrue(any("The default was not saved" in n
                                for n in self.notices(app)), self.notices(app))
        _, ctl = self.drive(go)
        self.assertEqual([r["action"] for r in ctl.requests], ["start"])

    def test_the_key_is_masked_on_the_benchmark_screen(self):
        # With no tunnel to open, a start prints the key whole.
        key = "0123456789abcdef0123456789abcdef"

        async def go(app, pilot):
            await pilot.press("b")
            await pilot.pause(0.1)
            app.screen.feed("    API key: " + key[:9])
            app.screen.feed(key[9:] + "\n")
            await pilot.pause(0.1)
            said = "\n".join(line.text for line in
                             app.screen.query_one("#bench-log").lines)
            self.assertIn("API key: 012345\u2026cdef", said)
            self.assertNotIn(key, said)
        with mock.patch.object(self.tui_app.server, "read_key", return_value=key):
            self.drive(go)

    def test_no_quitting_from_a_dialog_over_a_running_benchmark(self):
        class SlowRunner:
            def __init__(self, ctl, chosen, depth, emit, fidelity=False):
                self.stopped = threading.Event()

            def cancel(self):
                self.stopped.set()

            def run(self):
                self.stopped.wait(20)

        self.bench.Runner = SlowRunner

        async def go(app, pilot):
            await pilot.press("b")
            await pilot.pause(0.1)
            screen = app.screen
            await pilot.press("r")
            await pilot.pause(0.2)
            self.assertIsNotNone(screen.runner)
            # ctrl+q belongs to the app, so it reaches action_quit from
            # the help screen too. Quitting there would leave the run's
            # server behind.
            await pilot.press("question_mark")
            await pilot.pause(0.1)
            await pilot.press("ctrl+q")
            await pilot.pause(0.2)
            self.assertTrue(app.is_running)
            self.assertFalse(screen.runner.stopped.is_set())
            screen.runner.cancel()
        self.drive(go)

    def test_quitting_stops_the_jobs_once(self):
        async def go(app, pilot):
            await pilot.press("q")
            await pilot.pause(0.2)
        ctl = CountingControl()
        app, _ = self.drive(go, ctl)
        self.assertFalse(app.is_running)
        app.stop_jobs()
        self.assertEqual(ctl.shutdowns, 1)

    def test_the_interpreter_exiting_does_not_stop_the_jobs_twice(self):
        # main() hands stop_jobs to atexit, so whatever ends the app,
        # an uncaught error included, runs it once more at the end.
        ctl = CountingControl()
        with mock.patch.object(self.tui_app.control, "Control",
                               return_value=ctl), \
                mock.patch.object(self.tui_app.KilnApp, "run"), \
                mock.patch.object(self.tui_app.atexit, "register") as reg:
            self.assertEqual(self.tui_app.main([]), 0)
        stop, = reg.call_args[0]
        stop()
        stop()
        self.assertEqual(ctl.shutdowns, 1)

    def test_only_the_events_that_close_the_window_stop_the_jobs(self):
        stops = []

        def stop():
            stops.append(True)

        self.assertFalse(self.tui_app.closing_event(0, stop))  # Ctrl+C
        self.assertEqual(stops, [])
        for event in (2, 5, 6):   # close, logoff, shutdown
            self.assertTrue(self.tui_app.closing_event(event, stop))
        self.assertEqual(len(stops), 3)

    @unittest.skipUnless(os.name == "nt", "a Windows console handler")
    def test_the_console_close_hook_is_registered_and_stops_the_jobs(self):
        import ctypes
        stops = []

        def stop():
            stops.append(True)

        hook = self.tui_app.console_close_hook(stop)
        self.addCleanup(ctypes.windll.kernel32.SetConsoleCtrlHandler,
                        hook, False)
        self.assertTrue(hook(2))       # called directly, no event sent
        self.assertEqual(stops, [True])

    @unittest.skipIf(os.name == "nt", "SIGHUP and SIGTERM are Unix signals")
    def test_hangup_and_term_stop_the_jobs_and_the_app_exits(self):
        # A closed terminal sends SIGHUP; kill sends SIGTERM. Either must
        # cancel the download, which runs in its own session and would
        # otherwise go on unseen, and then leave cleanly.
        here = os.path.dirname(os.path.abspath(__file__))
        harness = HANGUP_HARNESS % ([here, ROOT],)
        for sig in (signal.SIGHUP, signal.SIGTERM):
            with self.subTest(signal=sig.name):
                proc = subprocess.Popen(
                    [sys.executable, "-c", harness], stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE, universal_newlines=True)
                # If the child never says ready, the watchdog stops it so
                # the test fails instead of waiting forever.
                watchdog = threading.Timer(60, proc.kill)
                watchdog.start()
                try:
                    if proc.stdout.readline().strip() != "ready":
                        proc.kill()
                        self.fail("harness did not start: "
                                  + proc.communicate()[1])
                    os.kill(proc.pid, sig)
                    out, err = proc.communicate(timeout=60)
                finally:
                    watchdog.cancel()
                    proc.kill()
                lines = [x for x in out.splitlines() if x != "ready"]
                self.assertEqual(lines, ["cancelled", "exited"], err)
                self.assertEqual(proc.returncode, 0, err)

    def test_a_benchmark_that_crashes_leaves_the_app_running(self):
        bench = self.bench

        class CrashingRunner:
            def __init__(self, ctl, chosen, depth, emit, fidelity=False):
                self.chosen, self.emit = chosen, emit
                self.results = []

            def cancel(self):
                pass

            def run(self):
                s = self.chosen[0]
                self.emit("result", {
                    "id": s.id, "variant": s.variant, "label": s.label,
                    "quant": s.quant, "mtp": s.mtp, "no_mtp": s.no_mtp,
                    "ctx_expected": s.ctx, "ctx": s.ctx, "load_s": 30.0,
                    "prefill_tps": 3000.0, "accept_pct": 70.0,
                    "gen_tps": 85.0})
                raise RuntimeError("disk on fire")

        bench.Runner = CrashingRunner

        async def go(app, pilot):
            await pilot.press("b")
            await pilot.pause(0.1)
            screen = app.screen
            await pilot.press("r")
            for _ in range(40):
                await pilot.pause(0.1)
                if screen.runner is None:
                    break
            # The error is a notification; the screen is usable again and
            # keeps the setup that was measured before the crash.
            self.assertTrue(app.is_running)
            self.assertIsNone(screen.runner)
            self.assertEqual(screen.results["base"]["gen_tps"], 85.0)
            await pilot.press("escape")
            await pilot.pause(0.1)
            self.assertNotIsInstance(app.screen, self.tui_app.BenchScreen)
        self.drive(go)

    def test_a_result_that_could_not_be_saved_is_said_so_and_kept(self):
        bench = self.bench
        message = ("could not save kiln-benchmark.json: "
                   "[Errno 13] Permission denied")

        class UnsavedRunner:
            def __init__(self, ctl, chosen, depth, emit, fidelity=False):
                self.chosen, self.depth, self.emit = chosen, depth, emit

            def cancel(self):
                pass

            def run(self):
                results = [{"id": s.id, "variant": s.variant, "label": s.label,
                            "quant": s.quant, "mtp": s.mtp,
                            "no_mtp": s.no_mtp, "ctx_expected": s.ctx,
                            "ctx": s.ctx, "load_s": 30.0,
                            "prefill_tps": 3000.0, "accept_pct": 70.0,
                            "gen_tps": 85.0} for s in self.chosen]
                doc = {"when": "now", "depth": self.depth, "machine": {},
                       "results": results, "save_error": message}
                self.emit("done", doc, False)
                return doc

        bench.Runner = UnsavedRunner

        async def go(app, pilot):
            said = []
            notify = app.notify

            def record(text, **kw):
                said.append((text, kw))
                notify(text, **kw)

            app.notify = record
            await pilot.press("b")
            await pilot.pause(0.1)
            screen = app.screen
            await pilot.press("r")
            for _ in range(40):
                await pilot.pause(0.1)
                if screen.doc:
                    break
            # The results stay in the table, and the reason is an error
            # notification, shown as text: the path has brackets in it.
            self.assertEqual(screen.row_ids, ["base", "base-nomtp"])
            errors = [(t, kw) for t, kw in said
                      if kw.get("severity") == "error"]
            self.assertEqual([t for t, _ in errors], [message])
            self.assertFalse(errors[0][1]["markup"])
        self.drive(go)


    # ---- the Activity dashboard ----------------------------------

    GPU = {"util": 97.0, "used_mib": 29400.0, "total_mib": 32607.0,
           "watts": 412.0, "temp": 64.0}

    def gpu_answering(self, answer):
        calls = []

        def gpu_now():
            calls.append(True)
            return answer
        self.tui_app.GPU_NOW = gpu_now
        return calls

    def serve_log(self, text, mode="w"):
        with open(self.tui_app.SERVER_LOG, mode, encoding="utf-8",
                  newline="\n") as fh:
            fh.write(text)

    async def until(self, pilot, check, seconds=8.0):
        for _ in range(int(seconds / 0.05)):
            if check():
                return True
            await pilot.pause(0.05)
        return check()

    def replies(self, app):
        return (app.usage or {}).get("session", {}).get("requests")

    def stats_text(self, app):
        """What the numbers side shows, as plain lines: every one, with
        the server's slots and window as the app passes them."""
        srv = app.status["server"]
        return [t.plain for t in self.tui_app.stats_view(
            app.usage, app.gpu, srv.get("ctx") or 0,
            slots=srv.get("slots", 1), suggest=srv.get("slots_suggested", 1),
            window=self.tui_app.window_parts(srv))]

    def server_log_lines(self, app):
        return [line.text for line in app.query_one("#srvlog").lines]

    def feed_text(self, app):
        """The readable log without the time of day each line starts
        with, which every line must have."""
        lines = self.server_log_lines(app)
        for line in lines:
            self.assertRegex(line, r"^\d\d:\d\d  \S")
        return [line[7:] for line in lines]

    def test_serving_splits_activity_into_the_log_and_the_numbers(self):
        from test_serverlog import CLEAN_MTP_ON, CLEAN_STARTUP, MTP_ON, STARTUP
        self.serve_log(STARTUP + MTP_ON)
        self.gpu_answering(self.GPU)

        async def go(app, pilot):
            self.assertTrue(await self.until(
                pilot, lambda: self.replies(app) == 1 and app.gpu))
            await pilot.pause(0.1)
            self.assertEqual(app.shown, "dash")
            box, stats = app.query_one("#activity"), app.query_one("#stats")
            self.assertTrue(app.query_one("#bottom").has_class("-dash"))
            self.assertTrue(app.query_one("#srv").display)
            self.assertTrue(stats.display)
            self.assertFalse(app.query_one("#log").display)
            self.assertEqual(self.feed_text(app),
                             CLEAN_STARTUP + CLEAN_MTP_ON)
            # Half each: the numbers had a fixed 48 columns, which a
            # user found too small beside the log.
            self.assertLessEqual(abs(box.outer_size.width
                                     - stats.outer_size.width), 1)
            self.assertGreater(stats.outer_size.width, 55)
            # A panel of its own, named as the others are, that says
            # what its numbers are of and where each is explained.
            self.assertEqual(str(stats.border_title), "Run statistics")
            self.assertEqual(str(stats.border_subtitle),
                             "since the server started  ·  e explains")
            text = self.stats_text(app)
            self.assertEqual(text[0], "Now      idle · last reply 152 t/s")
            self.assertIn("Speed    █  152 t/s · last reply", text)
            self.assertIn("Prompt   1.1k t/s · first token 0.9 s", text)
            self.assertIn("Cache    98% of prompt tokens reused", text)
            self.assertIn("MTP      41% kept · avg 2.2 tokens", text)
            self.assertTrue([t for t in text
                             if t.startswith("Session  1 request · up ")],
                            text)
            self.assertIn("Tokens   1.0k in · 1.3k out", text)
            # The window the Server panel shows (114,688), not the log's.
            self.assertIn("Context  ██████░░░░░░  61k of 115k", text)
            self.assertIn("GPU      97% · 28.7/32 GB · 412 W · 64°C", text)
            self.assertIn("All time 1 request · 1.0k in · 1.3k out", text)
            # One conversation so far, on one slot: it says so, as
            # the Agents line is always there now.
            self.assertIn("Agents   1 slot \u00b7 one conversation at a time",
                          text)
            # The window, and that no optimizer record explains it.
            self.assertIn("Window   112K \u00b7 optimizer off: no VRAM check",
                          text)
            # No quant from the server (an older status): the label alone.
            self.assertEqual(str(box.border_title),
                             "Activity  ·  Qwen3.8-27B")
            self.assertEqual(str(box.border_subtitle), "serving  ·  v raw log")
            # Idle, there is no live line under the log.
            self.assertFalse(app.query_one("#srvlive").display)
        self.drive(go, FakeControl(canned_status("ready")))

    def test_the_dashboard_title_names_the_quant_that_serves(self):
        # As in the approved mockup: "Activity · Qwen4-35B-A3B Q4_K".
        # The quant is the server's own (status reads its weights file),
        # not the row's: here the row says UD-Q5_K_XL.
        from test_serverlog import MTP_ON, STARTUP
        self.serve_log(STARTUP + MTP_ON)
        served = canned_status("ready")
        served["server"]["quant"] = "Q8_0"
        stranger = canned_status("ready")
        stranger["server"].update(alias="someone-elses", quant="Q8_0")
        for status, title in ((served, "Qwen3.8-27B Q8_0"),
                              (stranger, "someone-elses")):
            async def go(app, pilot):
                self.assertTrue(await self.until(
                    pilot, lambda: app.shown == "dash"))
                self.assertEqual(str(app.query_one("#activity").border_title),
                                 "Activity  ·  " + title)
            with self.subTest(title=title):
                self.drive(go, FakeControl(status))

    def test_a_request_in_flight_is_said_once(self):
        # Beside the numbers, their first line says it. The line under
        # the log is for the log shown alone, on a narrow terminal.
        from test_serverlog import MTP_ON, STARTUP
        cut = MTP_ON.index("\n", MTP_ON.index("n_gen =    935")) + 1
        self.serve_log(STARTUP + MTP_ON[:cut])

        async def wide(app, pilot):
            self.assertTrue(await self.until(
                pilot, lambda: app.usage and app.shown == "dash"
                and self.stats_text(app)[0]
                == "Now      writing a reply  ▶ 162 t/s"))
            await pilot.pause(0.1)
            self.assertFalse(app.query_one("#srvlive").display)
        self.drive(wide, FakeControl(canned_status("ready")))

        async def narrow(app, pilot):
            self.assertTrue(await self.until(
                pilot, lambda: app.usage and app.shown == "stats"))
            self.assertFalse(app.query_one("#srvlive").display)
            await pilot.press("a")
            live = app.query_one("#srvlive")
            self.assertTrue(await self.until(pilot, lambda: live.display))
            self.assertEqual(app.shown, "srvlog")
            self.assertEqual(str(live.render()).strip(),
                             "writing  935 tok  162 t/s")
        self.drive(narrow, FakeControl(canned_status("ready")), size=(80, 40))

    def stats_drawn(self, app):
        """What the mounted #stats draws, as plain lines without its
        border: not what stats_view returns."""
        from textual.geometry import Region
        stats = app.query_one("#stats")
        drawn = [strip.text.strip(" \u2502\u2503\u258f")
                 for strip in stats.render_lines(
                     Region(0, 0, stats.outer_size.width,
                            stats.outer_size.height))]
        # Less the panel's own top and bottom edges.
        return [t.strip() for t in drawn
                if t.strip() and t.strip()[0] not in "\u256d\u2570"], stats

    def test_the_numbers_side_fits_its_pane_with_big_totals(self):
        # What #stats draws, with the all-time line at its widest. Tall
        # enough for every line: at the default size the all-time line
        # gives way (the next test).
        from test_serverlog import MTP_OFF, MTP_ON, STARTUP
        os.makedirs(os.path.dirname(self.tui_app.USAGE_FILE))
        with open(self.tui_app.USAGE_FILE, "w", encoding="utf-8") as fh:
            json.dump({"totals": {"requests": 1203, "errors": 2,
                                  "prompt_tokens": 48100000,
                                  "gen_tokens": 3120000}}, fh)
        self.serve_log(STARTUP + MTP_OFF + MTP_ON)
        self.gpu_answering(self.GPU)

        async def go(app, pilot):
            self.assertTrue(await self.until(
                pilot, lambda: self.replies(app) == 2 and app.gpu))
            await pilot.pause(0.3)
            drawn, stats = self.stats_drawn(app)
            self.assertLessEqual(len(drawn), stats.content_size.height)
            self.assertFalse([t for t in drawn if "\u2026" in t], drawn)
            self.assertEqual(len(drawn), 12, drawn)
            self.assertEqual(drawn[-1],
                             "All time 1.2k requests · 48M in · 3.1M out")
            self.assertTrue(drawn[-2].startswith("GPU      97%"), drawn)
            self.assertEqual(drawn[0], "Now      idle · last reply 152 t/s")
        self.drive(go, FakeControl(canned_status("ready")), size=(120, 50))

    def test_a_short_pane_keeps_the_speeds(self):
        # At the default 120x40 Run statistics has 7 rows for 12 lines.
        # The all-time line goes, then the GPU's, the draft model's, a
        # Window line with nothing to explain, and the cache's; the
        # reply speeds, the prompt line and the Agents line stay.
        from test_serverlog import MTP_OFF, MTP_ON, STARTUP
        self.serve_log(STARTUP + MTP_OFF + MTP_ON)
        self.gpu_answering(self.GPU)

        async def go(app, pilot):
            self.assertTrue(await self.until(
                pilot, lambda: self.replies(app) == 2 and app.gpu))
            await pilot.pause(0.3)
            drawn, stats = self.stats_drawn(app)
            self.assertEqual(stats.content_size.height, 7)
            self.assertEqual(drawn[:4], [
                "Now      idle · last reply 152 t/s",
                "Speed    █▅  152–249 t/s · last 2 replies",
                "Prompt   1.1k t/s · first token 0.9 s",
                "Agents   1 slot · one conversation at a time"], drawn)
            self.assertEqual([t.split()[0] for t in drawn[4:]],
                             ["Session", "Tokens", "Context"], drawn)
        self.drive(go, FakeControl(canned_status("ready")))

    def test_while_a_model_serves_the_numbers_keep_six_lines(self):
        # At 120x30, the usual window, Run statistics had two lines while
        # Models kept four rows of models. Serving, Models gives up rows
        # first (down to one model) until the numbers have six lines, and
        # Estimated speed keeps its place.
        from test_serverlog import MTP_OFF, MTP_ON, STARTUP
        self.serve_log(STARTUP + MTP_OFF + MTP_ON)
        self.gpu_answering(self.GPU)
        ui = self.tui_app

        async def go(app, pilot):
            self.assertTrue(await self.until(
                pilot, lambda: self.replies(app) == 2 and app.gpu))
            for width, height in ((120, 30), (100, 30), (120, 34),
                                  (120, 40)):
                await pilot.resize_terminal(width, height)
                await pilot.pause(0.4)
                stats = app.query_one("#stats")
                table = app.query_one("#models")
                box = app.query_one("#speed")
                where = "%dx%d: %s" % (width, height, [
                    (w, app.query_one(w).outer_size.height) for w in
                    ("#next", "#server", "#models", "#speed", "#bottom")])
                lines = stats.content_size.height
                if lines < ui.DASH_LINES:
                    self.assertEqual(table.outer_size.height,
                                     ui.MODELS_MIN, where)
                if height >= 40:
                    self.assertGreaterEqual(lines, ui.DASH_LINES, where)
                self.assertLessEqual(box.region.bottom, height - 1, where)
                self.assertEqual(app.screen.max_scroll_y, 0, where)
        self.drive(go, FakeControl(canned_status("ready")), size=(120, 40))

    def test_fidelity_lines_give_way_to_the_numbers(self):
        # With both setups checked, Estimated speed is ten rows of a
        # 30-row terminal, and Run statistics had one line left.
        from test_serverlog import MTP_OFF, MTP_ON, STARTUP
        self.serve_log(STARTUP + MTP_OFF + MTP_ON)
        self.gpu_answering(self.GPU)
        self.with_reference()
        self.bench.load = lambda: self.fidelity_doc()
        ui = self.tui_app

        async def go(app, pilot):
            self.assertTrue(await self.until(
                pilot, lambda: self.replies(app) == 2 and app.gpu))
            for width, height, whole in ((120, 44, True), (120, 30, False),
                                         (90, 30, False), (120, 36, False),
                                         (90, 44, True)):
                await pilot.resize_terminal(width, height)
                await self.until(pilot, lambda: (
                    "agreement" in self.speed_text(app)[1]) == whole, 3)
                await pilot.pause(0.4)
                text = self.speed_text(app)[1]
                stats = app.query_one("#stats").content_size.height
                where = "%dx%d, %d lines: %s" % (width, height, stats, text)
                self.assertIn("240 t/s generating", text, where)
                self.assertEqual("agreement" in text, whole, where)
                self.assertGreaterEqual(stats, 4, where)
                if whole:
                    self.assertGreaterEqual(stats, ui.DASH_LINES, where)
                # The panel is as tall as what it says.
                self.assertEqual(app.screen.max_scroll_y, 0, where)
        self.drive(go, FakeControl(canned_status("ready")), size=(120, 40))

    def test_the_agents_line_outlasts_the_token_counts(self):
        # With four lines of room the subagents' line stays: it is there
        # only once conversations have shared the server.
        from test_serverlog import MTP_ON, STARTUP, feed
        from kiln.core import usage
        s = usage.Session()
        for e in feed(STARTUP + MTP_ON)[0]:
            s.add(e)
        now = 1000000.0
        snap = {"session": s.view(), "caught_up": True, "read": 1.0,
                "started": now - 60, "mtime": now - 2,
                "alltime": {"requests": 1, "errors": 0, "prompt_tokens": 9,
                            "gen_tokens": 9}}
        drawn = [t.plain.split()[0] for t in self.tui_app.stats_view(
            snap, now=now, rows=4, slots=4, suggest=4, ctx_max=262144)]
        self.assertEqual(drawn, ["Now", "Agents", "Session", "Context"])

    def server_drawn(self, app):
        """What the mounted Server panel draws, as plain lines inside
        its border."""
        from textual.geometry import Region
        box = app.query_one("#server")
        lines = [strip.text for strip in box.render_lines(
            Region(0, 0, box.outer_size.width, box.outer_size.height))]
        return [line.strip(" \u2502") for line in lines[1:-1]]

    def test_the_server_panel_never_breaks_a_fact_across_lines(self):
        # "4 slots" once wrapped to a line of its own under the panel's
        # edge, and "tunnel on" broke as "tunnel" / "on   m/l".
        st = canned_status("ready")
        st["server"].update(alias="muse-glimmer-1.5-30b", ctx=983040,
                            slots=4, vision=True)
        st["models"][0].update(label="Muse Glimmer 1.5 30B", quant="Q4_K",
                               alias="muse-glimmer-1.5-30b", draft="DFlash",
                               slots=4)

        async def go(app, pilot):
            for width, vision in ((120, False), (80, True)):
                await pilot.resize_terminal(width, 40)
                await pilot.pause(0.4)
                drawn = self.server_drawn(app)
                where = "%d: %s" % (width, drawn)
                self.assertTrue(drawn[0].startswith(
                    "\u25cf serving  muse-glimmer-1.5-30b  \u00b7  960K "
                    "context  \u00b7  4 slots"), where)
                self.assertEqual("vision" in drawn[0], vision, where)
                self.assertTrue(drawn[1].startswith("URL"), where)
                start = next(i for i, line in enumerate(drawn)
                             if line.startswith("Start"))
                self.assertIn("4 slots", drawn[start], where)
                # The tunnel on the row, or whole on the next line.
                said = drawn[start] + " / " + drawn[start + 1].strip()
                self.assertTrue("\u00b7  tunnel on   m/l" in drawn[start]
                                or drawn[start + 1].strip()
                                == "tunnel on   m/l", said)
        self.drive(go, FakeControl(st), size=(120, 40))

    def test_help_and_explain_fit_their_box(self):
        # The box is 72 wide, less its border and padding: a longer line
        # wraps back to the left edge.
        ui = self.tui_app
        rows = [{"label": "Qwen4-35B-A3B abliterated", "quant": "Q4_K",
                 "ctx": 212992, "slots_suggested": 4}]
        for name, text in (("help", ui.help_text(())),
                           ("explain", ui.explain_text("DFlash", rows, 4))):
            for line in text.splitlines():
                self.assertLessEqual(len(line), 66, (name, line))

    def test_explain_says_what_the_new_rows_are(self):
        text = self.tui_app.explain_text("MTP", (), 1)
        for said in ("Judge", "with no answer", "Switch", "kiln switch",
                     "Reported for the RTX 5090 32 GB", "kiln share",
                     "(kiln optimize): the Server line says what it got"):
            self.assertIn(said, text)

    def test_the_numbers_side_never_shows_text_from_the_log(self):
        from test_serverlog import MTP_ON, STARTUP
        secret = "please summarise my secret plan"
        self.serve_log(STARTUP + "9.00.000.001 E srv  send_error: task id = 1,"
                       " error: Failed to parse: " + secret + "\n" + MTP_ON)

        async def go(app, pilot):
            self.assertTrue(await self.until(
                pilot, lambda: self.replies(app) == 2))
            await pilot.pause(0.1)
            self.assertNotIn("secret", "\n".join(self.stats_text(app)))
            # The failure is counted, as a request and as failed.
            text = self.stats_text(app)
            self.assertIn("Tokens   1.0k in · 1.3k out", text)
            self.assertTrue(any(
                t.startswith("Session  2 requests · 1 failed · up ")
                for t in text), text)
            self.assertNotIn("secret", "\n".join(self.server_log_lines(app)))
        self.drive(go, FakeControl(canned_status("ready")))

    def test_v_shows_the_raw_log_with_the_key_masked(self):
        from test_serverlog import MTP_ON, STARTUP
        key = "sk-" + "a" * 40 + "WXYZ"
        self.serve_log(STARTUP + "0.07.000.000 I srv  key %s\n" % key + MTP_ON)

        async def go(app, pilot):
            with mock.patch.object(self.tui_app.server, "read_key",
                                   return_value=key):
                self.assertTrue(await self.until(
                    pilot, lambda: self.replies(app) == 1))
                await pilot.pause(0.1)
                await pilot.press("v")
                await pilot.pause(0.2)
                self.assertTrue(app.raw_log)
                raw = "\n".join(self.server_log_lines(app))
                self.assertIn("print_timing", raw)
                self.assertIn("sk-aaa", raw)
                self.assertNotIn(key, raw.replace("\n", ""))
                self.assertIn("v readable log",
                              str(app.query_one("#activity").border_subtitle))
                await pilot.press("v")
                await pilot.pause(0.2)
                self.assertFalse(app.raw_log)
                self.assertEqual(self.feed_text(app)[0], "server starting")
        self.drive(go, FakeControl(canned_status("ready")))

    def test_a_narrow_terminal_shows_the_numbers_or_the_log(self):
        from test_serverlog import MTP_ON, STARTUP
        self.serve_log(STARTUP + MTP_ON)

        async def go(app, pilot):
            self.assertTrue(await self.until(
                pilot, lambda: self.replies(app) == 1))
            await pilot.pause(0.1)
            self.assertEqual(app.shown, "stats")
            # The numbers alone: their panel has the row, and says
            # underneath what Activity would have.
            self.assertFalse(app.query_one("#activity").display)
            self.assertTrue(app.query_one("#stats").display)
            self.assertFalse(app.check_action("raw_log", ()))
            self.assertEqual(str(app.query_one("#stats").border_subtitle),
                             "serving  ·  a server log")
            await pilot.press("a")
            await pilot.pause(0.2)
            self.assertEqual(app.shown, "srvlog")
            self.assertTrue(app.query_one("#activity").display)
            self.assertTrue(app.query_one("#srv").display)
            self.assertFalse(app.query_one("#stats").display)
            self.assertTrue(app.check_action("raw_log", ()))
            self.assertIn("model loaded", self.feed_text(app))
            await pilot.press("a")
            await pilot.pause(0.1)
            self.assertEqual(app.shown, "stats")
            # Wide again: the two side by side.
            await pilot.resize_terminal(120, 40)
            await pilot.pause(0.3)
            self.assertEqual(app.shown, "dash")
        self.drive(go, FakeControl(canned_status("ready")), size=(80, 40))

    def job_control(self, code=0, seconds=0.0):
        """A FakeControl whose jobs print a line, take seconds, and exit
        with code."""
        script = ("import sys, time; print('job says hi'); sys.stdout.flush();"
                  " time.sleep(%r); sys.exit(%d)" % (seconds, code))

        class Ctl(FakeControl):
            def run(self, req):
                control.build_args(req)
                self.requests.append(req)
                job = control.Job(str(len(self.jobs) + 1), req["action"],
                                  control.title_for(req), ["x"])
                self.jobs[job.id] = job
                job.start([sys.executable, "-c", script], lambda: None)
                return job
        return Ctl(canned_status("ready"))

    def test_c_asks_before_it_stops_a_model_that_serves(self):
        # On macOS and Linux start.sh stays in the foreground, so its job
        # still runs while the model serves: c killed it without a word.
        async def start(app, pilot, state, alias):
            job = control.Job("9", "start", "Start", ["start", "base"])
            job.cancel = lambda: cancelled.append(state)
            app.ctl.jobs["9"] = job
            app.attach(job)
            app.status["server"].update(state=state, alias=alias)
            await pilot.press("c")
            await pilot.pause(0.1)

        async def go(app, pilot):
            await start(app, pilot, "loading", "")
            self.assertEqual(cancelled, ["loading"])
            # The model it replaces, still up while the new one starts.
            await start(app, pilot, "ready", "alias-9b")
            self.assertEqual(cancelled, ["loading", "ready"])
            for alias in ("", control.hardware.MODELS["base"]["alias"]):
                await start(app, pilot, "ready", alias)
                self.assertIsInstance(app.screen, self.tui_app.Confirm)
                self.assertEqual(app.screen.heading, "Stop the server?")
                await pilot.press("escape")
                await pilot.pause(0.1)
            self.assertEqual(cancelled, ["loading", "ready"])
            self.assertEqual(app.ctl.requests, [])
        cancelled = []
        self.drive(go, FakeControl(canned_status("ready")))

    def test_a_job_that_never_ran_is_said(self):
        # kiln could not be started: it is over before the first look.
        ctl, said = self.job_control(), []

        def run(req):
            job = control.Job("1", req["action"], "Set up OpenCode", ["x"])
            ctl.jobs["1"] = job
            job.start([os.path.join(ROOT, "no-such-program")], lambda: None)
            return job
        ctl.run = run

        async def go(app, pilot):
            app.notify = lambda text, **kw: said.append(text)
            await pilot.press("o")
            self.assertTrue(await self.job_done(app, pilot))
            self.assertIn("Set up OpenCode failed (exit 127). The output is "
                          "under Activity.", said)
        self.drive(go, ctl)

    async def job_done(self, app, pilot):
        return await self.until(pilot, lambda: (
            app.job_id and not app.ctl.jobs[app.job_id].running
            and app.job_reported and app.job_state != "running"))

    def test_a_job_has_activity_while_it_runs_then_hands_it_back(self):
        async def go(app, pilot):
            await self.until(pilot, lambda: app.shown == "dash")
            await pilot.press("o")            # OpenCode: no confirmation
            await pilot.pause(0.3)
            # Its single log, as when nothing serves.
            self.assertEqual(app.shown, "job")
            self.assertFalse(app.query_one("#activity").has_class("-dash"))
            self.assertTrue(app.query_one("#log").display)
            self.assertTrue(app.check_action("activity_view", ()))
            self.assertTrue(await self.job_done(app, pilot))
            await pilot.pause(0.2)
            self.assertEqual(app.shown, "dash")     # done: back
            # a shows its output again, and the dashboard after it.
            await pilot.press("a")
            await pilot.pause(0.2)
            self.assertEqual(app.shown, "job")
            lines = [line.text for line in app.query_one("#log").lines]
            self.assertIn("job says hi", lines)
            self.assertIn("a dashboard",
                          str(app.query_one("#activity").border_subtitle))
            await pilot.press("a")
            await pilot.pause(0.1)
            self.assertEqual(app.shown, "dash")
        self.drive(go, self.job_control(seconds=1.0))

    def test_a_job_that_fails_keeps_its_output_on_screen(self):
        async def go(app, pilot):
            await self.until(pilot, lambda: app.shown == "dash")
            await pilot.press("o")
            self.assertTrue(await self.job_done(app, pilot))
            await pilot.pause(0.2)
            self.assertEqual(app.shown, "job")
            self.assertIn("failed, exit 3",
                          str(app.query_one("#activity").border_subtitle))
        self.drive(go, self.job_control(code=3))

    def test_with_nothing_serving_activity_is_the_single_log(self):
        calls = self.gpu_answering(self.GPU)

        async def go(app, pilot):
            await pilot.pause(0.5)
            self.assertEqual(app.shown, "job")
            self.assertFalse(app.query_one("#srv").display)
            self.assertFalse(app.query_one("#stats").display)
            self.assertFalse(app.check_action("activity_view", ()))
            self.assertFalse(app.check_action("raw_log", ()))
            await pilot.press("v", "a")
            await pilot.pause(0.1)
            self.assertFalse(app.raw_log)
        self.drive(go)
        self.assertEqual(calls, [])          # no GPU line to fill

    def test_the_dashboard_keys_do_nothing_under_another_screen(self):
        async def go(app, pilot):
            await self.until(pilot, lambda: app.shown == "dash")
            await pilot.press("question_mark")
            await pilot.pause(0.1)
            self.assertIsInstance(app.screen, self.tui_app.Help)
            await pilot.press("v", "a")
            await pilot.pause(0.1)
            self.assertIsInstance(app.screen, self.tui_app.Help)
            self.assertFalse(app.raw_log)
            self.assertEqual(app.shown, "dash")
        self.drive(go, FakeControl(canned_status("ready")))

    def test_e_explains_the_statistics_and_the_intelligence_column(self):
        text = self.tui_app.explain_text("DFlash")
        # Every label Run statistics can draw is explained, the draft
        # model's under the name it is drawn with.
        for label in ("Now", "Speed", "Prompt", "Cache", "DFlash", "Agents",
                      "Session", "Tokens", "Context", "GPU", "All time"):
            self.assertRegex(text, r"(?m)^  %s +\S" % label)
        self.assertNotIn("%", text.replace("%s", ""))
        self.assertRegex(self.tui_app.explain_text(), r"(?m)^  MTP +\S")
        # What the Intelligence column is: the 0-100 index by its own
        # name and the day it was read, then what "PI" in a cell is,
        # with the two models that fix that scale.
        for said in ("Intelligence Index v5.1", "read 2026-12-19",
                     "0 to 100", "nine evaluations", '"PI 298"',
                     "Index v1", "o3-mini", "220", "GPT-5.5 (xhigh) is 320",
                     "Do not", '"unrated"'):
            self.assertIn(said, text)
        cell = self.tui_app.intelligence_cell
        self.assertEqual(cell({"intelligence_index": 31,
                               "progress_index": 324}), "31")
        self.assertEqual(cell({"intelligence_index": None,
                               "progress_index": 298}), "PI 298")
        self.assertEqual(cell({"progress_index": None}), "unrated")
        self.assertEqual(cell({}), "unrated")
        # The box is 72 cells: less its border, padding and scrollbar.
        self.assertLessEqual(max(len(x) for x in text.splitlines()), 65)

        async def go(app, pilot):
            await pilot.press("e")
            await pilot.pause(0.2)
            self.assertIsInstance(app.screen, self.tui_app.Help)
            shown = str(app.screen.query_one("#help-text").render())
            self.assertIn("Run statistics", shown)
            self.assertIn("Intelligence", shown)
            # Longer than a short terminal: it scrolls.
            box = app.screen.query_one("#help")
            self.assertGreater(box.max_scroll_y, 0)
            await pilot.press("pagedown")
            await pilot.pause(0.2)
            self.assertGreater(box.scroll_y, 0)
            # Under it the main screen's keys do nothing, e included.
            self.assertFalse(app.check_action("explain", ()))
            await pilot.press("e")
            await pilot.pause(0.2)
            self.assertNotIsInstance(app.screen, self.tui_app.Help)
        self.drive(go, FakeControl(canned_status("ready")), size=(100, 30))

    def test_the_same_thing_again_is_counted_not_repeated(self):
        # A user's Activity was six "refused a request" lines among
        # fourteen. Now a line that says what the last one said is that
        # line once more, counted, and each says when it happened.
        from test_serverlog import REFUSED, STARTUP, STOPPING, later
        self.serve_log(STARTUP + REFUSED)

        async def go(app, pilot):
            self.assertTrue(await self.until(
                pilot, lambda: len(self.server_log_lines(app)) == 5))
            last = "refused a request: wrong or no API key"
            self.assertEqual(self.feed_text(app)[-1], last)
            self.serve_log(REFUSED + REFUSED, "a")
            self.assertTrue(await self.until(
                pilot, lambda: self.server_log_lines(app)[-1].endswith(
                    "\u00d73")), self.server_log_lines(app))
            self.assertEqual(len(self.server_log_lines(app)), 5)
            self.assertEqual(self.feed_text(app)[-1], last + "  \u00d73")
            # Something else between, and the count starts again.
            self.serve_log(later(STOPPING, -312) + later(REFUSED, 1), "a")
            self.assertTrue(await self.until(
                pilot, lambda: len(self.server_log_lines(app)) == 7))
            self.assertEqual(self.feed_text(app)[-2:],
                             ["server stopping", last])
            # v and back draws the same lines.
            before = self.feed_text(app)
            await pilot.press("v", "v")
            await pilot.pause(0.2)
            self.assertEqual(self.feed_text(app), before)
        # Wide enough that no line of the log wraps.
        self.drive(go, FakeControl(canned_status("ready")), size=(150, 40))

    def test_a_readable_line_says_when_it_happened(self):
        # From the log's own clock and when the run began: a line 40
        # minutes into a run that began at 14:00 says 14:40.
        ui = self.tui_app
        started = time.mktime((2026, 12, 19, 14, 0, 0, 0, 0, -1))
        self.assertEqual(ui.feed_line([None, 2400.0, "model loaded", 1],
                                      started), "14:40  model loaded")
        self.assertEqual(ui.feed_line([None, 2400.0, "refused", 4], started),
                         "14:40  refused  \u00d74")
        # Until the log has been read to its end the run's start is not
        # known: the line is drawn without a time, not with a wrong one.
        self.assertEqual(ui.feed_line([None, 2400.0, "model loaded", 1],
                                      None), "model loaded")
        # A run that is over keeps the times its lines were given.
        self.assertEqual(ui.feed_line(["09:15", None, "server stopping", 1],
                                      started), "09:15  server stopping")
        from test_serverlog import MTP_ON, STARTUP, later
        self.serve_log(STARTUP + MTP_ON)
        watch = ui.Watch(ui.SERVER_LOG, ui.USAGE_FILE)
        while watch.step()[3]:
            pass
        first, timed = watch.feed()
        self.assertTrue(timed)
        # The server starts again: the first run's lines keep theirs.
        self.serve_log(later(STARTUP, 0))
        while watch.step()[3]:
            pass
        again, _ = watch.feed()
        self.assertEqual(again[:len(first)], first)
        self.assertEqual(len(again), 2 * len(first))
        self.assertEqual([e[1] for e in list(watch.clean)[:len(first)]],
                         [None] * len(first))

    def test_the_speed_line_says_what_its_bars_are(self):
        text = self.tui_app.spark_text
        self.assertEqual(text([152.4]), "\u2588  152 t/s \u00b7 last reply")
        self.assertEqual(text([152.4, 249.3]),
                         "\u2585\u2588  152\u2013249 t/s \u00b7 last 2 replies")
        recent = [170 + 22.5 * i for i in range(20)]
        whole = text(recent)
        self.assertTrue(whole.endswith("  170\u2013598 t/s \u00b7 last 20 replies"))
        self.assertEqual(len(whole.split()[0]), 20)
        # Short of room it shows fewer replies, and says how many, down
        # to SPARK_MIN; then all it can without the count.
        fewer = text(recent, len(whole) - 3)
        self.assertLessEqual(len(fewer), len(whole) - 3)
        self.assertRegex(fewer, r"last 1\d replies$")
        self.assertEqual(len(fewer.split()[0]),
                         int(fewer.split()[-2]))
        tight = text(recent, 30)
        self.assertLessEqual(len(tight), 30)
        self.assertNotIn("last", tight)
        self.assertRegex(tight, r" t/s$")

    def test_agents_are_counted_once_conversations_share_the_server(self):
        from test_serverlog import STARTUP, TURNS
        self.serve_log(STARTUP + TURNS)

        async def go(app, pilot):
            self.assertTrue(await self.until(
                pilot, lambda: self.replies(app) == 3))
            await pilot.pause(0.1)
            text = self.stats_text(app)
            self.assertIn("Agents   1 slot \u00b7 2 switches, 1.9 s \u00b7 "
                          "2 waited", text)
            self.assertIn("Cache    100% of prompt tokens reused", text)
        self.drive(go, FakeControl(canned_status("ready")), size=(120, 50))
        parts = self.tui_app.agents_parts
        # A log that does not say how its slot was chosen; one
        # conversation; one new conversation begun: one slot, and
        # nothing has shared it.
        alone = ["1 slot", "one conversation at a time"]
        self.assertEqual(parts(None), alone)
        self.assertEqual(parts({"of": 9, "waited": 0, "switches": 0,
                                "switch_s": 0.0}), alone)
        self.assertEqual(parts({"of": 9, "waited": 0, "switches": 1,
                                "switch_s": 0.4}), alone)
        self.assertEqual(parts({"of": 9, "waited": 1, "switches": 0,
                                "switch_s": 0.0}), ["1 slot", "1 waited"])
        busy = {"of": 223, "waited": 69, "switches": 76, "switch_s": 57.3}
        self.assertEqual(parts(busy), ["1 slot", "76 switches, 57 s",
                                       "69 waited"])
        # kiln slots. One slot and a window with room for more: the
        # setting that would end the waiting, once there has been some.
        self.assertEqual(parts(busy, 1, 4), ["1 slot", "76 switches, 57 s",
                                             "69 waited", "try kiln slots 4"])
        self.assertEqual(parts(None, 1, 4), alone)
        self.assertEqual(parts({"of": 9, "waited": 0, "switches": 1,
                                "switch_s": 0.4}, 1, 4), alone)
        # Turns taken with nobody waiting: more slots would gain nothing.
        self.assertEqual(parts({"of": 9, "waited": 0, "switches": 5,
                                "switch_s": 2.0}, 1, 4),
                         ["1 slot", "5 switches, 2.0 s"])
        # More slots: how many, from the first request on.
        self.assertEqual(parts(None, 4, 4), ["4 slots"])
        self.assertEqual(parts(busy, 4, 4), ["4 slots", "76 switches, 57 s",
                                             "69 waited"])
        # And the most requests that have run at once: said from two
        # up, never more than the slots, and not with one slot.
        self.assertEqual(parts(dict(busy, at_once=3), 4, 4),
                         ["4 slots", "up to 3 at once", "76 switches, 57 s",
                          "69 waited"])
        self.assertEqual(parts(dict(busy, at_once=9), 4, 4)[1],
                         "up to 4 at once")
        self.assertEqual(parts(dict(busy, at_once=1), 4, 4),
                         ["4 slots", "76 switches, 57 s", "69 waited"])
        self.assertEqual(parts(dict(busy, at_once=2)),
                         ["1 slot", "76 switches, 57 s", "69 waited"])
        quiet = {"of": 2, "waited": 0, "switches": 0, "switch_s": 0.0,
                 "at_once": 2}
        self.assertEqual(parts(quiet, 4, 4), ["4 slots", "up to 2 at once"])

    def test_the_agents_line_says_the_servers_slots(self):
        # One conversation so far: with one slot, that it runs one at a
        # time (a user missed the line when it said nothing), and with
        # four, that there are four.
        from test_serverlog import MTP_ON, STARTUP, feed
        from kiln.core import usage
        s = usage.Session()
        for e in feed(STARTUP + MTP_ON)[0]:
            s.add(e)
        now = 1000000.0
        snap = {"session": s.view(), "caught_up": True, "read": 1.0,
                "started": now - 60, "mtime": now - 2,
                "alltime": {"requests": 1, "errors": 0, "prompt_tokens": 9,
                            "gen_tokens": 9}}
        view = self.tui_app.stats_view
        self.assertIn("Agents   1 slot \u00b7 one conversation at a time",
                      [t.plain for t in view(snap, now=now)])
        self.assertIn("Agents   4 slots", [
            t.plain for t in view(snap, now=now, slots=4, suggest=4)])

    def test_the_window_line_reads_a_damaged_optimizer_file(self):
        for planned, used in (("a", "b"), (None, None), ([], {}), (float("nan"), True)):
            with self.subTest(planned=planned):
                parts, _, _ = self.tui_app.window_parts({"ctx": 131072, "optimize": {
                    "last": {"window": 131072, "why": "busy", "planned": planned,
                             "used_mib": used}}})
                self.assertEqual(parts[0], "128K")

    def test_the_window_line_says_what_the_optimizer_did(self):
        parts = self.tui_app.window_parts
        self.assertIsNone(parts({}))
        big = 983040
        self.assertEqual(parts({"ctx": big, "optimize": None}),
                         (["960K", "optimizer off: no VRAM check"], "",
                          False))
        on = {"last": {}, "env_off": False}
        self.assertEqual(parts({"ctx": big, "optimize": dict(
            on, env_off=True)}), (["960K", "optimizer off here "
                                   "(KILN_NO_OPTIMIZE)"], "", False))
        # A record of another window: a start by hand, or an older kiln.
        self.assertEqual(parts({"ctx": big, "optimize": dict(
            on, last={"window": 131072, "planned": 131072})}),
            (["960K", "optimizer on"], "", False))

        def chose(window, planned, why, used=0):
            return {"ctx": window, "optimize": dict(on, last={
                "window": window, "planned": planned, "why": why,
                "used_mib": used, "vram_mib": 32768})}
        self.assertEqual(parts(chose(big, big, "full")),
                         (["960K", "the full estimate"], "", False))
        # The real run on the 5090 with 1.9 GB held by desktop apps.
        self.assertEqual(parts(chose(954368, big, "busy", 1946)),
                         (["932K of 960K", "1.9 GB in use by other apps"],
                          "", True))
        self.assertEqual(parts(chose(954368, big, "remembered"))[0][1],
                         "a window that worked before")
        self.assertEqual(parts(chose(98304, 131072, "retry"))[0],
                         ["96K of 128K", "after running out of memory"])
        # Under the 96K kiln sizes for: said, in yellow.
        self.assertEqual(parts(chose(8192, 20480, "busy", 24000)),
                         (["8K of 20K", "23.4 GB in use by other apps",
                           "under 96K"], "bold yellow", True))
        # Six lines, as while a model serves at 120x30: a window that
        # was cut stays in view, one with nothing to say gives way.
        from test_serverlog import MTP_ON, STARTUP, feed
        from kiln.core import usage
        s = usage.Session()
        for e in feed(STARTUP + MTP_ON)[0]:
            s.add(e)
        now = 1000000.0
        snap = {"session": s.view(), "caught_up": True, "read": 1.0,
                "started": now - 60, "mtime": now - 2,
                "alltime": {"requests": 1, "errors": 0, "prompt_tokens": 9,
                            "gen_tokens": 9}}

        def six(window):
            return [t.plain.split()[0] for t in self.tui_app.stats_view(
                snap, now=now, rows=6, window=window)]
        self.assertIn("Window", six(parts(chose(954368, big, "busy", 1946))))
        self.assertNotIn("Window", six(parts(chose(big, big, "full"))))
        self.assertIn("Speed", six(parts(chose(big, big, "full"))))

    def test_j_and_w_turn_the_judge_and_the_optimizer_on_and_off(self):
        for key, name, was, action, said in (
                ("j", "judge", False, "judge-on", "two slots"),
                ("j", "judge", True, "judge-off", "OpenCode, pi and Cursor"),
                ("w", "optimize", True, "optimize-off", "full window"),
                ("w", "optimize", False, "optimize-on", "Window line")):
            st = canned_status()
            st["switches"] = dict(st.get("switches") or {}, **{name: was})

            async def go(app, pilot):
                await pilot.press(key)
                await pilot.pause(0.1)
                self.assertIsInstance(app.screen, self.tui_app.Confirm)
                self.assertIn(said, app.screen.body)
                self.assertEqual(app.screen.yes, "Turn it %s"
                                 % action.split("-")[1])
                await pilot.press("y")
                await pilot.pause(0.2)
            with self.subTest(action):
                _, ctl = self.drive(go, FakeControl(st))
                self.assertEqual(ctl.requests, [{"action": action}])
                argv = control.build_args({"action": action})[0]
                self.assertEqual(argv[-2:], ["disable" if was else "enable",
                                             name])

    def test_explain_says_how_many_subagents_each_model_has_room_for(self):
        text = self.tui_app.explain_text
        rows = [{"label": "Qwen4-35B-A3B", "quant": "Q4_K", "ctx": 233472,
                 "slots_suggested": 4},
                {"label": "Gemma 4 12B", "quant": "UD-Q6_K_XL",
                 "ctx": 155648, "slots_suggested": 2},
                {"label": "Qwen3.8-27B", "quant": "UD-Q5_K_XL",
                 "ctx": 114688, "slots_suggested": 1},
                {"label": "Not downloaded", "quant": "", "ctx": 0}]
        got = text("MTP", rows, 4).split("\n")
        at = got.index("Subagents")
        self.assertEqual(got[-5:], [
            "    Qwen4-35B-A3B   228K  kiln slots 4  (3 subagents)",
            "    Gemma 4 12B     152K  kiln slots 2  (1 subagent)",
            "    Qwen3.8-27B     112K  one at a time",
            "  Set now: kiln slots 4", ""])
        self.assertLess(at, len(got) - 5)
        # As wide as the rest of the screen, and no wider.
        self.assertLessEqual(max(len(line) for line in got), 64)
        self.assertEqual(text("MTP").split("\n")[-3:], [
            "    (no model is downloaded)", "  Set now: kiln slots 1", ""])
        # With the judge on, the start opens two whatever is set.
        self.assertEqual(text("MTP", rows, 1, 2).split("\n")[-2],
                         "  Set now: kiln slots 1 (2 while the judge is on)")
        self.assertEqual(text("MTP", rows, 4, 4).split("\n")[-2],
                         "  Set now: kiln slots 4")

    def test_help_names_the_dashboard_keys(self):
        text = self.tui_app.help_text(())
        self.assertIn("  a        while a model serves", text)
        self.assertIn("  v        the dashboard's server log", text)
        self.assertIn("  e        explain every line of Run statistics", text)

    def test_all_time_is_saved_on_quitting_and_counted_once(self):
        from test_serverlog import MTP_OFF, MTP_ON, STARTUP
        self.serve_log(STARTUP + MTP_ON)

        def saved():
            with open(self.tui_app.USAGE_FILE, encoding="utf-8") as fh:
                return json.load(fh)["totals"]

        # The session is the whole log, read from its start each time.
        session = [1]

        async def go(app, pilot):
            self.assertTrue(await self.until(
                pilot, lambda: self.replies(app) == session[0]))
            await pilot.press("q")
            await pilot.pause(0.2)
        self.drive(go, FakeControl(canned_status("ready")))
        self.assertEqual(saved()["requests"], 1)
        # The next kiln tui reads the log from its start again, plus a
        # request served while none was open.
        self.serve_log(MTP_OFF, "a")
        session[0] = 2
        self.drive(go, FakeControl(canned_status("ready")))
        self.assertEqual(saved()["requests"], 2)
        self.assertEqual(saved()["gen_tokens"], 1256 + 1042)

    def test_a_usage_file_that_cannot_be_read_is_said_once(self):
        os.makedirs(os.path.dirname(self.tui_app.USAGE_FILE))
        with open(self.tui_app.USAGE_FILE, "w", encoding="utf-8") as fh:
            fh.write('{"totals": ')

        # From the app's first moment: the file is read as it mounts.
        said = []
        real = self.tui_app.KilnApp.notify

        def record(app, message, **kw):
            said.append(message)
            return real(app, message, **kw)

        async def go(app, pilot):
            await pilot.pause(1.0)
            warned = [t for t in said if "cannot be used" in t]
            self.assertEqual(len(warned), 1, said)
            self.assertIn("start again from zero", warned[0])
        with mock.patch.object(self.tui_app.KilnApp, "notify", record):
            self.drive(go, FakeControl(canned_status("ready")))

    def test_sustained_slowdown_warning_follows_the_optimize_switch(self):
        from test_serverlog import MTP_ON, STARTUP
        slow = MTP_ON.replace("152.41 tokens", "12.00 tokens")
        self.serve_log(STARTUP + MTP_ON * 5 + slow * 3)
        self.gpu_answering(dict(self.GPU, used_mib=32500))
        with mock.patch.dict(os.environ, KILN_NO_OPTIMIZE=""):
            for enabled in (True, False):
                state = canned_status("ready")
                state["switches"] = {"optimize": enabled}
                warnings = []

                def record(app, message, **kw):
                    if "VRAM is nearly full" in message:
                        warnings.append(message)

                async def go(app, pilot):
                    self.assertTrue(await self.until(
                        pilot, lambda: self.replies(app) == 8 and app.gpu))
                    await pilot.pause(0.6)
                    self.assertEqual(len(warnings), int(enabled))
                with mock.patch.object(self.tui_app.KilnApp, "notify", record):
                    self.drive(go, FakeControl(state))

    def test_no_nvidia_smi_means_no_gpu_line_and_no_more_asking(self):
        calls = self.gpu_answering(None)

        async def go(app, pilot):
            await self.until(pilot, lambda: app.shown == "dash" and calls)
            await pilot.pause(0.6)              # six more polls' worth
            self.assertEqual(len(calls), 1)
            self.assertFalse([t for t in self.stats_text(app)
                              if t.startswith("GPU")])
        self.drive(go, FakeControl(canned_status("ready")))

    def test_the_numbers_side_as_it_reads(self):
        # The numbers side for one session, line for line: a reply
        # without MTP, then task 460045 with it, read in full.
        from test_serverlog import MTP_OFF, MTP_ON, STARTUP, feed
        from kiln.core import usage
        s = usage.Session()
        for e in feed(STARTUP + MTP_OFF + MTP_ON)[0]:
            s.add(e)
        now = 1000000.0
        snap = {"session": s.view(), "caught_up": True, "read": 1.0,
                "started": now - 4320, "mtime": now - 2,
                "alltime": {"requests": 1204, "errors": 2,
                            "prompt_tokens": 48100000,
                            "gen_tokens": 3120000}}
        lines = [t.plain for t in self.tui_app.stats_view(
            snap, self.GPU, 233472, now=now)]
        # A served model whose draft model is no MTP head: its name.
        self.assertEqual(
            [t.plain for t in self.tui_app.stats_view(
                snap, self.GPU, 233472, now=now, draft="DFlash")][4],
            "DFlash   41% kept · avg 2.2 tokens")
        # Each line says first what it is of, in a column, as the Server
        # and This machine panels do. The Speed line's bars were once
        # followed by "last 2 replies" alone, which a user called
        # nonsense: now the figures say they are speeds.
        self.assertEqual(lines, [
            "Now      idle · last reply 152 t/s",
            "Speed    █▅  152–249 t/s · last 2 replies",
            "Prompt   1.1k t/s · first token 0.9 s",
            "Cache    94% of prompt tokens reused",
            "MTP      41% kept · avg 2.2 tokens",
            "Agents   1 slot · one conversation at a time",
            "Session  2 requests · up 1 h 12 m",
            "Tokens   4.3k in · 2.3k out",
            "Context  ███░░░░░░░░░  61k of 233k",
            "GPU      97% · 28.7/32 GB · 412 W · 64°C",
            "All time 1.2k requests · 48M in · 3.1M out",
        ])
        # Every line fits the panel at its narrowest, with its numbers at
        # their widest. From NARROW columns up the bottom row is two
        # panels: less their margins (3), half each, then the panel's
        # own border and padding (4).
        pane = (self.tui_app.NARROW - 3) // 2 - 4
        self.assertEqual(pane, 44)
        self.assertLessEqual(max(len(x) for x in lines), pane)
        wide = dict(snap, alltime={"requests": 999400, "errors": 0,
                                   "prompt_tokens": 999e9,
                                   "gen_tokens": 9940000})
        wide["session"] = dict(
            snap["session"], requests=999400, errors=1200,
            recent=[999.4] * 20, ctx_used=983040,
            turns={"of": 5000, "waited": 1200, "switches": 1200,
                   "switch_s": 45000.0})
        full = [t.plain for t in self.tui_app.stats_view(
            wide, {"util": 100.0, "used_mib": 144384.0, "total_mib": 146432.0,
                   "watts": 1000.0, "temp": 100.0}, 983040, now=now)]
        fitted = [t.plain for t in self.tui_app.stats_view(
            wide, {"util": 100.0, "used_mib": 144384.0, "total_mib": 146432.0,
                   "watts": 1000.0, "temp": 100.0}, 983040, now=now,
            width=pane)]
        self.assertGreater(max(len(x) for x in full), pane)
        self.assertLessEqual(max(len(x) for x in fitted), pane, fitted)
        # What is left out is what matters least: the last of a line.
        self.assertIn("Session  999k requests · 1.2k failed", fitted)
        self.assertIn("Agents   1 slot · 1.2k switches, 12 h 30 m", fitted)
        self.assertIn("GPU      100% · 141.0/143 GB · 1000 W", fitted)
        self.assertIn("All time 999k requests · 999G in · 9.9M out", fitted)
        self.assertEqual(self.tui_app.joined(["a", "", "b"]), "a · b")
        self.assertEqual(self.tui_app.joined(["one", "two"], 3), "one")
        for n, text in ((999, "999"), (1000, "1.0k"), (9949, "9.9k"),
                        (9950, "10k"), (999499, "999k"), (999500, "1.0M"),
                        (999500000, "1.0G")):
            self.assertEqual(self.tui_app.compact(n), text)
        # A short panel keeps the speeds: the all-time line goes first,
        # then the GPU's, then the draft model's and the cache's. At
        # 120x40 the panel has 7 rows.
        def short(rows, gpu=self.GPU, s=snap):
            return [t.plain for t in self.tui_app.stats_view(
                s, gpu, 233472, now=now, rows=rows)]
        self.assertEqual(short(11), lines)
        self.assertEqual(short(10), lines[:10])
        self.assertEqual(short(9), lines[:9])
        self.assertEqual(short(8), lines[:4] + lines[5:9])
        self.assertEqual(short(7), lines[:3] + lines[5:9])
        self.assertEqual(short(6), lines[:2] + lines[5:9])
        # Without a GPU line there is room for one more of the others.
        self.assertEqual(short(8, gpu=None), lines[:4] + lines[5:9])
        # Narrow and short: what the server is doing, the slots and the
        # session.
        self.assertEqual(short(4), [lines[0]] + lines[5:7] + [lines[8]])
        self.assertEqual(short(1), [lines[0]])
        # While it writes, the live speed; once its log has been quiet
        # for LIVE_STALE, it is not writing any more.
        s.add(usage.event("start", 0, task="9"))
        s.add(usage.event("progress", 0, task="9", phase="gen", tokens=935,
                          tps=162.01))
        snap["session"] = s.view()
        self.assertEqual(self.tui_app.stats_view(snap, now=now)[0].plain,
                         "Now      writing a reply  ▶ 162 t/s")
        self.assertEqual(self.tui_app.live_text(snap, now=now),
                         "    writing  935 tok  162 t/s")
        stale = now + self.tui_app.LIVE_STALE
        self.assertEqual(self.tui_app.stats_view(snap, now=stale)[0].plain,
                         "Now      idle · last reply 152 t/s")
        self.assertEqual(self.tui_app.live_text(snap, now=stale), "")
        # A prompt read slowly says how far it has got only once a batch:
        # at 100 t/s that is every 41 s, and it is still being read.
        s.add(usage.event("start", 0, task="10"))
        snap["session"] = s.view()
        self.assertIsNotNone(self.tui_app.live_now(snap, stale))
        self.assertIsNone(self.tui_app.live_now(
            snap, now + self.tui_app.PROMPT_QUIET + 1))
        s.add(usage.event("progress", 0, task="10", phase="prompt",
                          tokens=4096, done=0.1, tps=100.0))
        snap["session"] = s.view()
        self.assertIsNotNone(self.tui_app.live_now(snap, now + 100))
        self.assertIsNone(self.tui_app.live_now(snap, now + 130))
        # However slowly: a server that has gone is not shown at work
        # for long.
        s.add(usage.event("progress", 0, task="10", phase="prompt",
                          tokens=8192, done=0.2, tps=2.0))
        snap["session"] = s.view()
        self.assertIsNone(self.tui_app.live_now(
            snap, now + self.tui_app.PROMPT_QUIET_MOST + 1))
        s.add(usage.event("done", 0, task="10", ctx_used=None))
        snap["session"] = s.view()
        # Catching up on a long log says how far it has got.
        snap.update(caught_up=False, read=0.4)
        self.assertEqual(self.tui_app.stats_view(snap, now=now)[0].plain,
                         "Log      reading server.log  40%")
        # No GPU figures, no GPU line; a card without util or power.
        self.assertEqual(self.tui_app.gpu_parts(None), [])
        self.assertEqual(self.tui_app.gpu_parts({"used_mib": 1024.0,
                                                 "temp": 50.0}),
                         ["1.0 GB", "50°C"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
