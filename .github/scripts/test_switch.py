"""Switch between fake local servers. No installed models or live services touched."""
import hermetic  # noqa: F401  (first: moves this to a private copy)
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import signal
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
from test_gguf import write_gguf  # noqa: E402
from kiln.core import config, control, features, hardware, plan, server  # noqa: E402
from kiln.features import switch as sw  # noqa: E402

LAUNCH = sw.launch   # the real one: Switching replaces it with a fake

URL = "https://keep-it.trycloudflare.com/v1"
OLD = sw.Setup("base", "UD-Q5_K_XL", True)
NEW = sw.Setup("9b", "Q8_0")


def facts(model, **options):
    row = dict(state="ready" if model else "stopped", port=8080,
               local_url="http://127.0.0.1:8080/v1", managed=bool(model),
               shadowed=False, auth=True, tunnel=URL if model else "",
               alias=hardware.MODELS[model.variant]["alias"] if model else "",
               quant=model.quant if model else "")
    return dict(row, **options)


class Sandbox(unittest.TestCase):
    def patch(self, obj, name, value):
        p = mock.patch.object(obj, name, value)
        self.addCleanup(p.stop)
        return p.start()

    def setUp(self):
        d = tempfile.TemporaryDirectory(prefix="kiln switch ")
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        for folder in ("models", "llama-bin", ".kiln"):
            (self.root / folder).mkdir()
        self.patch(plan, "MODELS_DIR", str(self.root / "models"))
        self.patch(sw, "STATE_DIR", str(self.root / ".kiln"))
        for name in ("LOCK", "HISTORY", "PENDING"):
            self.patch(sw, name, str(self.root / ".kiln" / Path(getattr(sw, name)).name))
        self.patch(config, "PATH", str(self.root / ".kiln/config.json"))
        self.exe = self.root / "llama-bin" / ("llama-server.exe" if os.name == "nt" else "llama-server")
        self.exe.touch()
        self.exe.chmod(0o755)
        self.patch(control, "llama_binary", lambda: str(self.exe))
        self.patch(hardware, "detect_gpu", lambda: (0, "", "unknown"))
        self.patch(server, "read_key", lambda: "test-key")
        self.patch(server, "listening", lambda port: False)
        env = mock.patch.dict(os.environ, {})
        env.start()
        self.addCleanup(env.stop)
        for k in list(os.environ):
            if k.startswith("KILN_") or k in ("VARIANT", "QUANT"):
                del os.environ[k]
        self.download(OLD)
        self.download(NEW)
        sw.remember(OLD, None)
        # A cancel leaves this process deaf to a second one.
        for s in sw.SIGNALS:
            self.addCleanup(signal.signal, s, signal.getsignal(s))

    def download(self, setup):
        paths = []
        for name in hardware.weights_files(hardware.MODELS[setup.variant], setup.quant):
            path = self.root / "models" / name
            write_gguf(path, {}, [("a", hardware.MIB)])
            paths.append(path)
        return paths


class Switching(Sandbox):
    def setUp(self):
        super().setUp()
        self.ctl = mock.Mock()
        self.ctl.server.return_value = facts(OLD)
        self.patch(control, "Control", lambda: self.ctl)
        self.hooks = self.patch(features, "run_hook", mock.Mock())

        def load(ctl, target, old, keep, wait, force):
            config.write({"from": vars(old) if old else None}, sw.PENDING)
            ctl.server.return_value = facts(target, tunnel=URL if keep else "")
            return 0
        self.load = self.patch(sw, "launch", mock.Mock(side_effect=load))

    def cli(self, *args, rc=0):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            self.assertEqual(sw.main(list(args)), rc, out.getvalue())
        return out.getvalue()

    def test_list_same_model_and_validation_leave_server_alone(self):
        text = self.cli()
        self.assertIn("base", text)
        self.assertIn("(serving)", text)
        self.assertIn("9b", text)
        self.assertIn("Already serving", self.cli("base", "--no-mtp"))
        for args in (("missing",), ("4b",), ("9b", "--quant", "garbage"), ("--back",)):
            self.cli(*args, rc=1)
        self.load.assert_not_called()
        self.hooks.assert_not_called()

    def test_nothing_serving_starts_it_as_kiln_start_would(self):
        # Nothing to keep, so a plain start: its tunnel, its clients.
        self.ctl.server.return_value = facts(None)
        self.ctl.command.side_effect = lambda args: ["kiln"] + args
        seen = []

        def record(cmd, env):
            with sw.exclusive():      # the lock is not held by now
                seen.append((cmd, env["QUANT"], "KILN_NO_MTP" in env))

        def popen(cmd, cwd=None, env=None):
            record(cmd, env)
            proc = mock.Mock()
            # Ctrl+C reaches the start too, which stops its own server:
            # this waits for it rather than leave that server behind.
            proc.wait.side_effect = [KeyboardInterrupt, 0]
            return proc

        def become(cmd, env):
            record(cmd, env)
            return 0
        os.environ["KILN_NO_MTP"] = "1"
        with mock.patch.object(sw, "become", become), \
                mock.patch.object(sw.subprocess, "Popen", popen):
            for posix in (True, False):
                seen.clear()
                with mock.patch.object(sw, "POSIX", posix):
                    self.assertIn("No model is serving", self.cli("9b"))
                    self.cli("base", "--no-mtp")
                self.assertEqual(seen, [
                    (["kiln", "start", "9b"], "Q8_0", False),
                    (["kiln", "start", "base", "--no-mtp"], "UD-Q5_K_XL", False)])
        self.load.assert_not_called()
        self.hooks.assert_not_called()

    def test_nothing_serving_still_checks_the_files_first(self):
        self.ctl.server.return_value = facts(None)
        for path in self.download(NEW):
            path.unlink()
        with mock.patch.object(sw.subprocess, "Popen") as popen, \
                mock.patch.object(sw, "become") as become:
            self.assertIn("kiln get 9b", self.cli("9b", rc=1))
        popen.assert_not_called()
        become.assert_not_called()

    def test_wrong_server_or_key_refused_even_with_force(self):
        for opts in (dict(managed=False), dict(state="loading"), dict(state="foreign"),
                     dict(auth=False), dict(alias="stranger"), dict(shadowed=True)):
            self.ctl.server.return_value = facts(OLD, **opts)
            self.cli("9b", "--force", rc=1)
        self.load.assert_not_called()

    def test_preflight_reads_all_parts_and_checks_build_and_fit(self):
        split = sw.Setup("qwen4-35b", "Q4_K")
        parts = self.download(split)
        self.assertGreater(len(parts), 1)
        parts[-1].write_bytes(b"broken")
        self.assertIn("GGUF", self.cli(split.variant, rc=1))
        parts[-1].unlink()
        self.assertIn("incomplete", self.cli(split.variant, rc=1))
        self.download(split)
        self.patch(hardware, "llama_build", lambda exe: 9000)
        self.assertIn("kiln update", self.cli(split.variant, rc=1))
        self.patch(hardware, "detect_gpu", lambda: (1024, "test", "nvidia"))
        self.assertIn("no room", self.cli("9b", rc=1))
        self.load.assert_not_called()

    def test_back_recovers_quant_draft_and_preserves_default(self):
        config.set_default_model("4b")
        self.cli("9b")
        self.assertEqual(self.load.call_args.args[1:4], (NEW, OLD, True))
        self.assertEqual(self.hooks.call_args_list, [mock.call("ready"), mock.call("ready", URL)])
        self.assertEqual(sw.saved("previous"), OLD)
        self.cli("--back")
        self.assertEqual(self.load.call_args.args[1:4], (OLD, NEW, True))
        self.assertEqual(sw.saved("previous"), NEW)
        self.assertEqual(config.default_model(), "4b")
        self.assertFalse(Path(sw.PENDING).exists())

    def test_local_stays_local_and_explicit_opt_out_closes_tunnel(self):
        self.ctl.server.return_value = facts(OLD, tunnel="")
        self.cli("9b")
        self.assertFalse(self.load.call_args.args[3])
        self.ctl.server.return_value = facts(NEW)
        os.environ["KILN_NO_TUNNEL"] = "1"
        self.cli("--back")
        self.assertFalse(self.load.call_args.args[3])
        self.assertNotIn(mock.call("ready", URL), self.hooks.call_args_list)

    def test_normal_start_records_selection_benchmark_does_not(self):
        path = self.download(NEW)[0]
        os.environ.update(KILN_STARTED_MODEL=str(path), KILN_BENCHMARK="1")
        sw.on_ready({})
        self.assertEqual(sw.saved("current"), OLD)
        del os.environ["KILN_BENCHMARK"]
        sw.on_ready({})
        self.assertEqual(sw.saved("current"), NEW)
        self.assertEqual(sw.saved("previous"), OLD)

    def test_changed_model_does_not_run_hooks_or_replace_history(self):
        self.ctl.server.side_effect = [facts(OLD), facts(NEW, quant="another-quant")]
        self.cli("9b", rc=1)
        self.hooks.assert_not_called()
        self.assertEqual(sw.saved("current"), OLD)
        self.assertEqual(self.load.call_count, 1)

    def test_stop_during_load_suppresses_recovery(self):
        def stop(*args):
            sw.cancel()
            return 1
        self.load.side_effect = stop
        self.cli("9b", rc=1)
        self.assertEqual(self.load.call_count, 1)
        self.hooks.assert_not_called()

    def test_exclusive_switch_and_stale_source(self):
        with sw.exclusive():
            self.assertIn("in progress", self.cli("9b", rc=1))
            config.write({"from": vars(NEW)}, sw.PENDING)
            with self.assertRaisesRegex(ValueError, "changed"):
                sw.handoff()
        self.load.assert_not_called()

    def test_waits_for_every_slot_and_rejects_unknown_activity(self):
        def slots(*busy):
            return 200, json.dumps([dict(is_processing=b, prompt="private") for b in busy]).encode()
        get = self.patch(server, "get", mock.Mock(side_effect=[
            slots(False, True), slots(False, False)]))
        with mock.patch.object(sw.time, "sleep"), contextlib.redirect_stdout(io.StringIO()) as out:
            sw.wait_idle(facts(OLD), 5)
        self.assertNotIn("private", out.getvalue())
        self.assertEqual(get.call_count, 2)
        get.assert_called_with("http://127.0.0.1:8080/slots", "test-key")
        for answer in (slots(True), slots(), slots(1), (404, b""), (200, b"bad")):
            get.side_effect = [answer]
            with self.assertRaisesRegex(ValueError, "force"):
                sw.wait_idle(facts(OLD), 0)

    def test_a_server_too_busy_to_answer_is_waited_for(self):
        # /slots is answered between two batches of a long prompt.
        done = (200, json.dumps([{"is_processing": False}]).encode())
        get = self.patch(server, "get", mock.Mock(side_effect=[(0, b""), (0, b""), done]))
        up = self.patch(server, "listening", mock.Mock(return_value=True))
        with mock.patch.object(sw.time, "sleep"), contextlib.redirect_stdout(io.StringIO()):
            sw.wait_idle(facts(OLD), 5)
            self.assertEqual(get.call_count, 3)
            get.side_effect = [(0, b"")]
            with self.assertRaisesRegex(ValueError, "still busy"):
                sw.wait_idle(facts(OLD), 0)
            get.side_effect = [(0, b"")]
            with self.assertRaisesRegex(ValueError, "cancelled"):
                sw.wait_idle(facts(OLD), 60, wanted=lambda: False)
            # One that says no, or has gone, is not worth the wait.
            up.return_value = False
            for up.return_value, answer in ((True, (404, b"")), (True, (501, b"{}")),
                                            (False, (0, b""))):
                get.side_effect = [answer]
                with self.assertRaisesRegex(ValueError, "Cannot check"):
                    sw.wait_idle(facts(OLD), 60)

    def test_older_names_and_a_missing_quant(self):
        sw.remember(OLD, None)
        self.assertIn("Already serving base", self.cli("stock", "--no-mtp"))
        text = self.cli("base", "--quant", "UD-Q4_K_XL", rc=1)
        self.assertIn("QUANT=UD-Q4_K_XL kiln get base" if sw.POSIX else
                      "kiln get base and pick UD-Q4_K_XL", text)
        self.load.assert_not_called()

    def test_no_history_or_hooks_on_double_failure_and_close_abandoned_tunnel(self):
        def fail(*args):
            config.write({"wait": 0}, sw.PENDING)
            self.ctl.server.return_value = facts(None)
            return 1
        self.load.side_effect = fail
        with mock.patch.object(subprocess, "run") as run:
            self.cli("9b", rc=1)
        self.assertEqual(self.load.call_count, 2)
        self.ctl.command.assert_called_once_with(["stop"])
        run.assert_called_once()
        self.hooks.assert_not_called()
        self.assertEqual(sw.saved("current"), OLD)

    def test_cancel_verb_removes_only_a_pending_switch(self):
        self.assertIn("No model switch", self.cli("--cancel"))
        config.write({"from": None}, sw.PENDING)
        self.assertIn("Cancelling", self.cli("--cancel"))
        self.assertFalse(Path(sw.PENDING).exists())
        self.load.assert_not_called()

    def test_cancel_before_the_old_model_stops_leaves_it_serving(self):
        self.load.side_effect = lambda *args: sw.CANCELLED
        with mock.patch.object(subprocess, "run") as run:
            self.assertIn("still serving", self.cli("9b", rc=1))
        run.assert_not_called()
        self.hooks.assert_not_called()
        self.assertEqual(self.load.call_count, 1)
        self.assertEqual(sw.saved("current"), OLD)

    def test_cancel_after_the_old_model_stopped_leaves_nothing_running(self):
        def gone(*args):
            self.ctl.server.return_value = facts(None)
            return sw.CANCELLED
        self.load.side_effect = gone
        with mock.patch.object(subprocess, "run") as run:
            text = self.cli("9b", rc=1)
        # kiln stop: no load, no tunnel to an empty port, the stop hooks.
        self.ctl.command.assert_called_once_with(["stop"])
        run.assert_called_once()
        self.assertIn("No model is serving", text)
        self.assertIn("kiln switch base --quant UD-Q5_K_XL --no-mtp", text)
        self.assertEqual(self.load.call_count, 1)
        self.hooks.assert_not_called()
        self.assertEqual(sw.saved("current"), OLD)

    def test_one_last_answer_from_a_server_going_down_is_not_serving(self):
        self.ctl.server.side_effect = [facts(OLD), facts(OLD), facts(None)]
        self.load.side_effect = lambda *args: sw.CANCELLED
        with mock.patch.object(subprocess, "run") as run, \
                mock.patch.object(sw.time, "sleep") as sleep:
            self.assertIn("No model is serving", self.cli("9b", rc=1))
        run.assert_called_once()
        self.assertEqual(sleep.call_args_list, [mock.call(1)])

    @unittest.skipIf(os.name == "nt", "a second cancel is a signal on POSIX")
    def test_a_second_cancel_does_not_skip_kiln_stop(self):
        self.ctl.server.return_value = facts(None)

        def stop(*args, **kw):
            for s in sw.SIGNALS:
                os.kill(os.getpid(), s)
            # Nor does the terminal's Ctrl+C reach kiln stop itself.
            self.assertTrue(kw["start_new_session"])
            stopped.append(1)
        stopped = []
        with mock.patch.object(subprocess, "run", stop), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(sw.cancelled(self.ctl, OLD), 1)
        self.assertEqual(stopped, [1])

    def test_cancel_during_the_restore_does_not_try_again(self):
        def fail_then_cancel(*args):
            config.write({"from": None}, sw.PENDING)
            self.ctl.server.return_value = facts(None)
            return 1 if self.load.call_count == 1 else sw.CANCELLED
        self.load.side_effect = fail_then_cancel
        with mock.patch.object(subprocess, "run") as run:
            self.assertIn("kiln switch base --quant UD-Q5_K_XL --no-mtp", self.cli("9b", rc=1))
        self.assertEqual(self.load.call_count, 2)
        run.assert_called_once()
        self.hooks.assert_not_called()

    def test_cancel_while_waiting_for_replies(self):
        busy = (200, json.dumps([{"is_processing": True}]).encode())
        self.patch(server, "get", mock.Mock(return_value=busy))
        with mock.patch.object(sw.time, "sleep"), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "cancelled"):
                sw.wait_idle(facts(OLD), 60, wanted=lambda: False)


class Cancelling(Sandbox):
    """The real launch() against a stand-in launcher that never returns:
    a cancel must end it and the server it started."""

    # Gives up by itself after 40 s, so a launcher left running fails
    # the test instead of hanging it.
    CHILD = """
import subprocess, sys
beat = ("import time\\nfor _ in range(800):\\n    open('beat', 'a').write('.')\\n"
        "    time.sleep(0.05)\\n")
subprocess.Popen([sys.executable, "-c", beat]).wait()
"""

    def setUp(self):
        super().setUp()
        self.ctl = mock.Mock()
        self.ctl.command.return_value = [sys.executable, "-c", self.CHILD]
        self.patch(sw, "ROOT", str(self.root))

    def beating(self):
        beat = self.root / "beat"
        for _ in range(200):
            if beat.exists():
                return True
            time.sleep(0.05)
        return False

    def assert_stopped(self):
        beat = self.root / "beat"
        before, after = -1, beat.stat().st_size
        for _ in range(60):
            if before == after:
                return
            time.sleep(0.25)
            before, after = after, beat.stat().st_size
        self.fail("the stand-in server is still running")

    def launch(self):
        began = time.monotonic()
        self.assertEqual(LAUNCH(self.ctl, NEW, OLD, False, 0, False), sw.CANCELLED)
        self.assertLess(time.monotonic() - began, 20, "the cancel did not end the launcher")

    def test_cancel_ends_the_launcher_and_what_it_started(self):
        def cancel_once_loading():
            if self.beating():
                sw.cancel()
        t = threading.Thread(target=cancel_once_loading)
        t.start()
        self.launch()
        t.join()
        self.assert_stopped()

    @unittest.skipIf(os.name == "nt", "a terminal's Ctrl+C is a signal on POSIX")
    def test_ctrl_c_cancels_and_ends_the_launcher(self):
        def interrupt_once_loading():
            if self.beating():
                os.kill(os.getpid(), signal.SIGINT)
        t = threading.Thread(target=interrupt_once_loading)
        t.start()
        self.launch()
        t.join()
        self.assertFalse(Path(sw.PENDING).exists())
        self.assert_stopped()


# A common file stands in for the network at all three stages of a
# switch. The fake server receives the real launcher's final argv.
PROBES = '''
from pathlib import Path
from kiln.core import control, features, hardware, server
def record(s):
    with open("events", "a") as fh:
        print(s, file=fh)

def facts(self):
    alias, quant = Path("live").read_text().split() if Path("live").exists() else ("", "")
    return dict(state="ready" if alias else "stopped", alias=alias, quant=quant,
                local_url="http://localhost:8080/v1", port=8080,
                auth=True, managed=bool(alias), shadowed=False,
                tunnel="https://keep-it.trycloudflare.com/v1" if Path("tunnel").exists() else "")

control.Control.server = facts
hardware.detect_gpu = lambda: (0, "", "unknown")
server.listening = lambda port: False
server.get = lambda url, key: (200, b'[{"is_processing":' + os.environ["BUSY"].encode() + b'}]')
features.run_hook = lambda event, url="", **kwargs: record(event + " " + url if url else event)
_command = control.Control.command
def command(self, args):
    # kiln stop, run after a cancelled switch, would reach real hooks.
    if args == ["stop"]:
        return [sys.executable, "-c", "print('stop', file=open('events', 'a'))"]
    return _command(self, args)
control.Control.command = command
'''

FAKE = '''#!/usr/bin/env python3
import os, sys
from pathlib import Path
args = sys.argv
def arg(name):
    return args[args.index(name) + 1]
alias = arg("--alias")
with open("events", "a") as fh:
    print("launch", alias, os.environ["QUANT"], file=fh)
if os.environ["FAIL"] == alias:
    Path("server.log").write_text("failed to load model")
    sys.exit(1)
if os.environ.get("SLOW") == alias:
    import time
    for _ in range(1800):
        with open("beat", "a") as fh:
            fh.write(".")
        time.sleep(0.05)
Path("live").write_text(alias + " " + os.environ["QUANT"])
Path("server.log").write_text("listening on http")
'''


class Launchers(Sandbox):
    """Run the CLI, handoff, real flag selection and recovery in a copy.
    Stub every operation that can start or stop a service."""

    def setUp(self):
        super().setUp()
        for name in ("kiln.bat", "kiln.sh"):
            shutil.copy(ROOT / name, self.root)
        for name in ("scripts", "kiln"):
            shutil.copytree(ROOT / name, self.root / name,
                            ignore=shutil.ignore_patterns("__pycache__"))
        # hardware runs as __main__ in the shell's size-model probe.
        # Stub it at the definition, so it never reads the machine's GPU.
        hw = self.root / "kiln/core/hardware.py"
        hw.write_text(hw.read_text(encoding="utf-8").replace(
            "def detect_gpu():", 'def detect_gpu():\n    return 32768, "test", "nvidia"'),
            encoding="utf-8")
        entry = self.root / "kiln/features/switch.py"
        entry.write_text(entry.read_text(encoding="utf-8").replace(
            'if __name__ == "__main__":', PROBES + '\nif __name__ == "__main__":'),
            encoding="utf-8")
        (self.root / "api_key.txt").write_text("private-test-key")
        (self.root / "tunnel").touch()
        (self.root / "live").write_text("qwen3.8-27b UD-Q5_K_XL")
        if os.name == "nt":
            self.windows()
        else:
            self.unix()

    def unix(self):
        scripts = self.root / "scripts/unix"
        self.exe.write_text(FAKE)
        self.exe.chmod(0o755)
        (scripts / "start.sh").chmod(0o755)
        (scripts / "lib_server.sh").write_text('''KILN_TUNNEL_ERROR=.kiln/tunnel-error
kiln_stop_server() { echo release >> events; rm -f live; }
kiln_wait_healthy() { wait "$2"; }
kiln_shutdown() { exit 1; }
''')
        (scripts / "lib_tunnel.sh").write_text(
            'kiln_stop_tunnel() { echo close >> events; rm -f tunnel; }\n')
        self.argv = ["bash", "kiln.sh", "switch"]

    def windows(self):
        scripts = self.root / "scripts/windows"
        (self.root / "fake.py").write_text(FAKE)
        (self.root / "help.cmd").write_text("@echo --kv-unified --cache-ram\n")
        (scripts / "lib_api_key.bat").write_text('@set "API_KEY=private-test-key"\n@exit /b 0\n')
        for name in ("kiln_server.ps1", "kiln_tunnel.ps1"):
            (scripts / name).write_text("exit 1\n")
        p = scripts / "start.bat"
        lines = []
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.startswith("set BINARY="):
                line = "set BINARY=help.cmd"
            elif "kiln_server.ps1" in line and "-Stop" in line:
                line = 'echo release>>events\ndel live >nul 2>&1'
            elif "kiln_tunnel.ps1" in line and "-Stop" in line:
                line = 'if not defined KILN_SWITCH_KEEP (echo close>>events& del tunnel)'
            elif "kiln_server.ps1" in line and "-Port" in line:
                line = "cmd /d /c exit 1"
            elif line.lstrip().startswith("start /B "):
                line = "    python fake.py %ARGS%"
            elif line.startswith(("call :sleep ", "call :progress", "    powershell ")):
                line = "rem no real progress poll"
            lines.append(line)
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        self.argv = ["cmd", "/d", "/c", "kiln.bat", "switch"]

    def run_switch(self, *args, rc=0, busy=False, fail="", **env):
        events = self.root / "events"
        events.write_text("")
        r = subprocess.run(self.argv + list(args), cwd=self.root, timeout=60,
                           capture_output=True, text=True, errors="replace",
                           stdin=subprocess.DEVNULL,
                           env=dict(os.environ, BUSY=json.dumps(busy), FAIL=fail,
                                    KILN_NO_OPTIMIZE="1", NO_COLOR="1", **env))
        self.out = r.stdout + r.stderr
        self.assertEqual(r.returncode, rc, self.out)
        self.assertNotIn("private-test-key", self.out)
        return events.read_text().splitlines()

    def start_switch(self, *args, **env):
        (self.root / "events").write_text("")
        out = open(str(self.root / "switch.out"), "w")
        self.addCleanup(out.close)
        full = dict(os.environ, BUSY="false", FAIL="", KILN_NO_OPTIMIZE="1", NO_COLOR="1")
        full.update(env)
        proc = subprocess.Popen(self.argv + list(args), cwd=self.root, stdout=out,
                                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=full)
        self.addCleanup(lambda: proc.poll() is None and proc.kill())
        return proc

    def wait_until(self, name, text):
        path = self.root / name
        for _ in range(240):
            if path.exists() and text in path.read_text(errors="replace"):
                return
            time.sleep(0.25)
        self.fail("no %r in %s: %s" % (text, name, (self.root / "switch.out").read_text()))

    def cancel_and_finish(self, proc):
        r = subprocess.run(self.argv + ["--cancel"], cwd=self.root, timeout=60,
                           capture_output=True, text=True, errors="replace",
                           stdin=subprocess.DEVNULL)
        self.assertIn("Cancelling", r.stdout + r.stderr)
        # Well inside the 90 s the slow load would take by itself.
        self.assertEqual(proc.wait(timeout=45), 1)
        self.out = (self.root / "switch.out").read_text(errors="replace")
        return (self.root / "events").read_text().split()

    def test_cancel_while_waiting_for_replies_keeps_the_old_model(self):
        proc = self.start_switch("9b", "--wait", "120", BUSY="true")
        self.wait_until("switch.out", "Waiting for active replies")
        self.assertEqual(self.cancel_and_finish(proc), [], self.out)
        self.assertIn("still serving", self.out)
        self.assertEqual((self.root / "live").read_text(), "qwen3.8-27b UD-Q5_K_XL")

    def test_cancel_during_the_load_stops_it_and_runs_kiln_stop(self):
        proc = self.start_switch("9b", SLOW="qwen3.8-9b")
        self.wait_until("beat", ".")
        self.assertEqual(self.cancel_and_finish(proc),
                         ["release", "launch", "qwen3.8-9b", "Q8_0", "stop"], self.out)
        self.assertIn("No model is serving", self.out)
        self.assertNotIn("private-test-key", self.out)
        beat = self.root / "beat"
        size = beat.stat().st_size
        time.sleep(1)
        self.assertEqual(beat.stat().st_size, size, "the loading server still runs")
        self.assertEqual(sw.saved("current"), OLD)

    @unittest.skipIf(os.name == "nt", "taskkill ends the whole tree on Windows")
    def test_a_terminated_switch_cancels_and_ends_the_load(self):
        # c pressed twice in kiln tui, or a closing terminal: the switch
        # (exec'd by kiln.sh, so this pid) gets a signal, and the load
        # in its own session must not go on unchecked.
        proc = self.start_switch("9b", SLOW="qwen3.8-9b")
        self.wait_until("beat", ".")
        proc.terminate()
        self.assertEqual(proc.wait(timeout=45), 1)
        self.out = (self.root / "switch.out").read_text(errors="replace")
        self.assertEqual((self.root / "events").read_text().split(),
                         ["release", "launch", "qwen3.8-9b", "Q8_0", "stop"], self.out)
        self.assertIn("No model is serving", self.out)
        self.assertFalse(Path(sw.PENDING).exists())

    def test_switch_and_back_keep_live_url_and_verify_before_hooks(self):
        self.assertEqual(self.run_switch("9b"), [
            "release", "launch qwen3.8-9b Q8_0", "ready", "ready " + URL], self.out)
        self.assertEqual(self.run_switch("--back"), [
            "release", "launch qwen3.8-27b UD-Q5_K_XL", "ready", "ready " + URL], self.out)
        self.assertEqual(sw.saved("current"), OLD)
        self.assertEqual((self.root / "api_key.txt").read_text(), "private-test-key")

    def test_busy_is_left_untouched_and_force_can_go_local(self):
        self.assertEqual(self.run_switch("9b", "--wait", "0", busy=True, rc=1), [], self.out)
        self.assertIn("still busy", self.out)
        events = self.run_switch("9b", "--force", busy=True, KILN_NO_TUNNEL="1")
        self.assertEqual(events[:3], ["release", "close", "launch qwen3.8-9b Q8_0"], self.out)
        self.assertNotIn("ready " + URL, events)

    def test_failed_target_restores_once_without_changing_clients_first(self):
        events = self.run_switch("9b", fail="qwen3.8-9b", rc=1)
        self.assertEqual(events, ["release", "launch qwen3.8-9b Q8_0", "release",
                                  "launch qwen3.8-27b UD-Q5_K_XL", "ready", "ready " + URL],
                         self.out)
        self.assertIn("previous model is serving again", self.out)
        self.assertEqual(sw.saved("current"), OLD)


if __name__ == "__main__":
    unittest.main(verbosity=2)
