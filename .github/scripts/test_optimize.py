"""Automatic launch sizing and recovery. No real model, device or process control."""
import hermetic  # noqa: F401  (first: moves this to a private copy)
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
from kiln.core import config, control, hardware, plan, server  # noqa: E402
from kiln.features import optimize as opt  # noqa: E402


class Sandbox(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="kiln optimize ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.state = self.root / ".kiln" / "optimize.json"
        self.patch(opt, "PATH", str(self.state))
        self.patch(opt, "LAST", str(self.root / ".kiln" / "optimize-last.json"))
        self.patch(config, "PATH", str(self.root / ".kiln" / "config.json"))
        env = mock.patch.dict(os.environ, {})
        env.start()
        self.addCleanup(env.stop)
        for k in list(os.environ):
            if k.startswith("KILN_"):
                del os.environ[k]

    def patch(self, module, name, value):
        p = mock.patch.object(module, name, value)
        self.addCleanup(p.stop)
        return p.start()

    def command(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = opt.main(list(args))
        self.assertEqual(rc, 0)
        return out.getvalue()


class Recovery(Sandbox):
    def test_only_clear_memory_errors_retry(self):
        log = self.root / "server.log"
        self.assertFalse(opt.memory_failure(log))
        for line in ("CUDA error: out of memory", "cudaMalloc failed", "CUDA_ERROR_OUT_OF_MEMORY",
                     "VK_ERROR_OUT_OF_DEVICE_MEMORY", "hipErrorOutOfMemory",
                     "ggml_metal: failed to allocate buffer of size 4096 MiB",
                     "llama_kv_cache: failed to allocate CUDA0 buffer",
                     "cannot allocate memory"):
            with self.subTest(line):
                log.write_text(line)
                self.assertEqual(opt.retry_window(log, 131072, 0), 98304)
                self.assertEqual(opt.retry_window(log, 98304, 1), 73728)
                self.assertFalse(opt.retry_window(log, 73728, 2))
                self.assertEqual(opt.retry_window(log, 12288, 0), 8192)
                self.assertFalse(opt.retry_window(log, 8192, 0))
        for line in ("failed to load model", "CUDA error: invalid device",
                     "unknown flag", "could not bind port", "model buffer size = 4 MiB",
                     "out of memory\n" + "x" * 65536):
            log.write_text(line)
            self.assertEqual(self.command("--retry", str(log), "65536", "1", "0"), "")

    def test_count_only_usage_beyond_the_existing_reserve(self):
        total = 32768
        for sample in (None, {}, {"total_mib": total}, {"used_mib": 9999},
                       {"total_mib": 8192, "used_mib": 7000},
                       *({"total_mib": total, "used_mib": u} for u in
                         (100, 0, hardware.DRIVER_RESERVE, -1, 99999, None, float("nan")))):
            self.assertEqual(opt.available(total, sample), total)
        sample = dict(total_mib=total, used_mib=hardware.DRIVER_RESERVE + 4096)
        self.assertEqual(opt.available(total, sample), total - 4096)

    def test_forced_slots_and_switches(self):
        log = self.root / "server.log"
        log.write_text("out of memory")
        args = ("--retry", str(log), "131072", "3", "0")
        self.assertIn("OPT_SLOTS=1", self.command(*args))
        os.environ["KILN_SLOTS"] = "3"
        text = self.command(*args)
        self.assertIn("OPT_SLOTS=3", text)
        self.assertIn("OPT_SESSION=%d" % hardware.session_ctx(98304, 3), text)
        os.environ["KILN_NO_OPTIMIZE"] = "1"
        self.assertEqual(self.command(*args), "")
        del os.environ["KILN_NO_OPTIMIZE"]
        config.write({"features": {"optimize": False}})
        self.assertEqual(self.command(*args), "")

    def test_memory_limited_window_reuses_only_matching_successes(self):
        model = self.root / "Qwen3.8-27B-UD-Q5_K_XL.gguf"
        model.touch()
        files = (str(model), "", "")
        gpu = self.patch(hardware, "detect_gpu", mock.Mock(return_value=(32768, "GPU", "nvidia")))
        sample = self.patch(hardware, "gpu_now", mock.Mock(return_value={
            "total_mib": 32768, "used_mib": hardware.DRIVER_RESERVE + 4096}))
        version = self.patch(hardware, "llama_build", mock.Mock(return_value=11111))
        sizing = self.patch(plan, "planned_ctx", mock.Mock(return_value=98304))

        def launch(f=files, slots=3):
            return opt.launch(f, 176128, slots)

        limit, ctx, key, build = launch()
        self.assertEqual((limit, ctx), (98304, 98304))
        sizing.assert_called_once_with("base", files, 28672)
        self.assertFalse(self.state.exists())
        opt.remember(key, str(model), build, limit, 73728, 1)
        self.assertEqual(launch()[1], 73728)
        self.assertIn("recovered from 98304", self.command())
        self.assertEqual(launch(slots=1)[1], 98304)
        other = self.root / "head.gguf"
        other.touch()
        self.assertEqual(launch((str(model), str(other), ""))[1], 98304)
        self.assertEqual(launch((str(model), "", str(other)))[1], 98304)
        version.return_value += 1
        self.assertEqual(launch()[1], 98304)
        version.return_value -= 1
        gpu.return_value = (32768, "another GPU", "nvidia")
        self.assertEqual(launch()[1], 98304)
        gpu.return_value = (32768, "GPU", "nvidia")
        sample.return_value["used_mib"] = 500
        self.assertEqual(launch()[1], 176128)
        sample.return_value["used_mib"] += 4096
        self.assertEqual(launch()[1], 73728)
        self.command("--reset")
        self.assertEqual(launch()[1], 98304)
        self.assertEqual(opt.profiles(), [])

    def test_a_capped_estimate_does_not_keep_a_busy_cards_recovery(self):
        model = self.root / "test.gguf"
        model.write_bytes(bytes(hardware.MIB))
        self.patch(hardware, "detect_gpu", lambda: (32768, "GPU", "nvidia"))
        self.patch(hardware, "llama_build", lambda exe: 10000)
        sample = {"total_mib": 32768, "used_mib": 8000}
        self.patch(hardware, "gpu_now", lambda: sample)
        files = (str(model), "", "")
        limit, window, key, build = opt.launch(files, 131072, 1)
        self.assertEqual(window, 131072)
        opt.remember(key, str(model), build, limit, 98304, 1)
        self.assertEqual(opt.launch(files, 131072, 1)[1], 98304)
        sample["used_mib"] = 500
        self.assertEqual(opt.launch(files, 131072, 1)[1], 131072)

    def test_the_slots_a_window_was_sized_for_are_the_slots_it_opens(self):
        # One slot fits 131072 tokens, two 126976. Counted again from
        # that, it is room for one.
        model = self.root / "Qwen3.8-27B-UD-Q5_K_XL.gguf"
        model.touch()
        self.patch(hardware, "detect_gpu", lambda: (32768, "GPU", "nvidia"))
        self.patch(hardware, "gpu_now", lambda: {"total_mib": 32768, "used_mib": 8000})
        self.patch(hardware, "llama_build", lambda exe: 10000)
        self.patch(plan, "planned_ctx",
                   lambda fam, files, vram, slots=1: 131072 if slots == 1 else 126976)
        out = self.command("--plan", str(model), "", "", "176128", "2")
        self.assertIn("OPT_CTX=126976\nOPT_SLOTS=2\n", out)

    def test_unknown_build_and_gpu_do_not_teach(self):
        self.patch(hardware, "detect_gpu", lambda: (0, "", "unknown"))
        self.patch(hardware, "llama_build", lambda exe: 0)
        self.assertEqual(opt.launch(("missing", "", ""), 32768, 1), (32768, 32768, "", 0))
        opt.remember("", "model", 0, 32768, 16384, 1)
        self.assertFalse(self.state.exists())

    def test_history_is_bounded_and_malformed_rows_are_ignored(self):
        config.write({"profiles": [None, {"key": 1}, {"ctx": "bad"}]}, str(self.state))
        self.assertEqual(opt.profiles(), [])
        for n in range(opt.MAX_PROFILES + 1):
            opt.remember("%064x" % n, "test.gguf", 12345, 24576, 16384, 1)
        self.assertEqual(len(opt.profiles()), opt.MAX_PROFILES)
        self.assertEqual(opt.profiles()[-1]["key"], "%064x" % 1)


class LastChoice(Sandbox):
    def test_the_tui_row_is_the_last_choice_and_whether_this_start_skips_it(self):
        self.assertEqual(opt.board_row({}), {"last": {}, "env_off": False})
        doc = {"model": "m.gguf", "planned": 131072, "window": 98304, "slots": 1,
               "why": "busy", "used_mib": 4096, "vram_mib": 32768}
        opt.note(doc)
        self.assertEqual(opt.last(), doc)
        os.environ["KILN_NO_OPTIMIZE"] = "1"
        self.assertEqual(opt.board_row({}), {"last": doc, "env_off": True})

    def test_a_record_that_cannot_be_written_never_fails_the_start(self):
        with mock.patch.object(config, "write", side_effect=OSError("read-only")):
            opt.note({"window": 1})
        (self.root / ".kiln").mkdir(parents=True, exist_ok=True)
        Path(opt.LAST).write_text("[1, 2]")
        self.assertEqual(opt.last(), {})

    def test_a_smaller_window_does_not_replace_one_that_worked(self):
        args = ("e" * 64, "test.gguf", 100, 131072)
        opt.remember(*args, 131072, 2)
        opt.remember(*args, 98304, 1)
        self.assertEqual([r["ctx"] for r in opt.profiles()], [131072])
        # A new build starts over.
        opt.remember("e" * 64, "test.gguf", 101, 131072, 98304, 1)
        self.assertEqual([r["ctx"] for r in opt.profiles()], [98304])


class Restore(Sandbox):
    def setUp(self):
        super().setUp()
        self.live = self.root / "llama-bin"
        self.backup = self.root / "llama-bin-b100"
        self.aside = self.root / "llama-bin-b200"
        for path, build in ((self.live, "200"), (self.backup, "100")):
            path.mkdir()
            (path / "server").write_text(build)
        self.patch(opt, "ROOT", str(self.root))
        self.patch(control, "llama_binary", lambda: str(self.live / "server"))
        self.patch(hardware, "llama_build", lambda exe: int(Path(exe).read_text()))
        self.patch(control, "processes", lambda *a: (False, False))
        self.patch(server, "listening", lambda port: False)
        opt.remember("f" * 64, "test.gguf", 100, 32768, 24576, 1)

    def test_restore_keeps_both_builds(self):
        self.assertIn("Restored llama.cpp b100", self.command("--restore"))
        self.assertEqual((self.live / "server").read_text(), "100")
        self.assertEqual((self.aside / "server").read_text(), "200")
        self.assertFalse(self.backup.exists())

    def test_refuses_busy_server_wrong_version_or_existing_backup(self):
        with mock.patch.object(server, "listening", return_value=True):
            with self.assertRaisesRegex(ValueError, "kiln stop"):
                opt.restore()
        (self.backup / "server").write_text("99")
        with self.assertRaisesRegex(ValueError, "No older"):
            opt.restore()
        self.aside.mkdir()
        with self.assertRaisesRegex(ValueError, "already exists"):
            opt.restore()
        self.assertEqual((self.live / "server").read_text(), "200")

    def test_rename_failure_puts_live_build_back(self):
        rename = os.rename

        def fail(src, dst):
            if Path(src) == self.backup:
                raise OSError("busy")
            rename(src, dst)

        with mock.patch.object(os, "rename", fail):
            with self.assertRaisesRegex(OSError, "busy"):
                opt.restore()
        self.assertEqual((self.live / "server").read_text(), "200")
        self.assertFalse(self.aside.exists())



class Launcher(Sandbox):
    """Run both platforms' actual retry loops with a pretend server.
    The only server, key, logs and launch history live under self.root."""

    def setUp(self):
        super().setUp()
        for name in ("models", "llama-bin", "scripts"):
            (self.root / name).mkdir()
        (self.root / "models/test.gguf").write_bytes(bytes(hardware.MIB))
        shutil.copytree(ROOT / "kiln", self.root / "kiln",
                        ignore=shutil.ignore_patterns("__pycache__"))
        entry = self.root / "kiln/__main__.py"
        stub = '''from kiln.core import hardware
hardware.llama_build = lambda exe: 12345
hardware.detect_gpu = lambda: (32768, "GPU", "nvidia")
def sample():
    with open("events") as fh:
        later = "measure" in fh.read()
    with open("events", "a") as fh:
        print("measure", file=fh)
    busy = later and os.environ.get("BUSY_LATER") or os.environ.get("BUSY_MIB", 50)
    return {"total_mib": 32768, "used_mib": int(busy)}
hardware.gpu_now = sample

'''
        entry.write_text(entry.read_text(encoding="utf-8").replace(
            "MODULES = {", stub + "MODULES = {"), encoding="utf-8")
        fake = self.root / "llama-bin/llama-server"
        fake.write_text('''#!/usr/bin/env python3
import os, sys
if "--help" in sys.argv:
    print("--kv-unified --cache-ram")
    sys.exit(0)
def arg(flag):
    return sys.argv[sys.argv.index(flag) + 1]
ctx = int(arg("--ctx-size"))
with open("events", "a") as fh:
    print(ctx, arg("--parallel"), file=fh)
if ctx > int(os.environ["MAX_CTX"]):
    if os.environ["ERROR_TEXT"]:
        with open(arg("--log-file"), "a") as fh:
            print(os.environ["ERROR_TEXT"], file=fh)
    sys.exit(1)
with open(arg("--log-file"), "a") as fh:
    print("listening on http", file=fh)
''')
        if os.name == "nt":
            self.windows()
        else:
            fake.chmod(0o755)
            self.unix()

    def unix(self):
        scripts = self.root / "scripts/unix"
        scripts.mkdir()
        for name in ("start.sh", "lib_python.sh"):
            shutil.copy(ROOT / "scripts/unix" / name, scripts)
        for name, body in {
            "lib_api_key": "API_KEY_FILE=/dev/null; API_KEY=fake",
            "lib_variants": 'V_LABEL=test; V_ID=test; . "$SCRIPT_DIR/lib_python.sh"',
            "lib_features": 'kiln_feature_on() { :; }\nkiln_hooks() { echo "$1" >> events; }',
            "lib_tunnel": "kiln_stop_tunnel() { :; }",
            "lib_server": """KILN_TUNNEL_ERROR=.kiln/tunnel-error
kiln_stop_server() { echo stopped >> events; }
kiln_wait_healthy() { wait "$2"; }
kiln_shutdown() { exit 1; }""",
            "lib_select": """MODEL=models/test.gguf; V_ALIAS=test
CTX=131072; SLOTS=2; ACTIVE_MTP=""; MMPROJ=""; MIN_CTX=98304
FIT_ARGS=(--ctx-size "$CTX")
kiln_model_args() { :; }
kiln_slot_args() { SLOT_ARGS=(--parallel "$SLOTS"); }""",
        }.items():
            (scripts / (name + ".sh")).write_text(body + "\n")
        self.argv = ["bash", "scripts/unix/start.sh", "linux"]

    def windows(self):
        scripts = self.root / "scripts/windows"
        scripts.mkdir()
        text = (ROOT / "scripts/windows/start.bat").read_text(encoding="utf-8")
        block = text[text.index('set "OPT_KEY="'):text.index(":: ---- report what actually")]
        block = block.replace('start /B "" "%BINARY%" %ARGS%', 'python llama-bin/llama-server %ARGS%')
        block = "\n".join("cmd /d /c exit 1" if line.startswith("powershell ")
                          else line for line in block.splitlines())
        helpers = text[text.index("\n:optimize\n"):text.index(":: :check_build --")]
        head = r'''@echo off
setlocal enabledelayedexpansion
set "PY_EXE=python"
set "CTX=131072"
set "SLOTS=2"
set "BINARY=help.cmd"
set "MODEL=models\test.gguf"
set "LOG=server.log"
set "PORT=8080"
set "CORES=0"
set "MIN_CTX=98304"
set "PROBE_MTP="
set "PROBE_MMPROJ="
call :slot_args
echo stopped>>events
del "%LOG%" >nul 2>&1
'''
        tail = '''echo ready>>events
exit /b 0
:progress
:sleep
:clearline
exit /b 0
'''
        (self.root / "help.cmd").write_text("@echo --kv-unified --cache-ram\n")
        (scripts / "test.bat").write_text(head + block + "\n" + tail + helpers,
                                          encoding="utf-8")
        self.argv = ["cmd", "/d", "/c", "scripts\\windows\\test.bat"]

    def start(self, maximum, error="CUDA out of memory", **env):
        events = self.root / "events"
        events.write_text("")
        # A start takes a second or two. The ones that took over 30 s on
        # Windows ran while test_hardware wrote a real 33 GB file, which
        # it no longer does, so the limit is only there to catch a hang.
        r = subprocess.run(self.argv, cwd=self.root, stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, timeout=120, errors="replace",
                           env=dict(os.environ, KILN_NO_TUNNEL="1", MAX_CTX=str(maximum),
                                    ERROR_TEXT=error, **env))
        self.out = r.stdout + r.stderr
        return r.returncode, events.read_text().splitlines()

    def last(self):
        """What kiln tui's Window line reads about the last start."""
        return json.loads((self.root / ".kiln/optimize-last.json").read_text())

    def test_retry_then_reuse_with_the_right_slot_count(self):
        rc, events = self.start(100000)
        self.assertEqual(rc, 0, self.out)
        self.assertEqual(events[:6], ["stopped", "measure", "131072 2", "measure",
                                      "98304 1", "ready"], self.out)
        self.assertEqual(events.count("ready"), 1)
        row, = json.loads(self.state.read_text())["profiles"]
        self.assertEqual((row["ctx"], row["slots"]), (98304, 1))
        self.assertEqual(self.last(), {"model": "test.gguf", "planned": 131072,
                                       "window": 98304, "slots": 1, "why": "retry",
                                       "vram_mib": 32768, "used_mib": 0})
        rc, events = self.start(100000)
        self.assertEqual(rc, 0, self.out)
        self.assertEqual(events[:4], ["stopped", "measure", "98304 1", "ready"], self.out)
        self.assertIn("previously working", self.out)
        self.assertEqual((self.last()["why"], self.last()["window"]), ("remembered", 98304))

    def test_adjust_before_first_launch_then_grow_when_free(self):
        rc, events = self.start(131072, BUSY_MIB="28000")
        self.assertEqual(rc, 0, self.out)
        self.assertIn("VRAM in use", self.out)
        self.assertEqual(events[:2], ["stopped", "measure"])
        ctx, slots = map(int, events[2].split())
        self.assertTrue(8192 <= ctx < 131072)
        self.assertEqual(slots, 1)
        self.assertEqual(events[3], "ready")
        self.assertEqual("small window for an agent" in self.out,
                         ctx < 98304, self.out)
        self.assertEqual(self.last(), {"model": "test.gguf", "planned": 131072,
                                       "window": ctx, "slots": 1, "why": "busy",
                                       "vram_mib": 32768, "used_mib": 28000})
        rc, events = self.start(131072)
        self.assertEqual(rc, 0, self.out)
        self.assertEqual(events[2:4], ["131072 2", "ready"], self.out)
        self.assertEqual((self.last()["why"], self.last()["window"], self.last()["used_mib"]),
                         ("full", 131072, 0))

    def test_a_passing_squeeze_is_not_remembered(self):
        # Another program takes memory after the window was chosen.
        rc, events = self.start(100000, BUSY_LATER="3584")
        self.assertEqual(rc, 0, self.out)
        self.assertEqual(events[:6], ["stopped", "measure", "131072 2", "measure",
                                      "98304 1", "ready"], self.out)
        self.assertFalse(self.state.exists())
        rc, events = self.start(131072)
        self.assertEqual(rc, 0, self.out)
        self.assertEqual(events[2:4], ["131072 2", "ready"], self.out)

    def test_limit_no_success_no_save(self):
        rc, events = self.start(0)
        self.assertNotEqual(rc, 0, self.out)
        self.assertEqual(events, ["stopped", "measure", "131072 2", "measure", "98304 1",
                                  "measure", "73728 1"], self.out)
        self.assertIn("Still out of memory", self.out)
        self.assertFalse(self.state.exists())

    def test_old_log_unrelated_error_and_opt_out(self):
        for error in ("", "unknown flag"):
            (self.root / "server.log").write_text("CUDA out of memory\n")
            rc, events = self.start(0, error)
            self.assertNotEqual(rc, 0, self.out)
            self.assertEqual(events, ["stopped", "measure", "131072 2"], self.out)
        (self.root / ".kiln/optimize-last.json").unlink()
        rc, events = self.start(0, KILN_NO_OPTIMIZE="1")
        self.assertNotEqual(rc, 0, self.out)
        self.assertEqual(events, ["stopped", "131072 2"])
        self.assertFalse(self.state.exists())
        # Off for this start: nothing said about a window it did not choose.
        self.assertFalse((self.root / ".kiln/optimize-last.json").exists())

if __name__ == "__main__":
    unittest.main(verbosity=2)
