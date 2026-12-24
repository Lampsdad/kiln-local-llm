#!/usr/bin/env python3
"""Tests for how kiln finds and stops its llama-server on Windows:
scripts/windows/kiln_server.ps1, behind `kiln stop`, start.bat, the
sweep script, and control.processes(), behind kiln
tui's server row.

What is worth pinning down is what it leaves alone. `taskkill /IM
llama-server.exe` stopped every llama-server.exe on the machine, and the
status checks counted any of them as kiln's. kiln's server is the one
started with `--port PORT` for kiln's port, and nothing else is kiln's
to stop.

The wiring checks run everywhere. The behaviour checks need Windows
processes, so they run only there. Their llama-server.exe is a copy of
cmd.exe under that name, waiting for a line on stdin. It starts no
children, so stopping it leaves nothing running behind.
"""
import hermetic  # noqa: F401  (first: moves this to a private copy)
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SERVER = os.path.join(ROOT, "scripts", "windows", "kiln_server.ps1")
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True
from kiln.core import control  # noqa: E402


def read(*parts):
    with open(os.path.join(ROOT, *parts), encoding="utf-8") as fh:
        return fh.read()


class Wiring(unittest.TestCase):
    def test_server_script_is_crlf_and_ascii(self):
        with open(SERVER, "rb") as fh:
            data = fh.read()
        self.assertTrue(all(b < 0x80 for b in data))
        stripped = data.replace(b"\r\n", b"")
        self.assertIn(b"\r\n", data)
        self.assertNotIn(b"\n", stripped)
        self.assertNotIn(b"\r", stripped)

    def test_start_checks_and_stops_only_its_port(self):
        text = read("scripts", "windows", "start.bat")
        self.assertIn('"%~dp0kiln_server.ps1" -Port %PORT% -Stop', text)
        # A server that died during startup is seen by its exit code.
        self.assertRegex(text, r'kiln_server\.ps1" -Port %PORT% >nul 2>&1\nif errorlevel 1 \(')

    def test_the_draft_model_runs_as_its_familys_spec_type(self):
        # Muse Glimmer's drafter is draft-dflash2, not draft-mtp: start.bat
        # asks the build for the family's own type, and passes that.
        text = read("scripts", "windows", "start.bat")
        self.assertIn('--help 2>&1 | findstr /C:"%V_SPEC_TYPE%" >nul', text)
        self.assertIn("set ARGS=!ARGS! --spec-type %V_SPEC_TYPE%\n", text)
        self.assertNotIn("--spec-type draft-", text)
        lib = read("scripts", "windows", "lib_variants.bat")
        self.assertIn('set "V_SPEC_TYPE=draft-mtp"\n', lib)
        self.assertIn('set "V_DRAFT_NAME=MTP"\n', lib)

    def test_kiln_stop_and_status_use_port_8080(self):
        text = read("scripts", "windows", "kiln.bat")
        self.assertRegex(text, r'kiln_server\.ps1" -Port 8080 -Stop\nif not errorlevel 1 set "HIT=1"')
        self.assertRegex(text, r'kiln_server\.ps1" -Port 8080 >nul 2>&1\nif errorlevel 1 \(')

    def test_bench_and_quality_free_only_kilns_server(self):
        self.assertIn('"%~dp0kiln_server.ps1" -Port 8080 -Stop',
                      read("scripts", "windows", "sweep.bat"))

    def test_nothing_sleeps_after_a_stop_that_waits(self):
        # kiln_server.ps1 and kiln_tunnel.ps1 wait for what they stopped
        # to exit, so a sleep after them only adds seconds to every run.
        self.assertNotIn("timeout /t", read("scripts", "windows", "sweep.bat"))
        text = read("scripts", "windows", "start.bat")
        stop = text.index('kiln_tunnel.ps1" -Port %PORT% -Stop')
        between = text[stop:text.index('del "%LOG%"', stop)]
        self.assertNotIn("call :sleep", between)

    def test_start_waits_six_minutes_a_second_at_a_time(self):
        # The wait counts ticks, so the tick and the limit go together:
        # a 1 s tick with the old 72-tick limit would give up after 72 s.
        text = read("scripts", "windows", "start.bat")
        loop = text[text.index(":wait_loop\n"):text.index("\n:ready\n")]
        self.assertIn("call :sleep 1\n", loop)
        self.assertIn("set /a ELAPSED=TRIES\n", loop)
        self.assertIn("if %TRIES% GEQ 360 (", loop)
        self.assertIn("timed out after 6 minutes", loop)

    def test_tui_asks_the_script(self):
        self.assertIn('"kiln_server.ps1"', read("kiln", "core", "control.py"))


# What a load writes before "listening on http", one line per stage change,
# and the stage start.bat should show once each line is in the log.
# Windows, b11669, Qwen3.8-27B with its MTP head and projector, at the
# default verbosity: the loader itself writes nothing.
LOAD_B11669 = [
    ("0.00.081.751 I cmn  common_param: common_params_print_info: verbosity = 3",
     "starting up"),
    ("0.00.104.313 I srv    load_model: loading model 'models\\Qwen3.8-27B-UD-Q5_K_XL.gguf'",
     "loading the model"),
    ("0.10.825.550 I cmn          init: llama threadpool init, n_threads = 12",
     "loading the model"),
    ("0.10.936.179 I common_speculative_init_result: loading draft model "
     "'models\\mtp-Qwen3.8-27B-Q8_0.gguf'",
     "loading the MTP draft head"),
    ("0.12.398.991 W load_hparams: Qwen-VL models require at minimum 1024 image tokens",
     "loading the vision projector"),
    ("0.15.334.065 I srv    load_model: loaded multimodal model, 'models\\mmproj-F16.gguf'",
     "loading the vision projector"),
    ("0.15.375.163 I srv    load_model: initializing, n_slots = 1, n_ctx_slot = 114688",
     "starting the server"),
]
# Linux, b13019, Qwen4-35B-A3B: the same few lines.
LOAD_B13019 = [
    ("0.00.230.622 I srv  llama_server: initializing ...",
     "starting up"),
    ("0.00.235.429 I srv    load_model: loading model "
     "'./models/Qwen4-35B-A3B-Q4_K-00001-of-00003.gguf'",
     "loading the model"),
    ("0.05.592.387 I common_speculative_init_result: loading draft model "
     "'./models/mtp-Qwen4-35B-A3B-Q8_0.gguf'",
     "loading the MTP draft head"),
    ("0.06.190.286 W load_hparams: Qwen-VL models require at minimum 1024 image tokens",
     "loading the vision projector"),
    ("0.06.350.557 I srv    load_model: initializing, n_slots = 1, n_ctx_slot = 233472",
     "starting the server"),
]
# b12973 at verbosity 4, which writes the loader's lines too, as older
# builds did by default. The MTP head's loader lines must not take the
# stage back to the main model's.
LOAD_VERBOSE = [
    ("0.00.231.823 I srv    load_model: loading model 'models/Qwen4-35B-A3B-Q4_K-00001-of-00003.gguf'",
     "loading the model"),
    ("0.00.744.194 I llama_model_loader: loaded meta data with 63 key-value pairs and 882 tensors",
     "reading model metadata"),
    ("0.00.843.128 I load_tensors: loading model tensors, this can take a while... (load_mode = mmap)",
     "loading tensors onto the GPU"),
    ("0.04.323.789 I llama_context: constructing llama_context",
     "allocating the KV cache"),
    ("0.04.761.763 I common_speculative_init_result: loading draft model "
     "'models/mtp-Qwen4-35B-A3B-Q8_0.gguf'",
     "loading the MTP draft head"),
    ("0.04.818.887 I llama_model_loader: loaded meta data with 51 key-value pairs and 32 tensors",
     "loading the MTP draft head"),
    ("0.05.016.338 I load_tensors: loading model tensors, this can take a while... (load_mode = mmap)",
     "loading the MTP draft head"),
    ("0.05.422.970 I llama_context: constructing llama_context",
     "loading the MTP draft head"),
    ("0.08.081.027 I load_hparams: projector:          qwen3vl_merger",
     "loading the vision projector"),
    ("0.09.214.465 I srv    load_model: initializing, n_slots = 1, n_ctx_slot = 524288",
     "starting the server"),
]


SLOTS_HEAD = ":: ---- slots, and the RAM the waiting conversations may use ----"
SLOTS_TAIL = ":: ---- end slot arguments ----"


class SlotsWiring(unittest.TestCase):
    """kiln slots in start.bat: the rows it reads, the block that turns
    them into flags, and where the flags go."""

    def setUp(self):
        self.text = read("scripts", "windows", "start.bat")

    def test_the_block_is_there_to_cut(self):
        self.assertEqual(self.text.count(SLOTS_HEAD), 1)
        self.assertLess(self.text.index(SLOTS_HEAD), self.text.index(SLOTS_TAIL))

    def test_the_rows_start_at_one_slot_and_no_cache_size(self):
        # hardware --size-model sets them; without Python they stand, and
        # a SLOTS left in the environment is not read as kiln's.
        for line in ('set "SLOTS=1"', 'set "SLOTS_SUGGESTED=1"',
                     'set "SESSION_CTX=0"', 'set "CACHE_RAM="'):
            with self.subTest(line):
                self.assertLess(self.text.index(line + "\n"),
                                self.text.index("hardware --size-model"))

    def test_the_flags_are_what_the_block_made(self):
        self.assertIn("set ARGS=%ARGS% %SLOT_ARGS%\n", self.text)
        self.assertNotIn("set ARGS=%ARGS% --parallel", self.text)
        # Asked of the build's own help, as the draft model is.
        for flag in ("--kv-unified", "--cache-ram"):
            self.assertIn('--help 2>&1 | findstr /C:"%s" >nul' % flag, self.text)


@unittest.skipUnless(sys.platform == "win32", "runs start.bat's slots block under cmd.exe")
class SlotArgs(unittest.TestCase):
    """start.bat's slots block, cut from the file as it is, run against
    a build that prints the help it is given."""
    HELP = ("usage: llama-server [options]\n"
            "-kvu,  --kv-unified, -no-kvu, --no-kv-unified\n"
            "-cram, --cache-ram N   set the maximum cache size in MiB\n")

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name
        lines = read("scripts", "windows", "start.bat").split("\n")
        self.block = lines[lines.index(SLOTS_HEAD):lines.index(SLOTS_TAIL)]

    def run_block(self, help_text, slots=1, cache_ram=""):
        """(what the block says, SLOT_ARGS, SLOTS afterwards)."""
        with open(os.path.join(self.tmp, "help.txt"), "w") as fh:
            fh.write(help_text)
        with open(os.path.join(self.tmp, "server.cmd"), "w", newline="") as fh:
            fh.write("@type help.txt\r\n")
        head = ["@echo off", "setlocal enabledelayedexpansion",
                'set "BINARY=server.cmd"', 'set "SLOTS=%d"' % slots,
                'set "CACHE_RAM=%s"' % cache_ram]
        tail = ["echo ARGS=!SLOT_ARGS!", "echo SLOTS=!SLOTS!", "exit /b 0", ""]
        with open(os.path.join(self.tmp, "drive.cmd"), "w", newline="") as fh:
            fh.write("\r\n".join(head + self.block + tail))
        r = subprocess.run(["cmd", "/d", "/c", "drive.cmd"], cwd=self.tmp,
                           stdin=subprocess.DEVNULL, capture_output=True,
                           text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stderr, "")
        out = [line.rstrip() for line in r.stdout.splitlines()]
        return out[:-2], out[-2][len("ARGS="):], out[-1]

    def test_one_slot_unless_kiln_slots_says_more(self):
        self.assertEqual(self.run_block(self.HELP),
                         ([], "--parallel 1", "SLOTS=1"))

    def test_more_slots_share_the_one_window(self):
        self.assertEqual(self.run_block(self.HELP, slots=4), (
            [], "--parallel 4 --kv-unified --slot-prompt-similarity 0.5",
            "SLOTS=4"))

    def test_a_build_that_cannot_share_the_window_starts_with_one(self):
        said, args, slots = self.run_block(
            "usage: llama-server [options]\n  --parallel N\n", slots=4)
        self.assertEqual((args, slots), ("--parallel 1", "SLOTS=1"))
        self.assertEqual(said, [
            " [WARN] this llama.cpp cannot share one window between slots",
            "        (no --kv-unified), so the server starts with one.",
            "        Run: kiln update"])

    def test_the_ram_cache_is_passed_where_the_build_takes_it(self):
        for slots, lead in ((1, "--parallel 1"),
                            (4, "--parallel 4 --kv-unified "
                                "--slot-prompt-similarity 0.5")):
            with self.subTest(slots=slots):
                self.assertEqual(
                    self.run_block(self.HELP, slots, "24576")[1],
                    lead + " --cache-ram 24576")
        self.assertEqual(self.run_block("usage: llama-server\n", 1,
                                        "24576")[1], "--parallel 1")


@unittest.skipUnless(sys.platform == "win32", "runs start.bat's :progress under cmd.exe")
class LoadProgress(unittest.TestCase):
    """start.bat's :progress, cut from the file as it is, run against the
    log of a load as it grows a line at a time."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name
        text = read("scripts", "windows", "start.bat")
        lines = text.split("\n")
        body = []
        for line in lines[lines.index(":progress"):]:
            if body and line.startswith(":") and not line.startswith("::"):
                break
            body.append(line)
        self.progress = body

    def run_cmd(self, calls, esc):
        """Run `calls` (batch lines) with :progress below them; stdout."""
        head = ["@echo off", "setlocal enabledelayedexpansion",
                'set "ESC=%s"' % ("1" if esc else ""),
                'set "C_CLR="', 'set "C_HOME="', 'set "C_AC="', 'set "C_MU="',
                'set "C_0="']
        script = "\r\n".join(head + calls + ["exit /b 0"] + self.progress + [""])
        with open(os.path.join(self.tmp, "drive.cmd"), "w", newline="") as fh:
            fh.write(script)
        # A bare relative name: cmd /c strips quotes round a path its own way.
        r = subprocess.run(["cmd", "/d", "/c", "drive.cmd"], cwd=self.tmp,
                           stdin=subprocess.DEVNULL, capture_output=True,
                           text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        return r.stdout

    def stages(self, load, first=()):
        calls = list(first)
        for n in range(1, len(load) + 1):
            name = "log%d.txt" % n
            with open(os.path.join(self.tmp, name), "w") as fh:
                fh.write("\n".join(line for line, _ in load[:n]) + "\n")
            calls += ['set "LOG=%s"' % name, "set /a TRIES=%d" % n,
                      "set /a ELAPSED=TRIES", "call :progress", "echo."]
        out = self.run_cmd(calls, esc=True).splitlines()
        return [line.strip().split("  ")[1] for line in out]

    def test_current_builds_move_through_their_stages(self):
        for load in (LOAD_B11669, LOAD_B13019):
            with self.subTest(load[1][0]):
                self.assertEqual(self.stages(load), [s for _, s in load])

    def test_a_drafter_that_is_no_mtp_head_is_named(self):
        # Muse Glimmer's draft model is a DFlash drafter; the families
        # with an MTP head keep their wording.
        load = LOAD_B13019[:3]
        self.assertEqual(self.stages(load, ['set "V_DRAFT_NAME=DFlash"'])[-1],
                         "loading the DFlash drafter")
        self.assertEqual(self.stages(load, ['set "V_DRAFT_NAME=MTP"'])[-1],
                         "loading the MTP draft head")

    def test_older_builds_loader_lines_still_count(self):
        self.assertEqual(self.stages(LOAD_VERBOSE), [s for _, s in LOAD_VERBOSE])

    def test_no_log_yet_is_starting_up(self):
        out = self.run_cmd(['set "LOG=missing.log"', "set /a TRIES=2",
                            "set /a ELAPSED=TRIES", "call :progress"], esc=True)
        # set /p drops leading spaces; the escape codes go first in a
        # real terminal, so there they stay.
        self.assertEqual(out, "-  starting up  2s elapsed")

    def test_without_ansi_a_dot_every_fifth_second(self):
        calls = ['set "LOG=missing.log"']
        for n in range(1, 11):
            calls += ["set /a TRIES=%d" % n, "call :progress"]
        self.assertEqual(self.run_cmd(calls, esc=False), "..")


@unittest.skipUnless(sys.platform == "win32", "needs Windows processes")
class OnlyKilnsServer(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.port = random.randint(50000, 59000)
        root = os.environ.get("SystemRoot", r"C:\Windows")
        self.tmp = tmp.name
        # A copy: it writes down what it stopped in its checkout's .kiln.
        self.ps1 = os.path.join(tmp.name, "scripts", "windows", "kiln_server.ps1")
        os.makedirs(os.path.dirname(self.ps1))
        shutil.copyfile(SERVER, self.ps1)
        self.fake = os.path.join(tmp.name, "llama-server.exe")
        shutil.copyfile(os.path.join(root, "System32", "cmd.exe"), self.fake)
        self.procs = {}
        self.addCleanup(self.kill_all)

    def kill_all(self):
        for p in self.procs.values():
            if p.poll() is None:
                p.kill()
                p.wait()
            p.stdin.close()

    def spawn(self, name, args):
        # `set /p` blocks until a line arrives on stdin, so the fake does
        # nothing else and has no child process to outlive a kill.
        cmdline = '"%s" /d /c "set /p x= & rem" %s' % (self.fake, args)
        self.procs[name] = subprocess.Popen(cmdline, stdin=subprocess.PIPE,
                                            stdout=subprocess.DEVNULL,
                                            stderr=subprocess.DEVNULL,
                                            creationflags=subprocess.CREATE_NO_WINDOW)
        time.sleep(0.3)

    def script(self, *args):
        return subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
                               "-File", self.ps1, "-Port", str(self.port), *args],
                              stdin=subprocess.DEVNULL, capture_output=True,
                              text=True, timeout=120)

    def alive(self):
        time.sleep(0.5)
        return sorted(n for n, p in self.procs.items() if p.poll() is None)

    def test_finds_only_the_server_on_its_port(self):
        self.spawn("next", "--port %d" % (self.port + 1))
        self.spawn("longer", "--port %d0" % self.port)
        self.assertEqual(self.script().returncode, 1)
        self.spawn("kiln", "--port %d" % self.port)
        self.assertEqual(self.script().returncode, 0)

    def test_stop_takes_only_kilns_server(self):
        self.spawn("kiln", "--port %d" % self.port)
        self.spawn("next", "--port %d" % (self.port + 1))
        self.spawn("longer", "--port %d0" % self.port)
        r = self.script("-Stop")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.alive(), ["longer", "next"])
        self.assertEqual(self.script().returncode, 1)
        self.assertEqual(self.script("-Stop").returncode, 1)
        self.assertEqual(self.alive(), ["longer", "next"])

    def test_a_stop_is_written_down_and_list_names_the_server(self):
        self.assertEqual(self.script("-List").stdout.split(), [])
        self.spawn("next", "--port %d" % (self.port + 1))
        self.spawn("kiln", "--port %d" % self.port)
        pid = str(self.procs["kiln"].pid)
        r = self.script("-List")
        self.assertEqual((r.returncode, r.stdout.split()), (0, [pid]))
        record = os.path.join(self.tmp, ".kiln", "stopped-servers")
        self.assertFalse(os.path.exists(record))
        self.assertEqual(self.script("-Stop").returncode, 0)
        with open(record) as fh:
            self.assertEqual(fh.read().split(), [pid])

    def test_equals_form_is_kilns_too(self):
        self.spawn("kiln", "--port=%d" % self.port)
        self.assertEqual(self.script().returncode, 0)
        self.assertEqual(self.script("-Stop").returncode, 0)
        self.assertEqual(self.alive(), [])

    def test_tui_sees_only_kilns_server(self):
        self.spawn("next", "--port %d" % (self.port + 1))
        self.assertFalse(control.processes("windows", self.port)[0])
        self.spawn("kiln", "--port %d" % self.port)
        self.assertTrue(control.processes("windows", self.port)[0])
        self.assertEqual(self.script("-Stop").returncode, 0)
        self.assertFalse(control.processes("windows", self.port)[0])
        self.assertEqual(self.alive(), ["next"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
