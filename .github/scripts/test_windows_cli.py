#!/usr/bin/env python3
"""Tests for the Windows front door: scripts\\windows\\kiln.bat, and the
shim at the root that calls it.

What is worth pinning down: a verb exits with the code of the script it
hands off to, because kiln tui judges success by exit code; an unknown
command fails; `kiln key set` writes the key it was given, byte for byte,
whatever cmd would otherwise do to it; `kiln quality` reaches sweep.bat;
and a checkout in a folder cmd cannot handle is refused, not run.

The Windows half runs the real batch files under cmd.exe, in copies made
in a temporary folder, so api_key.txt is never written in the checkout.
Anything that would download, install or stop a server is replaced by a
stub in that copy, except the unknown-variant path, which is refused
before any of that happens. The static checks run on any platform.
"""
import hermetic  # noqa: F401  (first: moves this to a private copy)
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from collections import namedtuple

from http.server import BaseHTTPRequestHandler

from http_fixture import start_server

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WIN = sys.platform == "win32"

# NO_COLOR keeps lib_ui from asking PowerShell for an ESC byte, and keeps
# the output free of escape codes for the string checks.
ENV = dict(os.environ, NO_COLOR="1")

# Keys cmd would mangle if the batch files did not quote them carefully.
# "pair%...%" has a complete pair of percent signs, and the name is one no
# environment variable has, so cmd leaves it alone on a command line.
KEYS = [
    "plainkey123",
    "ends-in-equals=",
    "with spaces in it",
    "bang!here",
    "caret^here",
    "it's",
    "amp&here",
    "gt>here",
    "lt<here",
    "pipe|here",
    "pct%here",
    "pair%KILN_NO_SUCH_NAME%b",
    "all ! ^ ' & > < | % spaces",
]

BATCH_FILES = [("kiln.bat",)] + [
    ("scripts", "windows", f)
    for f in sorted(os.listdir(os.path.join(ROOT, "scripts", "windows")))
    if f.endswith(".bat")
]

Result = namedtuple("Result", "returncode out")


def read(*parts):
    with open(os.path.join(ROOT, *parts), encoding="utf-8", errors="replace") as fh:
        return fh.read()


def section(text, label):
    """The lines after `label` up to the next label."""
    lines = text.split("\n")
    out = []
    for line in lines[lines.index(label) + 1:]:
        if line.startswith(":") and not line.startswith("::"):
            break
        out.append(line)
    return "\n".join(out)


def answering(**paths):
    """A program on a loopback port. paths: the JSON answer, by the path's
    last part; "server" is its Server header."""
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            doc = paths.get(self.path.rsplit("/", 1)[-1])
            body = json.dumps(doc).encode()
            self.send_response_only(200 if doc is not None else 404)
            self.send_header("Server", paths.get("server", "something"))
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass
    return start_server(Handler)


def llama(alias):
    return answering(server="llama.cpp", health={"status": "ok"}, props={},
                     models={"data": [{"id": alias, "owned_by": "llamacpp"}]})


class StaticChecks(unittest.TestCase):
    def test_the_tunnel_is_only_opened_to_the_model_just_started(self):
        # Docker or WSL publishing the same port takes 127.0.0.1 ahead of
        # llama-server. The question start.bat asks is run here as it is.
        text = read("scripts", "windows", "start.bat")
        ask = re.search(r'\n%PY_EXE% -B -c "([^"]+)" 2>nul\nif errorlevel 3 '
                        r"goto tunnel_shadowed\n:open_tunnel\n", text)
        self.assertIsNotNone(ask)
        self.assertLess(ask.end(), text.index("Start-Process -FilePath $env:KILN_PS_EXE"))
        # What cmd would take for its own, inside the quotes too.
        self.assertNotRegex(ask.group(1).replace("%PORT%", "").replace("%ALIAS%", ""), "[%!^]")

        def answer(server):
            port = server.server_address[1]
            try:
                return subprocess.run(
                    [sys.executable, "-B", "-c", ask.group(1).replace(
                        "%PORT%", str(port)).replace("%ALIAS%", "qwen3.8-9b")],
                    cwd=ROOT, timeout=60).returncode
            finally:
                server.shutdown()
                server.server_close()
        self.assertEqual(answer(llama("qwen3.8-9b")), 0)
        self.assertEqual(answer(answering(models={"hello": 1})), 3)
        self.assertEqual(answer(answering()), 3)
        self.assertEqual(answer(llama("someone-elses")), 3)
        free = answering()
        free.shutdown()
        free.server_close()
        self.assertEqual(subprocess.run(
            [sys.executable, "-B", "-c", ask.group(1).replace(
                "%PORT%", str(free.server_address[1]))], cwd=ROOT, timeout=60).returncode, 0)

    def test_python_is_asked_for_by_its_exe(self):
        # A python.bat run without call never comes back.
        self.assertIn("in (python.exe python3.exe py.exe) do",
                      read("scripts", "windows", "lib_python.bat"))

    def test_the_key_file_is_granted_to_a_sid_in_one_place(self):
        lib = read("scripts", "windows", "lib_api_key.bat")
        acl = read("scripts", "windows", "kiln_key_acl.ps1")
        self.assertIn("WindowsIdentity]::GetCurrent().User", acl)
        self.assertIn("GetAccessRules(", acl)
        self.assertIn('kiln_key_acl.ps1" >nul 2>&1\n'
                      'if not errorlevel 1 set "API_KEY_PRIVATE=1"\n', lib)
        self.assertNotIn("icacls", read("scripts", "windows", "kiln.bat"))

    def test_the_first_tunnel_address_is_the_one(self):
        # cloudflared logs the URL of a failed request later on, and that
        # is the sender's choice.
        body = section(read("scripts", "windows", "start.bat"), ":got_tunnel")
        self.assertIn('do if not defined TUNNEL_URL set "TUNNEL_URL=%%U"', body)
        self.assertLess(body.index('set "TUNNEL_URL="\n'), body.index("for /f"))

    def test_bench_closes_the_tunnel_of_the_server_it_stops(self):
        text = read("scripts", "windows", "sweep.bat")
        order = [text.index(s) for s in (
            '"%~dp0kiln_server.ps1" -Port 8080 -Stop',
            '"%~dp0kiln_tunnel.ps1" -Port 8080 -Stop',
            '__main__.py" hooks stop', "sweep %~1 windows\n")]
        self.assertEqual(order, sorted(order))

    def test_cloudflared_on_path_will_do_for_setup_and_start(self):
        for name in ("install.bat", "start.bat"):
            text = read("scripts", "windows", name)
            self.assertIn('if not exist "%CF_EXE%" for %%I in (cloudflared.exe) do if not '
                          '"%%~$PATH:I"=="" set "CF_EXE=%%~$PATH:I"\n', text)
        # winget's can run under a longer name, and kiln stop must find it.
        self.assertIn("Name LIKE 'cloudflared%.exe'",
                      read("scripts", "windows", "kiln_tunnel.ps1"))

    def test_kiln_path_writes_the_shim_as_the_console_reads_it(self):
        ps1 = read("scripts", "windows", "kiln_path.ps1")
        self.assertIn("$oem  = [Console]::OutputEncoding", ps1)
        # WriteAllText would start a UTF-8 shim with a byte order mark.
        self.assertIn("[IO.File]::WriteAllBytes($shim, $oem.GetBytes($text))", ps1)

    def test_setup_is_not_complete_without_the_cuda_runtime(self):
        text = read("scripts", "windows", "update.bat")
        self.assertRegex(text, r'if defined KILN_CUDA_MAJOR if not exist '
                               r'"llama-bin\\cudart64_\*\.dll" \((?:\n    .*)+exit /b 1\n\)\n'
                               r"pause\nexit /b 0\n")

    def test_the_folder_kiln_was_typed_in_is_kept(self):
        text = read("scripts", "windows", "kiln.bat")
        self.assertLess(text.index("setlocal enabledelayedexpansion"),
                        text.index('set "KILN_CWD=!CD!"\n'))
        self.assertLess(text.index('set "KILN_CWD=!CD!"\n'), text.index('\ncd /d "'))

    def test_doctor_dispatch_checks_feature_and_forwards_flags(self):
        text = read("scripts", "windows", "kiln.bat")
        self.assertRegex(text, r'if /I "%CMD%"=="doctor"\s+goto :cmd_doctor')
        body = section(text, ":cmd_doctor")
        self.assertIn('main__.py" run bat doctor %2 %3', body)
        self.assertIn("exit /b %errorlevel%", body)
        self.assertIn("%C_AC%doctor%C_0%", section(text, ":cmd_help"))

    def test_no_errorlevel_is_read_inside_an_if_block(self):
        # The house style indents every line inside a ( ) block. Inside
        # one, %errorlevel% is expanded when the block is parsed, before
        # the command that sets it has run, so the block has to test it
        # with `if errorlevel` or read it as !errorlevel!.
        bad = []
        for parts in BATCH_FILES:
            for n, line in enumerate(read(*parts).split("\n"), 1):
                if "%errorlevel%" in line.lower() and line[:1] in (" ", "\t"):
                    bad.append("%s:%d" % ("/".join(parts), n))
        self.assertEqual(bad, [])

    def test_default_is_dispatched_to_the_tools_and_is_in_the_help(self):
        text = read("scripts", "windows", "kiln.bat")
        self.assertRegex(text,
                         r'if /I "%CMD%"=="default"\s+goto :cmd_default_model')
        body = section(text, ":cmd_default_model")
        self.assertIn("tools default windows %2 %3", body)
        self.assertIn("exit /b %errorlevel%", body)
        self.assertIn("%C_AC%default%C_0% [VARIANT^|none]",
                      section(text, ":cmd_help"))
        self.assertIn("kiln default [VARIANT|none]", text)

    def test_with_no_default_saved_the_picker_asks_as_it_always_did(self):
        menu = read("scripts", "windows", "launch.bat")
        self.assertIn('set "ENTER=recommended"\n', menu)
        self.assertIn('set /p SEL="Enter choice [%CHOICES%, Q] '
                      '(default=%ENTER%): "\n', menu)
        # Enter: the saved default, then the recommended build, then base.
        picks = [line.strip() for line in menu.split("\n")
                 if 'set "PICK=' in line and "%%" not in line
                 and "~1" not in line]
        self.assertEqual(picks, ['set "PICK=%DEFAULT_MODEL%"',
                                 'if not defined PICK set "PICK=%REC_FAMILY%"',
                                 'if not defined PICK set "PICK=base"'])

    def test_quality_is_dispatched_to_sweep_bat(self):
        text = read("scripts", "windows", "kiln.bat")
        self.assertRegex(text, r'if /I "%CMD%"=="quality"\s+goto :cmd_quality')
        body = section(text, ":cmd_quality")
        self.assertIn('call "%~dp0sweep.bat" quality', body)
        self.assertIn("exit /b %errorlevel%", body)

    def test_quality_is_in_the_help_and_the_header(self):
        text = read("scripts", "windows", "kiln.bat")
        self.assertIn("quality", section(text, ":cmd_help"))
        self.assertIn("KL-divergence of each quant vs Q8_0", section(text, ":cmd_help"))
        self.assertIn("kiln bench | quality | clean | help", text)

    def test_help_names_the_feature_switches_on_both(self):
        bat = section(read("scripts", "windows", "kiln.bat"), ":cmd_help")
        sh = read("kiln.sh")
        sh = sh[sh.index("usage() {"):sh.index("\nUSAGE\n")]
        for verb in ("features", "enable", "disable"):
            with self.subTest(verb=verb):
                self.assertIn("echo   %C_AC%" + verb + "%C_0% ", bat)
                self.assertIn("\n   " + verb + " ", sh)

    def test_help_names_every_self_update_flag(self):
        # The help on both platforms once left out --release, the only way
        # back to releases after --main. kiln.sh's help is checked here too
        # so the two lists stay the same.
        bat = section(read("scripts", "windows", "kiln.bat"), ":cmd_help")
        sh = read("kiln.sh")
        sh = sh[sh.index("   self-update       "):]
        sh = sh[:sh.index("   tui ")]
        for flag in ("--main", "--release", "--check"):
            with self.subTest(flag=flag):
                self.assertIn("%C_AC%" + flag + "%C_0%", bat)
                self.assertIn(flag, sh)

    def test_unknown_command_prints_help_then_fails(self):
        text = read("scripts", "windows", "kiln.bat")
        self.assertRegex(text, r"(?s)Unknown command:.*?\ncall :cmd_help\nexit /b 1\n")

    def test_key_set_takes_the_key_from_the_third_argument_not_arg2(self):
        body = section(read("scripts", "windows", "kiln.bat"), ":key_set")
        self.assertNotIn("%ARG2%", body)
        self.assertLess(body.index("setlocal DisableDelayedExpansion"),
                        body.index('set "KILN_NEWKEY=%~3"'))
        self.assertLess(body.index('set "KILN_NEWKEY=%~3"'), body.index("powershell"))
        self.assertIn("$env:KILN_NEWKEY", body)

    def test_key_set_usage_shows_the_quoting(self):
        self.assertIn('kiln key set "YOUR-KEY"', read("scripts", "windows", "kiln.bat"))
        self.assertIn('kiln key set "MY-SECRET"', read("README.md"))

    def test_path_guard_runs_before_anything_reads_the_path(self):
        guard = 'findstr /L "! %% [ ]"'
        inner = read("scripts", "windows", "kiln.bat")
        self.assertIn(guard, inner)
        self.assertIn("setlocal enabledelayedexpansion", inner)
        self.assertLess(inner.index(guard), inner.index("setlocal enabledelayedexpansion"))

    def test_root_shim_runs_the_cli_as_its_last_line_with_no_call(self):
        # call re-reads % and ^ in the arguments, and returns to this file.
        lines = [l for l in read("kiln.bat").split("\n")
                 if l.strip() and not l.startswith("::")]
        self.assertEqual(lines[-1], '"%~dp0scripts\\windows\\kiln.bat" %*')
        self.assertNotIn("call", " ".join(lines).lower())

    def test_powershell_takes_its_paths_from_the_environment(self):
        text = read("scripts", "windows", "start.bat")
        self.assertNotIn("'%CF_LOG%'", text)
        self.assertIn("-LiteralPath $env:KILN_PS_FILE", text)
        # A caret inside the quotes reaches PowerShell as a literal ^ and
        # stops the pipeline with a parse error, so the URL row never showed.
        self.assertNotIn("^| Select-Object", text)

    def test_kiln_path_shim_chains_and_doubles_percent_signs(self):
        # kiln path writes a kiln.cmd that chains to kiln.bat without call,
        # so a percent sign in the checkout path has to be doubled there.
        ps1 = read("scripts", "windows", "kiln_path.ps1")
        self.assertIn('.Replace("%", "%%")', ps1)
        self.assertIn('"`"$target`" %*', ps1)


@unittest.skipUnless(WIN, "runs the batch files under cmd.exe")
class FrontDoor(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name

    def checkout(self, name="kiln", stubs=None):
        """A copy of the files kiln runs from, in a folder called `name`.
        `stubs` maps a path under the copy to replacement batch text."""
        dst = os.path.join(tempfile.mkdtemp(dir=self.tmp), name)
        os.makedirs(dst)
        shutil.copy(os.path.join(ROOT, "kiln.bat"), dst)
        shutil.copytree(os.path.join(ROOT, "scripts"), os.path.join(dst, "scripts"))
        shutil.copytree(os.path.join(ROOT, "kiln"), os.path.join(dst, "kiln"))
        for rel, body in (stubs or {}).items():
            with open(os.path.join(dst, *rel.split("/")), "w", newline="\r\n") as fh:
                fh.write(body)
        return dst

    def run_line(self, line):
        """Run a command line the way control.py's Job does: stdin from NUL,
        output captured, the same environment kiln tui gives it."""
        p = subprocess.run(line, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, env=ENV, timeout=180)
        return Result(p.returncode, p.stdout.decode("latin-1"))

    def run_kiln(self, target, tail):
        """Run `target` the way a user types it at a prompt, through cmd /c."""
        args = " " + tail if tail else ""
        return self.run_line('cmd.exe /d /c ""%s"%s"' % (target, args))

    def shim_for(self, root_kiln):
        """Write a kiln.cmd the way kiln path does, into a temporary folder
        so nothing on the real PATH is touched. Returns its path."""
        shim = os.path.join(tempfile.mkdtemp(dir=self.tmp), "kiln.cmd")
        target = root_kiln.replace("%", "%%")
        with open(shim, "w", newline="\r\n") as fh:
            fh.write('@echo off\n"%s" %%*\n' % target)
        return shim

    def test_root_shim_passes_the_exit_code_as_control_runs_it(self):
        # Control.command() builds /s /c with only the outer quotes stripped.
        root = os.path.join(self.checkout(), "kiln.bat")
        for tail, want in (("help", 0), ("bogus", 1), ("get nosuchvariant", 1)):
            with self.subTest(tail=tail):
                p = self.run_line('cmd.exe /d /s /c ""%s" %s"' % (root, tail))
                self.assertEqual(p.returncode, want, p.out)
                p = self.run_kiln(root, tail)
                self.assertEqual(p.returncode, want, p.out)

    def test_bare_kiln_without_a_terminal_shows_the_status_board(self):
        # The TUI needs a terminal. With stdin from NUL kiln prints the board
        # and returns; it must not wait for a key.
        root = os.path.join(self.checkout(), "kiln.bat")
        p = self.run_kiln(root, "")
        self.assertEqual(p.returncode, 0, p.out)
        self.assertIn("llama.cpp", p.out)

    def test_kiln_cmd_on_path_chains_to_the_checkout(self):
        dst = self.checkout(name="ok")
        shim = self.shim_for(os.path.join(dst, "kiln.bat"))
        p = self.run_kiln(shim, "bogus")
        self.assertEqual(p.returncode, 1, p.out)
        self.assertIn("Unknown command: bogus", p.out)
        p = self.run_kiln(shim, 'key set "pct%here"')
        self.assertEqual(p.returncode, 0, p.out)
        with open(os.path.join(dst, "api_key.txt"), "rb") as fh:
            self.assertTrue(fh.read() == b"pct%here", "key was not stored exactly as typed")

        dst = self.checkout(name="a%b")
        p = self.run_kiln(self.shim_for(os.path.join(dst, "kiln.bat")), "help")
        self.assertEqual(p.returncode, 1, p.out)
        self.assertIn("cannot run from a folder", p.out)

    def test_unknown_variant_is_refused_before_anything_is_fetched(self):
        dst = self.checkout()
        p = self.run_kiln(os.path.join(dst, "kiln.bat"), "get nosuchvariant")
        self.assertEqual(p.returncode, 1, p.out)
        self.assertIn('unknown variant "nosuchvariant"', p.out)
        self.assertNotIn("Installing/upgrading", p.out)
        self.assertNotIn("Downloading", p.out)

    def test_get_preview_never_calls_the_download_script(self):
        dst = self.checkout(stubs={"scripts/windows/download.bat": "@exit /b 7\n"})
        root = os.path.join(dst, "kiln.bat")
        for args in ("get 9b --dry-run", "get --dry-run 9b"):
            with self.subTest(args=args):
                p = self.run_kiln(root, args)
                self.assertEqual(p.returncode, 0, p.out)
                self.assertIn("Preview only", p.out)
                self.assertNotIn("Installing/upgrading", p.out)

    def test_benchmark_can_select_the_lower_installed_quant(self):
        # Stop just after the real weight picker, before touching any server.
        start = read("scripts", "windows", "start.bat")
        marker = ":: ---- MTP head and vision projector"
        self.assertIn(marker, start)
        start = start.replace(marker, "echo CHOSEN=!MODEL!\nexit /b 0\n" + marker, 1)
        dst = self.checkout(stubs={"scripts/windows/start.bat": start})
        for quant in ("Q8_0", "Q4_K_M"):
            self.gguf(dst, "Qwen3.8-9B-%s.gguf" % quant)
        target = os.path.join(dst, "kiln.bat")
        with mock.patch.dict(ENV, QUANT="Q4_K_M"):
            p = self.run_kiln(target, "start 9b")
        self.assertEqual(p.returncode, 0, p.out)
        self.assertIn(r"CHOSEN=models\Qwen3.8-9B-Q4_K_M.gguf", p.out)

    def test_unknown_variant_is_refused_before_any_server_is_stopped(self):
        dst = self.checkout()
        p = self.run_kiln(os.path.join(dst, "kiln.bat"), "start nosuchvariant")
        self.assertEqual(p.returncode, 1, p.out)
        self.assertIn('unknown variant "nosuchvariant"', p.out)
        self.assertNotIn("Stopping any existing instances", p.out)

    def test_each_verb_exits_with_the_code_of_the_script_it_runs(self):
        # Stubs stand in for the scripts, so nothing downloads or starts.
        # A stub that exits 7 is what a failed download or start looks like.
        stub = "@echo off\necho STUB-RAN\nexit /b 7\n"
        stubs = {"scripts/windows/%s" % n: stub
                 for n in ("download.bat", "start.bat", "launch.bat")}
        dst = self.checkout(stubs=stubs)
        kiln = os.path.join(dst, "kiln.bat")
        for tail in ("get base", "get", "start base", "start"):
            with self.subTest(tail=tail):
                p = self.run_kiln(kiln, tail)
                self.assertEqual(p.returncode, 7, p.out)
                self.assertIn("STUB-RAN", p.out)

    def test_kiln_default_saves_the_model_and_enter_in_the_picker_takes_it(self):
        stubs = {"scripts/windows/start.bat":
                 "@echo off\necho STUB-START %~1\nexit /b 7\n"}
        dst = self.checkout(stubs=stubs)
        kiln = os.path.join(dst, "kiln.bat")
        settings = os.path.join(dst, ".kiln", "config.json")
        self.gguf(dst, "Qwen3.8-9B-Q8_0.gguf")
        p = self.run_kiln(kiln, "default")
        self.assertEqual(p.returncode, 0, p.out)
        self.assertIn("No default model is set.", p.out)
        self.assertFalse(os.path.exists(settings))
        p = self.run_kiln(kiln, "default 9b")
        self.assertEqual(p.returncode, 0, p.out)
        self.assertIn("Default model: Qwen3.8-9B distill (9b)", p.out)
        self.assertIn("kiln start runs it when you name no model.", p.out)
        with open(settings) as fh:
            self.assertEqual(json.load(fh), {"default_model": "9b"})
        p = self.run_kiln(kiln, "default nosuchmodel")
        self.assertEqual(p.returncode, 1, p.out)
        self.assertIn("unknown variant 'nosuchmodel'", p.out)
        # stdin is NUL, which is Enter at the picker: the user's
        # default starts, not the build this machine is sized for.
        p = self.run_kiln(kiln, "start")
        self.assertIn("(default=9b, your default)", p.out)
        self.assertIn("STUB-START 9b", p.out)
        self.assertEqual(p.returncode, 7, p.out)
        p = self.run_kiln(kiln, "default none")
        self.assertEqual(p.returncode, 0, p.out)
        with open(settings) as fh:
            self.assertEqual(json.load(fh), {})

        # By its number, in the list the menu prints.
        p = subprocess.run('cmd.exe /d /c ""%s" start"' % kiln, input=b"5\r\n",
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           env=ENV, timeout=180)
        out = p.stdout.decode("latin-1")
        self.assertRegex(out, r"\[5\] .*9B")
        self.assertIn("Enter choice [1-13, Q]", out)
        self.assertIn("STUB-START 9b", out)

    def test_without_python_the_picker_offers_the_two_it_can_start(self):
        # It listed all 13, and most of them ended in "unknown variant".
        dst = self.checkout(stubs={"scripts/windows/start.bat":
                                   "@echo off\necho STUB-START %~1\nexit /b 7\n"})
        self.gguf(dst, "Huihui-Qwen3.8-27B-abliterated-UD-Q4_K_XL.gguf")
        env = dict(ENV, PATH=os.path.join(os.environ["SystemRoot"], "System32"))
        for typed, starts in (("4", True), ("1\r\n4", True), ("1\r\nQ", False)):
            with self.subTest(typed=typed):
                # From a file: set /p loses the lines after the first one of
                # a pipe, and choice waits for ever at the end of one.
                answers = os.path.join(self.tmp, "answers")
                with open(answers, "wb") as fh:
                    fh.write(typed.encode() + b"\r\n")
                with open(answers, "rb") as fh:
                    p = subprocess.run('cmd.exe /d /c ""%s" start"' % os.path.join(dst, "kiln.bat"),
                                       stdin=fh, env=env, timeout=180,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                out = p.stdout.decode("latin-1")
                self.assertIn("kiln needs Python 3.8", out)
                self.assertRegex(out, r"\[4\] Qwen3.8-27B abliterated\s+installed: UD-Q4_K_XL")
                self.assertIn("Enter choice [3, 4, Q]", out)
                self.assertEqual("Not a choice" in out, typed[0] == "1", out)
                self.assertNotIn("unknown variant", out)
                self.assertEqual("STUB-START ablit" in out, starts, out)

    def test_bench_and_quality_run_sweep_bat_and_pass_its_exit_code(self):
        stubs = {"scripts/windows/sweep.bat":
                 "@echo off\necho SWEEP-STUB %*\nexit /b 5\n"}
        dst = self.checkout(stubs=stubs)
        for verb in ("bench", "quality"):
            p = self.run_kiln(os.path.join(dst, "kiln.bat"), verb)
            self.assertEqual(p.returncode, 5, p.out)
            self.assertIn("SWEEP-STUB " + verb, p.out)

    # In place of kiln_server.ps1 and kiln_tunnel.ps1: write down that they
    # were asked, and find nothing.
    ASKED = ('param([int]$Port = 8080, [switch]$Stop)\n'
             'Add-Content -LiteralPath (Join-Path (Join-Path $PSScriptRoot "..\\..") '
             '"events") -Value "$(Split-Path -Leaf $PSCommandPath)-$Stop"\nexit 1\n')

    def quiet(self, **more):
        """A checkout with no way to a real server, tunnel or client. Its
        kiln/__main__.py answers hooks itself, writing them down."""
        stubs = {"scripts/windows/kiln_server.ps1": self.ASKED,
                 "scripts/windows/kiln_tunnel.ps1": self.ASKED}
        stubs.update({"scripts/windows/%s.bat" % k: v for k, v in more.items()})
        dst = self.checkout(stubs=stubs)
        main = os.path.join(dst, "kiln", "__main__.py")
        os.rename(main, os.path.join(dst, "kiln", "real_main.py"))
        with open(main, "w") as fh:
            fh.write("import os, runpy, sys\n"
                     "here = os.path.dirname(os.path.abspath(__file__))\n"
                     "if sys.argv[1] == 'hooks':\n"
                     "    with open(os.path.join(here, '..', 'events'), 'a') as fh:\n"
                     "        fh.write('hooks:' + ':'.join(sys.argv[2:]) + '\\n')\n"
                     "    sys.exit()\n"
                     "runpy.run_path(os.path.join(here, 'real_main.py'), run_name='__main__')\n")
        return dst

    def recorder(self, dst):
        """Python in the checkout at dst only writes down what it is asked."""
        with open(os.path.join(dst, "kiln", "__main__.py"), "w") as fh:
            fh.write("import os, sys\n"
                     "with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"
                     " '..', 'events'), 'a') as fh:\n"
                     "    fh.write(':'.join(sys.argv[1:]) + '\\n')\n"
                     "print('CWD=' + os.environ.get('KILN_CWD', ''))\n")

    def test_bench_stops_the_server_then_closes_its_tunnel(self):
        dst = self.quiet()
        self.recorder(dst)
        p = self.run_line('cmd.exe /d /c ""%s" bench"' % os.path.join(
            dst, "scripts", "windows", "sweep.bat"))
        self.assertEqual(p.returncode, 0, p.out)
        self.assertEqual(self.events(dst), [
            "sweep:bench:windows:check", "kiln_server.ps1-True", "kiln_tunnel.ps1-True",
            "hooks:stop", "sweep:bench:windows"])

    def test_python_is_told_the_folder_kiln_was_typed_in(self):
        dst = self.quiet()
        self.recorder(dst)
        away = os.path.realpath(tempfile.mkdtemp(prefix="a!b ", dir=self.tmp))
        p = subprocess.run('cmd.exe /d /c ""%s" optimize"' % os.path.join(dst, "kiln.bat"),
                           stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, env=ENV, cwd=away, timeout=180)
        self.assertIn("CWD=" + away, p.stdout.decode("latin-1"))

    def test_a_python_bat_first_on_path_is_passed_over(self):
        # pyenv-win's. Run without call, it ended kiln without a word.
        shims = tempfile.mkdtemp(dir=self.tmp)
        with open(os.path.join(shims, "python.bat"), "w", newline="\r\n") as fh:
            fh.write("@exit /b 0\n")
        with mock.patch.dict(ENV, PATH=shims + os.pathsep + ENV["PATH"]):
            p = self.run_kiln(os.path.join(self.checkout(), "kiln.bat"), "features")
        self.assertEqual(p.returncode, 0, p.out)
        self.assertIn("tunnel", p.out)

    def test_only_this_account_can_read_the_key(self):
        dst = self.checkout()
        # Explicit entries survive inheritance removal. Seed one even on
        # machines where a new temporary file would only inherit entries.
        path = os.path.join(dst, "api_key.txt")
        with open(path, "w") as key:
            key.write("disposable-test-key")
        grant = self.run_line('icacls "%s" /grant *S-1-5-18:F' % path)
        self.assertEqual(grant.returncode, 0, grant.out)
        p = self.run_kiln(os.path.join(dst, "kiln.bat"), "key")
        self.assertEqual(p.returncode, 0, p.out)
        self.assertIn("readable only by", p.out)
        acl = self.run_line('icacls "%s"' % os.path.join(dst, "api_key.txt")).out
        self.assertEqual(acl.count(":("), 1, acl)
        self.assertIn(os.environ["USERNAME"].lower() + ":(f)", acl.lower())

    def test_a_key_file_that_could_not_be_made_private_is_not_called_so(self):
        dst = self.checkout(stubs={"scripts/windows/kiln_key_acl.ps1": "exit 1\n"})
        for tail in ("key", "key rotate", 'key set "plain"'):
            with self.subTest(tail):
                p = self.run_kiln(os.path.join(dst, "kiln.bat"), tail)
                self.assertEqual(p.returncode, 0, p.out)
                self.assertIn("could not be made private", p.out)
                self.assertNotIn("readable only by", p.out)

    def test_help_after_a_key_verb_or_a_client_changes_nothing(self):
        dst = self.quiet()
        kiln = os.path.join(dst, "kiln.bat")
        path = os.path.join(dst, "api_key.txt")
        for verb in ("cursor", "opencode", "pi"):
            for tail in (verb + " --help", verb + " --print -h"):
                with self.subTest(tail):
                    p = self.run_kiln(kiln, tail)
                    self.assertEqual(p.returncode, 0, p.out)
                    self.assertIn("usage:", p.out.lower())
                    self.assertFalse(os.path.exists(path))
        with open(path, "w") as fh:
            fh.write("kept")
        for tail in ("key rotate -h", "key set -h", "key set --help", "key rotate /?"):
            with self.subTest(tail):
                p = self.run_kiln(kiln, tail)
                self.assertEqual(p.returncode, 0, p.out)
                self.assertIn("kiln key [show|rotate|set KEY]", p.out)
                with open(path) as fh:
                    self.assertEqual(fh.read(), "kept")
        p = self.run_kiln(kiln, "disable tunnel --help")
        self.assertEqual(p.returncode, 0, p.out)
        self.assertEqual(self.events(dst), [])

    def test_key_set_refuses_a_key_no_client_could_send(self):
        dst = self.checkout()
        path = os.path.join(dst, "api_key.txt")
        with open(path, "w") as fh:
            fh.write("kept")
        for tail, says in (('key set " lead"', "plain ASCII"), ('key set "trail "', "plain ASCII"),
                           ('key set "schl\u00fcssel-geheim"', "plain ASCII"),
                           ("key set two words", "takes one key"),
                           ("key set a=b", "takes one key"),
                           ("key set abc=", "Put quotes")):
            with self.subTest(tail):
                p = self.run_kiln(os.path.join(dst, "kiln.bat"), tail)
                self.assertEqual(p.returncode, 1, p.out)
                self.assertIn(says, p.out)
                with open(path) as fh:
                    self.assertEqual(fh.read(), "kept")

    def test_rotate_does_not_call_the_old_key_new(self):
        dst = self.checkout()
        path = os.path.join(dst, "api_key.txt")
        with open(path, "w") as fh:
            fh.write("leaked-key")
        os.chmod(path, stat.S_IREAD)
        self.addCleanup(os.chmod, path, stat.S_IWRITE)
        p = self.run_kiln(os.path.join(dst, "kiln.bat"), "key rotate")
        self.assertEqual(p.returncode, 1, p.out)
        self.assertIn("still the old one", p.out)
        self.assertNotIn("leaked-key", p.out)

    def test_a_second_model_is_refused_and_stops_nothing(self):
        dst = self.quiet()
        self.gguf(dst, "Qwen3.8-9B-Q8_0.gguf")
        kiln = os.path.join(dst, "kiln.bat")
        p = self.run_kiln(kiln, "start 9b --no-mtp nonsense")
        self.assertEqual(p.returncode, 1, p.out)
        self.assertIn('takes one model, and got "9b" and "nonsense"', p.out)
        self.assertEqual(self.events(dst), [])

    def test_a_quant_that_is_not_there_is_named(self):
        dst = self.quiet()
        self.gguf(dst, "Qwen3.8-9B-Q8_0.gguf")
        with mock.patch.dict(ENV, QUANT="Q4_K_M"):
            p = self.run_kiln(os.path.join(dst, "kiln.bat"), "start 9b")
        self.assertEqual(p.returncode, 1, p.out)
        self.assertIn("QUANT=Q4_K_M was asked for", p.out)
        self.assertEqual(self.events(dst), [])

    def test_a_draft_model_that_is_off_says_why(self):
        text = read("scripts", "windows", "start.bat")
        first, last = 'set "DRAFT_OFF="\n', "where the GPU has room\n"
        block = text[text.index(first):text.index(last) + len(last)]
        for files, no_mtp, says in (
                ("mtp-x.gguf", "0", "MTP: disabled  (no MTP file in models\\)"),
                ("mtp-x.gguf", "1", "MTP: disabled  (--no-mtp)"),
                ("", "0", "MTP: disabled  (this model has none)")):
            with self.subTest(says):
                path = os.path.join(self.tmp, "draft.cmd")
                with open(path, "w", newline="\r\n") as fh:
                    fh.write('@echo off\nsetlocal enabledelayedexpansion\nset "MTP="\n'
                             'set "USE_MTP=0"\nset "V_DRAFT_NAME=MTP"\nset "V_ID=9b"\n'
                             'set "DRAFT_COL=MTP"\nset "V_MTP_FILES=%s"\nset "NO_MTP=%s"\n'
                             % (files, no_mtp) + block + "exit /b 0\n")
                p = self.run_line('cmd.exe /d /c "%s"' % path)
                self.assertEqual(p.returncode, 0, p.out)
                self.assertIn(says + "\r\n", p.out)
                self.assertEqual("kiln get 9b downloads it" in p.out, "no MTP file" in says)

    def gguf(self, dst, *files, data=b"GGUF"):
        os.makedirs(os.path.join(dst, "models"), exist_ok=True)
        for name in files:
            with open(os.path.join(dst, "models", name), "wb") as fh:
                fh.write(data)

    def test_help_and_a_stray_argument_run_nothing(self):
        # `kiln stop --help` once stopped the server.
        ran = "@echo off\necho RAN>>events\nexit /b 0\n"
        dst = self.quiet(install=ran, update=ran, start=ran, launch=ran, sweep=ran,
                         cleanup=ran, download=ran)
        kiln = os.path.join(dst, "kiln.bat")
        with open(os.path.join(dst, "api_key.txt"), "w") as fh:
            fh.write("kept")
        for verb in ("stop", "status", "setup", "update", "hardware", "bench",
                     "quality", "clean", "start", "rm", "default", "slots", "path",
                     "key", "key rotate", "get", "get 9b"):
            with self.subTest(verb):
                p = self.run_kiln(kiln, verb + " --help")
                self.assertEqual(p.returncode, 0, p.out)
                self.assertRegex(p.out.lower(), r"usage:\S*\s+(kiln|\S*kiln\.bat) " + verb.split()[0])
                self.assertNotIn("Press any key", p.out)
        for tail in ("stop now", "status x", "setup x", "update --yes", "hardware x",
                     "bench foo", "quality foo", "clean foo"):
            with self.subTest(tail):
                p = self.run_kiln(kiln, tail)
                self.assertEqual(p.returncode, 1, p.out)
                self.assertIn("takes no arguments", p.out)
        self.assertEqual(self.events(dst), [])
        with open(os.path.join(dst, "api_key.txt")) as fh:
            self.assertEqual(fh.read(), "kept")
        # And with none it still stops both.
        p = self.run_kiln(kiln, "stop")
        self.assertEqual(p.returncode, 0, p.out)
        self.assertEqual(self.events(dst), ["kiln_server.ps1-True", "kiln_tunnel.ps1-True",
                                            "hooks:stop"])

    def test_get_takes_yes_in_any_place_and_one_model(self):
        # A question reads an empty stdin with --yes, even here where the
        # test types an answer.
        dst = self.checkout(stubs={"scripts/windows/download.bat":
                                   "@echo off\nset \"A=\"\nset /p A=\n"
                                   "echo GOT [%~1] [%A%] [%~2]\nexit /b 0\n"})
        kiln = os.path.join(dst, "kiln.bat")

        def get(tail):
            p = subprocess.run('cmd.exe /d /c ""%s" %s"' % (kiln, tail), input=b"typed\r\n",
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               env=ENV, timeout=180)
            return Result(p.returncode, p.stdout.decode("latin-1"))
        for tail, says in (("get 9b", "GOT [9b] [typed] []"),
                           ("get 9b --yes", "GOT [9b] [] []"),
                           ("get --yes 9b", "GOT [9b] [] []"),
                           ("get --yes", "GOT [] [] []")):
            with self.subTest(tail):
                p = get(tail)
                self.assertEqual(p.returncode, 0, p.out)
                self.assertIn(says, p.out)
        p = get("get both --yes")
        self.assertEqual(p.returncode, 0, p.out)
        self.assertLess(p.out.index("GOT [base] []"), p.out.index("GOT [ablit] []"))
        for tail in ("get 9b 4b", "get --nope", "get 9b --nope"):
            with self.subTest(tail):
                p = get(tail)
                self.assertEqual(p.returncode, 1, p.out)
                self.assertIn("Usage: kiln get", p.out)
                self.assertNotIn("GOT", p.out)

    def test_a_mistyped_start_option_is_refused_and_stops_nothing(self):
        dst = self.quiet()
        self.gguf(dst, "Qwen3.8-9B-Q8_0.gguf")
        p = self.run_kiln(os.path.join(dst, "kiln.bat"), "start 9b --no-mpt")
        self.assertEqual(p.returncode, 1, p.out)
        self.assertIn('unknown start option "--no-mpt"', p.out)
        self.assertEqual(self.events(dst), [])

    def test_an_empty_model_is_refused_before_a_server_is_stopped(self):
        dst = self.quiet()
        self.gguf(dst, "Qwen3.8-9B-Q8_0.gguf", data=b"")
        p = self.run_kiln(os.path.join(dst, "kiln.bat"), "start 9b")
        self.assertEqual(p.returncode, 1, p.out)
        self.assertIn(r"models\Qwen3.8-9B-Q8_0.gguf is empty (0 bytes)", p.out)
        self.assertIn("kiln get 9b", p.out)
        self.assertEqual(self.events(dst), [])

    def test_a_good_quant_is_taken_over_an_empty_better_one(self):
        start = read("scripts", "windows", "start.bat")
        marker = 'if not exist "%BINARY%" ('
        self.assertEqual(start.count(marker), 1)
        start = start.replace(marker, "echo CHOSEN=!MODEL! [!MTP!]\nexit /b 0\n" + marker)
        dst = self.quiet(start=start)
        self.gguf(dst, "Qwen3.8-9B-Q8_0.gguf", "mtp-Qwen3.8-9B-Q8_0.gguf", data=b"")
        self.gguf(dst, "Qwen3.8-9B-Q4_K_M.gguf")
        p = self.run_kiln(os.path.join(dst, "kiln.bat"), "start 9b")
        self.assertEqual(p.returncode, 0, p.out)
        self.assertIn(r"CHOSEN=models\Qwen3.8-9B-Q4_K_M.gguf []", p.out)

    def test_a_mistyped_key_verb_is_refused(self):
        dst = self.checkout()
        p = self.run_kiln(os.path.join(dst, "kiln.bat"), "key bogus")
        self.assertEqual(p.returncode, 1, p.out)
        self.assertIn("kiln key [show|rotate|set KEY]", p.out)
        self.assertFalse(os.path.exists(os.path.join(dst, "api_key.txt")))

    ODD_KEY = "k!a^b&echo RAN|x%d>c"

    def test_kiln_key_shows_a_key_of_your_own_as_it_is(self):
        dst = self.checkout()
        with open(os.path.join(dst, "api_key.txt"), "w") as fh:
            fh.write(self.ODD_KEY)
        p = self.run_kiln(os.path.join(dst, "kiln.bat"), "key")
        self.assertEqual(p.returncode, 0, p.out)
        self.assertIn("   %s\r\n" % self.ODD_KEY, p.out)

    def tunnel(self, log, tries=40, since="echo Waiting for tunnel URL...\n", port=1):
        """start.bat from the wait for the tunnel's address on, or from the
        line `since`, with `log` as what cloudflared wrote."""
        text = read("scripts", "windows", "start.bat")
        at = text.index(since)
        self.assertIn("if %TTRIES% GEQ 40 (", text)
        text = ('@echo off\nsetlocal enabledelayedexpansion\ncd /d "%~dp0..\\.."\n'
                'call "%~dp0lib_ui.bat"\ncall "%~dp0lib_api_key.bat"\n'
                'call "%~dp0lib_python.bat"\n' + "set PORT=%d\n" % port +
                'set CF_LOG=cloudflared-err.log\nset ALIAS=m\nset "TUNNEL_URL="\n'
                'set "FEATURE_CURSOR=1"\n'
                + text[at:].replace("GEQ 40 (", "GEQ %d (" % tries))
        dst = self.quiet(start=text)
        for name, data in (("api_key.txt", self.ODD_KEY), ("cloudflared-err.log", log)):
            with open(os.path.join(dst, name), "w") as fh:
                fh.write(data)
        p = self.run_kiln(os.path.join(dst, "kiln.bat"), "start 9b")
        self.assertEqual(p.returncode, 0, p.out)
        try:
            with open(os.path.join(dst, ".kiln", "tunnel-error")) as fh:
                kept = fh.read()
        except FileNotFoundError:
            kept = None
        return p.out, self.events(dst), kept

    UNREACHABLE = ('ERR failed to request quick Tunnel: Post "https://api.trycloudflare.com'
                   '/tunnel": dial tcp: lookup api.trycloudflare.com: no such host\n')

    def test_the_tunnel_address_and_the_key_are_shown(self):
        out, events, kept = self.tunnel(
            "x https://api.trycloudflare.com/tunnel\n|  https://quiet-fox-1.trycloudflare.com  |\n")
        self.assertIn("    https://quiet-fox-1.trycloudflare.com/v1\r\n", out)
        self.assertIn("    %s\r\n" % self.ODD_KEY, out)
        self.assertEqual(events, ["hooks:ready:https://quiet-fox-1.trycloudflare.com/v1"])
        self.assertIsNone(kept)

    def test_an_address_a_stranger_put_in_the_log_is_not_ours(self):
        out, events, kept = self.tunnel(
            "|  https://quiet-fox-1.trycloudflare.com  |\n"
            "ERR Request failed dest=https://quiet-fox-1.trycloudflare.com/"
            "?u=https://evil.trycloudflare.com type=http\n"
            "ERR Request failed dest=https://evil.trycloudflare.com/ type=http\n")
        self.assertNotIn("evil", out)
        self.assertEqual(events, ["hooks:ready:https://quiet-fox-1.trycloudflare.com/v1"])

    def test_no_tunnel_opens_to_another_program(self):
        other = answering(health={}, models={})
        self.addCleanup(other.server_close)
        self.addCleanup(other.shutdown)
        out, events, kept = self.tunnel("", since="if not defined PY_EXE goto open_tunnel\n",
                                        port=other.server_address[1])
        self.assertIn("no tunnel. Another program on this PC", out)
        self.assertNotIn("Starting Cloudflare tunnel", out)
        self.assertIn("Another program on this PC answers on port", kept)
        self.assertEqual(events, ["hooks:stop"])

    def test_the_address_cloudflared_could_not_reach_is_no_tunnel(self):
        out, events, kept = self.tunnel(self.UNREACHABLE)
        self.assertNotIn("api.trycloudflare.com", out)
        self.assertIn("could not reach Cloudflare", out)
        self.assertIn("could not reach Cloudflare", kept)
        self.assertEqual(events, ["hooks:stop"])

    def test_a_tunnel_that_never_came_up_is_closed(self):
        out, events, kept = self.tunnel("INF starting\n", tries=1)
        self.assertIn("tunnel did not come up", out)
        self.assertIn("two minutes", kept)
        self.assertEqual(events, ["kiln_tunnel.ps1-True", "hooks:stop"])

    def install(self, update, cloudflared):
        """kiln setup with a stubbed update.bat, and a folder of its own for
        cloudflared, downloaded from a port nothing listens on."""
        text = read("scripts", "windows", "install.bat")
        folder = os.path.join(tempfile.mkdtemp(dir=self.tmp), "cf")
        for old, new in ((r"C:\Program Files (x86)\cloudflared", folder),
                         ("https://github.com/cloudflare/cloudflared/releases/latest/download/",
                          "http://127.0.0.1:1/"),
                         # As on a machine with no NVIDIA card.
                         ("\nnvidia-smi ", "\nno-such-nvidia-smi ")):
            self.assertIn(old, text)
            text = text.replace(old, new)
        if cloudflared:
            os.makedirs(folder)
            open(os.path.join(folder, "cloudflared.exe"), "w").close()
        dst = self.quiet(install=text, update="@echo off\necho UPDATE-STUB\nexit /b %d\n" % update)
        with open(os.path.join(dst, "scripts", "windows", "kiln_path.ps1"), "w") as fh:
            fh.write("exit 0\n")
        # What an interrupted unpack leaves: the server without its GPU half.
        os.makedirs(os.path.join(dst, "llama-bin"))
        open(os.path.join(dst, "llama-bin", "llama-server.exe"), "w").close()
        p = self.run_kiln(os.path.join(dst, "kiln.bat"), "setup")
        return p, os.listdir(folder) if os.path.isdir(folder) else None

    def test_setup_takes_the_cloudflared_that_is_on_path(self):
        winget = tempfile.mkdtemp(dir=self.tmp)
        open(os.path.join(winget, "cloudflared.exe"), "w").close()
        with mock.patch.dict(ENV, PATH=ENV["PATH"] + os.pathsep + winget):
            p, left = self.install(update=0, cloudflared=False)
        self.assertEqual(p.returncode, 0, p.out)
        self.assertIn("cloudflared already installed", p.out)
        self.assertIsNone(left)

    def test_setup_says_what_it_could_not_download(self):
        path = os.pathsep.join(d for d in ENV["PATH"].split(os.pathsep)
                               if not os.path.exists(os.path.join(d, "cloudflared.exe")))
        with mock.patch.dict(ENV, PATH=path):
            p, left = self.install(update=1, cloudflared=False)
        self.assertEqual(p.returncode, 1, p.out)
        self.assertIn("UPDATE-STUB", p.out)
        self.assertIn("llama.cpp and cloudflared could not be installed", p.out)
        self.assertNotIn("Setup complete", p.out)
        self.assertNotIn("cloudflared installed.", p.out)
        self.assertIn("Administrator prompt", p.out)
        self.assertEqual(left, [])

    def test_setup_completes_a_partial_llama_bin(self):
        p, _ = self.install(update=0, cloudflared=True)
        self.assertEqual(p.returncode, 0, p.out)
        self.assertIn("UPDATE-STUB", p.out)
        self.assertNotIn("already populated", p.out)
        self.assertIn("Setup complete", p.out)

    # In place of kiln_tunnel.ps1: writes down that it was asked, and
    # answers as if a tunnel were up while the file tunnel-up is there.
    # No test here may reach the real one, which stops a real tunnel.
    TUNNEL = {"scripts/windows/kiln_tunnel.ps1":
              'param([int]$Port = 8080, [switch]$Stop)\n'
              '$root = Join-Path $PSScriptRoot "..\\.."\n'
              'Add-Content -LiteralPath (Join-Path $root "events") '
              '-Value "stop $Port $Stop"\n'
              'if (Test-Path -LiteralPath (Join-Path $root "tunnel-up")) '
              '{ exit 0 }\nexit 1\n'}

    def events(self, dst):
        try:
            with open(os.path.join(dst, "events")) as fh:
                return fh.read().split()
        except FileNotFoundError:
            return []

    def test_a_verb_of_a_feature_that_is_off_names_the_switch(self):
        dst = self.checkout(stubs=self.TUNNEL)
        kiln = os.path.join(dst, "kiln.bat")
        # By hand: kiln disable bench is refused while kiln tui needs it.
        os.makedirs(os.path.join(dst, ".kiln"))
        with open(os.path.join(dst, ".kiln", "config.json"), "w") as fh:
            json.dump({"features": {"cursor": False, "bench": False}}, fh)
        p = self.run_kiln(kiln, "cursor --status")
        self.assertEqual(p.returncode, 1, p.out)
        self.assertIn(" cursor is turned off here. Turn it on with: kiln "
                      "enable cursor", p.out)
        p = self.run_kiln(kiln, "tui")
        self.assertEqual(p.returncode, 1, p.out)
        self.assertIn(" tui needs bench, which is turned off here. Turn it "
                      "on with: kiln enable bench", p.out)
        self.assertEqual(self.events(dst), [])

    def test_a_checked_verb_forwards_its_arguments_and_exit_code(self):
        dst = self.checkout()
        kiln = os.path.join(dst, "kiln.bat")
        switch = os.path.join(dst, "kiln", "features", "switch.py")
        with open(switch, "w") as fh:
            fh.write("import sys\nfrom kiln.core import features\n"
                     "FEATURE = features.Feature('switch', 'x', verbs=('switch',))\n"
                     "def main(argv=None):\n"
                     "    print(sys.argv[1:])\n    return 7\n")
        p = self.run_kiln(kiln, 'switch "two words" --back')
        self.assertEqual(p.returncode, 7, p.out)
        self.assertIn("['two words', '--back']", p.out)
        with open(switch, "w") as fh:
            fh.write("import no_such_module\n")
        p = self.run_kiln(kiln, "switch --help")
        self.assertEqual(p.returncode, 1, p.out)
        self.assertIn(" switch cannot be loaded here. kiln features says why.",
                      p.out)
        # Off until it is turned on, and pi's check comes before its key.
        p = self.run_kiln(kiln, "judge status")
        self.assertEqual(p.returncode, 1, p.out)
        self.assertIn(" judge is turned off here. Turn it on with: kiln "
                      "enable judge", p.out)
        self.assertEqual(self.run_kiln(kiln, "disable pi").returncode, 0)
        p = self.run_kiln(kiln, "pi --print")
        self.assertEqual(p.returncode, 1, p.out)
        self.assertIn(" pi is turned off here. Turn it on with: kiln enable pi",
                      p.out)
        self.assertFalse(os.path.exists(os.path.join(dst, "api_key.txt")))

    def test_disable_tunnel_closes_the_one_that_is_up(self):
        dst = self.checkout(stubs=self.TUNNEL)
        kiln = os.path.join(dst, "kiln.bat")
        up = os.path.join(dst, "tunnel-up")
        open(up, "w").close()
        p = self.run_kiln(kiln, "disable tunnel")
        self.assertEqual(p.returncode, 0, p.out)
        self.assertIn("tunnel is off. kiln enable tunnel turns it back on.",
                      p.out)
        self.assertIn(" stopped cloudflared: the tunnel that was up is "
                      "closed", p.out)
        # The verb in any case, as every other one.
        p = self.run_kiln(kiln, "Enable tunnel")
        self.assertIn("tunnel is on.", p.out)
        p = self.run_kiln(kiln, "Disable tunnel")
        self.assertEqual(p.returncode, 0, p.out)
        self.assertIn("the tunnel that was up is closed", p.out)
        # None up: it says only what the switch did.
        os.remove(up)
        p = self.run_kiln(kiln, "disable tunnel")
        self.assertEqual(p.returncode, 0, p.out)
        self.assertIn("tunnel is already off.", p.out)
        self.assertNotIn("stopped cloudflared", p.out)
        self.assertEqual(self.events(dst), ["stop", "8080", "True"] * 3)
        # No other switch looks for a tunnel.
        open(up, "w").close()
        for tail in ("disable cursor", "enable cursor", "enable tunnel",
                     "disable holodeck", "features"):
            self.run_kiln(kiln, tail)
        self.assertEqual(len(self.events(dst)), 9)

    def test_optimize_dispatch_and_switch(self):
        root = os.path.join(self.checkout(), "kiln.bat")
        r = self.run_kiln(root, "optimize --help")
        self.assertEqual(r.returncode, 0, r.out)
        self.assertIn("usage: kiln optimize", r.out)
        self.assertEqual(self.run_kiln(root, "disable optimize").returncode, 0)
        r = self.run_kiln(root, "optimize")
        self.assertEqual(r.returncode, 1, r.out)
        self.assertIn("kiln enable optimize", r.out)

    def test_unknown_command_fails_and_still_prints_help(self):
        dst = self.checkout()
        kiln = os.path.join(dst, "kiln.bat")
        bad = self.run_kiln(kiln, "bogus")
        self.assertEqual(bad.returncode, 1, bad.out)
        self.assertIn("Unknown command: bogus", bad.out)
        self.assertIn("Usage:", bad.out)
        good = self.run_kiln(kiln, "help")
        self.assertEqual(good.returncode, 0, good.out)
        self.assertIn("quality", good.out)

    def test_key_set_stores_the_key_exactly_as_typed(self):
        for via_root in (False, True):
            for i, key in enumerate(KEYS):
                with self.subTest(root=via_root, key=i):
                    dst = self.checkout()
                    path = os.path.join(dst, "api_key.txt")
                    self.assertFalse(os.path.exists(path), "api_key.txt already present")
                    if via_root:
                        target = os.path.join(dst, "kiln.bat")
                    else:
                        target = os.path.join(dst, "scripts", "windows", "kiln.bat")
                    p = self.run_kiln(target, 'key set "%s"' % key)
                    self.assertEqual(p.returncode, 0, p.out)
                    self.assertTrue(os.path.exists(path), "no api_key.txt was written")
                    with open(path, "rb") as fh:
                        stored = fh.read()
                    # Compared as bytes: a byte order mark or a trailing
                    # newline would make them unequal.
                    self.assertTrue(stored == key.encode("utf-8"),
                                    "key was not stored exactly as typed")

    def test_key_set_refuses_an_empty_key_and_a_double_quote(self):
        for tail, want in (('key set ""', "empty"), ('key set "a""b"', "double quote")):
            with self.subTest(tail=tail):
                dst = self.checkout()
                self.assertFalse(os.path.exists(os.path.join(dst, "api_key.txt")),
                                 "api_key.txt already present")
                p = self.run_kiln(os.path.join(dst, "kiln.bat"), tail)
                self.assertEqual(p.returncode, 1, p.out)
                self.assertIn(want, p.out)
                self.assertFalse(os.path.exists(os.path.join(dst, "api_key.txt")))

    def test_a_bang_percent_or_bracket_in_the_folder_is_refused(self):
        for name in ("a!b", "a%b", "a[1]b"):
            with self.subTest(folder=name):
                dst = self.checkout(name=name)
                for target in (os.path.join(dst, "kiln.bat"),
                               os.path.join(dst, "scripts", "windows", "kiln.bat")):
                    p = self.run_kiln(target, "help")
                    self.assertEqual(p.returncode, 1, p.out)
                    self.assertIn("contains ! or % or [ or ].", p.out)

    def test_a_plain_folder_still_runs(self):
        # An apostrophe is fine; only ! % [ and ] are refused.
        for name in ("ok", "a'b"):
            with self.subTest(folder=name):
                dst = self.checkout(name=name)
                for target in (os.path.join(dst, "kiln.bat"),
                               os.path.join(dst, "scripts", "windows", "kiln.bat")):
                    p = self.run_kiln(target, "help")
                    self.assertEqual(p.returncode, 0, p.out)
                    self.assertIn("Usage:", p.out)
                    self.assertNotIn("cannot run from a folder", p.out)

    def test_status_board_names_the_drive_the_checkout_is_on(self):
        root = os.path.join(self.checkout(), "kiln.bat")
        drive = os.path.splitdrive(root)[0].upper()
        p = self.run_kiln(root, "status")
        self.assertEqual(p.returncode, 0, p.out)
        self.assertIn("ON " + drive, p.out.upper())

    def _board(self, *files):
        dst = self.checkout()
        self.gguf(dst, *files)
        p = self.run_kiln(os.path.join(dst, "kiln.bat"), "status")
        self.assertEqual(p.returncode, 0, p.out)
        return [" ".join(line.split()) for line in p.out.splitlines()]

    def test_status_board_tells_the_two_qwen4_builds_apart(self):
        # models\Qwen4-35B-A3B-*.gguf also matches the abliterated files,
        # which get the row under stock's.
        board = self._board
        parts = ["Qwen4-35B-A3B-Q4_K-0000%d-of-00003.gguf" % i for i in (1, 2, 3)]
        out = board("Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf")
        self.assertIn("Qwen4-35B-A3B not downloaded", out)
        self.assertIn("abliterated Q4_K_M no MTP head no vision", out)
        out = board(*parts, "Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf")
        self.assertIn("Qwen4-35B-A3B Q4_K no MTP head no vision", out)
        self.assertIn("abliterated Q4_K_M", out)
        out = board(*parts)
        self.assertIn("Qwen4-35B-A3B Q4_K no MTP head no vision", out)
        self.assertFalse([l for l in out if l.startswith("abliterated Q4_K_M")])

    def test_status_board_gives_qwen4_its_own_head_and_projector(self):
        # Qwen4's are mtp-Qwen4-* and mmproj-Qwen4-*. The "shared files"
        # row is the 27B's pair, so with no 27B on disk it is left out
        # rather than saying "no MTP head" beside a Qwen4 that has one.
        parts = ["Qwen4-35B-A3B-Q4_K-0000%d-of-00003.gguf" % i for i in (1, 2, 3)]
        extras = ["mtp-Qwen4-35B-A3B-Q8_0.gguf", "mmproj-Qwen4-35B-A3B-Q8_0.gguf"]
        out = self._board(*parts + extras)
        self.assertIn("Qwen4-35B-A3B Q4_K MTP head vision", out)
        self.assertFalse([l for l in out if l.startswith("shared files")])
        out = self._board(*parts + extras + ["Qwen3.8-27B-UD-Q5_K_XL.gguf"])
        self.assertIn("Qwen4-35B-A3B Q4_K MTP head vision", out)
        self.assertIn("shared files no MTP head no vision", out)

    def test_status_board_gives_muse_glimmer_its_drafter_and_projector(self):
        # Its drafter is dflash-Muse-Glimmer-* and its projector
        # mmproj-Muse-Glimmer-*: on its row, and neither is weights.
        weights = "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
        extras = ["dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
                  "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf"]
        out = self._board(*extras)
        self.assertFalse([l for l in out if l.startswith("Muse Glimmer")])
        out = self._board(weights)
        self.assertIn("Muse Glimmer Q4_K no DFlash drafter no vision", out)
        out = self._board(weights, *extras)
        self.assertIn("Muse Glimmer Q4_K DFlash drafter vision", out)
        # It is on disk, so the next step is not to download something.
        self.assertFalse([l for l in out if "download the weights" in l])

    def test_help_lists_muse_glimmer(self):
        p = self.run_kiln(os.path.join(self.checkout(), "kiln.bat"), "help")
        self.assertEqual(p.returncode, 0, p.out)
        self.assertIn("glimmer-30b", p.out)
        self.assertIn("b13489+", p.out)

    def test_status_board_tells_the_two_inkling_builds_apart(self):
        # models\Inkling-2-Mini-*.gguf also matches the abliterated files,
        # which get the row under stock's.
        board = self._board
        out = board("Inkling-2-Mini-abliterated-IQ4_NL.gguf")
        self.assertIn("Inkling 2 Mini not downloaded", out)
        self.assertIn("abliterated IQ4_NL", out)
        out = board("Inkling-2-Mini-Q8_0.gguf", "Inkling-2-Mini-abliterated-IQ4_NL.gguf")
        self.assertIn("Inkling 2 Mini Q8_0", out)
        self.assertIn("abliterated IQ4_NL", out)
        out = board("Inkling-2-Mini-IQ4_NL.gguf")
        self.assertIn("Inkling 2 Mini IQ4_NL", out)
        self.assertNotIn("abliterated IQ4_NL", out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
