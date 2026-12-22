#!/usr/bin/env python3
"""Tests for how kiln finds and stops its Cloudflare tunnel:
scripts/unix/lib_tunnel.sh, behind `kiln stop` and the start scripts,
and control.processes(), behind kiln tui's tunnel row.

What is worth pinning down is what it leaves alone. kiln stop used to
`pkill -x cloudflared`, which also took down T3 Code's remote access, a
named tunnel, or any other project's quick tunnel. kiln's tunnel is the
quick tunnel to kiln's own port, and nothing else is kiln's to stop.

Hermetic: the "cloudflared" processes are shell scripts by that name,
on a random high port, so a real tunnel on this machine is never
matched. The Windows half, scripts/windows/kiln_tunnel.ps1 behind
`kiln stop` and start.bat, needs Windows processes, so it runs only
there; its "cloudflared.exe" is a copy of cmd.exe under that name, as
in test_windows_server.py.
"""
import os
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import unittest.mock

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LIB = os.path.join(ROOT, "scripts", "unix", "lib_tunnel.sh")
TUNNEL_PS1 = os.path.join(ROOT, "scripts", "windows", "kiln_tunnel.ps1")
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True
from kiln.core import control  # noqa: E402
from kiln.features import tunnel  # noqa: E402

QUICK = "https://quiet-fox-1.trycloudflare.com"
# What cloudflared says when it cannot ask Cloudflare for a tunnel.
UNREACHABLE = ('ERR failed to request quick Tunnel: Post "https://api.trycloudflare.com'
               '/tunnel": dial tcp: lookup api.trycloudflare.com: no such host\n')


@unittest.skipIf(sys.platform == "win32", "lib_tunnel.sh is the Unix half")
class OnlyOurs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name
        self.port = random.randint(50000, 59000)
        # A copy of bash named cloudflared, not a script: macOS's ps names
        # a script's interpreter, so a script would never be recognised.
        self.fake = os.path.join(tmp.name, "cloudflared")
        shutil.copy(shutil.which("bash"), self.fake)
        self.body = os.path.join(tmp.name, "body.sh")
        with open(self.body, "w") as fh:
            fh.write("while :; do sleep 1; done\n")
        self.procs = {}
        self.addCleanup(self.kill_all)

    def kill_all(self):
        # Each child leads its own session, so the `sleep` a fake starts
        # goes with it rather than outliving the test.
        for p in self.procs.values():
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except OSError:
                    pass
                p.wait()

    def spawn(self, name, *argv):
        self.procs[name] = subprocess.Popen(list(argv), stdin=subprocess.DEVNULL,
                                            stdout=subprocess.DEVNULL,
                                            stderr=subprocess.DEVNULL,
                                            start_new_session=True)

    def tunnel(self, name, *args):
        self.spawn(name, self.fake, self.body, "tunnel", *args)

    def start_everything(self):
        p = self.port
        # kiln's: start.sh on Linux, and on macOS / Fedora,
        # cursor_tunnel.sh.
        self.tunnel("linux", "--url", "http://127.0.0.1:%d" % p)
        self.tunnel("mac", "--url", "http://localhost:%d" % p)
        self.tunnel("cursor", "--no-autoupdate", "--protocol", "quic",
                    "--url", "http://127.0.0.1:%d" % p)
        # Not kiln's.
        self.tunnel("t3", "--no-autoupdate", "--loglevel", "info",
                    "--output", "default", "run")
        self.tunnel("next_port", "--url", "http://127.0.0.1:%d" % (p + 1))
        self.tunnel("longer_port", "--url", "http://127.0.0.1:%d0" % p)
        self.spawn("not_cloudflared", "sh", "-c",
                   "sleep 300; : cloudflared tunnel --url http://127.0.0.1:%d" % p)
        time.sleep(0.5)

    def lib(self, call):
        return subprocess.run(["bash", "-c", '. "$1"; ' + call, "-", LIB],
                              cwd=self.tmp, capture_output=True, text=True, timeout=30)

    def alive(self):
        time.sleep(0.5)
        return sorted(n for n, p in self.procs.items() if p.poll() is None)

    def test_lists_only_kilns_tunnels(self):
        self.start_everything()
        r = self.lib("kiln_tunnel_pids %d" % self.port)
        want = sorted(str(self.procs[n].pid) for n in ("linux", "mac", "cursor"))
        self.assertEqual(sorted(r.stdout.split()), want)

    def test_stop_leaves_everyone_elses_running(self):
        self.start_everything()
        self.assertEqual(self.lib("kiln_stop_tunnel %d" % self.port).returncode, 0)
        self.assertEqual(self.alive(), ["longer_port", "next_port",
                                        "not_cloudflared", "t3"])

    def test_a_tunnel_that_went_leaves_no_address(self):
        # Closing after a crash takes only the one kiln start opened.
        self.start_everything()
        os.mkdir(os.path.join(self.tmp, ".kiln"))
        files = {"cloudflared.url": QUICK,
                 os.path.join(".kiln", "tunnel.pid"): str(self.procs["linux"].pid)}
        for call, alive in (("kiln_close_tunnel", 6), ("kiln_stop_tunnel", 4)):
            for name, text in files.items():
                with open(os.path.join(self.tmp, name), "w") as fh:
                    fh.write(text)
            with self.subTest(call):
                self.assertEqual(self.lib("%s %d" % (call, self.port)).returncode, 0)
                self.assertEqual(len(self.alive()), alive)
                for name in files:
                    self.assertFalse(os.path.exists(os.path.join(self.tmp, name)))
        self.assertEqual(self.lib("kiln_close_tunnel %d" % self.port).returncode, 1)

    def test_stop_with_nothing_to_stop_says_so(self):
        self.tunnel("t3", "--no-autoupdate", "run")
        time.sleep(0.3)
        self.assertEqual(self.lib("kiln_stop_tunnel %d" % self.port).returncode, 1)
        self.assertEqual(self.alive(), ["t3"])

    def test_tui_sees_only_kilns_tunnel(self):
        # Another program's tunnel must not make a stale log URL look live.
        self.tunnel("t3", "--no-autoupdate", "run")
        time.sleep(0.3)
        self.assertFalse(control.processes("linux", self.port)[1])
        self.tunnel("linux", "--url", "http://127.0.0.1:%d" % self.port)
        time.sleep(0.3)
        self.assertTrue(control.processes("linux", self.port)[1])


@unittest.skipUnless(sys.platform == "win32", "kiln_tunnel.ps1 needs Windows processes")
class OnlyOursOnWindows(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name
        self.port = random.randint(50000, 59000)
        root = os.environ.get("SystemRoot", r"C:\Windows")
        self.fake = os.path.join(tmp.name, "cloudflared.exe")
        shutil.copyfile(os.path.join(root, "System32", "cmd.exe"), self.fake)
        self.procs = {}
        self.addCleanup(self.kill_all)

    def kill_all(self):
        for p in self.procs.values():
            if p.poll() is None:
                p.kill()
                p.wait()
            p.stdin.close()

    def tunnel(self, name, url, log=None):
        # `set /p` waits for a line on stdin; `rem` swallows the arguments
        # the script matches on. With `log`, the fake holds that file open
        # as cloudflared holds the log start.bat sends its stderr to.
        cmdline = '"%s" /d /c "set /p x= & rem" tunnel --url %s' % (self.fake, url)
        err = open(log, "w") if log else subprocess.DEVNULL
        try:
            self.procs[name] = subprocess.Popen(cmdline, stdin=subprocess.PIPE,
                                                stdout=subprocess.DEVNULL, stderr=err,
                                                creationflags=subprocess.CREATE_NO_WINDOW)
        finally:
            if log:
                err.close()
        time.sleep(0.3)

    def script(self, *args, **kw):
        # kw["first"]: PowerShell to run before the script, in its session.
        command = "%s& $env:KILN_TUNNEL_PS1 -Port %d %s; exit $LASTEXITCODE" % (
            kw.get("first", ""), self.port, " ".join(args))
        return subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
                               "-Command", command],
                              env=dict(os.environ, KILN_TUNNEL_PS1=TUNNEL_PS1),
                              stdin=subprocess.DEVNULL, capture_output=True,
                              text=True, timeout=120)

    def alive(self):
        return sorted(n for n, p in self.procs.items() if p.poll() is None)

    def test_stop_takes_only_kilns_tunnel(self):
        self.tunnel("kiln", "http://localhost:%d" % self.port)
        self.tunnel("loopback", "http://127.0.0.1:%d" % self.port)
        self.tunnel("next", "http://localhost:%d" % (self.port + 1))
        self.tunnel("longer", "http://localhost:%d0" % self.port)
        self.assertEqual(self.script().returncode, 0)
        r = self.script("-Stop")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.alive(), ["longer", "next"])
        self.assertEqual(self.script().returncode, 1)
        self.assertEqual(self.script("-Stop").returncode, 1)

    def test_stop_returns_once_the_tunnel_has_gone(self):
        # start.bat deletes cloudflared's log straight after the stop, and
        # Stop-Process returns before the process has gone. Here the going
        # takes 1.5 s: Stop-Process does nothing, and this side kills the
        # fake then. The script must still be waiting when it does.
        log = os.path.join(self.tmp, "cloudflared-err.log")
        self.tunnel("kiln", "http://localhost:%d" % self.port, log)
        late = threading.Timer(1.5, self.procs["kiln"].kill)
        self.addCleanup(late.cancel)
        late.start()
        r = self.script("-Stop", first="function Stop-Process {}; ")
        self.assertEqual(r.returncode, 0, r.stderr)
        # No grace period here: gone on return, and its log free to delete.
        self.assertEqual(self.alive(), [])
        os.remove(log)

    def test_a_tunnel_that_will_not_go_holds_the_stop_for_seconds_only(self):
        self.tunnel("kiln", "http://localhost:%d" % self.port)
        began = time.monotonic()
        r = self.script("-Stop", first="function Stop-Process {}; ")
        took = time.monotonic() - began
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.alive(), ["kiln"])
        self.assertGreater(took, 4)
        # Bounded, not forever: a wait without its 5 s limit runs into the
        # 120 s timeout above. Not tighter, since PowerShell and its process
        # query alone took over 30 s on a GitHub Windows runner.
        self.assertLess(took, 90)


class Address(unittest.TestCase):
    """The tunnel's address, as cloudflared's log gives it."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name
        p = unittest.mock.patch.object(tunnel, "ROOT", tmp.name)
        p.start()
        self.addCleanup(p.stop)

    def write(self, name, text, age=0):
        path = os.path.join(self.tmp, name)
        with open(path, "w") as fh:
            fh.write(text)
        os.utime(path, (1e9 - age, 1e9 - age))

    def test_the_address_cloudflared_could_not_reach_is_not_it(self):
        self.write("cloudflared.log", UNREACHABLE)
        self.assertEqual(tunnel.tunnel_url(), "")
        self.write("cloudflared.log", "|  %s  |\n" % QUICK + UNREACHABLE)
        self.assertEqual(tunnel.tunnel_url(), QUICK)

    def test_the_newest_log_that_has_one(self):
        self.write("cloudflared.log", QUICK, age=9)
        self.write("cloudflared-err.log", UNREACHABLE)
        self.assertEqual(tunnel.tunnel_url(), QUICK)
        self.write("cloudflared-err.log", "https://newer-1.trycloudflare.com")
        self.assertEqual(tunnel.tunnel_url(), "https://newer-1.trycloudflare.com")


@unittest.skipUnless(sys.platform.startswith("linux"), "the script systemd runs")
class CursorTunnel(unittest.TestCase):
    """cursor_tunnel.sh with a stand-in cloudflared and hooks."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        unix = os.path.join(self.root, "scripts", "unix")
        os.makedirs(unix)
        shutil.copy(os.path.join(ROOT, "scripts", "unix", "cursor_tunnel.sh"), unix)
        self.write("scripts/unix/lib_python.sh", "KILN_PY=\n")
        self.write("scripts/unix/lib_features.sh",
                   "kiln_feature_on() { return 0; }\n"
                   'kiln_hooks() { echo "$*" >> hooks; }\n')

    def write(self, rel, text):
        path = os.path.join(self.root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as fh:
            fh.write(text)
        os.chmod(path, 0o755)

    def read(self, rel):
        try:
            with open(os.path.join(self.root, rel)) as fh:
                return fh.read()
        except FileNotFoundError:
            return ""

    def start(self, says):
        # exec, so nothing here looks like a tunnel to port 8080 for long:
        # another suite, or a kiln in use, might stop it.
        self.write("bin/cloudflared", "#!/bin/sh\necho '%s'\n%s\n" % (says, "exec sleep 60"))
        p = subprocess.Popen(
            ["bash", os.path.join(self.root, "scripts", "unix", "cursor_tunnel.sh")],
            env=dict(os.environ, PATH=os.path.join(self.root, "bin") + ":" + os.environ["PATH"],
                     XDG_RUNTIME_DIR=self.root),
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL)

        def end():
            if p.poll() is None:
                p.terminate()
            p.wait(timeout=30)
        self.addCleanup(end)
        return p

    def test_it_leaves_the_address_for_the_next_start_while_it_is_up(self):
        p = self.start("|  %s  |" % QUICK)
        for _ in range(100):
            if self.read("hooks"):
                break
            time.sleep(0.1)
        self.assertEqual(self.read("cloudflared.url"), QUICK + "/v1\n")
        self.assertEqual(self.read("hooks"), "ready %s/v1\n" % QUICK)
        p.terminate()
        self.assertEqual(p.wait(timeout=30), 0)
        self.assertFalse(os.path.exists(os.path.join(self.root, "cloudflared.url")))
        self.assertIn("stop", self.read("hooks"))

    def test_the_address_cloudflared_could_not_reach_is_not_it(self):
        self.start(UNREACHABLE.strip())
        time.sleep(2.5)
        self.assertEqual(self.read("cloudflared.url"), "")
        self.assertEqual(self.read("hooks"), "")


class LeftOpen(unittest.TestCase):
    def test_the_tui_names_a_tunnel_with_no_server_behind_it(self):
        from kiln.features import tunnel
        row = tunnel.board_row({"state": "stopped", "running": True})
        self.assertEqual(row["url"], "")
        self.assertIn("kiln stop", row["error"])
        for ctx in ({"state": "stopped", "running": False},
                    {"state": "loading", "running": False}):
            self.assertEqual(tunnel.board_row(ctx), {"url": "", "error": ""})


class NothingKillsByName(unittest.TestCase):
    """Every script goes through the rule above, on both platforms."""

    def scripts(self):
        out = subprocess.run(["git", "ls-files", "*.sh", "*.bat", "*.py"], cwd=ROOT,
                             capture_output=True, text=True).stdout.split()
        # One deleted but not committed yet is still listed.
        return [f for f in out if not f.startswith(".github/")
                and os.path.isfile(os.path.join(ROOT, f))]

    def test_no_kill_by_process_name(self):
        for f in self.scripts():
            with open(os.path.join(ROOT, f), encoding="utf-8", errors="replace") as fh:
                text = fh.read().lower()
            with self.subTest(f):
                self.assertNotIn("pkill -x cloudflared", text)
                self.assertNotIn("/im cloudflared.exe", text)
                # The llama-server rule, and its tests, are in
                # test_server.py and test_windows_server.py. These are the
                # name-based forms it bans.
                self.assertNotIn("pkill -x llama-server", text)
                self.assertNotIn("pgrep -x llama-server", text)
                self.assertNotIn('"-x", "llama-server"', text)
                self.assertNotIn("/im llama-server.exe", text)
                self.assertNotIn("imagename eq llama-server.exe", text)

    def test_windows_stop_and_start_use_kiln_tunnel_ps1(self):
        for f in ("kiln.bat", "start.bat"):
            with open(os.path.join(ROOT, "scripts", "windows", f)) as fh:
                self.assertIn('"%~dp0kiln_tunnel.ps1" -Port', fh.read())

    def test_kiln_tunnel_ps1_is_crlf_ascii_and_waits_after_a_stop(self):
        with open(TUNNEL_PS1, "rb") as fh:
            data = fh.read()
        self.assertTrue(all(b < 0x80 for b in data))
        self.assertNotIn(b"\n", data.replace(b"\r\n", b""))
        # start.bat no longer sleeps after the stop, so the script waits.
        self.assertIn(b"Get-Process -Id $ids", data)


if __name__ == "__main__":
    unittest.main(verbosity=2)
