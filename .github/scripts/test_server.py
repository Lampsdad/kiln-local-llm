#!/usr/bin/env python3
"""Tests for kiln's llama-server, and the start scripts that run it:
scripts/unix/lib_server.sh, behind `kiln stop`, the status board, the
start scripts and the benchmark; control.processes(), behind kiln tui's
server row; and the wiring of the start scripts themselves.

What is worth pinning down is which llama-server is kiln's. `pkill -x
llama-server` stopped every llama-server on the machine, another
project's and another checkout's on another port included. kiln's is the
one serving kiln's port, as the start scripts launch it. Stopping it has
to wait for the memory to be freed, or the next launch fails to load.

The start scripts cannot be run whole here: they stop whatever serves
port 8080. So their order (the Ctrl+C trap before the health poll, the
tunnel URL polled rather than slept for) is checked as text. What a start
stops, and when, is run for real, with every lib_*.sh it sources replaced
by one that only writes down what it was asked.

Hermetic: the "llama-server" processes are shell scripts by that name,
on a random high port, so a real server on this machine is never
matched. The MTP probe runs against a fake binary with a large help text.
"""
import os
import random
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
UNIX_DIR = os.path.join(ROOT, "scripts", "unix")
LIB = os.path.join(UNIX_DIR, "lib_server.sh")
SELECT = os.path.join(UNIX_DIR, "lib_select.sh")
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True
from kiln.core import control  # noqa: E402

LOOP = "while :; do sleep 1; done"

# A llama-server for the readiness wait, run as `python -c STUB PORT DELAY
# KEY`: DELAY s in, as the model finishes loading, it listens on 127.0.0.1
# only and answers /health only to KEY. With KEY "hang" it takes the
# connection and never answers.
STUB = r'''
import socket, socketserver, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
port, delay, key = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
time.sleep(delay)
if key == "hang":
    s = socket.socket()
    s.bind(("127.0.0.1", port))
    s.listen(8)
    time.sleep(300)
class Health(BaseHTTPRequestHandler):
    def do_GET(self):
        ok = (self.path == "/health"
              and self.headers.get("Authorization") == "Bearer " + key)
        self.send_response(200 if ok else 401)
        self.end_headers()
    def log_message(self, *args):
        pass
class Server(HTTPServer):
    # HTTPServer's own bind looks 127.0.0.1 up in DNS before it listens,
    # which on macOS runners took longer than the test's whole wait.
    def server_bind(self):
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = "localhost", port
Server(("127.0.0.1", port), Health).serve_forever()
'''


def free_port():
    """A port nothing listens on, with the one after it free too: the
    tests start a stub on each. A number picked blind was now and then
    one another test's listener had been given."""
    for _ in range(100):
        port = random.randint(20000, 30000)     # below the ephemeral range
        try:
            for p in (port, port + 1):
                with socket.socket() as s:
                    s.bind(("127.0.0.1", p))
        except OSError:
            continue
        return port
    raise RuntimeError("no free port found")


class Sandbox(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name
        self.port = free_port()
        self.procs = {}
        self.addCleanup(self.kill_all)

    def kill_all(self):
        # Each child leads its own session, so a `sleep` that a fake shell
        # started is stopped with it. Only while the leader is unreaped:
        # after that its PID, and so its group, could belong to anyone.
        for p in self.procs.values():
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except OSError:
                    pass
            p.wait()

    def fake(self, name, body, exe="llama-server"):
        """argv for a stand-in that ps names exe: a copy of bash under
        that name, running body. A script would not do: macOS's ps names
        a script's interpreter, so it would never be recognised there."""
        d = os.path.join(self.tmp, name)
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, exe)
        shutil.copy(shutil.which("bash"), path)
        body_path = os.path.join(d, "body.sh")
        with open(body_path, "w") as fh:
            fh.write(body + "\n")
        return [path, body_path]

    def script(self, name, body, exe="llama-server"):
        # Each fake lives in a directory of its own, so that every one can
        # be called llama-server.
        d = os.path.join(self.tmp, name)
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, exe)
        with open(path, "w") as fh:
            fh.write("#!/bin/sh\n" + body + "\n")
        os.chmod(path, 0o755)
        return path

    def spawn(self, name, *argv):
        self.procs[name] = subprocess.Popen(list(argv), stdin=subprocess.DEVNULL,
                                            stdout=subprocess.DEVNULL,
                                            stderr=subprocess.DEVNULL,
                                            start_new_session=True)
        return self.procs[name]

    def server(self, name, *args, body=LOOP):
        self.spawn(name, *self.fake(name, body), *args)

    def lib(self, call, *args):
        return subprocess.run(["bash", "-c", "set -euo pipefail; . \"$1\"; " + call, "-", LIB, *args],
                              capture_output=True, text=True, timeout=60)

    def alive(self):
        time.sleep(0.5)
        return sorted(n for n, p in self.procs.items() if p.poll() is None)


@unittest.skipIf(sys.platform == "win32", "lib_server.sh is the Unix half")
class OnlyOurs(Sandbox):
    def start_everything(self):
        p = self.port
        # kiln's, as start.sh launches it.
        self.server("kiln", "--model", "m.gguf", "--port", str(p), "--host", "0.0.0.0")
        # Not kiln's: the next port, a longer port that starts with kiln's,
        # and a process that only mentions kiln's command line in its args.
        self.server("next_port", "--port", str(p + 1))
        self.server("longer_port", "--port", "%d0" % p)
        self.spawn("not_llama", "sh", "-c",
                   "sleep 300; : llama-server --model m.gguf --port %d" % p)
        time.sleep(0.5)

    def test_lists_only_kilns_server(self):
        self.start_everything()
        r = self.lib("kiln_server_pids %d" % self.port)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.split(), [str(self.procs["kiln"].pid)])

    def test_stop_leaves_everyone_elses_running(self):
        self.start_everything()
        self.assertEqual(self.lib("kiln_stop_server %d" % self.port).returncode, 0)
        self.assertEqual(self.alive(), ["longer_port", "next_port", "not_llama"])

    def test_stop_with_nothing_to_stop_says_so(self):
        self.server("next_port", "--port", str(self.port + 1))
        self.spawn("not_llama", "sh", "-c",
                   "sleep 300; : llama-server --model m.gguf --port %d" % self.port)
        time.sleep(0.5)
        self.assertEqual(self.lib("kiln_stop_server %d" % self.port).returncode, 1)
        self.assertEqual(self.alive(), ["next_port", "not_llama"])

    def test_stop_waits_until_the_server_has_gone(self):
        # A server that takes a moment to exit still holds its memory, and
        # the next launch needs it free: stop must not return before then.
        self.server("slow", "--port", str(self.port),
                    body="trap 'sleep 2; exit 0' TERM\n" + LOOP)
        time.sleep(0.5)
        self.assertEqual(self.lib("kiln_stop_server %d" % self.port).returncode, 0)
        self.assertIsNotNone(self.procs["slow"].poll())

    def test_stop_kills_one_that_ignores_term(self):
        self.server("stubborn", "--port", str(self.port), body="trap '' TERM\n" + LOOP)
        time.sleep(0.5)
        self.assertEqual(self.lib("kiln_stop_server %d" % self.port).returncode, 0)
        self.assertIsNotNone(self.procs["stubborn"].poll())

    def test_tui_sees_only_kilns_server(self):
        # Another program's llama-server must not make the board say "running".
        self.server("next_port", "--port", str(self.port + 1))
        time.sleep(0.3)
        self.assertFalse(control.processes("linux", self.port)[0])
        self.server("kiln", "--model", "m.gguf", "--port", str(self.port))
        time.sleep(0.3)
        self.assertTrue(control.processes("linux", self.port)[0])


@unittest.skipIf(sys.platform == "win32", "lib_server.sh is the Unix half")
class Readiness(Sandbox):
    """kiln_wait_healthy is start.sh's wait for the model to load. A load
    here listens 6.4 s in, and a check every 5 s said ready at 10 s."""
    KEY = "not-a-real-key"

    def stub(self, name, delay, key=KEY):
        return self.spawn(name, sys.executable, "-c", STUB, str(self.port), str(delay), key)

    def wait(self, pid):
        started = time.time()
        r = subprocess.run(["bash", "-c", 'set -euo pipefail; . "$1"; API_KEY="$4"; '
                            'kiln_wait_healthy "$2" "$3"; echo ready',
                            "-", LIB, str(self.port), str(pid), self.KEY],
                           capture_output=True, text=True, timeout=30)
        return r, time.time() - started

    def dead(self):
        # Reaped, so kill -0 sees no process, as start.sh does once its own
        # server has exited.
        p = subprocess.Popen(["true"])
        p.wait()
        return p.pid

    def test_ready_soon_after_the_server_answers(self):
        # The stub answers only to the key, so this also shows the key
        # reaches the server.
        server = self.stub("server", 1.0)
        r, took = self.wait(server.pid)
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "ready"), r.stderr)
        # A 5 s tick could not say so before 5 s.
        self.assertLess(took, 4)

    def test_a_server_that_died_ends_the_wait(self):
        r, took = self.wait(self.dead())
        self.assertNotEqual(r.returncode, 0)
        self.assertNotIn("ready", r.stdout)
        self.assertLess(took, 5)

    def test_a_hung_connection_does_not_hold_the_wait(self):
        # Something takes the connection and never answers, and the server
        # has died: each try gives up, so the wait still sees the death.
        self.stub("hung", 0, key="hang")
        for _ in range(100):
            try:
                socket.create_connection(("127.0.0.1", self.port), timeout=1).close()
                break
            except OSError:
                time.sleep(0.1)
        r, took = self.wait(self.dead())
        self.assertNotEqual(r.returncode, 0)
        # At least one try was cut off; without the cap curl waits forever.
        self.assertGreater(took, 1.5)
        self.assertLess(took, 10)

    def test_the_key_stays_off_curls_command_line(self):
        # argv is world-readable in /proc: the key goes to curl on stdin.
        with open(LIB, encoding="utf-8") as fh:
            curl = [line for line in fh
                    if line.lstrip().startswith(("curl ", "| curl "))]
        self.assertTrue(curl)
        for line in curl:
            self.assertIn("-K -", line)
            self.assertNotIn("-H", line)


@unittest.skipIf(sys.platform == "win32", "lib_server.sh is the Unix half")
class TunnelAddress(Sandbox):
    URL = "https://quiet-fox-1.trycloudflare.com"

    def setUp(self):
        super().setUp()
        self.log = os.path.join(self.tmp, "cloudflared.log")

    def wait_for_url(self, pid):
        started = time.time()
        r = subprocess.run(["bash", "-c",
                            "set -euo pipefail; . \"$1\"; "
                            "url=\"$(kiln_wait_tunnel_url \"$2\" \"$3\")\"; echo \"url:[$url]\"",
                            "-", LIB, self.log, str(pid)],
                           capture_output=True, text=True, timeout=90)
        return r, time.time() - started

    def dead_cloudflared(self):
        p = subprocess.Popen(self.fake("dead", "exit 1", exe="cloudflared") + [self.log])
        p.wait()
        return p.pid

    def test_waits_for_an_address_printed_late(self):
        # cloudflared prints its address a few seconds in, as it does on a
        # slow link; the start script must not give up before then.
        body = 'sleep 3\necho "| %s |" >> "$1"\n%s' % (self.URL, LOOP)
        p = self.spawn("cf", *self.fake("late", body, exe="cloudflared"), self.log)
        r, took = self.wait_for_url(p.pid)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.strip(), "url:[%s]" % self.URL)
        self.assertLess(took, 60)

    def test_takes_an_address_already_printed(self):
        with open(self.log, "w") as fh:
            fh.write("| %s |\n" % self.URL)
        r, _ = self.wait_for_url(self.dead_cloudflared())
        self.assertEqual(r.stdout.strip(), "url:[%s]" % self.URL)

    def test_gives_up_quickly_when_cloudflared_has_died(self):
        # Nothing printed and no process: the caller warns, and carries on.
        open(self.log, "w").close()
        r, took = self.wait_for_url(self.dead_cloudflared())
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.strip(), "url:[]")
        self.assertLess(took, 10)


@unittest.skipIf(sys.platform == "win32", "lib_server.sh is the Unix half")
class ShutdownHandler(Sandbox):
    """kiln_shutdown is the trap the start scripts install. It is run as
    the trap would run it, with the PIDs of two stand-in processes."""

    def test_ctrl_c_stops_the_server_and_the_tunnel(self):
        server = self.spawn("server", "sleep", "300")
        tunnel = self.spawn("tunnel", "sleep", "300")
        r = self.lib('kiln_shutdown "$2" "$3"; echo notreached',
                     str(server.pid), str(tunnel.pid))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("Shutting down...", r.stdout)
        self.assertNotIn("notreached", r.stdout)
        server.wait(timeout=5)
        tunnel.wait(timeout=5)

    def test_a_reused_tunnel_is_left_running(self):
        # start.sh on Linux leaves a tunnel that was already up, and sets
        # CF_PID empty for it.
        server = self.spawn("server", "sleep", "300")
        tunnel = self.spawn("tunnel", "sleep", "300")
        r = self.lib('kiln_shutdown "$2" "$3"; echo notreached', str(server.pid), "")
        self.assertEqual(r.returncode, 0, r.stderr)
        server.wait(timeout=5)
        time.sleep(0.5)
        self.assertIsNone(tunnel.poll())


@unittest.skipIf(sys.platform == "win32", "lib_server.sh is the Unix half")
class TunnelRefused(Sandbox):
    """Cloudflare answers a burst of quick-tunnel requests with HTTP 429. A
    simulated user hit it on four starts out of five and was told only to
    check cloudflared.log."""

    def failed(self, log_text):
        log = os.path.join(self.tmp, "cf.log")
        with open(log, "w") as fh:
            fh.write(log_text)
        r = subprocess.run(["bash", "-c", 'set -euo pipefail; . "$1"; '
                            'kiln_tunnel_failed "$2" 8080', "-", LIB, log],
                           cwd=self.tmp, capture_output=True, text=True,
                           timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        with open(os.path.join(self.tmp, ".kiln", "tunnel-error")) as fh:
            return r.stdout, fh.read()

    def test_a_429_is_named_and_kept_for_the_board(self):
        out, kept = self.failed(
            "INF Requesting new quick Tunnel on trycloudflare.com...\n"
            "quick tunnel provisioning failed with status 429: [10000] "
            "Tunnelstore request failed\n")
        self.assertIn("HTTP 429", out)
        self.assertIn("kiln start", out)
        self.assertIn("localhost:8080", out)
        self.assertIn("HTTP 429", kept)

    def test_anything_else_quotes_cloudflared(self):
        # "429" inside an id is not a refusal.
        out, kept = self.failed("connector id 74291ab\nERR failed to dial\n")
        self.assertNotIn("HTTP 429", out)
        self.assertIn("failed to dial", kept)

    def test_ctrl_c_turns_cursor_following_off(self):
        server = self.spawn("server", "sleep", "300")
        r = subprocess.run(["bash", "-c", 'set -euo pipefail; . "$1"; '
                            'kiln_hooks() { echo "HOOKS $*"; }; '
                            'kiln_shutdown "$2" ""', "-", LIB, str(server.pid)],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        # The stop hooks, Cursor's unfollow among them (lib_features.sh).
        self.assertIn("HOOKS stop", r.stdout)

    def test_the_stop_hooks_run_once_the_server_has_gone(self):
        # The judge's hook keeps the judge while the model still answers,
        # so a server slow to exit must not still be there for the hooks.
        server = self.spawn("server", "sh", "-c",
                            'trap "sleep 1; exit 0" TERM; '
                            'while :; do sleep 0.1; done')
        time.sleep(0.3)
        r = subprocess.run(["bash", "-c", 'set -euo pipefail; . "$1"; '
                            'pid=$2; kiln_hooks() { echo "HOOKS [$(ps -o '
                            'stat= -p "$pid" 2>/dev/null || true)]"; }; '
                            'kiln_shutdown "$2" ""', "-", LIB, str(server.pid)],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        # Gone, or a zombie its parent has not reaped. macOS pads the
        # column: "Z<  ".
        self.assertRegex(r.stdout, r"HOOKS \[\s*(Z\S*)?\s*\]")


class StartScripts(unittest.TestCase):
    SCRIPTS = ("start.sh",)

    def read(self, path):
        with open(os.path.join(ROOT, path), encoding="utf-8") as fh:
            return fh.read()

    def test_tunnel_url_is_polled_not_slept_for(self):
        for f in self.SCRIPTS:
            text = self.read(os.path.join("scripts", "unix", f))
            with self.subTest(f):
                self.assertNotIn("sleep 12", text)
                self.assertNotIn("grep -o 'https", text)
                self.assertIn("kiln_wait_tunnel_url", text)
                # A start without a URL says why, and each start clears
                # the last one's reason before trying.
                self.assertIn('kiln_tunnel_failed "$CF_LOG" "$PORT"', text)
                self.assertIn('rm -f "$KILN_TUNNEL_ERROR"', text)
                self.assertLess(text.index('rm -f "$KILN_TUNNEL_ERROR"'),
                                text.index("Starting Cloudflare tunnel"))

    def test_stops_its_own_server_by_port(self):
        for f in self.SCRIPTS:
            text = self.read(os.path.join("scripts", "unix", f))
            with self.subTest(f):
                self.assertIn('kiln_stop_server "$PORT"', text)
                self.assertNotIn("pkill", text)

    def test_ctrl_c_is_handled_from_the_moment_the_server_starts(self):
        for f in self.SCRIPTS:
            lines = [line.lstrip() for line in
                     self.read(os.path.join("scripts", "unix", f)).splitlines()]
            with self.subTest(f):
                traps = [i for i, line in enumerate(lines) if line.startswith("trap ")]
                launch = lines.index('"$BINARY" \\')
                poll = next(i for i, line in enumerate(lines) if "kiln_wait_healthy" in line)
                self.assertEqual(len(traps), 1)
                # Single quotes, so the PIDs are read when Ctrl+C arrives.
                self.assertEqual(lines[traps[0]],
                                 "trap 'kiln_shutdown \"$SERVER_PID\" \"$CF_PID\"' INT TERM")
                self.assertLess(launch, traps[0])
                self.assertLess(traps[0], poll)
                # The trap reads CF_PID before any tunnel exists.
                self.assertLess(lines.index('CF_PID=""'), launch)

    def test_each_platform_runs_the_one_script(self):
        for plat in ("linux", "fedora", "mac"):
            with self.subTest(plat):
                self.assertIn('/start.sh" %s' % plat,
                              self.read(os.path.join("scripts", "unix", "start_%s.sh" % plat)))

    def test_no_install_script_advice(self):
        # The front door is kiln; the install scripts are not run by hand.
        for path in [os.path.join("scripts", "unix", f) for f in self.SCRIPTS] + ["kiln.sh"]:
            with self.subTest(path):
                self.assertNotIn("./install_", self.read(path))
        for f in self.SCRIPTS:
            self.assertIn("Run: ./kiln.sh setup", self.read(os.path.join("scripts", "unix", f)))

    def test_kiln_status_and_stop_find_the_server_by_port(self):
        text = self.read("kiln.sh")
        self.assertIn('kiln_stop_server "$port"', text)
        self.assertIn('kiln_server_pids "$port"', text)
        self.assertNotIn("pgrep -x", text)

    def test_benchmark_and_quality_stop_only_kilns_server(self):
        for f in ("benchmark.sh", "quality.sh"):
            text = self.read(os.path.join("scripts", "unix", f))
            with self.subTest(f):
                self.assertIn("kiln_stop_server 8080", text)
                self.assertNotIn("pkill", text)


@unittest.skipIf(sys.platform == "win32", "start.sh runs under bash")
class StartOrder(unittest.TestCase):
    """A start that is to have no tunnel leaves none forwarding to the new
    server. Linux keeps the tunnel across restarts for a stable address,
    and start.sh used to stop it only once the new server had loaded: for
    the minutes a load takes the old public address reached the new
    server, and it kept doing so when the load failed.

    start.sh runs here in a copy of the checkout whose lib_*.sh only
    write down what they are asked, so nothing real is stopped or
    started. The feature switch is the real one: lib_features.sh, and
    kiln/core/features.py reading .kiln/config.json."""

    STUBS = {
        "lib_variants.sh": 'V_LABEL=fake; V_ID=fake\n'
                           '. "$SCRIPT_DIR/lib_python.sh"\n',
        "lib_select.sh": 'MODEL=models/fake.gguf; V_ALIAS=fake\n'
                         'kiln_model_args() { :; }\n'
                         'kiln_slot_args() { :; }\n',
        "lib_api_key.sh": 'API_KEY_FILE=/dev/null; API_KEY=fake\n',
        "lib_tunnel.sh": 'kiln_stop_tunnel() { echo "stop tunnel" >> events; }\n'
                         'kiln_tunnel_pids() { :; }\n',
        "lib_server.sh": 'KILN_TUNNEL_ERROR=.kiln/tunnel-error\n'
                         'kiln_stop_server() { echo "stop server" >> events; }\n'
                         # The server is a background job: its line first.
                         'kiln_wait_healthy() {\n'
                         '    local n=0\n'
                         '    until grep -q launch events || [ $n -ge 100 ]; do\n'
                         '        sleep 0.1; n=$((n + 1))\n'
                         '    done\n'
                         '    echo "wait" >> events; return "$FAKE_HEALTH"\n'
                         '}\n'
                         'kiln_wait_tunnel_url() { echo "https://fake.trycloudflare.com"; }\n'
                         'kiln_tunnel_failed() { :; }\n'
                         'kiln_shutdown() { :; }\n',
    }

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        unix = os.path.join(self.root, "scripts", "unix")
        os.makedirs(unix)
        for name in ("start.sh", "lib_features.sh", "lib_python.sh"):
            shutil.copy(os.path.join(UNIX_DIR, name), unix)
        for name, body in self.STUBS.items():
            with open(os.path.join(unix, name), "w") as fh:
                fh.write(body)
        shutil.copytree(os.path.join(ROOT, "kiln"), os.path.join(self.root, "kiln"),
                        ignore=shutil.ignore_patterns("__pycache__"))
        for d in ("llama-bin", "models", ".kiln", "bin", "home"):
            os.mkdir(os.path.join(self.root, d))
        open(os.path.join(self.root, "models", "fake.gguf"), "w").close()
        # They exit at once: the fake server so start.sh's last `wait`
        # returns, the fake cloudflared because nothing reads from it.
        self.exe(os.path.join("llama-bin", "llama-server"), 'echo "launch" >> events')
        self.exe(os.path.join("bin", "cloudflared"), 'echo "tunnel" >> events')

    def exe(self, path, body):
        path = os.path.join(self.root, path)
        with open(path, "w") as fh:
            fh.write("#!/bin/sh\n" + body + "\n")
        os.chmod(path, 0o755)

    def start(self, plat, healthy=True, no_tunnel=False, off=False):
        """(exit code, what was asked, in order) for one start."""
        if off:
            with open(os.path.join(self.root, ".kiln", "config.json"), "w") as fh:
                fh.write('{"features": {"tunnel": false}}')
        env = {k: v for k, v in os.environ.items() if not k.startswith("KILN_")}
        # The fake cloudflared, ahead of a real one; HOME because start.sh
        # looks in ~/.local/bin for it on Linux.
        env.update(PATH=os.path.join(self.root, "bin") + os.pathsep + env["PATH"],
                   HOME=os.path.join(self.root, "home"),
                   FAKE_HEALTH="0" if healthy else "1",
                   KILN_NO_CLIENTS="1", PYTHONDONTWRITEBYTECODE="1")
        if no_tunnel:
            env["KILN_NO_TUNNEL"] = "1"
        events = os.path.join(self.root, "events")
        open(events, "w").close()
        r = subprocess.run(["bash", os.path.join(self.root, "scripts", "unix", "start.sh"), plat],
                           env=env, stdin=subprocess.DEVNULL, capture_output=True,
                           text=True, timeout=120)
        with open(events) as fh:
            return r.returncode, fh.read().split("\n")[:-1], r.stdout + r.stderr

    def test_no_tunnel_means_none_while_the_new_server_loads(self):
        for how in ({"no_tunnel": True}, {"off": True}):
            with self.subTest(how):
                code, events, out = self.start("linux", **how)
                self.assertEqual(code, 0, out)
                self.assertIn("stop tunnel", events, out)
                self.assertLess(events.index("stop tunnel"), events.index("launch"))
                self.assertNotIn("tunnel", events)
                self.assertNotIn("cloudflared left running", out)

    def test_no_tunnel_means_none_after_a_load_that_failed(self):
        for how in ({"no_tunnel": True}, {"off": True}):
            with self.subTest(how):
                code, events, out = self.start("linux", healthy=False, **how)
                self.assertEqual(code, 1, out)
                self.assertEqual(events, ["stop server", "stop tunnel", "launch", "wait"])

    def test_linux_keeps_its_tunnel_when_the_start_is_to_have_one(self):
        code, events, out = self.start("linux")
        self.assertEqual(code, 0, out)
        self.assertNotIn("stop tunnel", events)
        self.assertEqual(events[:3], ["stop server", "launch", "wait"])
        self.assertIn("tunnel", events)
        self.assertIn("cloudflared left running", out)

    def test_the_others_stop_the_tunnel_before_every_start(self):
        for plat in ("mac", "fedora"):
            for how in ({}, {"no_tunnel": True}):
                with self.subTest(plat=plat, how=how):
                    code, events, out = self.start(plat, **how)
                    self.assertEqual(code, 0, out)
                    self.assertEqual(events[:4],
                                     ["stop server", "stop tunnel", "launch", "wait"])
                    self.assertEqual("tunnel" in events, not how)


@unittest.skipIf(sys.platform == "win32", "the probe runs under bash")
class MtpProbe(Sandbox):
    """llama-server's --help is about 60 KB. Piped into grep -q, it quits
    at the first match, and the SIGPIPE for the rest of the help fails
    the probe under pipefail: MTP is then turned off without a word."""

    def test_no_probe_pipes_help_into_grep(self):
        for f in ("kiln.sh", os.path.join("scripts", "unix", "lib_select.sh")):
            with open(os.path.join(ROOT, f), encoding="utf-8") as fh:
                text = fh.read()
            with self.subTest(f):
                self.assertNotIn("--help 2>&1 | grep", text)

    def probe(self, help_text, **variant):
        with open(os.path.join(self.tmp, "help.txt"), "w") as fh:
            fh.write(help_text)
        binary = self.script("bin", 'cat "%s"' % os.path.join(self.tmp, "help.txt"))
        os.makedirs(os.path.join(self.tmp, "models"))
        open(os.path.join(self.tmp, "models", "mtp.gguf"), "w").close()
        env = dict({"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": self.tmp,
                    "V_PREFIX": "model", "V_ID": "base", "V_LABEL": "test",
                    "V_QUANTS": "", "V_MTP_FILES": "mtp.gguf",
                    "V_MMPROJ_FILES": ""}, **variant)
        cmd = 'set -euo pipefail; . "$1"; kiln_model_args "$2"; printf "%s\\n" "${EXTRA[*]}"'
        return subprocess.run(["bash", "-c", cmd, "-", SELECT, binary], cwd=self.tmp,
                              env=env, capture_output=True, text=True, timeout=60)

    def test_mtp_is_found_behind_a_large_help_text(self):
        padding = "  --flag  padding that makes this help as long as the real one\n"
        help_text = ("usage: llama-server [options]\n"
                     "  --spec-type draft-mtp   MTP speculative decoding\n"
                     + padding * 4000)
        self.assertGreater(len(help_text), 200000)
        r = self.probe(help_text)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("MTP speculative decoding: enabled", r.stdout)
        self.assertIn("--spec-type draft-mtp", r.stdout)
        self.assertIn("  MTP     : mtp.gguf\n", r.stdout)

    # Muse Glimmer's draft model: a DFlash-2 drafter, in the MTP slot.
    DFLASH = {"V_SPEC_N": "15", "V_SPEC_TYPE": "draft-dflash2",
              "V_DRAFT_NAME": "DFlash"}

    def test_a_dflash_drafter_runs_as_its_own_spec_type(self):
        r = self.probe(self.MTP_HELP + "  --spec-type {draft-mtp,draft-dflash,"
                       "draft-dflash2}\n" + "  --flag  padding\n" * 4000,
                       **self.DFLASH)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("--spec-type draft-dflash2 --spec-draft-model "
                      "./models/mtp.gguf --spec-draft-ngl 99 "
                      "--spec-draft-n-max 15", r.stdout.splitlines()[-1])
        self.assertIn("DFlash speculative decoding: enabled\n", r.stdout)
        self.assertIn("  DFlash  : mtp.gguf\n", r.stdout)
        self.assertNotIn("MTP", r.stdout)

    def test_a_build_without_that_spec_type_leaves_the_drafter_off(self):
        # It is probed for by its own name: draft-mtp alone is not enough,
        # and nor is the older draft-dflash.
        r = self.probe(self.MTP_HELP + "  --spec-type {draft-mtp,draft-dflash}\n",
                       **self.DFLASH)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("DFlash speculative decoding: unavailable (this "
                      "llama.cpp has no draft-dflash2)", r.stdout)
        self.assertNotIn("--spec-type", r.stdout.splitlines()[-1])

    def test_no_mtp_turns_a_dflash_drafter_off_too(self):
        r = self.probe(self.MTP_HELP + "  draft-dflash2\n", KILN_NO_MTP="1",
                       **self.DFLASH)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("  DFlash  : none\n", r.stdout)
        self.assertIn("DFlash speculative decoding: off (no DFlash drafter "
                      "for this build)", r.stdout)
        self.assertNotIn("--spec-type", r.stdout.splitlines()[-1])

    SAMPLED = {"V_SPEC_N": "3", "V_SPEC_SAMPLING": "probabilistic",
               "V_SPEC_SAMPLING_N": "4"}
    MTP_HELP = "usage: llama-server [options]\n  --spec-type draft-mtp\n"

    def test_sampled_drafts_where_the_build_has_the_flag(self):
        r = self.probe(self.MTP_HELP + "  --spec-draft-sampling {greedy,probabilistic}\n"
                       + "  --flag  padding\n" * 4000, **self.SAMPLED)
        self.assertEqual(r.returncode, 0, r.stderr)
        args = r.stdout.splitlines()[-1]
        self.assertIn("--spec-draft-n-max 4 --spec-draft-sampling probabilistic", args)
        self.assertIn("probabilistic drafts, n-max 4", r.stdout)

    def test_an_older_build_keeps_the_plain_n_max(self):
        # n-max 4 with greedy drafts was slower than 3, so never one
        # without the other.
        r = self.probe(self.MTP_HELP, **self.SAMPLED)
        self.assertEqual(r.returncode, 0, r.stderr)
        args = r.stdout.splitlines()[-1]
        self.assertIn("--spec-draft-n-max 3", args)
        self.assertNotIn("--spec-draft-sampling", args)

    def test_no_sampling_key_keeps_the_plain_n_max(self):
        r = self.probe(self.MTP_HELP + "  --spec-draft-sampling {greedy,probabilistic}\n",
                       V_SPEC_N="2")
        self.assertEqual(r.returncode, 0, r.stderr)
        args = r.stdout.splitlines()[-1]
        self.assertIn("--spec-draft-n-max 2", args)
        self.assertNotIn("--spec-draft-sampling", args)

    def test_a_build_without_mtp_says_so(self):
        r = self.probe("usage: llama-server [options]\n" + "  --flag  padding\n" * 4000)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("MTP speculative decoding: unavailable", r.stdout)

    # kiln slots: kiln_slot_args, and the rows it reads.
    SLOT_HELP = ("usage: llama-server [options]\n"
                 "-kvu,  --kv-unified, -no-kvu, --no-kv-unified\n"
                 "-cram, --cache-ram N   set the maximum cache size in MiB\n"
                 + "  --flag  padding\n" * 4000)

    def slot_args(self, help_text, set_vars="", **env):
        """(what kiln_slot_args says, SLOT_ARGS) for a build with that
        help, with set_vars run after lib_select.sh has been read."""
        with open(os.path.join(self.tmp, "help.txt"), "w") as fh:
            fh.write(help_text)
        binary = self.script("bin", 'cat "%s"' % os.path.join(self.tmp, "help.txt"))
        env = dict({"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": self.tmp,
                    "V_PREFIX": "model", "V_ID": "base", "V_LABEL": "test",
                    "V_QUANTS": "", "V_MTP_FILES": "", "V_MMPROJ_FILES": ""}, **env)
        cmd = ('set -euo pipefail; . "$1" >/dev/null; %s kiln_slot_args "$2"; '
               'printf "%%s\\n" "${SLOT_ARGS[*]}" "${FIT_ARGS[*]}"' % set_vars)
        r = subprocess.run(["bash", "-c", cmd, "-", SELECT, binary], cwd=self.tmp,
                           env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        lines = r.stdout.splitlines()
        return lines[:-2], lines[-2], lines[-1]

    def test_one_slot_unless_kiln_slots_says_more(self):
        self.assertEqual(self.slot_args(self.SLOT_HELP),
                         ([], "--parallel 1", "--fit on"))
        # No help is read for it: a build that cannot print one starts.
        self.assertEqual(self.slot_args("", "SLOTS=1;")[1], "--parallel 1")

    def test_more_slots_share_the_one_window(self):
        said, args, _ = self.slot_args(
            self.SLOT_HELP, "SLOTS=4; SLOTS_SUGGESTED=4; CTX=225280; "
                            "SESSION_CTX=126976;")
        self.assertEqual(args, "--parallel 4 --kv-unified "
                               "--slot-prompt-similarity 0.5")
        self.assertEqual(said, ["Slots: 4, sharing one window (a client is "
                                "told 124K)"])
        # --fit on: llama.cpp sizes the window, and kiln has no figure.
        said, args, _ = self.slot_args(self.SLOT_HELP, "SLOTS=2;")
        self.assertEqual((said, args), (
            ["Slots: 2, sharing one window"],
            "--parallel 2 --kv-unified --slot-prompt-similarity 0.5"))

    def test_a_build_that_cannot_share_the_window_starts_with_one(self):
        # Plain --parallel N would cut the window into N parts.
        said, args, _ = self.slot_args(
            "usage: llama-server [options]\n  --parallel N\n", "SLOTS=4;")
        self.assertEqual(args, "--parallel 1")
        self.assertEqual(said, [
            "[WARN] this llama.cpp cannot share one window between slots",
            "       (no --kv-unified), so the server starts with one.",
            "       For the newest build: kiln update"])

    def test_more_slots_than_the_window_has_room_for_are_said(self):
        # KILN_SLOTS=4, which a start takes as it is.
        said, args, _ = self.slot_args(
            self.SLOT_HELP, "SLOTS=4; SLOTS_SET=4; SLOTS_SUGGESTED=1; "
                            "CTX=114688; SESSION_CTX=57344;")
        self.assertEqual(args.split()[:2], ["--parallel", "4"])
        self.assertEqual(said, [
            "Slots: 4, sharing one window (a client is told 56K)",
            "[note] kiln suggests 1 for a 112K window."])

    def test_fewer_slots_than_were_set_say_why(self):
        # kiln slots 4, and a window with room for two, or for one.
        said, args, _ = self.slot_args(
            self.SLOT_HELP, "SLOTS=2; SLOTS_SET=4; SLOTS_SUGGESTED=2; "
                            "CTX=155648; SESSION_CTX=122880;")
        self.assertEqual(args.split()[:2], ["--parallel", "2"])
        self.assertEqual(said, [
            "Slots: 2, sharing one window (a client is told 120K)",
            "Slots: 2 of the 4 set (kiln slots): this 152K window has "
            "room for 2"])
        said, args, _ = self.slot_args(
            self.SLOT_HELP, "SLOTS=1; SLOTS_SET=4; CTX=114688;")
        self.assertEqual((said, args), (
            ["Slots: 1 of the 4 set (kiln slots): this 112K window has "
             "room for 1"], "--parallel 1"))
        # No card to size a window for: llama.cpp sizes it.
        said, args, _ = self.slot_args(self.SLOT_HELP,
                                       "SLOTS=1; SLOTS_SET=4; CTX=0;")
        self.assertEqual((said, args), (
            ["Slots: 1 of the 4 set (kiln slots): kiln could not size "
             "this window"], "--parallel 1"))
        # A build that cannot share says that, and not this as well.
        said, _, _ = self.slot_args("usage: llama-server\n",
                                    "SLOTS=2; SLOTS_SET=4; CTX=155648;")
        self.assertEqual(len(said), 3)
        self.assertIn("[WARN]", said[0])

    def test_the_ram_cache_is_passed_where_the_build_takes_it(self):
        for slots, lead in ((1, "--parallel 1"),
                            (4, "--parallel 4 --kv-unified "
                                "--slot-prompt-similarity 0.5")):
            with self.subTest(slots=slots):
                _, args, _ = self.slot_args(
                    self.SLOT_HELP, "SLOTS=%d; CACHE_RAM=24576;" % slots)
                self.assertEqual(args, lead + " --cache-ram 24576")
        _, args, _ = self.slot_args("usage: llama-server [options]\n",
                                    "CACHE_RAM=24576;")
        self.assertEqual(args, "--parallel 1")

    def test_a_start_reads_its_slots_from_the_sizing(self):
        # The whole of it: kiln slots (here, for one start), the card,
        # hardware --size-model, lib_select.sh, kiln_slot_args.
        os.makedirs(os.path.join(self.tmp, "models"))
        split = "-00001-of-00003"
        sizes = {"-00001-of-00003": 10948032, "-00002-of-00003": 27989660224,
                 "-00003-of-00003": 4897230240}
        for part, size in sizes.items():
            with open(os.path.join(self.tmp, "models", "Qwen4-35B-A3B-Q4_K"
                                   + part + ".gguf"), "wb") as fh:
                fh.truncate(size)
        smi = self.script("nvidia-smi", "echo '32607, NVIDIA GeForce RTX 5090'",
                          exe="nvidia-smi")
        env = {"PATH": os.path.dirname(smi) + os.pathsep
                       + os.environ.get("PATH", "/usr/bin:/bin"),
               "V_PREFIX": "Qwen4-35B-A3B", "V_ID": "qwen4-35b",
               "V_QUANTS": "Q4_K", "V_SPLIT": split, "KILN_BACKEND": "cuda",
               "KILN_CACHE_RAM": "24576"}
        _, one, fit_one = self.slot_args(self.SLOT_HELP, KILN_SLOTS="1", **env)
        said, four, fit_four = self.slot_args(self.SLOT_HELP, KILN_SLOTS="4",
                                              **env)
        self.assertEqual(one, "--parallel 1 --cache-ram 24576")
        self.assertEqual(four, "--parallel 4 --kv-unified "
                               "--slot-prompt-similarity 0.5 --cache-ram 24576")
        whole, ctx = int(fit_one.split()[1]), int(fit_four.split()[1])
        self.assertEqual((fit_one.split()[0], fit_four.split()[0]),
                         ("--ctx-size", "--ctx-size"))
        # Each slot past the first takes a little off the card.
        self.assertTrue(whole - 32768 < ctx < whole, (whole, ctx))
        self.assertEqual(said, ["Slots: 4, sharing one window (a client is "
                                "told %dK)" % ((ctx - 3 * 32768) // 1024)])

    def test_missing_weights_name_a_quant_the_family_has(self):
        # Inkling has no UD-Q5_K_XL, so the "not found" path must not
        # name one.
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": self.tmp,
               "V_PREFIX": "Inkling-2-Mini", "V_ID": "inkling-mini", "V_LABEL": "test",
               "V_QUANTS": "Q8_0 IQ4_NL", "V_MTP_FILES": "", "V_MMPROJ_FILES": ""}
        r = subprocess.run(["bash", "-c", 'set -euo pipefail; . "$1"; printf "%s\\n" "$MODEL"',
                            "-", SELECT], cwd=self.tmp, env=env,
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.splitlines()[-1], "./models/Inkling-2-Mini-IQ4_NL.gguf")

    def select(self, **variant):
        env = dict({"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": self.tmp,
                    "V_MTP_FILES": "", "V_MMPROJ_FILES": "", "V_QUANTS": "Q8_0 Q4_K",
                    "V_LABEL": "test"}, **variant)
        r = subprocess.run(["bash", "-c", 'set -euo pipefail; . "$1"; printf "%s\\n" "$MODEL"',
                            "-", SELECT], cwd=self.tmp, env=env,
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        return r.stdout

    def test_stock_qwen4_never_loads_the_abliterated_file(self):
        # Qwen4-35B-A3B- is a prefix of the abliterated names.
        os.makedirs(os.path.join(self.tmp, "models"))
        open(os.path.join(self.tmp, "models",
                          "Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf"), "w").close()
        out = self.select(V_PREFIX="Qwen4-35B-A3B", V_ID="qwen4-35b",
                          V_SPLIT="-00001-of-00003")
        self.assertEqual(out.splitlines()[-1],
                         "./models/Qwen4-35B-A3B-Q4_K-00001-of-00003.gguf")
        out = self.select(V_PREFIX="Qwen4-35B-A3B-Uncensored", V_ID="qwen4-35b-ablit",
                          V_QUANTS="Q8_0 Q6_K Q4_K_M")
        self.assertEqual(out.splitlines()[-1],
                         "./models/Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf")

    def test_stock_inkling_never_loads_the_abliterated_file(self):
        # Inkling-2-Mini- is a prefix of the abliterated names.
        os.makedirs(os.path.join(self.tmp, "models"))
        open(os.path.join(self.tmp, "models",
                          "Inkling-2-Mini-abliterated-Q8_0.gguf"), "w").close()
        out = self.select(V_PREFIX="Inkling-2-Mini", V_ID="inkling-mini",
                          V_QUANTS="Q8_0 IQ4_NL")
        self.assertEqual(out.splitlines()[-1], "./models/Inkling-2-Mini-IQ4_NL.gguf")
        out = self.select(V_PREFIX="Inkling-2-Mini-abliterated",
                          V_ID="inkling-mini-ablit",
                          V_QUANTS="Q8_0 IQ4_NL")
        self.assertEqual(out.splitlines()[-1],
                         "./models/Inkling-2-Mini-abliterated-Q8_0.gguf")

    def test_an_abliterated_build_says_so_at_start(self):
        # start.bat has always printed this; the Unix start scripts now do.
        warn = "This build has had its refusal behaviour ablated."
        self.assertIn(warn, self.select(V_PREFIX="Qwen4-35B-A3B-Uncensored",
                                        V_ID="qwen4-35b-ablit", V_UNCENSORED="1"))
        self.assertNotIn(warn, self.select(V_PREFIX="Qwen4-35B-A3B",
                                           V_ID="qwen4-35b", V_UNCENSORED="0"))
        self.assertIn(warn, self.select(V_PREFIX="Inkling-2-Mini-abliterated",
                                        V_ID="inkling-mini-ablit", V_UNCENSORED="1"))
        self.assertNotIn(warn, self.select(V_PREFIX="Inkling-2-Mini",
                                           V_ID="inkling-mini", V_UNCENSORED="0"))


@unittest.skipIf(sys.platform == "win32", "kiln.sh is the Unix front door")
class StatusBoard(unittest.TestCase):
    """kiln.sh status lists the weights in models/, one row per quant."""

    def board(self, *files):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = tmp.name
        shutil.copy(os.path.join(ROOT, "kiln.sh"), root)
        shutil.copytree(os.path.join(ROOT, "scripts"), os.path.join(root, "scripts"))
        shutil.copytree(os.path.join(ROOT, "kiln"), os.path.join(root, "kiln"))
        os.makedirs(os.path.join(root, "models"))
        for f in files:
            open(os.path.join(root, "models", f), "w").close()
        # No network: the board's update check is the only thing that asks.
        env = dict(os.environ, HOME=root, KILN_NO_UPDATE_CHECK="1")
        r = subprocess.run(["bash", os.path.join(root, "kiln.sh"), "status"],
                           cwd=root, env=env, stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr)
        # (label, weights) for each weights row. A row is printed as
        # '  %-14s %s', and a 14-character label such as "Inkling 2 Mini"
        # leaves one space before the weights, so cut by column.
        return [(line[2:16].strip(), line[17:].strip())
                for line in r.stdout.splitlines() if ".gguf" in line]

    def test_abliterated_qwen4_is_not_listed_as_stock(self):
        # Qwen4-35B-A3B-* also matches the abliterated files.
        self.assertEqual(self.board("Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf",
                                    "mmproj-Qwen4-35B-A3B-Q8_0.gguf"),
                         [("abliterated", "Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf")])
        parts = ["Qwen4-35B-A3B-Q4_K-0000%d-of-00003.gguf" % i for i in (1, 2, 3)]
        self.assertEqual(self.board(*parts, "Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf"),
                         [("Qwen4-35B-A3B", "Qwen4-35B-A3B-Q4_K.gguf (3 parts)"),
                          ("abliterated", "Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf")])

    def test_abliterated_inkling_is_not_listed_as_stock(self):
        # Inkling-2-Mini-* also matches the abliterated files.
        self.assertEqual(self.board("Inkling-2-Mini-abliterated-IQ4_NL.gguf",
                                    "mmproj-Inkling-2-Mini-BF16.gguf"),
                         [("abliterated", "Inkling-2-Mini-abliterated-IQ4_NL.gguf")])
        self.assertEqual(self.board("Inkling-2-Mini-IQ4_NL.gguf",
                                    "Inkling-2-Mini-abliterated-Q8_0.gguf"),
                         [("Inkling 2 Mini", "Inkling-2-Mini-IQ4_NL.gguf"),
                          ("abliterated", "Inkling-2-Mini-abliterated-Q8_0.gguf")])


if __name__ == "__main__":
    unittest.main(verbosity=2)
