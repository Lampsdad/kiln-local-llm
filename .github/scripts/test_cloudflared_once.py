#!/usr/bin/env python3
"""Tests for scripts/unix/start-cloudflared-once.sh, the manual tunnel
helper that goes with slurm-llama.sh on the cluster.

It used to exit silently the first time it looked for the URL before
cloudflared had printed one, to return the URL an earlier run left in
the log, and to start a second tunnel when one was running without a
saved URL.

Hermetic: HOME is a temporary directory, and "cloudflared" is a shell
script in its ~/.local/bin that prints a made-up URL and stays up. The
script finds its tunnel by the command line
`cloudflared tunnel --url http://127.0.0.1:8081`, so these tests skip
if any process on the machine already has that, and only ever stop the
processes they started.
"""
import os
import shutil
import signal
import subprocess
import tempfile
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIPT = os.path.join(ROOT, "scripts", "unix", "start-cloudflared-once.sh")
TUNNEL = r"cloudflared tunnel --url http://127\.0\.0\.1:8081( |$)"
NEW = "https://fresh-tunnel-1.trycloudflare.com"
OLD = "https://stale-tunnel-0.trycloudflare.com"

# Stands in for cloudflared: prints the URL in $HOME/fake-url, if any,
# a moment after it starts, as the real one does, then stays up like a
# tunnel. With $HOME/fake-dies it prints a failure and exits instead.
FAKE = """#!/bin/sh
{sleep} 0.3
if [ -f "$HOME/fake-url" ]; then
  printf 'INF |  '; cat "$HOME/fake-url"
fi
if [ -f "$HOME/fake-dies" ]; then
  echo 'ERR failed to request quick Tunnel: Post "https://api.trycloudflare.com/tunnel": EOF'
  exit 1
fi
while :; do {sleep} 1; done
"""


def pgrep(pattern):
    r = subprocess.run(["pgrep", "-f", pattern], stdout=subprocess.PIPE,
                       stderr=subprocess.DEVNULL, universal_newlines=True)
    return [int(p) for p in r.stdout.split()]


@unittest.skipIf(os.name == "nt", "start-cloudflared-once.sh runs under bash")
class StartOnce(unittest.TestCase):
    def setUp(self):
        if not shutil.which("pgrep"):
            self.skipTest("no pgrep")
        if pgrep(TUNNEL):
            self.skipTest("a tunnel to port 8081 is already running here")
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = tmp.name
        self.root = os.path.join(self.home, "research", "Local-LLM-setup-for-cursor")
        os.makedirs(self.root)
        self.bin = os.path.join(self.home, ".local", "bin")
        os.makedirs(self.bin)
        self.fake = os.path.join(self.bin, "cloudflared")
        self.write(self.fake, FAKE.format(sleep=shutil.which("sleep")), mode=0o755)
        # Never a real cloudflared: the script puts ~/.local/bin first,
        # and every other directory that has one is left out.
        path = [d for d in os.environ.get("PATH", "").split(os.pathsep)
                if d and not os.path.exists(os.path.join(d, "cloudflared"))]
        self.env = dict(os.environ, HOME=self.home, PATH=os.pathsep.join(path))
        self.addCleanup(self.stop_fakes)

    def stop_fakes(self):
        # Only processes whose command line has this temporary HOME in
        # it, which is the fake cloudflared and nothing else.
        for pid in pgrep(self.home):
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass

    def write(self, path, text, mode=None):
        with open(path, "w") as fh:
            fh.write(text)
        if mode is not None:
            os.chmod(path, mode)

    def read(self, name):
        with open(os.path.join(self.root, name)) as fh:
            return fh.read()

    def run_script(self):
        p = subprocess.Popen(["bash", SCRIPT], env=self.env, stdin=subprocess.DEVNULL,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             universal_newlines=True, start_new_session=True)
        out, err = p.communicate(timeout=120)
        return p.returncode, out, err

    def tunnels(self):
        return pgrep(self.fake + " tunnel --url")

    def test_fresh_start_prints_the_new_url(self):
        self.write(os.path.join(self.home, "fake-url"), NEW + "\n")
        code, out, err = self.run_script()
        self.assertEqual((code, out), (0, NEW + "/v1\n"), err)
        self.assertEqual(self.read("cloudflared.url"), NEW + "/v1\n")
        self.assertEqual(len(self.tunnels()), 1)

    def test_running_with_a_saved_url_prints_it(self):
        self.write(os.path.join(self.home, "fake-url"), NEW + "\n")
        self.assertEqual(self.run_script()[0], 0)
        start = time.time()
        code, out, err = self.run_script()
        self.assertEqual((code, out), (0, NEW + "/v1\n"), err)
        self.assertLess(time.time() - start, 2)
        self.assertEqual(len(self.tunnels()), 1)

    def test_running_without_a_saved_url_reads_its_log(self):
        self.write(os.path.join(self.home, "fake-url"), NEW + "\n")
        self.assertEqual(self.run_script()[0], 0)
        first = self.tunnels()
        os.remove(os.path.join(self.root, "cloudflared.url"))
        code, out, err = self.run_script()
        self.assertEqual((code, out), (0, NEW + "/v1\n"), err)
        self.assertEqual(self.read("cloudflared.url"), NEW + "/v1\n")
        # The same tunnel, not a second one.
        self.assertEqual(self.tunnels(), first)

    def test_a_fresh_start_ignores_an_old_log(self):
        self.write(os.path.join(self.root, "cloudflared.log"), "INF |  %s  |\n" % OLD)
        self.write(os.path.join(self.root, "cloudflared.url"), OLD + "/v1\n")
        self.write(os.path.join(self.home, "fake-url"), NEW + "\n")
        code, out, err = self.run_script()
        self.assertEqual((code, out), (0, NEW + "/v1\n"), err)
        self.assertNotIn(OLD, self.read("cloudflared.log"))

    def test_a_tunnel_that_fails_is_an_error_not_a_stale_url(self):
        # An old URL in the log, and the failed tunnel's own error names
        # api.trycloudflare.com: neither is this tunnel's address.
        self.write(os.path.join(self.root, "cloudflared.log"), "INF |  %s  |\n" % OLD)
        self.write(os.path.join(self.root, "cloudflared.url"), OLD + "/v1\n")
        self.write(os.path.join(self.home, "fake-dies"), "")
        start = time.time()
        code, out, err = self.run_script()
        self.assertEqual((code, out), (1, ""))
        self.assertIn("ERROR: could not read tunnel URL", err)
        self.assertIn("failed to request quick Tunnel", err)
        self.assertFalse(os.path.exists(os.path.join(self.root, "cloudflared.url")))
        # It stops waiting once the tunnel is gone, not after 80 s.
        self.assertLess(time.time() - start, 20)

    def test_no_url_within_the_wait_is_an_error(self):
        # A sleep that notes how long it was asked for and returns almost
        # at once, so the full wait takes about 2 s rather than 80.
        self.write(os.path.join(self.bin, "sleep"),
                   '#!/bin/sh\necho "$*" >>"$HOME/slept"\n%s 0.05\n' % shutil.which("sleep"),
                   mode=0o755)
        code, out, err = self.run_script()
        self.assertEqual((code, out), (1, ""))
        self.assertIn("ERROR: could not read tunnel URL", err)
        self.assertIn("still running", err)
        with open(os.path.join(self.home, "slept")) as fh:
            self.assertEqual(fh.read().split("\n"), ["2"] * 40 + [""])
        self.assertFalse(os.path.exists(os.path.join(self.root, "cloudflared.url")))
        self.assertEqual(len(self.tunnels()), 1)

    def test_without_cloudflared_says_so(self):
        os.remove(self.fake)
        if shutil.which("cloudflared", path=self.env["PATH"] + os.pathsep + self.bin):
            self.skipTest("a cloudflared is still on PATH")
        code, out, err = self.run_script()
        self.assertEqual((code, out), (1, ""))
        self.assertIn("cloudflared not found", err)
        self.assertFalse(os.path.exists(os.path.join(self.root, "cloudflared.log")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
