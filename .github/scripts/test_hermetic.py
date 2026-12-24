#!/usr/bin/env python3
"""Tests for hermetic.py, which runs every other test in a private copy.

What is worth pinning down: the copy runs the same command and returns
its exit code; the home it gives the tests is a new one; nothing of it is
left behind; and a command that leads back out of the copy stops, where
it once made copies without end.

They run on a checkout made here, with one small test in it.
"""
import hermetic  # noqa: F401  (first: moves this to a private copy)
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))

MINI = '''import hermetic
import os
import unittest


class T(unittest.TestCase):
    def test_a(self):
        for name in ("HOME", "APPDATA", "LOCALAPPDATA"):
            self.assertTrue(os.path.isdir(os.environ[name]), name)
        self.assertNotIn("GIT_DIR", os.environ)
        self.assertFalse(os.path.exists(os.path.join(hermetic.ROOT, "api_key.txt")))
        locked = os.path.join(hermetic.ROOT, "locked")
        with open(locked, "w") as fh:
            fh.write("x")
        os.chmod(locked, 0o444)

    def test_ctrl_c(self):
        import signal
        self.assertNotEqual(signal.getsignal(signal.SIGINT), signal.SIG_IGN)

    def test_fails(self):
        self.fail()


if __name__ == "__main__":
    unittest.main()
'''


class Copy(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = os.path.join(os.path.realpath(tmp.name), "checkout")
        self.scripts = os.path.join(self.root, ".github", "scripts")
        os.makedirs(self.scripts)
        shutil.copy(os.path.join(HERE, "hermetic.py"), self.scripts)
        for path, text in ((os.path.join(self.scripts, "test_mini.py"), MINI),
                           (os.path.join(self.root, "api_key.txt"), "mine")):
            with open(path, "w") as fh:
                fh.write(text)
        self.temp = os.path.join(os.path.realpath(tmp.name), "temp")
        os.mkdir(self.temp)

    def run_it(self, *args, cwd=None, **env):
        env = dict(os.environ, TMPDIR=self.temp, TEMP=self.temp, TMP=self.temp,
                   GIT_DIR=os.path.join(self.root, ".git"), **env)
        if hermetic.MARK in env and not env[hermetic.MARK]:
            del env[hermetic.MARK]
        r = subprocess.run([sys.executable] + list(args), cwd=cwd or self.scripts, env=env,
                           stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, timeout=120)
        return r.returncode, r.stdout.decode("utf-8", "replace")

    def outside(self, *args, **kw):
        return self.run_it(*args, **dict(kw, **{hermetic.MARK: ""}))

    def test_the_command_runs_in_a_copy_that_is_then_deleted(self):
        for cwd, args in ((self.scripts, ["-m", "unittest", "test_mini.T.test_a"]),
                          (self.root, [os.path.join(".github", "scripts", "test_mini.py"),
                                       "T.test_a"]),
                          # From outside the checkout, by its full path.
                          (self.temp, [os.path.join(self.scripts, "test_mini.py"),
                                       "T.test_a"])):
            with self.subTest(args[-2]):
                code, out = self.outside(*args, cwd=cwd)
                self.assertEqual(code, 0, out)
                self.assertIn("Ran 1 test", out)
                self.assertEqual(os.listdir(self.temp), [])
        self.assertFalse(os.path.exists(os.path.join(self.root, "locked")))

    @unittest.skipIf(os.name == "nt", "how a Unix shell starts a background job")
    def test_a_background_run_can_still_press_ctrl_c(self):
        env = dict(os.environ, TMPDIR=self.temp)
        del env[hermetic.MARK]
        r = subprocess.run(["sh", "-c", 'trap "" INT; exec "$@"', "-", sys.executable,
                            "-m", "unittest", "test_mini.T.test_ctrl_c"], cwd=self.scripts,
                           env=env, capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_a_failure_is_the_exit_code(self):
        code, out = self.outside("-m", "unittest", "test_mini.T.test_fails")
        self.assertEqual(code, 1, out)

    def test_a_command_that_leads_out_of_the_copy_stops(self):
        # The second process imports the checkout's tests again, not the
        # copy's, and each one like it made another copy.
        code, out = self.outside("-m", "unittest", "discover", "-s", self.scripts)
        self.assertEqual(code, 1, out)
        self.assertIn("is not the private copy", out)
        self.assertEqual(os.listdir(self.temp), [])

    def test_what_a_test_locked_goes_too(self):
        tree = os.path.join(self.temp, "tree")
        os.makedirs(os.path.join(tree, "sub"))
        with open(os.path.join(tree, "sub", "f"), "w") as fh:
            fh.write("x")
        os.chmod(os.path.join(tree, "sub", "f"), stat.S_IRUSR)
        os.chmod(os.path.join(tree, "sub"), stat.S_IRUSR | stat.S_IXUSR)
        hermetic.remove(tree)
        self.assertFalse(os.path.exists(tree))


if __name__ == "__main__":
    unittest.main(verbosity=2)
