#!/usr/bin/env python3
"""download.py's checks that run before anything is fetched, and what it
says once the download is done."""
import contextlib
import io
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from kiln.core import download  # noqa: E402


class Quant(unittest.TestCase):
    def run_unix(self, **env):
        base = {"V_ID": "qwen4-35b", "V_LABEL": "Qwen4-35B-A3B",
                "V_QUANTS": "Q8_0 Q4_K"}
        base.update(env)
        fetched = []
        with mock.patch.dict(os.environ, base, clear=False), \
                mock.patch.object(download, "build_too_old", lambda vid: False), \
                mock.patch.object(download, "kv", lambda *a: fetched.append(a) or {}), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            rc = download.unix()
        return rc, out.getvalue(), fetched

    def test_a_quant_the_model_lacks_stops_before_any_fetch(self):
        # A bare get is Qwen4 on a 32 GB NVIDIA card, so a 27B quant on
        # its own would ask for a Qwen4 file that does not exist.
        rc, out, fetched = self.run_unix(QUANT="UD-Q4_K_XL")
        self.assertEqual(rc, 1)
        self.assertEqual(fetched, [])
        self.assertIn("has no UD-Q4_K_XL quant", out)
        self.assertIn("VARIANT=base QUANT=UD-Q4_K_XL ./kiln.sh get", out)

    def test_the_27b_is_not_told_to_name_itself(self):
        rc, out, _ = self.run_unix(V_ID="base", V_LABEL="Qwen3.8-27B",
                                   V_QUANTS="UD-Q5_K_XL UD-Q4_K_XL",
                                   QUANT="Q4_K")
        self.assertEqual(rc, 1)
        self.assertNotIn("VARIANT=base", out)


class Upgrade(unittest.TestCase):
    """A model that needs a newer llama.cpp than llama-bin/ holds upgrades
    it before anything downloads, on every platform. kiln update runs by
    the checkout's full path, since kiln is typed from any directory."""

    def check(self, builds, rc=0, nt=False, answer=None):
        """build_too_old for Qwen4 (b13005), with llama-bin's build read as
        each of builds in turn and kiln update exiting rc. With an answer,
        stdin is a terminal that gives it. Returns (result, the commands
        run, what was said)."""
        reads = list(builds)
        calls = []

        def kv(*args):
            if args[0] == "--variant":
                return {"V_MIN_BUILD": "13005"}
            if args[0] == "--build":
                return {"BUILD": str(reads.pop(0))}
            return {}

        def call(cmd, **kw):
            calls.append((cmd, kw))
            return rc
        asked = []

        def ask(prompt):
            asked.append(prompt)
            return answer
        with mock.patch.object(download, "kv", kv), \
                mock.patch.object(download, "at_terminal", lambda: answer is not None), \
                mock.patch.object(download, "ask", ask), \
                mock.patch.object(download.os.path, "isfile", lambda p: True), \
                mock.patch.object(download.os, "name", "nt" if nt else "posix"), \
                mock.patch.object(download.subprocess, "call", call), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            got = download.build_too_old("qwen4-35b")
        self.assertEqual(len(asked), answer is not None)
        return got, calls, out.getvalue()

    def test_an_old_build_is_upgraded_and_the_download_goes_on(self):
        got, calls, out = self.check([11355, 13050])
        self.assertFalse(got, out)
        self.assertEqual(calls, [(["bash", os.path.join(ROOT, "kiln.sh"), "update"],
                                  {"stdin": download.subprocess.DEVNULL})])
        self.assertIn("needs llama.cpp b13005 or newer, and this one is b11355", out)
        self.assertIn("keeps\n this one in llama-bin-b11355", out)
        self.assertIn("On to the download", out)
        self.assertNotIn("mv llama-bin", out)

    def test_at_a_terminal_it_asks_first(self):
        for answer in ("", "y", "Y", "yes"):
            with self.subTest(answer=answer):
                got, calls, out = self.check([11355, 13050], answer=answer)
                self.assertFalse(got, out)
                self.assertEqual(len(calls), 1)

    def test_closed_stdin_is_not_a_terminal(self):
        # As kiln tui runs it. On Windows that is NUL, which isatty
        # calls a terminal.
        code = "import sys; sys.dont_write_bytecode = True; sys.path.insert(0, sys.argv[1]); " \
               "from kiln.core import download; print(download.at_terminal())"
        out = subprocess.run([sys.executable, "-c", code, ROOT],
                             stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                             universal_newlines=True, timeout=60).stdout
        self.assertEqual(out.strip(), "False")

    def test_no_at_the_terminal_changes_nothing(self):
        for answer in ("n", "N", "no"):
            with self.subTest(answer=answer):
                got, calls, out = self.check([11355], answer=answer)
                self.assertTrue(got)
                self.assertEqual(calls, [])
                self.assertIn("llama.cpp was left as it was, and nothing was downloaded", out)

    def test_windows_runs_update_bat_with_no_stdin_for_its_pause(self):
        got, calls, out = self.check([11355, 13050], nt=True)
        self.assertFalse(got, out)
        bat = os.path.join(ROOT, "scripts", "windows", "update.bat")
        self.assertEqual(calls, [('cmd.exe /d /s /c ""%s""' % bat,
                                  {"stdin": download.subprocess.DEVNULL})])

    def test_an_upgrade_that_fails_stops_before_any_download(self):
        got, calls, out = self.check([11355], rc=1)
        self.assertTrue(got)
        self.assertEqual(len(calls), 1)
        self.assertIn("could not be upgraded, so nothing was downloaded", out)
        self.assertIn("run kiln update, then download again", out)

    def test_the_newest_build_still_too_old_stops(self):
        got, _, out = self.check([11355, 12999])
        self.assertTrue(got)
        self.assertIn("The newest llama.cpp is b12999, still older than b13005", out)

    def test_a_build_new_enough_runs_nothing(self):
        for build in (13005, 13100, 0):
            with self.subTest(build=build):
                got, calls, out = self.check([build])
                self.assertFalse(got)
                self.assertEqual(calls, [])
                self.assertEqual(out, "")


# Stands in for huggingface_hub: draws its bar only when stderr is a
# terminal, as tqdm's disable=None does, and says what it was given.
FAKE_HUB = r'''
import os, sys

def hf_hub_download(repo_id, filename, local_dir):
    if sys.stderr.isatty():
        sys.stderr.write("\r%s:  50%%|#####     |" % filename)
        sys.stderr.write("\r%s: 100%%|##########|\n" % filename)
    print("TQDM_MININTERVAL=%s" % os.environ.get("TQDM_MININTERVAL"))
    path = os.path.join(local_dir, filename)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(b"x" * 1000)
    return path
'''

# The same through tqdm itself, as huggingface_hub creates its bars.
TQDM_HUB = r'''
import os
from tqdm import tqdm

def hf_hub_download(repo_id, filename, local_dir):
    with tqdm(total=1000, desc=filename, unit="B", unit_scale=True, disable=None) as bar:
        bar.update(1000)
    path = os.path.join(local_dir, filename)
    os.makedirs(local_dir, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(b"x" * 1000)
    return path
'''


class Progress(unittest.TestCase):
    """A download says how far along it is under kiln tui too, which reads
    its output from a file rather than a terminal. Before, huggingface_hub
    kept its bar to itself there, and a 30 GB download looked stalled."""

    def fetch(self, hub, name, local):
        """FETCH as fetch_unix and fetch_windows run it, with stdout and
        stderr going to a file. Returns (exit code, stdout, stderr)."""
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        fake = os.path.join(tmp, "fake")
        os.makedirs(os.path.join(fake, "huggingface_hub"))
        with open(os.path.join(fake, "huggingface_hub", "__init__.py"), "w") as fh:
            fh.write(hub)
        out, err = os.path.join(tmp, "out"), os.path.join(tmp, "err")
        env = dict(os.environ, PYTHONPATH=fake)
        env.pop("TQDM_MININTERVAL", None)
        with open(out, "w") as o, open(err, "w") as e:
            rc = subprocess.run([sys.executable, "-", "some/repo", name, local],
                                input=download.FETCH, universal_newlines=True,
                                cwd=tmp, env=env, stdout=o, stderr=e).returncode
        # newline="": text mode would read each CR as a line break.
        with open(out) as o, open(err, newline="") as e:
            return rc, o.read(), e.read()

    def test_the_bar_is_drawn_when_stderr_is_a_file(self):
        rc, out, err = self.fetch(FAKE_HUB, "w.gguf", "w.gguf")
        self.assertEqual(rc, 0, err)
        self.assertIn("\rw.gguf: 100%|##########|", err)
        self.assertIn("TQDM_MININTERVAL=1", out)
        self.assertIn("saved: %s" % os.path.join("models", "w.gguf"), out)

    def test_a_file_saved_under_another_name_still_moves_into_place(self):
        rc, out, err = self.fetch(FAKE_HUB, "mmproj-F16.gguf", "mmproj-gemma-4-F16.gguf")
        self.assertEqual(rc, 0, err)
        self.assertIn("mmproj-F16.gguf: 100%", err)
        self.assertIn("saved: %s (0.0 GB)" % os.path.join("models", "mmproj-gemma-4-F16.gguf"),
                      out)

    def test_tqdm_itself_draws_it(self):
        try:
            import tqdm  # noqa: F401
        except ImportError:
            self.skipTest("tqdm is not installed")
        rc, out, err = self.fetch(TQDM_HUB, "w.gguf", "w.gguf")
        self.assertEqual(rc, 0, err)
        self.assertIn("w.gguf: 100%", err)
        self.assertIn("\r", err)

    def test_windows_runs_the_same_fetch(self):
        runs = []

        def run(cmd, **kw):
            runs.append((cmd, kw))
            return mock.Mock(returncode=0)
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        cwd = os.getcwd()
        os.chdir(tmp)
        self.addCleanup(os.chdir, cwd)
        with mock.patch.object(download.subprocess, "run", run), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(download.fetch_windows("some/repo", "w.gguf"))
        self.assertEqual(runs, [([download.PY, "-", "some/repo", "w.gguf", "w.gguf"],
                                 {"input": download.FETCH, "universal_newlines": True})])


class Menu(unittest.TestCase):
    def test_the_build_menu_follows_launch_bat_and_the_registry(self):
        # Choice N is BUILDS[N-1] here and the Nth name in launch.bat.
        with open(os.path.join(ROOT, "scripts", "windows", "launch.bat"),
                  encoding="ascii", newline="") as fh:
            menu = fh.read()
        names = menu.split("for %%P in (", 1)[1].split(")", 1)[0].split()
        self.assertEqual(list(download.BUILDS), names)
        from kiln.core import hardware
        self.assertEqual(sorted(download.BUILDS), sorted(hardware.MODELS))
        # The first six are printed with the recommendation's mark, the
        # rest from BUILD_MENU.
        for n in range(7, len(names) + 1):
            self.assertIn("[%d] " % n, download.BUILD_MENU)
        self.assertNotIn("[%d] " % (len(names) + 1), download.BUILD_MENU)

    def test_a_quant_row_names_a_drafter_that_is_no_mtp_head(self):
        row = "Q4_K|15.7|983040|q4_k|q4_1|1|1"
        for draft, want in (("DFlash", "960K ctx, DFlash q4_k, vision q4_1"),
                            ("MTP", "960K ctx, MTP q4_k, vision q4_1")):
            with mock.patch.object(download, "lines", lambda *a: [row]), \
                    mock.patch.object(download, "ask", lambda prompt: ""), \
                    contextlib.redirect_stdout(io.StringIO()) as out:
                download.quant_menu("glimmer-30b", draft)
            self.assertIn(want, out.getvalue())


class Finish(unittest.TestCase):
    def test_windows_names_kiln_start_not_launch_bat(self):
        # launch.bat is in scripts\windows, not in the folder the user is
        # in. kiln start with no argument opens the same picker.
        def kv(*args):
            if args[0] == "--variant":
                return {"V_ID": "qwen4-35b", "V_LABEL": "Qwen4-35B-A3B",
                        "V_REPO": "unsloth/Qwen4", "V_PREFIX": "Qwen4"}
            return {}
        cwd = os.getcwd()
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        os.chdir(tmp)
        self.addCleanup(os.chdir, cwd)
        # Everything that would ask, install or fetch is stubbed.
        with mock.patch.dict(os.environ), \
                mock.patch.object(download, "kv", kv), \
                mock.patch.object(download, "lines", lambda *a: []), \
                mock.patch.object(download, "ask", lambda prompt: ""), \
                mock.patch.object(download, "build_too_old", lambda vid: False), \
                mock.patch.object(download, "quant_menu",
                                  lambda vid, draft: ([["Q4_K", "20"]], "1", "1")), \
                mock.patch.object(download, "space_ok", lambda gb: True), \
                mock.patch.object(download, "fetch_windows", lambda *a: True), \
                mock.patch.object(download.subprocess, "call", lambda *a, **k: 0), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            rc = download.windows("qwen4-35b")
        self.assertEqual(rc, 0, out.getvalue())
        self.assertIn("     kiln start            (picks between installed builds)",
                      out.getvalue())
        self.assertIn(" or  kiln start qwen4-35b", out.getvalue())
        self.assertNotIn("launch.bat", out.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=2)
