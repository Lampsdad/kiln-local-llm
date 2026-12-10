#!/usr/bin/env python3
"""download.py's checks that run before anything is fetched, and what it
says once the download is done."""
import contextlib
import io
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import download  # noqa: E402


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

    def check(self, builds, rc=0, nt=False):
        """build_too_old for Qwen4 (b13005), with llama-bin's build read as
        each of builds in turn and kiln update exiting rc. Returns (result,
        the commands run, what was said)."""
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
        with mock.patch.object(download, "kv", kv), \
                mock.patch.object(download.os.path, "isfile", lambda p: True), \
                mock.patch.object(download.os, "name", "nt" if nt else "posix"), \
                mock.patch.object(download.subprocess, "call", call), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            got = download.build_too_old("qwen4-35b")
        return got, calls, out.getvalue()

    def test_an_old_build_is_upgraded_and_the_download_goes_on(self):
        got, calls, out = self.check([11355, 13050])
        self.assertFalse(got, out)
        self.assertEqual(calls, [(["bash", os.path.join(ROOT, "kiln.sh"), "update"],
                                  {"stdin": download.subprocess.DEVNULL})])
        self.assertIn("needs llama.cpp b13005 or newer, and this one is b11355", out)
        self.assertIn("kept in llama-bin-backup", out)
        self.assertIn("On to the download", out)
        self.assertNotIn("mv llama-bin", out)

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
                                  lambda vid: ([["Q4_K", "20"]], "1", "1")), \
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
