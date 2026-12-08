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
