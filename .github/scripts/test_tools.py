#!/usr/bin/env python3
"""Tests for scripts/tools.py, the steps of kiln bench, quality and clean.

Each platform's results file is written as its script wrote it: on
Windows every line cmd echoed ends in a space and CRLF. clean deletes
only when DELETE is typed. The checks made before the server is stopped
say what is missing in each platform's words.
"""
import contextlib
import io
import os
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.dont_write_bytecode = True
import tools  # noqa: E402


class Sandbox(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        here = os.getcwd()
        self.addCleanup(os.chdir, here)
        os.chdir(tmp.name)

    def quiet(self, fn, *args, stdin=b""):
        out = io.StringIO()
        fake_in = mock.Mock(buffer=io.BytesIO(stdin))
        with contextlib.redirect_stdout(out), mock.patch.object(sys, "stdin", fake_in), \
                mock.patch.object(tools, "show"):
            got = fn(*args)
        return got, out.getvalue()


class Report(Sandbox):
    def test_windows_lines_end_in_a_space_as_cmd_wrote_them(self):
        for win, want in ((True, b"A \r\n \r\n"), (False, b"A\n\n")):
            with self.subTest(win=win):
                tools.Report("r.txt", win).put("A", "")
                with open("r.txt", "rb") as fh:
                    self.assertEqual(fh.read(), want)


class Checks(Sandbox):
    def test_a_missing_tool_is_named(self):
        for tool in ("bench", "quality"):
            for win, words in ((True, "Run: kiln update"), (False, "install script")):
                with self.subTest(tool=tool, win=win):
                    rc, out = self.quiet(getattr(tools, tool), win, True)
                    self.assertEqual(rc, 1, out)
                    self.assertIn(words, out)

    @unittest.skipIf(sys.platform == "win32", "the Unix check reads the execute bit")
    def test_quality_without_q8_0_says_how_to_get_it(self):
        os.makedirs("llama-bin")
        with open("llama-bin/llama-perplexity", "w") as fh:
            fh.write("#!/bin/sh\n")
        os.chmod("llama-bin/llama-perplexity", 0o755)
        rc, out = self.quiet(tools.quality, False, True)
        self.assertEqual(rc, 1, out)
        # VARIANT=base: a bare get is Qwen4 on a 32 GB NVIDIA card.
        self.assertIn("VARIANT=base QUANT=Q8_0 ./kiln.sh get", out)


@unittest.skipIf(sys.platform == "win32", "the Unix clean runs df and rm")
class CleanUnix(Sandbox):
    OLD = "models/Qwen3.6-27B-UD-Q4_K_XL.gguf"

    def old_file(self):
        os.makedirs("models")
        with open(self.OLD, "wb") as fh:
            fh.write(b"x")

    def test_nothing_to_reclaim(self):
        rc, out = self.quiet(tools.clean_unix)
        self.assertEqual(rc, 0, out)
        self.assertIn("Nothing to reclaim", out)

    def test_anything_but_delete_keeps_the_file(self):
        self.old_file()
        rc, out = self.quiet(tools.clean_unix, stdin=b"delete\n")
        self.assertEqual(rc, 0, out)
        self.assertIn("Cancelled", out)
        self.assertTrue(os.path.isfile(self.OLD))

    def test_delete_removes_it(self):
        self.old_file()
        rc, out = self.quiet(tools.clean_unix, stdin=b"DELETE\n")
        self.assertEqual(rc, 0, out)
        self.assertIn("[deleted] Qwen3.6-27B-UD-Q4_K_XL.gguf", out)
        self.assertFalse(os.path.exists(self.OLD))

    def test_end_of_input_stops_as_read_did(self):
        self.old_file()
        rc, out = self.quiet(tools.clean_unix, stdin=b"")
        self.assertEqual(rc, 1, out)
        self.assertTrue(os.path.isfile(self.OLD))


if __name__ == "__main__":
    unittest.main()
