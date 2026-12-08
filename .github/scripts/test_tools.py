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



class Remove(Sandbox):
    """kiln rm: lists what it would delete, asks unless --yes, and never
    deletes while the server may be serving the model."""
    BASE = "Qwen3.8-27B-UD-Q5_K_XL.gguf"
    ABLIT = "Huihui-Qwen3.8-27B-abliterated-UD-Q5_K_XL.gguf"
    HEAD = "mtp-Qwen3.8-27B-Q8_0.gguf"

    def setUp(self):
        Sandbox.setUp(self)
        os.makedirs("models")
        for name in (self.BASE, self.ABLIT, self.HEAD, "Modelfile"):
            with open(os.path.join("models", name), "wb") as fh:
                fh.write(b"x")
        self.why = ""
        patch = mock.patch.object(tools, "serving",
                                  lambda fam, win: self.why)
        patch.start()
        self.addCleanup(patch.stop)

    def left(self):
        return sorted(os.listdir("models"))

    def test_yes_deletes_the_model_and_keeps_what_another_uses(self):
        rc, out = self.quiet(tools.rm, False, ["base", "--yes"])
        self.assertEqual(rc, 0, out)
        self.assertIn("[deleted] " + self.BASE, out)
        self.assertIn("Kept: " + self.HEAD, out)
        self.assertIn("./kiln.sh get base", out)
        self.assertEqual(self.left(), sorted([self.ABLIT, self.HEAD,
                                              "Modelfile"]))
        # The last model using the head takes it along.
        rc, out = self.quiet(tools.rm, True, ["abliterated", "--yes"])
        self.assertEqual(rc, 0, out)
        self.assertIn("kiln get ablit", out)
        self.assertEqual(self.left(), ["Modelfile"])

    def test_asks_first_and_only_yes_deletes(self):
        rc, out = self.quiet(tools.rm, False, ["base"], stdin=b"n\n")
        self.assertEqual(rc, 0, out)
        self.assertIn("Cancelled", out)
        self.assertIn(self.BASE, self.left())
        rc, out = self.quiet(tools.rm, False, ["base"], stdin=b"y\n")
        self.assertEqual(rc, 0, out)
        self.assertNotIn(self.BASE, self.left())

    def test_no_one_to_answer_deletes_nothing(self):
        rc, out = self.quiet(tools.rm, False, ["base"], stdin=b"")
        self.assertEqual(rc, 1, out)
        self.assertIn("Nothing was deleted", out)
        self.assertIn(self.BASE, self.left())

    def test_the_server_can_say_no(self):
        self.why = "Qwen3.8-27B is being served."
        rc, out = self.quiet(tools.rm, False, ["base", "--yes"])
        self.assertEqual(rc, 1, out)
        self.assertIn("being served", out)
        self.assertEqual(len(self.left()), 4)

    def test_what_is_not_a_model_is_refused(self):
        for args in ([], ["--yes"], ["../models"], ["base", "ablit"]):
            with self.subTest(args):
                rc, out = self.quiet(tools.rm, False, args)
                self.assertEqual(rc, 1, out)
        self.assertEqual(len(self.left()), 4)
        rc, out = self.quiet(tools.rm, False, [])
        self.assertIn("On disk: base, ablit", out)

    def test_a_model_with_nothing_on_disk(self):
        rc, out = self.quiet(tools.rm, False, ["gemma-12b", "--yes"])
        self.assertEqual(rc, 0, out)
        self.assertIn("Nothing to delete", out)

    def test_a_part_1_that_will_not_go_keeps_the_rest(self):
        parts = ["Qwen4-35B-A3B-Q4_K-%05d-of-00003.gguf" % i
                 for i in (1, 2, 3)]
        for name in parts:
            with open(os.path.join("models", name), "wb") as fh:
                fh.write(b"x")
        real = os.remove

        def locked(path):
            if path.endswith(parts[0]):
                raise PermissionError(13, "in use")
            real(path)
        with mock.patch.object(tools.os, "remove", locked):
            rc, out = self.quiet(tools.rm, True, ["qwen4-35b", "--yes"])
        self.assertEqual(rc, 1, out)
        self.assertIn("[FAIL] %s: in use" % parts[0], out)
        # Still a model that starts, not two parts of one.
        for name in parts:
            self.assertIn(name, self.left())


class Serving(unittest.TestCase):
    """Whether kiln rm must leave a model alone, from the server itself."""
    FAM = {"label": "Qwen3.8-27B", "alias": "qwen3.8-27b"}

    def why(self, state, alias=""):
        import control
        facts = {"state": state, "alias": alias}
        with mock.patch.object(control, "server_facts",
                               lambda *a: facts):
            return tools.serving(self.FAM, False)

    def test_only_a_server_that_may_hold_the_files_stops_it(self):
        self.assertEqual(self.why("stopped"), "")
        self.assertEqual(self.why("foreign"), "")
        self.assertEqual(self.why("ready", "gemma-4-12b"), "")
        self.assertIn("being served", self.why("ready", "qwen3.8-27b"))
        self.assertIn("cannot tell", self.why("ready", ""))
        self.assertIn("loading", self.why("loading"))

if __name__ == "__main__":
    unittest.main()
