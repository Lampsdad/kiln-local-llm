#!/usr/bin/env python3
"""Tests for kiln/core/tools.py, the steps of kiln bench, quality and clean.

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
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True
from kiln.core import tools  # noqa: E402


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
        self.assertIn("Qwen3.8-27B", out)
        self.assertIn("run ./kiln.sh quality again", out)


def make(path, mode=0o644):
    os.makedirs("llama-bin", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    with open(path, "w") as fh:
        fh.write("#!/bin/sh\n")
    os.chmod(path, mode)


class Bench(Sandbox):
    """kiln bench measures Qwen3.8-27B only, so check, which runs before
    the server is stopped, refuses without it and names the download
    that gets it."""
    def setUp(self):
        Sandbox.setUp(self)
        self.root = os.getcwd()

    # Each platform's spelling of the paths, in a folder of its own: on
    # Windows both spellings reach the same file.
    def platform_dir(self, win):
        os.chdir(self.root)
        os.mkdir("win" if win else "unix")
        os.chdir("win" if win else "unix")
        make(r"llama-bin\llama-bench.exe" if win else "llama-bin/llama-bench", 0o755)

    def weights(self, win, quant):
        make(tools.paths(win)[0](tools.QWEN % quant))

    def test_check_needs_the_27b_weights(self):
        for win, kiln in ((True, "kiln"), (False, "./kiln.sh")):
            with self.subTest(win=win):
                self.platform_dir(win)
                # Qwen4's weights are what a bare kiln get brings on 32 GB.
                make(os.path.join("models", "Qwen4-35B-A3B-Q4_K.gguf"))
                rc, out = self.quiet(tools.bench, win, True)
                self.assertEqual(rc, 1, out)
                self.assertIn("measures Qwen3.8-27B", out)
                self.assertIn("   %s get base\n" % kiln, out)
                # Any quant kiln get base picks will do: UD-IQ4_XS is the
                # 24 GB card's, outside the quants bench used to look for.
                self.weights(win, "UD-IQ4_XS")
                rc, out = self.quiet(tools.bench, win, True)
                self.assertEqual(rc, 0, out)
                self.assertEqual(out, "")

    def test_the_windows_report_names_this_machine(self):
        self.platform_dir(True)
        self.weights(True, "UD-IQ4_XS")
        runs = []

        def captured(cmd, **kw):
            if cmd[0] == "nvidia-smi":
                return b"NVIDIA GeForce RTX 4090, 24564 MiB\r\n"
            return b"build: 13019 (abc1234) with MSVC\r\n"

        def call(cmd, **kw):
            runs.append(cmd)
            return 0
        with mock.patch.object(tools, "captured", captured), \
                mock.patch.object(tools, "call", call), \
                mock.patch.object(tools.shutil, "which", lambda tool: "nvidia-smi"):
            rc, out = self.quiet(tools.bench, True, False)
        self.assertEqual(rc, 0, out)
        with open("benchmark_results.txt", "rb") as fh:
            text = fh.read()
        self.assertNotIn(b"RTX 5090", text)
        self.assertNotIn(b"Ryzen", text)
        self.assertIn(b" GPU: NVIDIA GeForce RTX 4090, 24564 MiB \r\n", text)
        self.assertIn(b" llama.cpp: build: 13019", text)
        self.assertIn(b" Host: ", text)
        model = tools.paths(True)[0](tools.QWEN % "UD-IQ4_XS")
        self.assertIn(b" Primary model: " + model.encode(), text)
        # Section A compares the quant B-D run on, as well.
        self.assertEqual(runs[0][2], model)
        self.assertNotIn(b"quality.bat", text)
        self.assertIn(b"kiln quality", text)
        self.assertIn(b"kiln start base --no-mtp", text)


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
        from kiln.core import control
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
