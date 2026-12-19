#!/usr/bin/env python3
"""Tests for kiln/core/tools.py, the steps of kiln clean, kiln rm and
kiln default.

clean deletes only when DELETE is typed. rm asks first, keeps what
another model on disk uses, and leaves a model being served alone.
kiln bench and kiln quality are kiln/features/sweep.py: test_sweep.py.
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
from kiln.core import config, tools  # noqa: E402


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
        with contextlib.redirect_stdout(out), mock.patch.object(sys, "stdin", fake_in):
            got = fn(*args)
        return got, out.getvalue()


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


class Default(Sandbox):
    """kiln default: says, sets and clears the model a start with none
    named runs. Its settings file is one of its own, never the
    checkout's."""
    BASE = "Qwen3.8-27B-UD-Q5_K_XL.gguf"
    SMALL = "Qwen3.8-9B-Q8_0.gguf"

    def setUp(self):
        Sandbox.setUp(self)
        os.makedirs("models")
        for name in (self.BASE, self.SMALL):
            open(os.path.join("models", name), "wb").close()
        self.path = os.path.join(os.getcwd(), ".kiln", "config.json")
        patch = mock.patch.object(config, "PATH", self.path)
        patch.start()
        self.addCleanup(patch.stop)

    def default(self, *args, win=False):
        rc, out = self.quiet(tools.default, win, list(args))
        return rc, out.split("\n")

    def test_with_none_set_it_says_what_starts(self):
        self.assertEqual(self.default(), (0, [
            "", " No default model is set.",
            " ./kiln.sh start runs the first model on disk in kiln's own "
            "order: Qwen3.8-27B (base).",
            " Set one with: ./kiln.sh default VARIANT", "", ""]))
        self.assertFalse(os.path.exists(self.path))

    def test_setting_one_says_so_and_saves_it(self):
        self.assertEqual(self.default("9b"), (0, [
            "", " Default model: Qwen3.8-9B distill (9b)",
            " ./kiln.sh start runs it when you name no model.", "", ""]))
        self.assertEqual(config.default_model(), "9b")
        rc, out = self.default(win=True)
        self.assertEqual(rc, 0)
        self.assertEqual(out[1:4], [
            " Default model: Qwen3.8-9B distill (9b)",
            " kiln start runs it when you name no model.",
            " Change it with: kiln default VARIANT   (none: back to kiln's "
            "own order)"])

    def test_an_older_name_for_a_model_is_taken(self):
        self.assertEqual(self.default("stock")[0], 0)
        self.assertEqual(config.default_model(), "base")

    def test_one_that_is_not_downloaded_is_saved_and_says_what_runs(self):
        rc, out = self.default("gemma-12b")
        self.assertEqual((rc, out[1:4]), (0, [
            " Default model: Gemma 4 12B (gemma-12b)",
            " It is not downloaded. Get it with: ./kiln.sh get gemma-12b",
            " Until then, ./kiln.sh start runs Qwen3.8-27B (base)."]))
        self.assertEqual(config.default_model(), "gemma-12b")

    def test_a_name_that_is_not_a_model_changes_nothing(self):
        self.default("9b")
        rc, out = self.default("nosuchmodel")
        self.assertEqual(rc, 1)
        self.assertIn("kiln: unknown variant 'nosuchmodel' (use ", out[0])
        self.assertTrue(out[0].endswith(", or none)"), out[0])
        self.assertEqual(self.default("9b", "base"),
                         (1, ["usage: ./kiln.sh default [VARIANT|none]", ""]))
        self.assertEqual(config.default_model(), "9b")

    def test_none_goes_back_to_kilns_own_order(self):
        config.set_enabled("tunnel", False)
        self.default("9b")
        self.assertEqual(self.default("none"), (0, [
            "", " No default model now.",
            " ./kiln.sh start runs the first model on disk in kiln's own "
            "order: Qwen3.8-27B (base).", "", ""]))
        self.assertEqual(config.default_model(), "")
        self.assertFalse(config.enabled("tunnel"))

    def test_a_saved_name_this_kiln_does_not_know_is_said(self):
        config.set_default_model("some-future-model")
        rc, out = self.default()
        self.assertEqual((rc, out[1]), (
            0, " The saved default, 'some-future-model', is not a model "
               "this kiln knows, so it is not used."))

    def test_the_menu_is_told_the_default_and_nothing_else(self):
        self.assertEqual(self.default("--kv"), (0, [""]))
        self.default("9b")
        self.assertEqual(self.default("--kv"), (0, ["DEFAULT_MODEL=9b", ""]))
        config.set_default_model("some-future-model")
        self.assertEqual(self.default("--kv"), (0, [""]))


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
