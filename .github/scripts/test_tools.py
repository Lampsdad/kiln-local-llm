#!/usr/bin/env python3
"""Tests for kiln/core/tools.py, the steps of kiln clean, kiln rm,
kiln default and kiln slots.

clean deletes only when DELETE is typed. rm asks first, keeps what
another model on disk uses, and leaves a model being served alone.
kiln bench and kiln quality are kiln/features/sweep.py: test_sweep.py.
"""
import hermetic  # noqa: F401  (first: moves this to a private copy)
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True
from kiln.core import config, hardware, plan, tools  # noqa: E402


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


class Clean(Sandbox):
    OLD = "models/Qwen3.6-27B-UD-Q4_K_XL.gguf"

    def old_file(self):
        os.makedirs("models")
        with open(self.OLD, "wb") as fh:
            fh.write(b"x")

    def clean(self, win, typed):
        """Unix reads sys.stdin, Windows asks as set /p did (ask)."""
        with mock.patch.object(tools, "ask", lambda prompt: typed.strip()), \
                mock.patch.dict(os.environ):
            os.environ.pop("CONFIRM", None)
            return self.quiet(tools.clean, win, "C:", stdin=typed.encode())

    def test_nothing_to_reclaim(self):
        for win in (False, True):
            rc, out = self.clean(win, "")
            self.assertEqual(rc, 0, out)
            self.assertTrue(out.endswith("files are present.\n" + "\n" * win), out)

    def test_the_free_space_is_that_of_the_disk_models_is_on(self):
        os.makedirs("models", exist_ok=True)
        asked = []
        with mock.patch.object(tools.shutil, "disk_usage",
                               lambda p: asked.append(p) or mock.Mock(free=1 << 30)):
            self.quiet(tools.clean, False)
        self.assertEqual(set(asked), {"models"})

    def test_anything_but_delete_keeps_the_file(self):
        self.old_file()
        for win, typed in ((False, "delete\n"), (False, "no\n"), (True, "no\n"),
                           (True, "\n")):
            rc, out = self.clean(win, typed)
            self.assertEqual(rc, 0, out)
            self.assertIn("Cancelled", out)
            self.assertTrue(os.path.isfile(self.OLD))

    def test_delete_removes_it_and_empties_the_log(self):
        for win, typed in ((False, "DELETE\n"), (True, "delete\n")):
            with self.subTest(win=win):
                self.old_file()
                with open("server.log", "w") as fh:
                    fh.write("x" * 3 * 1024 * 1024)
                rc, out = self.clean(win, typed)
                self.assertEqual(rc, 0, out)
                # Each platform's own words and number formats.
                self.assertIn(
                    "   [1] Qwen3.6-27B-UD-Q4_K_XL.gguf  --  0 GB" if win else
                    "    [1] Qwen3.6-27B-UD-Q4_K_XL.gguf  --  0.0 GB", out)
                self.assertIn("   server.log  (3 MB, runaway" if win else
                              "    server.log  (0.0 GB, runaway", out)
                self.assertIn(" Free space on C: : " if win else
                              " Free space here: ", out)
                self.assertIn(" Next: kiln get\n" if win else
                              " Next: ./kiln.sh get\n", out)
                self.assertIn("[deleted] Qwen3.6-27B-UD-Q4_K_XL.gguf", out)
                self.assertFalse(os.path.exists(self.OLD))
                self.assertEqual(os.path.getsize("server.log"), 0)
                os.rmdir("models")

    def test_end_of_input_stops_as_read_did(self):
        self.old_file()
        rc, out = self.clean(False, "")
        self.assertEqual(rc, 1, out)
        self.assertTrue(os.path.isfile(self.OLD))


class RemoveSandbox(Sandbox):
    """A models folder with two builds of one model, which share an MTP
    head, and a file that is not a model."""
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


class Remove(RemoveSandbox):
    """kiln rm: lists what it would delete, asks unless --yes, and never
    deletes while the server may be serving the model."""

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

    def test_a_preview_works_while_the_model_is_served(self):
        self.why = "Qwen3.8-27B is being served."
        rc, out = self.quiet(tools.rm, False, ["base", "--dry-run"])
        self.assertEqual(rc, 0, out)
        self.assertIn(self.BASE, out)
        self.assertIn("Preview only", out)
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


class RemoveHardLinks(RemoveSandbox):
    """A model hard-linked into models is only deleted, and its space
    freed, once its other names go too. Looks only in the sandbox."""

    def setUp(self):
        RemoveSandbox.setUp(self)
        self.here = os.path.realpath(os.getcwd())
        os.makedirs("scratch")
        self.copy = os.path.join(self.here, "scratch", "copy.gguf")
        os.link(os.path.join("models", self.BASE), self.copy)
        patch = mock.patch.object(tools.links, "search_roots",
                                  lambda paths: [self.here])
        patch.start()
        self.addCleanup(patch.stop)

    def test_its_other_names_are_listed_and_go_with_it(self):
        rc, out = self.quiet(tools.rm, False, ["base"], stdin=b"y\n")
        self.assertEqual(rc, 0, out)
        self.assertIn("Their other names, deleted with them", out)
        self.assertIn("[deleted] " + self.copy, out)
        self.assertFalse(os.path.exists(self.copy))
        self.assertNotIn(self.BASE, self.left())

    def test_no_leaves_every_name(self):
        rc, out = self.quiet(tools.rm, False, ["base"], stdin=b"n\n")
        self.assertEqual(rc, 0, out)
        self.assertIn(self.copy, out)
        self.assertTrue(os.path.exists(self.copy))
        self.assertIn(self.BASE, self.left())

    def test_a_name_it_cannot_find_is_said(self):
        with mock.patch.object(tools.links, "search_roots",
                               lambda paths: [os.path.join(self.here,
                                                           "models")]):
            rc, out = self.quiet(tools.rm, False, ["base"], stdin=b"y\n")
        if sys.platform == "win32":     # Windows lists every name
            self.assertFalse(os.path.exists(self.copy))
            return
        self.assertIn("1 other name was not found, and keeps its space "
                      "in use: this frees 0.0 GB.", out)
        # Said again at the end, and not a success: the space is not free.
        self.assertEqual(rc, 1, out)
        self.assertIn("1 other name of these files is still on disk, so "
                      "0.0 GB stays in use.", out)
        self.assertNotIn("To get it back", out)
        self.assertTrue(os.path.exists(self.copy))

    def test_another_models_file_that_is_the_same_file_is_kept(self):
        os.remove(os.path.join("models", self.ABLIT))
        os.link(os.path.join("models", self.BASE),
                os.path.join("models", self.ABLIT))
        rc, out = self.quiet(tools.rm, False, ["base"], stdin=b"y\n")
        self.assertEqual(rc, 0, out)
        self.assertIn("another name of the same file, in models", out)
        self.assertIn(self.ABLIT, self.left())
        self.assertFalse(os.path.exists(self.copy))

    def test_preview_lists_other_names_without_asking_or_deleting(self):
        for args, expected in [(["base", "--dry-run"], 0),
                               (["base", "--yes", "--dry-run"], 1)]:
            rc, out = self.quiet(tools.rm, False, args, stdin=b"y\n")
            self.assertEqual(rc, expected, out)
            if not rc:
                self.assertIn(self.copy, out)
                self.assertIn("Preview only", out)
            self.assertNotIn("Delete them?", out)
            self.assertIn(self.BASE, self.left())
            self.assertTrue(os.path.exists(self.copy))

    def test_yes_alone_keeps_the_discovery_path_for_a_retry(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("KILN_RM_LINKS", None)
            rc, out = self.quiet(tools.rm, False, ["base", "--yes"])
        self.assertEqual(rc, 1, out)
        self.assertIn("Nothing was deleted", out)
        self.assertIn("./kiln.sh rm base", out)
        self.assertIn(self.BASE, self.left())
        self.assertTrue(os.path.exists(self.copy))
        rc, out = self.quiet(tools.rm, False, ["base"], stdin=b"y\n")
        self.assertEqual(rc, 0, out)
        self.assertFalse(os.path.exists(self.copy))

    def test_yes_does_not_block_a_link_to_another_installed_model(self):
        os.remove(self.copy)
        other = os.path.join("models", self.ABLIT)
        os.remove(other)
        os.link(os.path.join("models", self.BASE), other)
        rc, out = self.quiet(tools.rm, False, ["base", "--yes"])
        self.assertEqual(rc, 0, out)
        self.assertIn(self.ABLIT, self.left())
        self.assertNotIn(self.BASE, self.left())

    def test_a_damaged_review_list_keeps_the_discovery_path(self):
        for raw in ("", "{}", "[1]"):
            with mock.patch.dict(os.environ, {"KILN_RM_LINKS": raw}):
                rc, out = self.quiet(tools.rm, False, ["base", "--yes"])
            self.assertEqual(rc, 1, out)
            self.assertIn("Nothing was deleted", out)
            self.assertIn(self.BASE, self.left())
            self.assertTrue(os.path.exists(self.copy))

    def test_the_app_looked_and_found_none_to_give(self):
        # Its dialog said why; kiln rm only says what is left.
        with mock.patch.dict(os.environ, {"KILN_RM_LINKS": "[]"}):
            rc, out = self.quiet(tools.rm, False, ["base", "--yes"])
        self.assertEqual(rc, 1, out)
        self.assertNotIn("Without --yes", out)
        self.assertIn("1 other name of these files is still on disk", out)

    def test_a_name_it_was_not_given_is_said_at_the_end(self):
        second = os.path.join(self.here, "scratch", "second.gguf")
        os.link(self.copy, second)
        with mock.patch.dict(os.environ,
                             {"KILN_RM_LINKS": json.dumps([self.copy])}):
            rc, out = self.quiet(tools.rm, False, ["base", "--yes"])
        self.assertEqual(rc, 1, out)
        self.assertIn("[deleted] " + self.copy, out)
        self.assertIn("1 other name of these files is still on disk", out)
        self.assertTrue(os.path.exists(second))

    def test_yes_deletes_exactly_the_names_it_is_given(self):
        other = os.path.join(self.here, "scratch", "not-the-same.gguf")
        with open(other, "wb") as fh:
            fh.write(b"x")
        ablit = os.path.join(self.here, "models", self.ABLIT)
        given = [self.copy, other, ablit]
        with mock.patch.dict(os.environ,
                             {"KILN_RM_LINKS": json.dumps(given)}):
            rc, out = self.quiet(tools.rm, False, ["base", "--yes"])
        # Every name of the model's file is gone: its space is free.
        self.assertEqual(rc, 0, out)
        self.assertIn("[deleted] " + self.copy, out)
        self.assertFalse(os.path.exists(self.copy))
        # Not one of the model's files, or kiln's own folder: kept.
        self.assertIn("[kept] %s: no longer one of these files" % other, out)
        self.assertTrue(os.path.exists(other))
        self.assertIn("[kept] %s: in models" % ablit, out)
        self.assertIn(self.ABLIT, self.left())
        self.assertNotIn("still on disk", out)

    def test_a_name_that_will_not_go_is_said(self):
        real = os.remove

        def locked(path):
            if path == self.copy:
                raise PermissionError(13, "Permission denied")
            real(path)
        with mock.patch.object(tools.os, "remove", locked):
            rc, out = self.quiet(tools.rm, False, ["base"], stdin=b"y\n")
        self.assertEqual(rc, 1, out)
        self.assertIn("[FAIL] %s: Permission denied" % self.copy, out)
        self.assertIn("1 other name of these files is still on disk", out)
        self.assertNotIn(self.BASE, self.left())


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
            with open(os.path.join("models", name), "wb") as fh:
                fh.write(b"x")
        self.path = os.path.join(os.getcwd(), ".kiln", "config.json")
        patch = mock.patch.object(config, "PATH", self.path)
        patch.start()
        self.addCleanup(patch.stop)

    def default(self, *args, win=False):
        rc, out = self.quiet(tools.default, win, list(args))
        return rc, out.split("\n")

    def test_a_setting_that_cannot_be_saved_says_so(self):
        for tool, value in (("default", "9b"), ("slots", "2")):
            err = io.StringIO()
            with self.subTest(tool), mock.patch.object(
                    config.tempfile, "mkstemp",
                    side_effect=PermissionError(13, "Permission denied")), \
                    contextlib.redirect_stderr(err), \
                    mock.patch.object(tools.sys, "stdout", mock.Mock()):
                self.assertEqual(tools.main(["tools", tool, "unix", value]), 1)
            self.assertRegex(err.getvalue(), r"\Akiln: could not save .*config\.json: "
                                             r"Permission denied\n\Z")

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
        self.assertEqual(config.load()["features"], {"tunnel": False})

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


def name_of(path):
    return os.path.basename(path)


class Slots(Sandbox):
    """kiln slots: says and sets how many conversations the server runs
    at once, and what kiln suggests for the window the model a bare
    start runs opens on this card. Its settings file, its models folder
    and its card are its own."""
    QWEN4 = "Qwen4-35B-A3B-Q4_K-00001-of-00003.gguf"
    CARD = 32607

    def setUp(self):
        Sandbox.setUp(self)
        self.models = os.path.join(os.getcwd(), "models")
        os.makedirs(self.models)
        self.path = os.path.join(os.getcwd(), ".kiln", "config.json")
        self.vram = self.CARD
        self.sizes = {}
        for p in (mock.patch.object(config, "PATH", self.path),
                  mock.patch.object(plan, "MODELS_DIR", self.models),
                  mock.patch.object(hardware, "detect_gpu",
                                    lambda: (self.vram, "a card", "nvidia")),
                  mock.patch.object(hardware, "weights_bytes",
                                    lambda path, disk=None: self.sizes[name_of(path)]),
                  mock.patch.dict(os.environ)):
            p.start()
            self.addCleanup(p.stop)
        os.environ.pop("KILN_SLOTS", None)

    def have(self, fam_id, quant):
        """Put that quant of fam_id in models/, one byte but counted at its
        own size, and say the window it opens with n slots (n=1: the
        whole one)."""
        fam = hardware.MODELS[fam_id]
        for name in hardware.weights_files(fam, quant):
            with open(os.path.join(self.models, name), "wb") as fh:
                fh.write(b"x")
        self.sizes[name_of(plan.on_disk(fam_id)[0])] = dict(
            fam["quants"])[quant]

        def window(n=1):
            return plan.planned_ctx(fam_id, plan.on_disk(fam_id),
                                    self.vram, n)
        return window

    def slots(self, *args, win=False):
        rc, out = self.quiet(tools.slots, win, list(args))
        return rc, out.split("\n")

    def test_with_nothing_downloaded_it_says_only_the_setting(self):
        self.assertEqual(self.slots(), (0, [
            "", " Slots: 1. The server runs one conversation at a time: "
            "an agent",
            " and its subagents take turns.",
            " Change it with: ./kiln.sh slots N   (1 to 8; the next start "
            "uses it)", "", ""]))
        self.assertFalse(os.path.exists(self.path))

    def test_it_suggests_what_the_window_has_room_for(self):
        window = self.have("qwen4-35b", "Q4_K")
        whole = window()
        self.assertEqual(hardware.slots_for(whole), 4)
        rc, out = self.slots()
        self.assertEqual(rc, 0)
        self.assertEqual(out[3:5], [
            " Qwen4-35B-A3B opens a %dK window here, with room for 4: "
            "the main" % (whole // 1024),
            " conversation and 3 subagents at once. Set it with: "
            "./kiln.sh slots 4"])
        self.assertFalse(os.path.exists(self.path))

    def test_setting_it_saves_it_and_says_what_a_client_is_told(self):
        window = self.have("qwen4-35b", "Q4_K")
        told = hardware.session_ctx(window(4), 4)
        self.assertLess(window(4), window())
        self.assertEqual(self.slots("4", win=True), (0, [
            "", " Slots: 4. The server runs up to 4 conversations at "
            "once, in",
            " one shared window: the main one and up to 3 subagents.",
            " Qwen4-35B-A3B opens a %dK window here with one slot; kiln suggests 4 for "
            "that." % (window() // 1024),
            " With 4 slots the shared window is %dK. A client gets %dK for one "
            "conversation." % (window(4) // 1024, told // 1024),
            " The next start uses it: kiln start", "", ""]))
        self.assertEqual(config.slots(), 4)
        rc, out = self.slots("2")
        self.assertEqual(out[2], " one shared window: the main one and up "
                                 "to 1 subagent.")
        # Room for more than was set: it says so, and what two tell.
        self.assertIn("with room for 4: the main", out[3])
        self.assertIn("shared window is %dK" % (window(2) // 1024), out[5])
        self.assertIn("gets %dK" % (hardware.session_ctx(window(2), 2) // 1024), out[5])
        self.assertEqual(config.slots(), 2)

    def test_one_takes_the_setting_out(self):
        config.set_enabled("tunnel", False)
        self.slots("4")
        rc, out = self.slots("1")
        self.assertEqual((rc, out[1], out[-3]), (
            0, " Slots: 1. The server runs one conversation at a time: "
               "an agent",
            " The next start uses it: ./kiln.sh start"))
        self.assertEqual(config.slots(), 1)
        self.assertEqual(config.read(), {"features": {"tunnel": False}})

    def test_a_window_with_room_for_fewer_starts_with_fewer(self):
        # A 12 GB card: the window is too small to share. The setting
        # is kept, for a model with a larger one.
        self.vram = 12288
        window = self.have("9b", "Q5_K_M")
        whole = window()
        self.assertEqual(hardware.slots_for(whole), 1, whole)
        self.assertEqual(self.slots("4"), (0, [
            "", " Slots: 4. The server runs up to 4 conversations at "
            "once, in",
            " one shared window: the main one and up to 3 subagents.",
            " Qwen3.8-9B distill opens a %dK window here, with room for "
            "1, so it" % (whole // 1024),
            " starts with 1. A model with a larger window gets more.",
            " The next start uses it: ./kiln.sh start", "", ""]))
        self.assertEqual(config.slots(), 4)
        # Room for two of the four: a client is told what two leave.
        self.vram = 12288
        os.remove(os.path.join(self.models, "Qwen3.8-9B-Q5_K_M.gguf"))
        window = self.have("9b", "Q4_K_M")
        self.assertEqual(hardware.slots_for(window()), 2)
        rc, out = self.slots()
        self.assertEqual(out[3:6], [
            " Qwen3.8-9B distill opens a %dK window here with one slot, with room for "
            "2, so it" % (window() // 1024),
            " starts with 2. A model with a larger window gets more.",
            " With 2 slots the shared window is %dK. A client gets %dK for one "
            "conversation." % (window(2) // 1024, hardware.session_ctx(window(2), 2) // 1024)])

    def test_the_default_model_is_the_one_it_sizes_for(self):
        self.have("qwen4-35b", "Q4_K")
        small = self.have("9b", "Q5_K_M")
        config.set_default_model("9b")
        self.assertIn(" Qwen3.8-9B distill opens a %dK window here"
                      % (small() // 1024), self.slots()[1][3])

    def test_a_card_that_cannot_be_read_says_only_the_setting(self):
        self.have("qwen4-35b", "Q4_K")
        self.vram = 0
        self.assertEqual(len(self.slots()[1]), 6)
        self.assertEqual(len(self.slots("4")[1]), 6)

    def test_what_is_not_a_count_changes_nothing(self):
        self.slots("2")
        for bad in ("0", "9", "-1", "2.5", "many", ""):
            with self.subTest(bad=bad):
                self.assertEqual(self.slots(bad), (1, [
                    "kiln: slots takes a whole number from 1 to 8, not "
                    "'%s'" % bad, ""]))
        self.assertEqual(self.slots("2", "3"),
                         (1, ["usage: ./kiln.sh slots [N]", ""]))
        self.assertEqual(config.slots(), 2)

    def test_the_tool_is_reached_by_its_name(self):
        with mock.patch.object(tools, "slots", return_value=7) as verb, \
                mock.patch.object(sys.stdout, "reconfigure", create=True):
            self.assertEqual(tools.main(["tools.py", "slots", "windows",
                                         "4"]), 7)
        verb.assert_called_once_with(True, ["4"])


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
