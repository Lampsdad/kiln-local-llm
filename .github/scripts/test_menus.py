#!/usr/bin/env python3
"""The model menus, and every other place that lists the models, against
the registry: a new model must reach all of them."""
import hermetic  # noqa: F401  (first: moves this to a private copy)
import contextlib
import io
import os
import re
import shutil
import subprocess
import sys
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True
os.environ["KILN_BACKEND"] = "cuda"
from kiln.core import board, config, menus  # noqa: E402
from kiln.core.models import DISK_ORDER, MODELS  # noqa: E402

NUMBERS = list(range(1, len(DISK_ORDER) + 1))


def read(*parts):
    with open(os.path.join(ROOT, *parts), encoding="utf-8") as fh:
        return fh.read()


def numbered(lines):
    """[(star, number, the rest)] of a menu's rows."""
    rows = [re.match(r" ( |\*| \*|  )? ?\[(\d+)\] (.*)", line) for line in lines]
    return [("*" in (m.group(1) or ""), int(m.group(2)), m.group(3)) for m in rows if m]


class Words(unittest.TestCase):
    def test_every_model_is_in_the_menus_once_and_in_order(self):
        self.assertEqual(sorted(DISK_ORDER), sorted(MODELS))
        self.assertEqual(sorted(menus.WORDS), sorted(DISK_ORDER))
        self.assertEqual([fid for g in menus.GROUPS for fid in g.ids], DISK_ORDER)
        for g in menus.GROUPS:
            # A note says "7 to 10", so what it is about is side by side.
            at = [DISK_ORDER.index(fid) for fid in g.noted]
            self.assertEqual(at, list(range(at[0], at[0] + len(at))))
            self.assertLessEqual(set(g.noted), set(g.ids))

    def test_a_group_needs_one_llama_cpp_build(self):
        # The menu names the first one's for them all.
        for g in menus.GROUPS:
            self.assertEqual(len({MODELS[fid]["min_build"] for fid in g.ids}), 1, g.ids)

    def test_cmd_can_print_it(self):
        lines = menus.start("base", "a card", {}, False) + menus.get("base")
        for line in lines:
            with self.subTest(line):
                self.assertTrue(line.isascii())
                self.assertLess(len(line), 80)
                self.assertNotRegex(line, "[!^%|]")

    def test_choices(self):
        self.assertEqual([menus.choice(str(n)) for n in NUMBERS], DISK_ORDER)
        for typed in ("", "0", str(len(NUMBERS) + 1), "x", None):
            self.assertIsNone(menus.choice(typed))
        self.assertEqual([menus.choices(DISK_ORDER[a:b]) for a, b in ((0, 1), (0, 2), (6, 10))],
                         ["1", "1 and 2", "7 to 10"])


class Menus(unittest.TestCase):
    def test_start(self):
        text = menus.start("9b", "12 GB", {"9b": "Q5_K_M"}, False)
        rows = numbered(text)
        self.assertEqual([(n, label) for _, n, label in rows],
                         [(n, MODELS[fid]["label"]) for n, fid in zip(NUMBERS, DISK_ORDER)])
        self.assertEqual([n for star, n, _ in rows if star], [5])
        for fid in DISK_ORDER:
            self.assertIn("       Cursor model name: " + MODELS[fid]["alias"], text)
        self.assertIn(" This machine: 12 GB", text)
        self.assertIn("       installed: Q5_K_M", text)
        self.assertIn("       not downloaded, ~20 GB + ~4 GB shared MTP/vision", text)
        self.assertIn("   * = fits this machine best", text)
        self.assertNotIn("Nothing downloaded", "\n".join(text))

    def test_start_on_a_machine_nothing_is_known_about(self):
        text = "\n".join(menus.start("", "", {}, True))
        self.assertNotIn("This machine", text)
        self.assertNotIn("*", text)
        self.assertNotIn("shared MTP", text)
        self.assertIn(" Nothing downloaded yet -- picking one will fetch it.", text)

    def test_get(self):
        text = menus.get("base")
        rows = numbered(text)
        self.assertEqual([n for _, n, _ in rows], NUMBERS)
        self.assertEqual([n for star, n, _ in rows if star], [3])
        for (_, _, said), fid in zip(rows, DISK_ORDER):
            self.assertRegex(said, r"^%s  +%s$" % (re.escape(MODELS[fid]["label"]),
                                                   re.escape(menus.WORDS[fid].get)))
        self.assertIn("  7 to 10 are Gemma 4, which kiln never picks on its own. Each has", text)
        self.assertIn("  an MTP head and vision, and needs llama.cpp b11059 or newer.", text)

    def picker(self, default=""):
        with mock.patch.object(board.hardware, "recommend_rows",
                               lambda args: [("REC_FAMILY", "9b"), ("TIER_LABEL", "12 GB")]), \
                mock.patch.object(config, "default_model", lambda: default), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(board.main(["board", "picker"]), 0)
        lines = [line.split("|", 1) for line in out.getvalue().splitlines()]
        self.assertEqual({kind for kind, _ in lines}, {"T", "V"})
        return ([said for kind, said in lines if kind == "T"],
                dict(said.split("=", 1) for kind, said in lines if kind == "V"))

    def test_what_launch_bat_reads(self):
        shown, values = self.picker("gemma-12b")
        self.assertEqual(shown, menus.start("9b", "12 GB", {}, False))
        self.assertEqual([values.pop("ID%d" % n) for n in NUMBERS], DISK_ORDER)
        self.assertEqual(values, {"COUNT": str(len(NUMBERS)), "REC_FAMILY": "9b",
                                  "DEFAULT_MODEL": "gemma-12b"})
        # One a newer kiln saved is not offered.
        self.assertEqual(self.picker("some-future-model")[1]["DEFAULT_MODEL"], "")


class EveryOtherList(unittest.TestCase):
    def test_launch_bat_without_python_keeps_the_numbers(self):
        bat = read("scripts", "windows", "launch.bat")
        for fid in ("base", "ablit"):
            n = DISK_ORDER.index(fid) + 1
            self.assertIn("echo    [%d] %s\n" % (n, MODELS[fid]["label"]), bat)
            self.assertIn('set "ID%d=%s"\n' % (n, fid), bat)

    @unittest.skipIf(sys.platform == "win32" or not shutil.which("bash"), "needs bash")
    def test_the_shell_reads_the_same_names(self):
        lib = os.path.join(ROOT, "scripts", "unix", "lib_python.sh")
        out = subprocess.run(["bash", "-c", '. "$1"; kiln_variants "$2"', "-", lib, ROOT],
                             stdout=subprocess.PIPE, universal_newlines=True, timeout=60)
        self.assertEqual(out.stdout, ", ".join(DISK_ORDER))

    def test_the_help_and_the_readme_name_every_model(self):
        # Written by hand, for they must print without Python.
        for path in (("kiln.sh",), ("scripts", "windows", "kiln.bat"), ("README.md",)):
            text = re.sub(r"%C_\w+%", " ", read(*path))
            if path != ("README.md",):
                text = text[text.index("Variants:"):]
            for fid in DISK_ORDER:
                with self.subTest(path=path[-1], model=fid):
                    self.assertRegex(text, r"(?<![\w-])%s(?![\w-])" % re.escape(fid))


if __name__ == "__main__":
    unittest.main(verbosity=2)
