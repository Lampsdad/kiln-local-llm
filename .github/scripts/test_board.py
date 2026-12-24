#!/usr/bin/env python3
"""Tests for kiln/core/board.py, the status board behind `kiln status` on
both platforms, and for the short one the shell prints without Python.

What is worth pinning down: the two wordings, since each of them is what
that platform's users have always read; that a short key is not shown;
that a file of no bytes is called one and not a model; and that the board
starts nvidia-smi and llama-server no more often than it needs.

The wording runs in-process on either platform, on made-up facts. The
launches are counted through kiln.sh, with stubs in a copy of the
checkout.
"""
import hermetic  # noqa: F401  (first: moves this to a private copy)
import argparse
import contextlib
import io
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True
from kiln.core import board, hardware  # noqa: E402

KEY = "0123456789abcdef0123456789abcdef"
Q9 = "Qwen3.8-9B-Q8_0.gguf"


class InProcess(unittest.TestCase):
    """The board on an empty checkout, with every fact given."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        self.models = os.path.join(tmp.name, "models")
        os.mkdir(self.models)
        self.facts = dict(there=True, port=8080, build=14000, mtp=True, server="stopped",
                          gpus=(["Fake GPU, 32606 MiB"], True), kiln=("1.4.1", ""),
                          rec={"TIER_LABEL": "32 GB", "REC_FAMILY": "9b",
                               "REC_QUANT": "Q8_0", "REC_CTX": 131072,
                               "REC_TOTAL_GB": "9"})
        for name, new in (("ROOT", self.root), ("MODELS", self.models),
                          ("facts", lambda plat: argparse.Namespace(**self.facts)),
                          ("disk_free", lambda *a: "9 GB  on X:")):
            self.patch(mock.patch.object(board, name, new))
        self.patch(mock.patch.object(board.features, "is_on", lambda name: False))
        self.patch(mock.patch.object(board.features, "next_lines", lambda front: []))

    def patch(self, p):
        p.start()
        self.addCleanup(p.stop)

    def put(self, name, data=b"GGUF"):
        path = os.path.join(self.root, *name.split("/"))
        with open(path, "wb") as fh:
            fh.write(data)

    def board(self, which):
        lines = board.windows(False) if which == "windows" else board.unix("linux")
        return "\n".join(lines)

    def both(self):
        return {which: self.board(which) for which in ("unix", "windows")}


class Wording(InProcess):
    def test_the_unix_board(self):
        self.put("models/" + Q9)
        self.put("api_key.txt", KEY.encode())
        self.assertEqual(self.board("unix").split("\n"), [
            " " + "-" * 60,
            "  kiln           1.4.1",
            "  llama.cpp      installed  build 14000",
            "  MTP support    available",
            "  GPU            Fake GPU, 32606 MiB",
            "  profile        32 GB  runs 9b Q8_0 at 128K ctx",
            " " + "-" * 60,
            "   9B distill    " + Q9,
            " " + "-" * 60,
            "  server         stopped",
            "  API key        012345...cdef   ./kiln.sh key show",
            " " + "-" * 60,
            "",
            " Next:  ./kiln.sh start    start a model",
            ""])

    def test_the_windows_board(self):
        self.put("models/" + Q9)
        self.put("api_key.txt", KEY.encode())
        self.assertEqual(self.board("windows").split("\n"), [
            " " + "-" * 60,
            "  kiln           1.4.1",
            "  llama.cpp      installed  build 14000",
            "  MTP support    available",
            "  GPU            Fake GPU, 32606 MiB",
            "  profile        32 GB  runs 9b Q8_0 at 128K ctx",
            "  disk free      9 GB  on X:",
            " " + "-" * 60,
            "  Qwen4-35B-A3B  not downloaded",
            "  Qwen3.8-27B    not downloaded",
            "   abliterated   not downloaded",
            "   9B distill    Q8_0",
            "   4B distill    not downloaded",
            "  shared files   no MTP head   no vision",
            " " + "-" * 60,
            "  server         stopped",
            "  API key        012345...cdef   kiln key show",
            " " + "-" * 60,
            "",
            " Next:  kiln start    start a model",
            ""])

    def test_a_slow_nvidia_smi_is_not_a_missing_one(self):
        for gpus, says in ((None, "nvidia-smi not found"),
                           (([], False), "nvidia-smi did not answer")):
            self.facts["gpus"] = gpus
            self.assertIn(says, self.board("windows"))
        self.assertIn("  GPU            nvidia-smi did not answer\n", self.board("unix"))

    def test_a_driver_that_is_down_is_not_a_card(self):
        # nvidia-smi says so on stdout, and exits 9.
        error = ("NVIDIA-SMI has failed because it couldn't communicate with "
                 "the NVIDIA driver.\n")
        for said, code, want in (
                (error, 9, []), ("Fake GPU, 32606 MiB\n" + error, 9, ["Fake GPU, 32606 MiB"]),
                # A card that shares the system's memory has no size of its own.
                ("NVIDIA GH200, [N/A]\n", 0, ["NVIDIA GH200, [N/A]"])):
            with self.subTest(said=said), \
                    mock.patch.object(board.shutil, "which", lambda name: name), \
                    mock.patch.object(board.control, "run", lambda *a, **kw:
                                      subprocess.CompletedProcess(a, code, said, "")):
                self.assertEqual(board.gpu_lines(), (want, not code))

    def test_a_gpu_nobody_can_read_is_not_a_small_one(self):
        with mock.patch.object(hardware, "detect_gpu", lambda: (0, "", "unknown")):
            self.facts.update(gpus=([], False), rec=board.recommended(([], False)))
        for out in self.both().values():
            self.assertIn("  profile        GPU memory not readable\n", out)
        self.facts["rec"] = {"TIER_LABEL": "under 8 GB", "REC_REASON": "does-not-fit"}
        for out in self.both().values():
            self.assertIn("  profile        under 8 GB  nothing here fits\n", out)

    def test_a_model_still_loading_is_not_running_yet(self):
        self.put("models/" + Q9)
        self.facts.update(server="loading")
        self.assertIn("  server         loading\n", self.board("unix"))
        self.assertIn("  server         loading  port 8080\n", self.board("windows"))
        with mock.patch.object(board, "next_hint", side_effect=AssertionError):
            for out in self.both().values():
                self.assertIn("still loading", out)
                self.assertNotIn("Next:", out)

    def test_colour_changes_nothing_but_colour(self):
        self.put("models/" + Q9)
        plain, colour = board.windows(False), board.windows(True)
        self.assertIn("\033[92mQ8_0\033[0m", "\n".join(colour))
        self.assertEqual([re.sub("\033\\[\\d+m", "", line) for line in colour], plain)

    def test_the_next_step_walks_an_empty_checkout_to_a_served_model(self):
        def steps():
            return [re.search(r"Next:  (?:\./kiln\.sh|kiln) (\S+)", out).group(1)
                    for out in self.both().values()]
        self.facts.update(there=False, mtp=False, build=0)
        self.assertEqual(steps(), ["setup"] * 2)
        self.facts.update(there=True, build=9000)
        self.assertEqual(steps(), ["update"] * 2)
        self.facts.update(mtp=True)
        self.assertEqual(steps(), ["get"] * 2)
        self.put("models/Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf")
        self.assertEqual(steps(), ["update"] * 2)
        self.facts.update(build=14000)
        self.assertEqual(steps(), ["start"] * 2)
        self.facts.update(server="running")
        for out in self.both().values():
            self.assertNotIn("Next:", out)

    def test_a_quant_in_parts_is_one_row(self):
        for i in (1, 2, 3):
            self.put("models/Qwen4-35B-A3B-Q4_K-0000%d-of-00003.gguf" % i)
        out = self.board("unix")
        self.assertIn("  Qwen4-35B-A3B  Qwen4-35B-A3B-Q4_K.gguf (3 parts)\n", out)
        self.assertEqual(out.count("Qwen4-35B-A3B-Q4_K"), 1)

    def test_only_a_complete_split_quant_is_installed(self):
        first, middle, last = ["models/Qwen4-35B-A3B-Q4_K-0000%d-of-00003.gguf" % i
                               for i in (1, 2, 3)]
        self.put(first)
        self.assertEqual(board.quants_on_disk(), {})
        self.put(last)
        for which, out in self.both().items():
            with self.subTest(board=which):
                self.assertNotIn("Q4_K", out)
                self.assertIn(" get ", out)
        self.put(middle, b"")
        self.assertEqual(board.quants_on_disk(), {})
        for out in self.both().values():
            self.assertIn("doctor --no-inference", out)
        self.put(middle)
        self.assertEqual(board.quants_on_disk(), {"qwen4-35b": "Q4_K"})
        for which in ("unix", "windows"):
            with mock.patch.object(os, "listdir", wraps=os.listdir) as listing:
                self.assertIn("Q4_K", self.board(which))
            listing.assert_called_once_with(self.models)


class ServerState(unittest.TestCase):
    """Which of stopped, loading and running, from kiln's own process, the
    port and /health."""

    def state(self, process, listening, health):
        with mock.patch.object(board.control, "processes", lambda *a: (process, False)), \
                mock.patch.object(board.server, "listening", lambda port: listening), \
                mock.patch.object(board.server, "read_key", lambda: KEY), \
                mock.patch.object(board.control, "llama_health", lambda *a: health):
            return board.server_state("linux", 8080)

    def test_kilns_own_process_says_how_far_it_is(self):
        self.assertEqual(self.state(True, False, 0), "loading")
        self.assertEqual(self.state(True, True, 503), "loading")
        self.assertEqual(self.state(True, True, 200), "running")
        # Too busy to answer in time, or another program is in the way.
        self.assertEqual(self.state(True, True, 0), "running")

    def test_another_programs_server_is_not_kilns(self):
        for health in (200, 503, 0):
            self.assertEqual(self.state(False, True, health), "stopped")


class DiskFree(unittest.TestCase):
    def test_it_is_the_disk_models_is_on(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = os.path.realpath(tmp)
            asked = []

            def usage(path):
                asked.append(path)
                return argparse.Namespace(free=2 ** 30)
            models, other = os.path.join(tmp, "models"), os.path.join(tmp, "big")
            with mock.patch.object(board, "ROOT", tmp), \
                    mock.patch.object(board, "MODELS", models), \
                    mock.patch.object(board.shutil, "disk_usage", usage):
                board.disk_free("", "", lambda tint, text: text)
                os.mkdir(models)
                board.disk_free("", "", lambda tint, text: text)
                if os.name != "nt":
                    os.rmdir(models)
                    os.mkdir(other)
                    os.symlink(other, models)
                    board.disk_free("", "", lambda tint, text: text)
            self.assertEqual(asked, [tmp, models, other][:len(asked)])


class ShortKeys(InProcess):
    def test_a_key_that_its_ends_would_give_away_is_hidden(self):
        for key in ("a", "hunter2", "correct-horse-1"):
            self.assertLess(len(key), board.SHORT_KEY)
            self.put("api_key.txt", key.encode())
            for which, out in self.both().items():
                with self.subTest(board=which, length=len(key)):
                    self.assertIn("  API key        ********   ", out)
                    self.assertNotIn(key[-4:] + "   ", out)

    def test_none_yet(self):
        for out in self.both().values():
            self.assertIn("  API key        not generated yet", out)


class EmptyFiles(InProcess):
    def test_a_file_of_no_bytes_is_named_and_is_no_model(self):
        self.put("models/" + Q9, b"")
        for which, out in self.both().items():
            with self.subTest(which):
                self.assertIn("  empty file     %s  0 bytes, cannot load" % Q9, out)
                self.assertIn("doctor --no-inference", out)
        self.assertIn("   9B distill    not downloaded", self.board("windows"))

    def test_the_quant_that_start_would_take(self):
        self.put("models/" + Q9, b"")
        self.assertEqual(board.quants_on_disk(), {})
        self.put("models/Qwen3.8-9B-Q4_K_M.gguf")
        self.put("models/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(board.main(["board", "quants"]), 0)
        self.assertEqual(sorted(out.getvalue().split()),
                         ["HAVE_9b=Q4_K_M", "HAVE_glimmer-30b=Q4_K"])


@unittest.skipUnless(sys.platform.startswith("linux"), "runs kiln.sh with Linux stubs")
class ThroughTheShell(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = os.path.join(tmp.name, "kiln-copy")
        self.bin = os.path.join(tmp.name, "bin")
        for d in (self.root, self.bin):
            os.mkdir(d)
        shutil.copy(os.path.join(ROOT, "kiln.sh"), self.root)
        for d in ("kiln", "scripts"):
            shutil.copytree(os.path.join(ROOT, d), os.path.join(self.root, d),
                            ignore=shutil.ignore_patterns("__pycache__"))
        # Not kiln's port: a server may be up on this machine.
        start = os.path.join(self.root, "scripts", "unix", "start.sh")
        with open(start) as fh:
            text = fh.read()
        self.assertIn("\nPORT=8080\n", text)
        with open(start, "w") as fh:
            fh.write(text.replace("\nPORT=8080\n",
                                  "\nPORT=%d\n" % random.randint(20000, 60000)))
        os.makedirs(os.path.join(self.root, "models"))
        self.log = os.path.join(tmp.name, "launched")
        self.stub(os.path.join(self.bin, "nvidia-smi"),
                  "echo 'Fake GPU, 32606 MiB'")
        self.stub(os.path.join(self.root, "llama-bin", "llama-server"),
                  "echo 'version: 14000 (abc)'; echo '--spec-type draft-mtp'")
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("KILN_")}
        self.env.update(HOME=tmp.name, NO_COLOR="1",
                        PATH=self.bin + ":" + os.environ["PATH"])

    def stub(self, path, body):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as fh:
            fh.write('#!/bin/sh\necho "${0##*/} $*" >> "%s"\n%s\n' % (self.log, body))
        os.chmod(path, 0o755)

    def status(self):
        r = subprocess.run(["bash", os.path.join(self.root, "kiln.sh"), "status"],
                           env=self.env, stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, timeout=60)
        self.assertEqual((r.returncode, r.stderr), (0, ""), r.stdout)
        return r.stdout

    def test_one_nvidia_smi_and_each_question_to_llama_server_once(self):
        out = self.status()
        self.assertIn("  GPU            Fake GPU, 32606 MiB\n", out)
        self.assertIn("  llama.cpp      installed  build 14000\n", out)
        with open(self.log) as fh:
            ran = sorted(line.split()[0] + " " + line.split()[1].split("=")[0]
                         for line in fh)
        self.assertEqual(ran, ["llama-server --help", "llama-server --version",
                               "nvidia-smi --query-gpu"])

    def test_a_short_one_without_python(self):
        for name in ("python3", "python", "py"):
            self.stub(os.path.join(self.bin, name), "exit 1")
        with open(os.path.join(self.root, "models", Q9), "w") as fh:
            fh.write("GGUF")
        out = self.status()
        for line in ("  llama.cpp      installed\n", "  on disk        %s\n" % Q9,
                     "  server         stopped\n", " Next:  ./kiln.sh start\n"):
            self.assertIn(line, out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
