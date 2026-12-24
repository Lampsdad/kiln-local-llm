#!/usr/bin/env python3
"""Tests for kiln/features/sweep.py, the steps of kiln bench and quality.

Each platform's results file is written as its script wrote it: on
Windows every line cmd echoed ends in a space and CRLF. The checks made
before the server is stopped say what is missing in each platform's
words.
"""
import hermetic  # noqa: F401  (first: moves this to a private copy)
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
from kiln.features import sweep  # noqa: E402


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
                mock.patch.object(sweep, "show"):
            got = fn(*args)
        return got, out.getvalue()


class Report(Sandbox):
    def test_windows_lines_end_in_a_space_as_cmd_wrote_them(self):
        for win, want in ((True, b"A \r\n \r\n"), (False, b"A\n\n")):
            with self.subTest(win=win):
                sweep.Report("r.txt", win).put("A", "")
                with open("r.txt", "rb") as fh:
                    self.assertEqual(fh.read(), want)


class Checks(Sandbox):
    def test_a_missing_tool_is_named(self):
        for tool in ("bench", "quality"):
            for win, words in ((True, "Run: kiln update"), (False, "install script")):
                with self.subTest(tool=tool, win=win):
                    rc, out = self.quiet(getattr(sweep, tool), win, True)
                    self.assertEqual(rc, 1, out)
                    self.assertIn(words, out)

    @unittest.skipIf(sys.platform == "win32", "the Unix check reads the execute bit")
    def test_quality_without_q8_0_says_how_to_get_it(self):
        os.makedirs("llama-bin")
        with open("llama-bin/llama-perplexity", "w") as fh:
            fh.write("#!/bin/sh\n")
        os.chmod("llama-bin/llama-perplexity", 0o755)
        rc, out = self.quiet(sweep.quality, False, True)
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
        make(sweep.paths(win)[0](sweep.QWEN % quant))

    def test_check_needs_the_27b_weights(self):
        for win, kiln in ((True, "kiln"), (False, "./kiln.sh")):
            with self.subTest(win=win):
                self.platform_dir(win)
                # Qwen4's weights are what a bare kiln get brings on 32 GB.
                make(os.path.join("models", "Qwen4-35B-A3B-Q4_K.gguf"))
                rc, out = self.quiet(sweep.bench, win, True)
                self.assertEqual(rc, 1, out)
                self.assertIn("measures Qwen3.8-27B", out)
                self.assertIn("   %s get base\n" % kiln, out)
                # Any quant kiln get base picks will do: UD-IQ4_XS is the
                # 24 GB card's, outside the quants bench used to look for.
                self.weights(win, "UD-IQ4_XS")
                rc, out = self.quiet(sweep.bench, win, True)
                self.assertEqual(rc, 0, out)
                self.assertEqual(out, "")

    def test_the_windows_report_names_this_machine(self):
        self.platform_dir(True)
        self.weights(True, "UD-IQ4_XS")
        runs = []

        def captured(cmd, **kw):
            return b"build: 13019 (abc1234) with MSVC\r\n"

        def call(cmd, **kw):
            runs.append(cmd)
            return 0
        with mock.patch.object(sweep, "captured", captured), \
                mock.patch.object(sweep, "call", call), \
                mock.patch.object(sweep.probes, "_run", lambda cmd:
                                  "NVIDIA GeForce RTX 4090, 24564 MiB\n"), \
                mock.patch.object(sweep.shutil, "which", lambda tool: "nvidia-smi"):
            rc, out = self.quiet(sweep.bench, True, False)
        self.assertEqual(rc, 0, out)
        with open("benchmark_results.txt", "rb") as fh:
            text = fh.read()
        self.assertNotIn(b"RTX 5090", text)
        self.assertNotIn(b"Ryzen", text)
        self.assertIn(b" GPU: NVIDIA GeForce RTX 4090, 24564 MiB \r\n", text)
        self.assertIn(b" llama.cpp: build: 13019", text)
        self.assertIn(b" Host: ", text)
        model = sweep.paths(True)[0](sweep.QWEN % "UD-IQ4_XS")
        self.assertIn(b" Primary model: " + model.encode(), text)
        # Section A compares the quant B-D run on, as well.
        self.assertEqual(runs[0][2], model)
        self.assertNotIn(b"quality.bat", text)
        self.assertIn(b"kiln quality", text)
        self.assertIn(b"kiln start base --no-mtp", text)


    def test_an_nvidia_smi_that_fails_is_not_the_gpus_name(self):
        self.platform_dir(False)
        self.weights(False, "UD-IQ4_XS")
        said = """NVIDIA-SMI has failed because it couldn't communicate with
the NVIDIA driver. Make sure that the driver is installed, and running.
"""
        for out, want in ((said, "nvidia-smi did not answer"), (None, "nvidia-smi did not answer"),
                          ("NVIDIA RTX 6000 Ada, 49140 MiB\n", "NVIDIA RTX 6000 Ada, 49140 MiB"),
                          ("NVIDIA GB10, [N/A]\n", "NVIDIA GB10, [N/A]")):
            with self.subTest(want), mock.patch.object(
                    sweep.probes, "_run", lambda cmd, out=out: out), \
                    mock.patch.object(sweep, "captured", lambda cmd, **kw: b""), \
                    mock.patch.object(sweep, "call", lambda cmd, **kw: 0), \
                    mock.patch.object(sweep.shutil, "which", lambda tool: "nvidia-smi"):
                rc, said_out = self.quiet(sweep.bench, False, False)
                self.assertEqual(rc, 0, said_out)
                with open("benchmark_results.txt") as fh:
                    text = fh.read()
                self.assertIn(" GPU: %s\n" % want, text)
                self.assertNotIn("has failed", text)


class Quality(Sandbox):
    """kiln quality on the Unix paths, with every command it runs faked."""
    BASE = "models/kld-base-qwen3.8.dat"
    CORPUS = "models/wikitext-2-raw/wiki.test.raw"

    def setUp(self):
        Sandbox.setUp(self)
        make("llama-bin/llama-perplexity", 0o755)
        make(sweep.QWEN % "Q8_0")
        self.runs = []

    def corpus(self):
        os.makedirs(os.path.dirname(self.CORPUS), exist_ok=True)
        with open(self.CORPUS, "w") as fh:
            fh.write("text")

    def run_quality(self, call):
        def recorded(cmd, **kw):
            self.runs.append(cmd)
            return call(cmd)
        with mock.patch.object(sweep, "call", recorded):
            return self.quiet(sweep.quality, False, False)

    def test_the_download_has_a_folder_of_its_own(self):
        # Another user can put a link, or a zip of theirs, at a name in
        # /tmp they know beforehand.
        seen = []

        def call(cmd):
            if cmd[0] == "curl":
                archive = cmd[cmd.index("-o") + 1]
                folder = os.path.dirname(archive)
                seen.append(archive)
                self.assertNotEqual(os.path.realpath(folder),
                                    os.path.realpath(tempfile.gettempdir()))
                if os.name != "nt":
                    self.assertEqual(os.stat(folder).st_mode & 0o077, 0)
            if cmd[0] == "unzip":
                self.assertIn(seen[-1], cmd)
                self.corpus()
            if cmd[0].endswith("perplexity"):
                return 1
            return 0
        self.run_quality(call)
        os.remove(self.CORPUS)
        self.run_quality(call)
        self.assertEqual(len(set(seen)), 2, seen)
        for archive in seen:
            self.assertFalse(os.path.exists(os.path.dirname(archive)))

    def test_a_download_that_fails_ends_it(self):
        rc, _ = self.run_quality(lambda cmd: 22 if cmd[0] == "curl" else 0)
        self.assertEqual(rc, 22)
        self.assertEqual([c[0] for c in self.runs], ["curl"])

    def test_a_reference_pass_cut_short_is_not_reused(self):
        self.corpus()
        ends = []

        def call(cmd):
            with open(cmd[cmd.index("--kl-divergence-base") + 1], "w") as fh:
                fh.write("part of it")
            end = ends.pop(0)
            if end is KeyboardInterrupt:
                raise end
            return end
        for end in (1, KeyboardInterrupt):
            with self.subTest(end):
                ends[:] = [end]
                if end == 1:
                    self.assertEqual(self.run_quality(call)[0], 1)
                else:
                    self.assertRaises(end, self.run_quality, call)
                self.assertEqual([f for f in os.listdir("models") if "kld" in f], [])
        ends[:] = [0]
        rc, out = self.run_quality(call)
        self.assertEqual(rc, 0, out)
        self.assertIn("Generating reference logits", out)
        self.assertEqual([f for f in os.listdir("models") if "kld" in f],
                         [os.path.basename(self.BASE)])
        # A whole one is, and is what a quant is scored against.
        make(sweep.QWEN % "UD-IQ4_XS")
        ends[:] = [0]
        rc, out = self.run_quality(call)
        self.assertIn("already present", out)
        self.assertIn(self.BASE, self.runs[-1])
        self.assertIn("--kl-divergence", self.runs[-1])


if __name__ == "__main__":
    unittest.main()
