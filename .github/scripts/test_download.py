#!/usr/bin/env python3
"""download.py's checks that run before anything is fetched, and what it
says once the download is done."""
import hermetic  # noqa: F401  (first: moves this to a private copy)
import contextlib
import io
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from kiln.core import download  # noqa: E402


class Quant(unittest.TestCase):
    def run_unix(self, **env):
        base = {"V_ID": "qwen4-35b", "V_LABEL": "Qwen4-35B-A3B",
                "V_QUANTS": "Q8_0 Q4_K"}
        base.update(env)
        fetched = []
        with mock.patch.dict(os.environ, base, clear=False), \
                mock.patch.object(download, "build_too_old", lambda *a, **k: False), \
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

    def check(self, builds, rc=0, nt=False, answer=None, yes=False):
        """build_too_old for Qwen4 (b13005), with llama-bin's build read as
        each of builds in turn and kiln update exiting rc. With an answer,
        stdin is a terminal that gives it. Returns (result, the commands
        run, what was said)."""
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
        asked = []

        def ask(prompt):
            asked.append(prompt)
            return answer
        with mock.patch.object(download, "kv", kv), \
                mock.patch.object(download, "at_terminal", lambda: answer is not None), \
                mock.patch.object(download, "ask", ask), \
                mock.patch.object(download.os.path, "isfile", lambda p: True), \
                mock.patch.object(download.os, "name", "nt" if nt else "posix"), \
                mock.patch.object(download.subprocess, "call", call), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            got = download.build_too_old("qwen4-35b", yes=yes)
        self.assertEqual(len(asked), answer is not None and not yes)
        return got, calls, out.getvalue()

    def test_an_old_build_is_upgraded_and_the_download_goes_on(self):
        got, calls, out = self.check([11355, 13050])
        self.assertFalse(got, out)
        self.assertEqual(calls, [(["bash", os.path.join(ROOT, "kiln.sh"), "update"],
                                  {"stdin": download.subprocess.DEVNULL})])
        self.assertIn("needs llama.cpp b13005 or newer, and this one is b11355", out)
        self.assertIn("keeps\n this one in llama-bin-b11355", out)
        self.assertIn("On to the download", out)
        self.assertNotIn("mv llama-bin", out)

    def test_at_a_terminal_it_asks_first(self):
        for answer in ("", "y", "Y", "yes"):
            with self.subTest(answer=answer):
                got, calls, out = self.check([11355, 13050], answer=answer)
                self.assertFalse(got, out)
                self.assertEqual(len(calls), 1)

    def test_yes_upgrades_without_asking(self):
        got, calls, out = self.check([11355, 13050], answer="n", yes=True)
        self.assertFalse(got, out)
        self.assertEqual(len(calls), 1)
        self.assertIn("On to the download", out)

    def test_closed_stdin_is_not_a_terminal(self):
        # As kiln tui runs it. On Windows that is NUL, which isatty
        # calls a terminal.
        code = "import sys; sys.dont_write_bytecode = True; sys.path.insert(0, sys.argv[1]); " \
               "from kiln.core import download; print(download.at_terminal())"
        out = subprocess.run([sys.executable, "-c", code, ROOT],
                             stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                             universal_newlines=True, timeout=60).stdout
        self.assertEqual(out.strip(), "False")

    def test_no_at_the_terminal_changes_nothing(self):
        for answer in ("n", "N", "no"):
            with self.subTest(answer=answer):
                got, calls, out = self.check([11355], answer=answer)
                self.assertTrue(got)
                self.assertEqual(calls, [])
                self.assertIn("llama.cpp was left as it was, and nothing was downloaded", out)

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
        for build in (13005, 13100):
            with self.subTest(build=build):
                got, calls, out = self.check([build])
                self.assertFalse(got)
                self.assertEqual(calls, [])
                self.assertEqual(out, "")

    def test_a_build_that_cannot_be_read_is_let_through_with_a_word(self):
        got, calls, out = self.check([0])
        self.assertFalse(got)
        self.assertEqual(calls, [])
        self.assertIn("needs llama.cpp b13005 or newer, and the build in llama-bin/\n"
                      " could not be read", out)
        self.assertIn("run kiln update", out)

    def test_an_upgrade_that_cannot_be_read_back_is_not_called_up_to_date(self):
        # Story 02: update.bat exits 0, then the new build is unreadable.
        for nt in (False, True):
            with self.subTest(nt=nt):
                got, calls, out = self.check([11355, 0], nt=nt)
                self.assertFalse(got, out)
                self.assertEqual(len(calls), 1)
                self.assertNotIn("up to date", out)
                self.assertNotIn("On to the download", out)
                self.assertIn("could not be\n read, so kiln cannot confirm it is b13005 or newer",
                              out)

    def test_a_verified_upgrade_names_the_new_build(self):
        got, _, out = self.check([11355, 13050])
        self.assertFalse(got)
        self.assertIn("llama.cpp is now b13050. On to the download.", out)

    def test_a_preview_upgrades_nothing_and_asks_nothing(self):
        reads = [11355]

        def kv(*args):
            if args[0] == "--variant":
                return {"V_MIN_BUILD": "13005"}
            return {"BUILD": str(reads.pop(0))}
        with mock.patch.object(download, "kv", kv), \
                mock.patch.object(download, "at_terminal", lambda: True), \
                mock.patch.object(download, "ask", self.fail), \
                mock.patch.object(download.os.path, "isfile", lambda p: True), \
                mock.patch.object(download.subprocess, "call", self.fail), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            got = download.build_too_old("qwen4-35b", preview=True)
        self.assertFalse(got)
        self.assertIn("this one is b11355", out.getvalue())
        self.assertIn("kiln get asks before it upgrades", out.getvalue())


class Plan(unittest.TestCase):
    """Story 01: a plain get shows the files and their size before it
    installs or fetches anything, and asks only someone at a terminal."""

    PLAN = {"PROBED": "1", "GPU_NAME": "NVIDIA GeForce RTX 3060", "VRAM_MIB": "12288",
            "TIER_LABEL": "12 GB", "REC_QUANT": "Q5_K_M", "REC_CTX": "114688",
            "REC_TOTAL_GB": "6.6"}

    def setUp(self):
        cwd = os.getcwd()
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        os.chdir(self.tmp)
        self.addCleanup(os.chdir, cwd)

    def run_unix(self, terminal=False, answer="", models=(), **flags):
        env = {"V_ID": "9b", "V_LABEL": "Qwen3.8-9B distill", "V_QUANTS": "Q8_0 Q6_K Q5_K_M Q4_K_M",
               "V_REPO": "empero-ai/Qwen3.8-9B-Distill-GGUF", "V_PREFIX": "Qwen3.8-9B",
               "V_SPLIT": "", "V_THIRD_PARTY": "1"}
        if models:
            os.makedirs("models", exist_ok=True)
        for name, data in models:
            with open(os.path.join("models", name), "wb") as fh:
                fh.write(data)
        fetched, installed, asked = [], [], []

        def ask(prompt):
            asked.append(prompt)
            return answer
        with mock.patch.dict(os.environ, env), \
                mock.patch.object(download, "build_too_old", lambda *a, **k: False), \
                mock.patch.object(download, "kv", lambda *a: dict(self.PLAN)), \
                mock.patch.object(download, "lines",
                                  lambda *a: ["Qwen3.8-9B-Q5_K_M.gguf"]), \
                mock.patch.object(download, "at_terminal", lambda: terminal), \
                mock.patch.object(download, "ask", ask), \
                mock.patch.object(download, "modules", lambda: {
                    "huggingface_hub": "1.0.0", "hf_transfer": "0.1.9"}), \
                mock.patch.object(download.subprocess, "call",
                                  lambda *a, **k: installed.append(a) or 0), \
                mock.patch.object(download, "fetch_unix",
                                  lambda *a: fetched.append(a) or 0), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            os.environ.pop("QUANT", None)
            rc = download.unix(**flags)
        return rc, out.getvalue(), fetched, installed, asked

    def test_the_files_and_the_size_come_before_the_transfer(self):
        rc, out, fetched, _, asked = self.run_unix()
        self.assertEqual(rc, 0, out)
        self.assertEqual(asked, [])
        self.assertEqual(fetched, [("empero-ai/Qwen3.8-9B-Distill-GGUF",
                                    "Qwen3.8-9B-Q5_K_M.gguf")])
        self.assertIn("6.6 GB  Qwen3.8-9B-Q5_K_M.gguf\n", out)
        self.assertIn(" To download: ~6.6 GB (6,", out)
        self.assertLess(out.index("To download"), out.index("huggingface_hub"))

    def test_a_dry_run_fetches_and_installs_nothing(self):
        rc, out, fetched, installed, asked = self.run_unix(terminal=True, preview=True)
        self.assertEqual((rc, fetched, installed, asked), (0, [], [], []), out)
        self.assertIn("A preview: nothing was downloaded", out)
        self.assertIn("./kiln.sh get 9b", out)
        self.assertFalse(os.path.exists("models"))

    def test_at_a_terminal_it_asks_and_no_stops_it(self):
        rc, out, fetched, installed, asked = self.run_unix(terminal=True, answer="n")
        self.assertEqual((rc, fetched, installed), (1, [], []))
        self.assertEqual(asked, [" Download ~6.6 GB now? [Y/n] "])
        self.assertIn("Nothing was downloaded.", out)
        for answer in ("", "y"):
            with self.subTest(answer=answer):
                rc, out, fetched, _, _ = self.run_unix(terminal=True, answer=answer)
                self.assertEqual((rc, len(fetched)), (0, 1), out)

    def test_ctrl_d_at_the_question_is_a_no(self):
        rc, out, fetched, installed, _ = self.run_unix(terminal=True, answer=None)
        self.assertEqual((rc, fetched, installed), (1, [], []), out)
        self.assertIn("Nothing was downloaded.", out)

    def test_end_of_input_is_not_an_empty_line(self):
        code = ("import sys; sys.dont_write_bytecode = True; sys.path.insert(0, sys.argv[1]); "
                "from kiln.core import download; print(repr(download.ask('')))")
        for typed, want in (("", "None"), ("\n", "''"), ("n", "'n'")):
            out = subprocess.run([sys.executable, "-c", code, ROOT], input=typed,
                                 stdout=subprocess.PIPE, universal_newlines=True,
                                 timeout=60).stdout
            self.assertEqual(out.strip(), want)

    def test_yes_does_not_ask(self):
        rc, _, fetched, _, asked = self.run_unix(terminal=True, yes=True)
        self.assertEqual((rc, len(fetched), asked), (0, 1, []))

    def test_files_on_disk_are_skipped_and_empty_ones_counted(self):
        rc, out, _, _, asked = self.run_unix(
            terminal=True, models=[("Qwen3.8-9B-Q5_K_M.gguf", b"GGUF")])
        self.assertEqual((rc, asked), (0, []), out)
        self.assertIn("(already in models/, skipped)", out)
        self.assertIn(" To download: ~0.0 GB (0 bytes)", out)
        rc, out, _, _, asked = self.run_unix(
            models=[("Qwen3.8-9B-Q5_K_M.gguf", b"")], preview=True)
        self.assertIn("(empty in models/, downloaded again)", out)
        self.assertIn(" To download: ~6.6 GB", out)

    def test_both_previews_count_a_shared_projector_once(self):
        from kiln.core import hardware
        shared = {}
        plan = dict.fromkeys(download.SIDE, "")
        projector = next(iter(hardware.MODELS["base"]["mmproj"].values()))
        plan.update(REC_MMPROJ_FILE=projector.remote, REC_MMPROJ_LOCAL=projector.local)
        for vid in ("base", "ablit"):
            fam = hardware.MODELS[vid]
            quant, size = fam["quants"][0]
            files = hardware.weights_files(fam, quant)
            with contextlib.redirect_stdout(io.StringIO()):
                need = download.show_plan(vid, quant, files, plan, shared)
            self.assertEqual(need, size + (projector.bytes if vid == "base" else 0))

    def stopped(self, remote, size, aside=False, etag="e"):
        """What huggingface_hub leaves of REMOTE when it is stopped."""
        import base64
        import hashlib
        folder = os.path.join("models", *([".download"] if aside else []),
                              ".cache", "huggingface", "download")
        os.makedirs(folder, exist_ok=True)
        name = base64.urlsafe_b64encode(hashlib.sha1(
            (remote + ".metadata").encode()).digest()).decode()
        with open(os.path.join(folder, "%s.%s.incomplete" % (name, etag)), "wb") as fh:
            fh.write(b"x" * size)
            fh.flush()
            os.fsync(fh.fileno())

    def left(self, vid="qwen4-35b", quant="Q4_K", **plan):
        from kiln.core import hardware
        files = hardware.weights_files(hardware.MODELS[vid], quant)
        return files, download.left_to_get(
            vid, quant, files, dict(dict.fromkeys(download.SIDE, ""), **plan))[1:]

    def test_a_stopped_download_holds_room_but_is_still_to_get(self):
        from kiln.core import hardware
        files, (need, held) = self.left()
        self.assertEqual(held, 0)
        self.stopped(files[1], 65536)
        self.stopped("another-model.gguf", 65536)
        self.assertEqual(self.left()[1], (need, 65536))
        # Of two versions, only one is gone on from: the smaller, to be safe.
        self.stopped(files[1], 4096, etag="older")
        self.assertEqual(self.left()[1], (need, 4096))
        # Once the file is whole, what is left of a partial counts no more.
        with open(os.path.join("models", files[1]), "wb") as fh:
            fh.write(b"GGUF")
        self.assertEqual(self.left()[1], (need - 4, 0))
        # One whose local name differs is fetched aside.
        vid, eyes = next((v, x) for v, fam in hardware.MODELS.items()
                         for x in fam["mmproj"].values() if x.local != x.remote)
        self.stopped(eyes.remote, 8192, aside=True)
        self.assertEqual(self.left(vid, hardware.MODELS[vid]["quants"][0][0],
                                   REC_MMPROJ_FILE=eyes.remote,
                                   REC_MMPROJ_LOCAL=eyes.local)[1][1], 8192)

    @unittest.skipIf(os.name == "nt", "a file with a hole")
    def test_a_hole_holds_no_room(self):
        files, _ = self.left()
        self.stopped(files[0], 0)
        name = next(n for n in os.listdir("models/.cache/huggingface/download"))
        os.truncate(os.path.join("models/.cache/huggingface/download", name), 10 ** 9)
        self.assertLess(self.left()[1][1], 10 ** 6)

    def test_a_partial_as_long_as_the_file_is_still_fetched(self):
        rc, out, fetched, _, _ = self.run_unix()
        self.assertEqual(len(fetched), 1, out)
        with mock.patch.object(download, "unfinished", lambda *a: 10 ** 12):
            rc, out, fetched, _, _ = self.run_unix()
        self.assertEqual((rc, len(fetched)), (0, 1), out)
        self.assertIn(" To download: ~6.6 GB", out)

    def test_the_room_is_measured_where_models_is(self):
        asked = []
        usage = mock.Mock(free=10 ** 12)
        with mock.patch.object(download.shutil, "disk_usage",
                               lambda path: asked.append(path) or usage):
            for want in (".", "models"):
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertTrue(download.space_ok("1.0"))
                    self.run_unix(preview=True)
                self.assertEqual(asked, [want, want])
                asked.clear()
                os.makedirs("models", exist_ok=True)

    def both(self, free, *flags):
        """kiln get both: the exit code, what it said and what it fetched."""
        real, fetched = download.kv, []
        out = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
        with mock.patch.dict(os.environ), \
                mock.patch.object(download, "kv", lambda *a: dict(real(*a), **(
                    {"REC_QUANT": "UD-Q5_K_XL"} if a[0] == "--recommend" else {}))), \
                mock.patch.object(download.shutil, "disk_usage",
                                  lambda path: mock.Mock(free=free)), \
                mock.patch.object(download, "at_terminal", lambda: False), \
                mock.patch.object(download, "install_hub", lambda **k: 0), \
                mock.patch.object(download, "fetch_unix",
                                  lambda *a: fetched.append(a) or 0), \
                contextlib.redirect_stdout(out):
            os.environ.pop("QUANT", None)
            rc = download.main(["download.py", "unix"] + list(flags) + ["both"])
        out.flush()
        return rc, out.buffer.getvalue().decode(), fetched

    def test_both_is_weighed_as_one_before_the_first_is_fetched(self):
        from kiln.core import hardware
        sizes = [dict(hardware.MODELS[v]["quants"])["UD-Q5_K_XL"] for v in ("base", "ablit")]
        room = max(sizes) + 5 * 10 ** 9
        self.assertLess(room, sum(sizes))
        rc, out, fetched = self.both(room, "--dry-run")
        self.assertEqual((rc, fetched), (0, []), out)
        self.assertEqual(out.count("[WARN] not enough free space"), 1, out)
        self.assertIn("not enough free space for both", out)
        rc, out, fetched = self.both(10 ** 12)
        self.assertEqual(rc, 0, out)
        self.assertNotIn("not enough free space", out)
        # The heads and projectors too, on a machine whose GPU has room.
        self.assertEqual([a[1] for a in fetched if "UD-Q5_K_XL" in a[1]],
                         [hardware.weights_file(hardware.MODELS[v], "UD-Q5_K_XL")
                          for v in ("base", "ablit")])

    def test_a_card_too_small_is_not_one_that_could_not_be_read(self):
        env = {"V_ID": "base", "V_LABEL": "Qwen3.8-27B", "V_REPO": "r", "V_PREFIX": "p",
               "V_QUANTS": "UD-Q5_K_XL"}
        for probed, said in (("1", "no quant of Qwen3.8-27B fits this GPU"),
                             ("0", "could not size this GPU")):
            def kv(*args):
                found = {"PROBED": probed, "VRAM_MIB": "8188"}
                return found if "--family" in args else dict(found, REC_FAMILY="9b")
            with mock.patch.dict(os.environ, env), mock.patch.object(download, "kv", kv), \
                    mock.patch.object(download, "lines", lambda *a: []), \
                    contextlib.redirect_stdout(io.StringIO()) as out:
                os.environ.pop("QUANT", None)
                self.assertEqual(download.unix(preview=True), 0)
            self.assertIn(said, out.getvalue())
            self.assertEqual("./kiln.sh get 9b" in out.getvalue(), probed == "1")

    def test_hf_transfer_is_asked_for_only_where_it_installed(self):
        for here in (False, True):
            with mock.patch.dict(os.environ), \
                    mock.patch.object(download.subprocess, "call", lambda *a, **k: 1), \
                    mock.patch.object(download, "modules", lambda: dict(
                        {"huggingface_hub": "1.0.0"},
                        **({"hf_transfer": "0.1.9"} if here else {}))), \
                    contextlib.redirect_stdout(io.StringIO()):
                os.environ.pop("HF_HUB_ENABLE_HF_TRANSFER", None)
                self.assertEqual(download.install_hub(), 0)
                self.assertEqual("HF_HUB_ENABLE_HF_TRANSFER" in os.environ, here)

    def test_split_preview_excludes_parts_already_present(self):
        from kiln.core import hardware
        fam = hardware.MODELS["qwen4-35b"]
        files = hardware.weights_files(fam, "Q4_K")
        os.makedirs("models")
        with open(os.path.join("models", files[0]), "wb") as fh:
            fh.write(b"GGUF")
        plan = dict.fromkeys(download.SIDE, "")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            need = download.show_plan("qwen4-35b", "Q4_K", files, plan)
        self.assertEqual(need, dict(fam["quants"])["Q4_K"] - 4)
        self.assertNotIn(files[0], out.getvalue())
        for part in files[1:]:
            self.assertIn(part, out.getvalue())

    def test_an_empty_file_is_replaced_not_kept(self):
        os.makedirs("models")
        open(os.path.join("models", "x.gguf"), "wb").close()
        runs = []

        def run(cmd, **kw):
            runs.append(cmd)
            self.assertFalse(os.path.exists(os.path.join("models", "x.gguf")))
            return subprocess.CompletedProcess(cmd, 0)
        with mock.patch.object(download.subprocess, "run", run), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(download.fetch_unix("org/repo", "x.gguf"), 0)
        self.assertEqual(len(runs), 1)
        self.assertIn("models/x.gguf is empty; replacing it.", out.getvalue())


class Dependencies(unittest.TestCase):
    """pip runs only for a download that is needed and a module that is
    missing, and the modules are looked for once, or once more after pip."""

    HUB = "huggingface_hub>=0.22"
    BOTH = {"huggingface_hub": "1.0.0", "hf_transfer": "0.1.9"}
    PARTS = ["w-00002-of-00002.gguf", "w-00001-of-00002.gguf"]
    PROJECTOR = "mmproj-local.gguf"

    def setUp(self):
        cwd = os.getcwd()
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        os.chdir(self.tmp)
        self.addCleanup(os.chdir, cwd)

    def get(self, platform, probes=(), files=None, pip=0):
        """A download of two parts and a projector. files: {name: bytes}
        in models/; probes: what each look for the modules finds; pip: its
        exit code. (exit code, output, pip's arguments, fetches, the
        hf_transfer setting)."""
        if files:
            os.makedirs("models", exist_ok=True)
            for name, data in files.items():
                with open(os.path.join("models", name), "wb") as fh:
                    fh.write(data)
        probes, installed, fetched = list(probes), [], []
        fam = {"quants": [("Q4", 1000)], "mtp_heads": {},
               "mmproj": {"f16": mock.Mock(local=self.PROJECTOR, bytes=100)}}
        variant = {"V_ID": "x", "V_LABEL": "X", "V_REPO": "o/x", "V_PREFIX": "w",
                   "V_QUANTS": "Q4", "V_SPLIT": "-00001-of-00002"}
        plan = {"REC_QUANT": "Q4", "REC_MMPROJ_REPO": "o/x",
                "REC_MMPROJ_FILE": "mmproj.gguf", "REC_MMPROJ_LOCAL": self.PROJECTOR}

        def call(cmd, **kw):
            self.assertEqual(cmd[:5], [download.PY, "-m", "pip", "install", "-q"])
            installed.append(cmd[5:])
            return pip

        def run(cmd, **kw):
            self.assertEqual(kw["input"], download.FETCH)
            fetched.append(cmd[3])
            return subprocess.CompletedProcess(cmd, 0)
        from kiln.core import hardware
        with mock.patch.dict(os.environ), \
                mock.patch.dict(hardware.MODELS, x=fam), \
                mock.patch.object(download, "kv", lambda *a: dict(
                    variant if a[0] == "--variant" else plan)), \
                mock.patch.object(download, "lines", lambda *a: self.PARTS), \
                mock.patch.object(download, "build_too_old", lambda *a, **k: False), \
                mock.patch.object(download, "at_terminal", lambda: False), \
                mock.patch.object(download, "space_ok", lambda gb: True), \
                mock.patch.object(download, "quant_menu",
                                  lambda *a: ([["Q4", "0.1"]], "1", "1")), \
                mock.patch.object(download, "modules", lambda: probes.pop(0)), \
                mock.patch.object(download.subprocess, "call", call), \
                mock.patch.object(download.subprocess, "run", run), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            os.environ.pop("HF_HUB_ENABLE_HF_TRANSFER", None)
            rc = (download.windows("x") if platform == "windows"
                  else download.unix(envs=[variant]))
            transfer = os.environ.get("HF_HUB_ENABLE_HF_TRANSFER")
        self.assertEqual(probes, [])
        return rc, out.getvalue(), installed, fetched, transfer

    def complete(self, **changed):
        files = dict.fromkeys(self.PARTS + [self.PROJECTOR], b"GGUF")
        files.update(changed)
        return files

    def test_a_complete_model_probes_installs_and_fetches_nothing(self):
        # With no probe to hand out, looking for the modules would fail.
        for platform in ("windows", "unix"):
            with self.subTest(platform=platform):
                rc, out, installed, fetched, _ = self.get(platform, files=self.complete())
                self.assertEqual((rc, installed, fetched), (0, [], []), out)
                if platform == "windows":
                    self.assertIn("nothing to download", out)
                    self.assertIn("Download complete: w-Q4", out)
                    self.assertIn("kiln start x", out)

    def test_only_the_missing_and_empty_files_are_fetched(self):
        for platform in ("windows", "unix"):
            for name, remote in ((self.PARTS[0], self.PARTS[0]), (self.PARTS[1], self.PARTS[1]),
                                 (self.PROJECTOR, "mmproj.gguf")):
                for empty in (False, True):
                    with self.subTest(platform=platform, name=name, empty=empty):
                        shutil.rmtree("models", ignore_errors=True)
                        files = self.complete(**{name: b""})
                        if not empty:
                            del files[name]
                        rc, out, installed, fetched, transfer = self.get(
                            platform, [self.BOTH], files)
                        self.assertEqual((rc, installed, fetched, transfer),
                                         (0, [], [remote], "1"), out)

    def test_windows_installs_only_what_is_missing_or_too_old(self):
        for have, want in (({}, [[self.HUB], ["hf_transfer"]]),
                           ({"huggingface_hub": "0.30.0"}, [["hf_transfer"]]),
                           ({"hf_transfer": "0.1.9"}, [[self.HUB]]),
                           (dict(self.BOTH, huggingface_hub="0.21.4"), [[self.HUB]])):
            with self.subTest(have=have):
                looks = [have] if "hf_transfer" in have else [have, self.BOTH]
                rc, out, installed, fetched, transfer = self.get("windows", looks)
                self.assertEqual((rc, installed, len(fetched), transfer),
                                 (0, want, 3, "1"), out)
        # With nothing to download with, nothing is fetched.
        rc, _, _, fetched, _ = self.get("windows", [{}], pip=3)
        self.assertEqual((rc, fetched), (1, []))

    def test_unix_installs_what_is_missing(self):
        user = ["--user", "--break-system-packages"]
        for have, want in (({}, [[self.HUB], user + ["hf_transfer"]]),
                           ({"huggingface_hub": "0.30.0"}, [user + ["hf_transfer"]])):
            with self.subTest(have=have):
                rc, out, installed, fetched, transfer = self.get("unix", [have, self.BOTH])
                self.assertEqual((rc, installed, len(fetched), transfer), (0, want, 3, "1"), out)
        rc, _, installed, fetched, _ = self.get("unix", [{}], pip=3)
        self.assertEqual((rc, installed, fetched), (3, [[self.HUB], user + [self.HUB]], []))

    def test_a_failed_hf_transfer_install_is_not_switched_on(self):
        # Set without the module, it makes huggingface_hub refuse to download.
        hub = {"huggingface_hub": "0.30.0"}
        for platform in ("windows", "unix"):
            with self.subTest(platform=platform):
                rc, out, _, fetched, transfer = self.get(platform, [hub, hub], pip=1)
                self.assertEqual((rc, len(fetched), transfer), (0, 3, None), out)
                self.assertIn("hf_transfer is not installed", out)

    def test_the_probe_reads_modules_from_one_interpreter(self):
        os.mkdir("huggingface_hub")
        with open(os.path.join("huggingface_hub", "__init__.py"), "w") as fh:
            fh.write("print('noise')\n__version__ = '0.21.4'\n")
        with open("hf_transfer.py", "w") as fh:
            fh.write("raise RuntimeError('broken')\n")
        with mock.patch.dict(os.environ, PYTHONPATH=self.tmp), \
                mock.patch.object(download.subprocess, "run", wraps=subprocess.run) as run:
            self.assertEqual(download.modules(), {"huggingface_hub": "0.21.4"})
        self.assertEqual(run.call_count, 1)

    def test_the_oldest_huggingface_hub_that_will_do(self):
        for version, old in (("0.9.1", True), ("0.21.4", True), ("0.22.0", False),
                             ("0.100.0", False), ("1.0.0rc1", False), ("", False)):
            self.assertEqual(download.hub_too_old(version), old, version)


class Main(unittest.TestCase):
    def test_help_and_unknown_options(self):
        # main sets line buffering, which a StringIO cannot take.
        out = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
        with contextlib.redirect_stdout(out):
            self.assertEqual(download.main(["download.py", "windows", "--help"]), 0)
        out.flush()
        self.assertIn(b"Usage:  kiln get [VARIANT|both]", out.buffer.getvalue())
        with contextlib.redirect_stdout(io.TextIOWrapper(io.BytesIO())), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(download.main(["download.py", "unix", "--nope"]), 1)
        self.assertIn("unknown option '--nope'", err.getvalue())


# Stands in for huggingface_hub: draws its bar only when stderr is a
# terminal, as tqdm's disable=None does, and says what it was given.
FAKE_HUB = r'''
import os, sys

def hf_hub_download(repo_id, filename, local_dir):
    if sys.stderr.isatty():
        sys.stderr.write("\r%s:  50%%|#####     |" % filename)
        sys.stderr.write("\r%s: 100%%|##########|\n" % filename)
    print("TQDM_MININTERVAL=%s" % os.environ.get("TQDM_MININTERVAL"))
    path = os.path.join(local_dir, filename)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(b"x" * 1000)
    return path
'''

# The same through tqdm itself, as huggingface_hub creates its bars.
TQDM_HUB = r'''
import os
from tqdm import tqdm

def hf_hub_download(repo_id, filename, local_dir):
    with tqdm(total=1000, desc=filename, unit="B", unit_scale=True, disable=None) as bar:
        bar.update(1000)
    path = os.path.join(local_dir, filename)
    os.makedirs(local_dir, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(b"x" * 1000)
    return path
'''

# A Xet download as huggingface_hub 2.4 draws it (its
# XetDownloadProgressReporter): the bytes arriving on the first row and
# the file being put together on the row under it, both left on screen
# when they close. ROWS names the rows to draw.
ROWS_HUB = r'''
import os
from tqdm.std import tqdm

def hf_hub_download(repo_id, filename, local_dir):
    rows = [int(row) for row in os.environ["ROWS"].split()]
    bars = [tqdm(desc="%s: %s" % (filename, ("downloading bytes", "reconstructing file")[row]),
                 total=100, position=row, leave=True, disable=None, ascii=True,
                 mininterval=0, miniters=1)
            for row in reversed(rows)]
    for step in range(4):
        for bar in reversed(bars):
            bar.update(25)
    for bar in reversed(bars):
        bar.close()
    path = os.path.join(local_dir, filename)
    os.makedirs(local_dir, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(b"x" * 1000)
    return path
'''

# What tqdm.std.tqdm does to put a bar on its row, for the interpreters
# that have no tqdm: a row further down is reached by line feeds and left
# by cursor-ups, and a bar that is left on screen closes on the top row.
FAKE_TQDM = r'''
import sys, weakref


class tqdm:
    _instances = weakref.WeakSet()

    def __init__(self, desc, total, position, leave, disable, **more):
        self.desc, self.total, self.n, self.fp = desc, total, 0, sys.stderr
        self.disable = not self.fp.isatty() if disable is None else disable
        if self.disable:
            return
        self.pos = -position
        self._instances.add(self)
        self.display()

    def moveto(self, n):
        self.fp.write("\n" * n + "\x1b[A" * -n)

    def display(self, msg=None, pos=None):
        if pos is None:
            pos = abs(self.pos)
        if pos:
            self.moveto(pos)
        self.fp.write("\r%s: %3d%%" % (self.desc, 100 * self.n // self.total))
        if pos:
            self.moveto(-pos)
        return True

    def update(self, n):
        self.n += n
        if not self.disable:
            self.display()

    def close(self):
        if self.disable:
            return
        self._instances.remove(self)
        self.display(pos=0)
        self.fp.write("\n")
'''


def shown(text):
    """What a terminal, and kiln tui, leave on screen of text: of each
    line, the last thing drawn over its start."""
    return [line.rstrip("\r").rsplit("\r", 1)[-1] for line in text.split("\n")]


class Progress(unittest.TestCase):
    """A download says how far along it is under kiln tui too, which reads
    its output from a file rather than a terminal. Before, huggingface_hub
    kept its bar to itself there, and a 30 GB download looked stalled."""

    def sandbox(self, hub, tqdm=None, **env):
        """A directory to fetch into, and the environment that has HUB
        for huggingface_hub and, if given, TQDM for tqdm.std."""
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        fake = os.path.join(tmp, "fake")
        files = {os.path.join("huggingface_hub", "__init__.py"): hub}
        if tqdm:
            files.update({os.path.join("tqdm", "__init__.py"): "",
                          os.path.join("tqdm", "std.py"): tqdm})
        for name, text in files.items():
            os.makedirs(os.path.dirname(os.path.join(fake, name)), exist_ok=True)
            with open(os.path.join(fake, name), "w") as fh:
                fh.write(text)
        env = dict(os.environ, PYTHONPATH=fake, **env)
        env.pop("TQDM_MININTERVAL", None)
        return tmp, env

    def fetch(self, hub, name, local, tqdm=None, **env):
        """FETCH as fetch_unix and fetch_windows run it, with stdout and
        stderr going to a file. Returns (exit code, stdout, stderr)."""
        tmp, env = self.sandbox(hub, tqdm, **env)
        out, err = os.path.join(tmp, "out"), os.path.join(tmp, "err")
        with open(out, "w") as o, open(err, "w") as e:
            rc = subprocess.run([sys.executable, "-", "some/repo", name, local],
                                input=download.FETCH, universal_newlines=True,
                                cwd=tmp, env=env, stdout=o, stderr=e).returncode
        # newline="": text mode would read each CR as a line break.
        with open(out) as o, open(err, newline="") as e:
            return rc, o.read(), e.read()

    def test_the_bar_is_drawn_when_stderr_is_a_file(self):
        rc, out, err = self.fetch(FAKE_HUB, "w.gguf", "w.gguf")
        self.assertEqual(rc, 0, err)
        self.assertIn("\rw.gguf: 100%|##########|", err)
        self.assertIn("TQDM_MININTERVAL=1", out)
        self.assertIn("saved: %s" % os.path.join("models", "w.gguf"), out)

    def test_a_file_saved_under_another_name_still_moves_into_place(self):
        rc, out, err = self.fetch(FAKE_HUB, "mmproj-F16.gguf", "mmproj-gemma-4-F16.gguf")
        self.assertEqual(rc, 0, err)
        self.assertIn("mmproj-F16.gguf: 100%", err)
        self.assertIn("saved: %s (0.0 GB)" % os.path.join("models", "mmproj-gemma-4-F16.gguf"),
                      out)

    def test_a_failed_fetch_says_why_in_words(self):
        hub = ("def hf_hub_download(**kw):\n    try:\n"
               "        raise OSError(28, 'No space left on device')\n"
               "    except OSError:\n        raise RuntimeError('gave up\\nmore')\n")
        rc, _, err = self.fetch(hub, "w.gguf", "w.gguf")
        self.assertEqual(rc, 1)
        self.assertEqual(err.replace("\r\n", "\n"), "ERROR: w.gguf was not downloaded: gave up\n"
                              "       It began with: [Errno 28] No space left on device\n")
        rc, _, err = self.fetch("def hf_hub_download(**kw):\n    raise KeyboardInterrupt\n",
                                "w.gguf", "w.gguf")
        self.assertEqual((rc, err), (130, ""))

    def test_tqdm_itself_draws_it(self):
        try:
            import tqdm  # noqa: F401
        except ImportError:
            self.skipTest("tqdm is not installed")
        rc, out, err = self.fetch(TQDM_HUB, "w.gguf", "w.gguf")
        self.assertEqual(rc, 0, err)
        self.assertIn("w.gguf: 100%", err)
        self.assertIn("\r", err)

    def one_line(self, tqdm):
        """Two bars on two rows come out as one line redrawn in place,
        then each bar's closing line."""
        rc, out, err = self.fetch(ROWS_HUB, "w.gguf", "w.gguf", tqdm, ROWS="0 1")
        self.assertEqual(rc, 0, err)
        # Before, the second row cost a line feed at every redraw, and
        # each began a new line in Activity: one download, dozens of bars.
        self.assertEqual(err.count("\n"), 2, repr(err))
        self.assertNotIn("\x1b", err)
        running, closing, after = shown(err)
        self.assertIn("w.gguf: downloading bytes: 100%", running)
        self.assertIn("w.gguf: reconstructing file: 100%", closing)
        self.assertEqual(after, "")
        # The line is redrawn as it goes, and by the bar on the top row:
        # once that bar is up, the one under it waits for its close.
        redraws = err.split("\n")[0].split("\r")
        top = [i for i, drawn in enumerate(redraws) if "downloading bytes" in drawn]
        self.assertGreaterEqual(len(top), 4, redraws)
        self.assertNotIn("reconstructing file", "".join(redraws[top[0]:]))

    def test_two_bars_redraw_one_line(self):
        self.one_line(FAKE_TQDM)

    def test_tqdm_itself_keeps_two_bars_to_one_line(self):
        try:
            import tqdm  # noqa: F401
        except ImportError:
            self.skipTest("tqdm is not installed")
        self.one_line(None)

    def test_a_bar_alone_on_a_lower_row_is_still_drawn(self):
        # The row goes to the topmost bar still running, not to row 0:
        # a download drawn only on the second row is not left blank.
        rc, out, err = self.fetch(ROWS_HUB, "w.gguf", "w.gguf", FAKE_TQDM, ROWS="1")
        self.assertEqual(rc, 0, err)
        self.assertEqual(err.count("\n"), 1, repr(err))
        self.assertNotIn("\x1b", err)
        self.assertIn("w.gguf: reconstructing file: 100%", shown(err)[0])
        self.assertGreaterEqual(err.count("\rw.gguf: reconstructing file"), 4, repr(err))

    @unittest.skipIf(os.name == "nt", "a pseudo-terminal, which Windows has no pty for")
    def test_a_real_terminal_keeps_both_rows(self):
        import pty
        tmp, env = self.sandbox(ROWS_HUB, FAKE_TQDM, ROWS="0 1")
        master, slave = pty.openpty()
        try:
            proc = subprocess.Popen([sys.executable, "-", "some/repo", "w.gguf", "w.gguf"],
                                    stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                    stderr=slave, cwd=tmp, env=env,
                                    universal_newlines=True)
        finally:
            os.close(slave)
        self.addCleanup(os.close, master)
        # Read while it runs: macOS drops what is left unread once the
        # last writer closes the terminal.
        chunks = []

        def drain():
            while True:
                try:
                    more = os.read(master, 65536)
                except OSError:     # Linux: the other end has closed
                    return
                if not more:        # macOS
                    return
                chunks.append(more)
        reader = threading.Thread(target=drain, daemon=True)
        reader.start()
        proc.communicate(download.FETCH)
        self.assertEqual(proc.returncode, 0)
        reader.join(30)
        drawn = b"".join(chunks)
        # Drawn as tqdm draws it: down a row for the second bar, and up.
        self.assertIn(b"reconstructing file:  25%\x1b[A", drawn)

    def test_windows_runs_the_same_fetch(self):
        runs = []

        def run(cmd, **kw):
            runs.append((cmd, kw))
            return mock.Mock(returncode=0)
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        cwd = os.getcwd()
        os.chdir(tmp)
        self.addCleanup(os.chdir, cwd)
        with mock.patch.object(download.subprocess, "run", run), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(download.fetch_windows("some/repo", "w.gguf"))
        self.assertEqual(runs, [([download.PY, "-", "some/repo", "w.gguf", "w.gguf"],
                                 {"input": download.FETCH, "universal_newlines": True})])


class Menu(unittest.TestCase):
    def test_the_build_menu_follows_launch_bat_and_the_registry(self):
        # Choice N is BUILDS[N-1] here and the Nth name in launch.bat.
        with open(os.path.join(ROOT, "scripts", "windows", "launch.bat"),
                  encoding="ascii", newline="") as fh:
            menu = fh.read()
        names = menu.split("for %%P in (", 1)[1].split(")", 1)[0].split()
        self.assertEqual(list(download.BUILDS), names)
        from kiln.core import hardware
        self.assertEqual(sorted(download.BUILDS), sorted(hardware.MODELS))
        # The first six are printed with the recommendation's mark, the
        # rest from BUILD_MENU.
        for n in range(7, len(names) + 1):
            self.assertIn("[%d] " % n, download.BUILD_MENU)
        self.assertNotIn("[%d] " % (len(names) + 1), download.BUILD_MENU)

    def test_a_quant_row_names_a_drafter_that_is_no_mtp_head(self):
        row = "Q4_K|15.7|983040|q4_k|q4_1|1|1"
        for draft, want in (("DFlash", "960K ctx, DFlash q4_k, vision q4_1"),
                            ("MTP", "960K ctx, MTP q4_k, vision q4_1")):
            with mock.patch.object(download, "lines", lambda *a: [row]), \
                    mock.patch.object(download, "ask", lambda prompt: ""), \
                    contextlib.redirect_stdout(io.StringIO()) as out:
                download.quant_menu("glimmer-30b", draft)
            self.assertIn(want, out.getvalue())


class Finish(unittest.TestCase):
    def test_windows_preview_cannot_upgrade_install_or_fetch(self):
        with mock.patch.object(download, "build_too_old", return_value=False) as check, \
                mock.patch.object(download, "ask", return_value=""), \
                mock.patch.object(download.subprocess, "call", self.fail), \
                mock.patch.object(download, "fetch_windows", self.fail), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            rc = download.windows("9b", preview=True)
        check.assert_called_once_with("9b", True)
        self.assertEqual(rc, 0, out.getvalue())
        self.assertIn("To download:", out.getvalue())
        self.assertIn("Preview only", out.getvalue())

    def test_windows_needs_room_only_for_what_is_left(self):
        # Two of three parts are here: it asked for room for all three,
        # and refused a download that was nearly done.
        from kiln.core import hardware
        fam = hardware.MODELS["qwen4-35b"]
        names = hardware.weights_files(fam, "Q4_K")
        total = dict(fam["quants"])["Q4_K"]
        cwd, tmp = os.getcwd(), tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        os.chdir(tmp)
        self.addCleanup(os.chdir, cwd)
        os.mkdir("models")

        def kv(*args):
            return {"V_ID": "qwen4-35b", "V_LABEL": "Qwen4", "V_REPO": "r",
                    "V_PREFIX": fam["prefix"]} if args[0] == "--variant" else {}

        def asked():
            rooms = []
            with mock.patch.object(download, "kv", kv), \
                    mock.patch.object(download, "lines", lambda *a: names), \
                    mock.patch.object(download, "build_too_old", lambda *a: False), \
                    mock.patch.object(download, "ask", lambda prompt: ""), \
                    mock.patch.object(download, "quant_menu", lambda vid, draft: (
                        [["Q4_K", "%.1f" % (total / 1e9)]], "1", "1")), \
                    mock.patch.object(download.os.path, "getsize",
                                      lambda path: 10 ** 8), \
                    mock.patch.object(download, "space_ok",
                                      lambda gb: rooms.append(gb)), \
                    contextlib.redirect_stdout(io.StringIO()) as out:
                rc = download.windows("qwen4-35b")
            self.assertEqual(rc, 2, out.getvalue())
            return rooms
        self.assertEqual(asked(), ["%.1f" % (total / 1e9)])
        for name in names[:2]:
            with open(os.path.join("models", name), "wb") as fh:
                fh.write(b"x")
        self.assertEqual(asked(), ["%.1f" % (total / 1e9 - 0.2)])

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
                mock.patch.object(download, "build_too_old", lambda *a, **k: False), \
                mock.patch.object(download, "quant_menu",
                                  lambda vid, draft: ([["Q4_K", "20"]], "1", "1")), \
                mock.patch.object(download, "space_ok", lambda gb: True), \
                mock.patch.object(download, "modules", dict), \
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
