#!/usr/bin/env python3
"""Tests for kiln/core/hardware.py, the model registry and the sizing
arithmetic every launch goes through.

What is worth pinning down is what the scripts trust it for: that two
families never fight over one file in models/, that a weights file is
recognised as the family it belongs to, that the opt-in families stay
opt-in, and that the flags it hands to the start scripts are safe to
splice into a command line unquoted. The Qwen numbers README.md,
docs/models.md and docs/NOTES.md quote are pinned too, so a registry
change that moves them has to say so.

Hermetic: no GPU, no network; VRAM is passed in, and the backend is
pinned to CUDA, which the numbers below are for.
"""
import hermetic  # noqa: F401  (first: moves this to a private copy)
import contextlib
import io
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True
# hardware.py picks the backend at import, from nvidia-smi on PATH, and
# the CI runners have none. Pin it, so every machine tests the same
# numbers; OffCuda below tests the other side.
os.environ["KILN_BACKEND"] = "cuda"
from kiln.core import features, hardware  # noqa: E402

M = hardware.MODELS
CARD_32 = 32607
CARD_24 = 24564
CARD_16 = 16384
CARD_12 = 12288
GEMMA = [f for f in M if M[f]["group"] == "gemma"]
INKLING = ["inkling-mini", "inkling-mini-ablit"]
QWEN4 = ["qwen4-35b", "qwen4-35b-ablit"]
GLIMMER = ["glimmer-30b"]
OPT_IN = [f for f in M if M[f]["group"] not in ("qwen", "qwen4")]


# Read once: a test that patches sys.platform (hardware.sys is sys)
# must not make sized() write out every byte on Windows.
WINDOWS = sys.platform == "win32"


def put(folder, name):
    """A model file that is there. One byte: an empty one is not."""
    with open(os.path.join(folder, name), "wb") as fh:
        fh.write(b"x")


def sized(path, size):
    """A file of `size` bytes that takes no disk space. truncate() makes
    a sparse file on Linux and macOS, but on Windows CPython extends a
    file by writing out every zero: minutes for a 33 GB model on a CI
    runner. So on Windows, mark the file sparse and write its last byte."""
    with open(path, "wb") as fh:
        if size and WINDOWS:
            import ctypes
            import msvcrt
            from ctypes import wintypes
            fsctl_set_sparse = 0x000900C4
            returned = wintypes.DWORD()
            if ctypes.windll.kernel32.DeviceIoControl(
                    wintypes.HANDLE(msvcrt.get_osfhandle(fh.fileno())),
                    fsctl_set_sparse, None, 0, None, 0,
                    ctypes.byref(returned), None):
                fh.seek(size - 1)
                fh.write(b"\0")
                return
        fh.truncate(size)


def setUpModule():
    # No test here reads this checkout's own settings: --pick-on-disk
    # follows a default model saved in them (DefaultModel has its own).
    tmp = tempfile.TemporaryDirectory()
    unittest.addModuleCleanup(tmp.cleanup)
    patch = mock.patch.object(hardware.config, "PATH",
                              os.path.join(tmp.name, "config.json"))
    patch.start()
    unittest.addModuleCleanup(patch.stop)


def output(argv):
    """hardware.py's stdout for argv, from its main()."""
    out = io.StringIO()
    saved = sys.argv
    sys.argv = ["hardware.py"] + argv
    try:
        with contextlib.redirect_stdout(out):
            hardware.main()
    finally:
        sys.argv = saved
    return out.getvalue()


def keys(argv):
    """Run hardware.py's main with argv; KEY=VALUE output as a dict."""
    return dict(line.split("=", 1) for line in output(argv).splitlines()
                if "=" in line)


class Files(unittest.TestCase):
    def test_one_local_name_is_one_file(self):
        # mmproj-F16.gguf is the name unsloth gives both the Qwen and the
        # Gemma projector. Two different files under one local name and
        # the download skips the second as "already present".
        seen = {}
        for fid, fam in M.items():
            for extra in list(fam["mtp_heads"].values()) + list(fam["mmproj"].values()):
                src = (extra.repo, extra.remote)
                self.assertEqual(seen.setdefault(extra.local, src), src,
                                 "%s: %s" % (fid, extra.local))

    def test_weights_names_do_not_collide(self):
        names = {}
        for fid, fam in M.items():
            for q, _ in fam["quants"]:
                for name in hardware.weights_files(fam, q):
                    self.assertNotIn(name, names)
                    names[name] = fid

    def test_weights_are_recognised_as_their_family(self):
        for fid, fam in M.items():
            for q, _ in fam["quants"]:
                for name in hardware.weights_files(fam, q):
                    self.assertEqual(hardware.family_of(name), fid, name)
                    self.assertEqual(hardware.quant_of(fam, name), q, name)

    def test_the_quant_that_serves_comes_from_its_file(self):
        # What kiln tui's dashboard title shows (control.server_facts):
        # every quant of every model, by the name llama-server was given.
        for fid, fam in M.items():
            for q, _ in fam["quants"]:
                name = hardware.weights_file(fam, q)
                self.assertEqual(hardware.served_quant(fam["alias"], name),
                                 q, name)
        q4 = M["qwen4-35b"]
        self.assertEqual(hardware.served_quant(
            q4["alias"], "Qwen4-35B-A3B-Q4_K-00001-of-00003.gguf"), "Q4_K")
        # Anything else is "", and the title shows the model alone.
        for alias, name in (
                # the abliterated file under the stock alias, whose
                # prefix it starts with
                (q4["alias"], "Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf"),
                (M["qwen4-35b-ablit"]["alias"], "Qwen4-35B-A3B-Q4_K-00001-of-00003.gguf"),
                (q4["alias"], "Qwen4-35B-A3B-IQ1_S.gguf"),      # not kiln's
                (q4["alias"], "Qwen4-35B-A3B-Q4_K.bin"),
                (q4["alias"], "none"),          # a router: no one model
                (q4["alias"], ""), (q4["alias"], None),
                ("someone-elses", "Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf"),
                ("", "")):
            self.assertEqual(hardware.served_quant(alias, name), "", name)


class Split(unittest.TestCase):
    """A quant published in parts: llama-server is given part 1 and
    finds the rest by name, so every path that names, finds, sizes or
    downloads weights has to know about the others."""

    fam = M["qwen4-35b"]

    def make(self, tmp, quant, parts=None, sizes=None):
        names = sorted(hardware.weights_files(self.fam, quant))
        for i, name in enumerate(names):
            if parts is not None and i + 1 not in parts:
                continue
            sized(os.path.join(tmp, name), sizes[i] if sizes else 1)
        return os.path.join(tmp, names[0])

    def test_part_one_is_loaded_and_downloaded_last(self):
        self.assertEqual(hardware.weights_file(self.fam, "Q4_K"),
                         "Qwen4-35B-A3B-Q4_K-00001-of-00003.gguf")
        self.assertEqual(hardware.weights_files(self.fam, "Q4_K"),
                         ["Qwen4-35B-A3B-Q4_K-00002-of-00003.gguf",
                          "Qwen4-35B-A3B-Q4_K-00003-of-00003.gguf",
                          "Qwen4-35B-A3B-Q4_K-00001-of-00003.gguf"])
        self.assertEqual(output(["--files", "qwen4-35b", "--quant", "Q4_K"])
                         .split(), hardware.weights_files(self.fam, "Q4_K"))
        # A single-file family is one name, as before.
        self.assertEqual(output(["--files", "base", "--quant", "UD-Q5_K_XL"])
                         .split(), ["Qwen3.8-27B-UD-Q5_K_XL.gguf"])

    def test_the_start_scripts_get_the_suffix(self):
        self.assertEqual(keys(["--variant", "qwen4-35b"])["V_SPLIT"],
                         "-00001-of-00003")
        for fid in M:
            if not M[fid].get("split"):
                self.assertEqual(keys(["--variant", fid])["V_SPLIT"], "", fid)

    def test_a_quant_is_on_disk_only_whole(self):
        with tempfile.TemporaryDirectory() as tmp:
            def pick():
                return keys(["--pick-on-disk", "--models-dir", tmp])["VARIANT"]
            self.make(tmp, "Q4_K", parts={2, 3})
            self.assertEqual(hardware.on_disk("qwen4-35b", tmp), "")
            self.assertEqual(pick(), "")
            self.make(tmp, "Q4_K", parts={1})
            self.assertEqual(hardware.on_disk("qwen4-35b", tmp), "Q4_K")
            self.assertEqual(pick(), "qwen4-35b")

    def test_sizing_counts_every_part(self):
        # Part 1 is 11 MB of metadata. Sized alone, it would leave the
        # whole card for context.
        sizes = [10948032, 27989660224, 4897230240]
        self.assertEqual(sum(sizes), dict(self.fam["quants"])["Q4_K"])
        with tempfile.TemporaryDirectory() as tmp:
            path = self.make(tmp, "Q4_K", sizes=sizes)
            got = keys(["--size-model", path, "--vram", str(CARD_32)])
            want = hardware.gpu_mib(self.fam, "Q4_K", sum(sizes))
            self.assertEqual(int(got["WEIGHTS_MIB"]), want)
            self.assertEqual(int(got["CTX"]),
                             hardware.fam_context(self.fam, CARD_32, want))
            self.assertEqual(got["REC_SAME"], "1")
            os.remove(os.path.join(tmp, hardware.weights_files(
                self.fam, "Q4_K")[0]))
            got = keys(["--size-model", path, "--vram", str(CARD_32)])
            self.assertEqual((got["CTX"], got["ERROR"]), ("0", "missing-part"))

    def test_extras_are_not_weights(self):
        # The status boards find Gemma weights with gemma-4-*.gguf; a head
        # or projector matching that would be listed as a model.
        for fam in M.values():
            for extra in list(fam["mtp_heads"].values()) + list(fam["mmproj"].values()):
                self.assertIsNone(hardware.family_of(extra.local), extra.local)


class Registry(unittest.TestCase):
    SAFE = re.compile(r"^[A-Za-z0-9 ._=-]*$")

    def test_every_family_has_its_fields(self):
        for fid in M:
            v = keys(["--variant", fid])
            self.assertEqual(v["V_ID"], fid)
            for k in ("V_LABEL", "V_REPO", "V_PREFIX", "V_ALIAS", "V_QUANTS",
                      "V_SAMPLING", "V_SPEC_N", "V_MIN_BUILD"):
                self.assertTrue(v.get(k), "%s %s" % (fid, k))

    def test_flags_splice_unquoted(self):
        # start.bat and lib_select.sh paste these into the command line
        # as they are. A quote, % or & would be parsed by cmd.exe.
        for fid in M:
            v = keys(["--variant", fid])
            for k in ("V_SAMPLING", "V_REASONING", "V_MTP_FILES",
                      "V_MMPROJ_FILES", "V_SPEC_N", "V_SPEC_SAMPLING",
                      "V_SPEC_SAMPLING_N", "V_MIN_BUILD",
                      "V_UBATCH", "V_EFFORT", "V_SPLIT"):
                self.assertRegex(v[k], self.SAFE, "%s %s" % (fid, k))

    def test_aliases_are_distinct(self):
        aliases = [fam["alias"] for fam in M.values()]
        self.assertEqual(len(aliases), len(set(aliases)))

    def test_orders_cover_the_registry(self):
        self.assertEqual(sorted(hardware.DISK_ORDER), sorted(M))
        for order in hardware.SIBLINGS.values():
            self.assertTrue(set(order) <= set(M))

    def test_every_family_has_a_score_or_is_said_to_have_none(self):
        # In exactly one of the three, so a new family is not listed
        # by a score nobody gave it, nor left out without a word.
        scored, same, none = (set(hardware.PROGRESS_INDEX),
                              set(hardware.RATED_AS), set(hardware.UNRATED))
        self.assertEqual(sorted(list(scored) + list(same) + list(none)),
                         sorted(M))
        for fid, fam in M.items():
            self.assertEqual(fid in same, fam["uncensored"], fid)
            self.assertEqual(hardware.progress_index(fid) is None,
                             fid in none, fid)

    def test_the_0_to_100_index_is_shown_and_the_other_orders_the_list(self):
        # A model scored from 0 to 100 has the score the list is
        # ordered by as well, or it would be shown but sorted as if
        # nobody had rated it. And the two agree on the order, so the
        # numbers a list shows never run against the order they are in.
        shown, order = hardware.INTELLIGENCE_INDEX, hardware.PROGRESS_INDEX
        self.assertTrue(set(shown) <= set(order))
        self.assertEqual((shown["glimmer-30b"], shown["qwen4-35b"],
                          shown["inkling-mini"]), (31, 24, 19))
        for fid, score in shown.items():
            self.assertTrue(0 <= score <= 100, fid)
        self.assertEqual(sorted(shown, key=shown.get),
                         sorted(shown, key=order.get))
        # No score of its own on either: the model it was made from.
        self.assertEqual(hardware.intelligence_index("qwen4-35b-ablit"), 24)
        self.assertEqual(hardware.intelligence_index("inkling-mini-ablit"),
                         19)
        self.assertIsNone(hardware.intelligence_index("base"))
        self.assertIsNone(hardware.intelligence_index("9b"))

    def test_an_abliterated_build_is_scored_as_the_model_it_came_from(self):
        for fid, base in hardware.RATED_AS.items():
            self.assertFalse(M[base]["uncensored"], base)
            self.assertEqual(M[fid]["group"], M[base]["group"], fid)
            self.assertEqual(hardware.progress_index(fid),
                             hardware.PROGRESS_INDEX[base])

    def test_a_score_changes_nothing_a_start_script_reads(self):
        # It orders a list. What a family launches with and what a card
        # is told to download do not read it.
        said = "".join(keys(["--variant", "glimmer-30b"]))
        self.assertNotIn("INTELLIGENCE", said)
        self.assertNotIn("PROGRESS", said)
        self.assertEqual(hardware.recommend(32607)["family"], "qwen4-35b")
        self.assertEqual(hardware.recommend(24564)["family"], "base")

    def test_qwen_launches_as_before(self):
        for fid in ("base", "ablit", "9b", "4b"):
            v = keys(["--variant", fid])
            self.assertEqual(v["V_SAMPLING"],
                             "--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0")
            self.assertEqual(v["V_SPEC_N"], "3")
            self.assertEqual(v["V_REASONING"], "")
            self.assertEqual(v["V_MIN_BUILD"], "0")
            self.assertEqual(v["V_UBATCH"], "")
            self.assertEqual(v["V_EFFORT"], "")

    def test_sampled_drafts_only_for_the_stock_27b(self):
        # Measured there, on CUDA (the tests pin KILN_BACKEND=cuda). The
        # plain n-max stays 3, for a build without the flag.
        v = keys(["--variant", "base"])
        self.assertEqual((v["V_SPEC_N"], v["V_SPEC_SAMPLING"],
                          v["V_SPEC_SAMPLING_N"]), ("3", "probabilistic", "4"))
        for fid in M:
            if fid != "base":
                v = keys(["--variant", fid])
                self.assertEqual((v["V_SPEC_SAMPLING"], v["V_SPEC_SAMPLING_N"]),
                                 ("", ""), fid)

    def test_qwen4_drafts_two_ahead_but_not_its_ablation(self):
        self.assertEqual(keys(["--variant", "qwen4-35b"])["V_SPEC_N"], "2")
        self.assertEqual(keys(["--variant", "qwen4-35b-ablit"])["V_SPEC_N"], "3")

    def test_only_muse_glimmer_drafts_with_something_other_than_mtp(self):
        # Its draft model is a DFlash-2 drafter: its own --spec-type, in
        # blocks of 16, and its own name in what the start scripts print.
        v = keys(["--variant", "glimmer-30b"])
        self.assertEqual((v["V_SPEC_TYPE"], v["V_DRAFT_NAME"], v["V_SPEC_N"]),
                         ("draft-dflash2", "DFlash", "15"))
        self.assertEqual(hardware.draft_noun(M["glimmer-30b"]), "DFlash drafter")
        for fid in M:
            if fid not in GLIMMER:
                v = keys(["--variant", fid])
                self.assertEqual((v["V_SPEC_TYPE"], v["V_DRAFT_NAME"]),
                                 ("draft-mtp", "MTP"), fid)
                self.assertEqual(hardware.draft_noun(M[fid]), "MTP head")

    def test_only_a_growing_compute_buffer_pins_a_ubatch(self):
        # Everything else launches at the start script's own ubatch, which
        # its sizing (COMPUTE_BUF_MIB) already assumes. Inkling, Qwen4 and
        # Muse Glimmer have a compute buffer that grows with context,
        # sized for one ubatch, so they launch at that one.
        pinned = [f for f in M if keys(["--variant", f])["V_UBATCH"]]
        self.assertEqual(sorted(pinned), sorted(INKLING + QWEN4 + GLIMMER))
        for fid in M:
            if fid not in pinned:
                self.assertEqual(hardware.ctx_bytes(M[fid]), M[fid]["kv_bytes"])
            else:
                self.assertGreater(M[fid]["ubatch_ctx_bytes"], 0, fid)


class OptIn(unittest.TestCase):
    def test_opt_in_lines_are_never_picked_for_you(self):
        self.assertTrue(set(GEMMA) | set(INKLING) | set(GLIMMER)
                        <= set(OPT_IN))
        self.assertFalse(set(QWEN4) & set(OPT_IN))
        for vram in range(6000, 98000, 1024):
            plan = hardware.recommend(vram)
            if plan:
                self.assertNotIn(plan["family"], OPT_IN, vram)

    def test_qwen4_is_picked_where_it_clears_the_bar_on_cuda(self):
        # The tests run as CUDA. Stock only: the ablation is a choice.
        for vram in range(6000, 131072, 512):
            plan = hardware.recommend(vram)
            if plan and plan["family"] == "qwen4-35b":
                self.assertGreaterEqual(plan["ctx"], hardware.MIN_CTX, vram)
                self.assertFalse(plan.get("below_min"), vram)
            elif plan:
                self.assertIsNone(hardware.plan_for(vram, "qwen4-35b"), vram)
        self.assertEqual(hardware.recommend(CARD_32)["family"], "qwen4-35b")
        self.assertEqual(hardware.recommend(49140)["family"], "qwen4-35b")
        self.assertEqual(hardware.recommend(CARD_24)["family"], "base")
        self.assertNotIn("qwen4-35b-ablit",
                         {(hardware.recommend(v) or {}).get("family")
                          for v in range(6000, 131072, 512)})

    def test_off_cuda_the_pick_is_qwen38(self):
        # Qwen4 was tuned and measured on CUDA only.
        self.addCleanup(hardware.set_backend, True)
        hardware.set_backend(False)
        for vram in (CARD_24, CARD_32, 49140, 98304):
            self.assertEqual(hardware.recommend(vram)["family"], "base", vram)

    def test_e4b_is_never_suggested(self):
        quiet = [f for f in M if not M[f].get("suggest", True)]
        self.assertEqual(quiet, ["gemma-e4b"])
        for order in [hardware.FAMILY_ORDER] + list(hardware.SIBLINGS.values()):
            self.assertFalse(set(quiet) & set(order))
        with tempfile.TemporaryDirectory() as tmp:
            # A 31B on cards too small for it points at a sibling.
            path = os.path.join(tmp, "gemma-4-31B-it-UD-Q5_K_XL.gguf")
            sized(path, 21890429888)
            for vram in (CARD_24, CARD_16, CARD_12, 8192, 6144):
                rec = keys(["--size-model", path, "--vram", str(vram)])
                self.assertNotEqual(rec.get("REC_FAMILY"), "gemma-e4b", vram)
            self.assertEqual(keys(["--size-model", path, "--vram",
                                   str(CARD_24)])["REC_FAMILY"], "gemma-26b")

    def test_disk_pick_prefers_qwen(self):
        with tempfile.TemporaryDirectory() as tmp:
            def pick():
                return keys(["--pick-on-disk", "--models-dir", tmp])["VARIANT"]
            self.assertEqual(pick(), "")
            put(tmp, "gemma-4-E4B-it-Q8_0.gguf")
            self.assertEqual(pick(), "gemma-e4b")
            put(tmp, "gemma-4-12b-it-IQ4_XS.gguf")
            self.assertEqual(pick(), "gemma-12b")
            put(tmp, "Qwen3.8-9B-Q8_0.gguf")
            self.assertEqual(pick(), "9b")

    def test_an_empty_file_is_not_a_model_on_disk(self):
        # What a failed download or a full disk leaves. A better quant
        # that is empty once hid the good one, and kiln start named it.
        fam = M["qwen4-35b"]
        with tempfile.TemporaryDirectory() as tmp:
            def empty(name):
                open(os.path.join(tmp, name), "wb").close()

            def pick():
                return keys(["--pick-on-disk", "--models-dir", tmp])["VARIANT"]
            empty("Qwen3.8-9B-Q8_0.gguf")
            self.assertEqual(hardware.on_disk("9b", tmp), "")
            self.assertEqual(pick(), "")
            put(tmp, "Qwen3.8-9B-Q5_K_M.gguf")
            self.assertEqual(hardware.on_disk("9b", tmp), "Q5_K_M")
            self.assertEqual(pick(), "9b")
            # kiln rm still finds the empty one.
            self.assertEqual(hardware.removable("9b", tmp)[0],
                             ["Qwen3.8-9B-Q8_0.gguf", "Qwen3.8-9B-Q5_K_M.gguf"])
            # One empty part, and a quant in parts is not whole.
            names = hardware.weights_files(fam, "Q4_K")
            for name in names:
                put(tmp, name)
            self.assertEqual(hardware.on_disk("qwen4-35b", tmp), "Q4_K")
            empty(names[0])
            self.assertEqual(hardware.on_disk("qwen4-35b", tmp), "")

    def test_disk_pick_runs_inkling_only_when_alone(self):
        with tempfile.TemporaryDirectory() as tmp:
            def pick():
                return keys(["--pick-on-disk", "--models-dir", tmp])["VARIANT"]
            # Its projector is not weights.
            put(tmp, "mmproj-Inkling-2-Mini-BF16.gguf")
            self.assertEqual(pick(), "")
            put(tmp, "Inkling-2-Mini-IQ4_NL.gguf")
            self.assertEqual(pick(), "inkling-mini")
            put(tmp, "Qwen3.8-4B-Q8_0.gguf")
            self.assertEqual(pick(), "4b")

    def test_disk_pick_runs_muse_glimmer_only_when_alone(self):
        with tempfile.TemporaryDirectory() as tmp:
            def pick():
                return keys(["--pick-on-disk", "--models-dir", tmp])["VARIANT"]
            # Its drafter and its projector are not weights.
            for extra in ("dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
                          "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf"):
                put(tmp, extra)
            self.assertEqual(pick(), "")
            put(tmp, "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")
            self.assertEqual(pick(), "glimmer-30b")
            self.assertEqual(hardware.family_of(
                "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"), "glimmer-30b")
            put(tmp, "Qwen3.8-4B-Q8_0.gguf")
            self.assertEqual(pick(), "4b")

    def test_disk_pick_runs_qwen4_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            def pick():
                return keys(["--pick-on-disk", "--models-dir", tmp])["VARIANT"]
            # Its head and projector are not weights.
            for extra in ("mtp-Qwen4-35B-A3B-Q8_0.gguf",
                          "mmproj-Qwen4-35B-A3B-Q8_0.gguf"):
                put(tmp, extra)
            self.assertEqual(pick(), "")
            put(tmp, "Inkling-2-Mini-IQ4_NL.gguf")
            put(tmp, "Qwen3.8-27B-UD-Q5_K_XL.gguf")
            self.assertEqual(pick(), "base")
            # Qwen4 heads every list, so it runs ahead of the others.
            for name in hardware.weights_files(M["qwen4-35b"], "Q4_K"):
                put(tmp, name)
            self.assertEqual(pick(), "qwen4-35b")

    def test_qwen4_heads_the_registry(self):
        self.assertEqual(list(M)[:2], ["qwen4-35b", "qwen4-35b-ablit"])
        self.assertEqual(hardware.DISK_ORDER[:2], ["qwen4-35b", "qwen4-35b-ablit"])

    def test_disk_pick_takes_stock_qwen4_over_abliterated(self):
        # As for Qwen3.8: stock first. The abliterated file starts with
        # the stock prefix, so on its own it must not read as stock.
        with tempfile.TemporaryDirectory() as tmp:
            def pick():
                return keys(["--pick-on-disk", "--models-dir", tmp])["VARIANT"]
            put(tmp, "Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf")
            self.assertEqual(hardware.on_disk("qwen4-35b", tmp), "")
            self.assertEqual(pick(), "qwen4-35b-ablit")
            for name in hardware.weights_files(M["qwen4-35b"], "Q4_K"):
                put(tmp, name)
            self.assertEqual(pick(), "qwen4-35b")

    def test_disk_pick_takes_stock_inkling_over_abliterated(self):
        # As for Qwen: stock first. The abliterated file starts with the
        # stock prefix, so on its own it must not read as stock.
        with tempfile.TemporaryDirectory() as tmp:
            def pick():
                return keys(["--pick-on-disk", "--models-dir", tmp])["VARIANT"]
            put(tmp, "Inkling-2-Mini-abliterated-IQ4_NL.gguf")
            self.assertEqual(hardware.on_disk("inkling-mini", tmp), "")
            self.assertEqual(pick(), "inkling-mini-ablit")
            put(tmp, "Inkling-2-Mini-Q8_0.gguf")
            self.assertEqual(pick(), "inkling-mini")


class MinCtx(unittest.TestCase):
    """KILN_MIN_CTX is read on import, so a value it could not read
    raised there and took every feature that sizes along."""

    def test_what_it_takes(self):
        for text, want in ((None, 98304), ("", 98304), ("  ", 98304),
                           ("98304", 98304), ("0", 0), (" 32768 ", 32768),
                           ("96K", 98304), ("128k", 131072), ("64 K", 65536)):
            with self.subTest(text=text), \
                    contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(hardware.min_ctx(text), want)
                self.assertEqual(err.getvalue(), "")

    def test_anything_else_is_said_once_and_not_used(self):
        for text in ("lots", "-5", "1e5", "96KB", "9.5K", "K"):
            with self.subTest(text=text), \
                    contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(hardware.min_ctx(text), 98304)
                self.assertEqual(err.getvalue().count("KILN_MIN_CTX=" + text), 1)

    def test_the_import_survives_it(self):
        code = ("import sys; sys.dont_write_bytecode = True; "
                "sys.path.insert(0, sys.argv[1]); "
                "from kiln.core import hardware; print(hardware.MIN_CTX)")
        for text, want in (("", "98304"), ("lots", "98304"), ("64K", "65536")):
            with self.subTest(text=text):
                r = subprocess.run([sys.executable, "-c", code, ROOT],
                                   env=dict(os.environ, KILN_MIN_CTX=text),
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   universal_newlines=True, timeout=60)
                self.assertEqual(r.stdout.strip(), want, r.stderr)
                self.assertEqual(r.stderr.count("KILN_MIN_CTX"), text == "lots")


class InklingAbliterated(unittest.TestCase):
    """The abliterated build is ggml-org's files patched in place, so it
    is the stock build in everything but its weights and its name."""

    NAMED = {"V_ID", "V_LABEL", "V_REPO", "V_PREFIX", "V_ALIAS",
             "V_UNCENSORED"}

    def test_launches_exactly_as_stock(self):
        stock = keys(["--variant", "inkling-mini"])
        ablit = keys(["--variant", "inkling-mini-ablit"])
        self.assertEqual(set(stock), set(ablit))
        for k in set(stock) - self.NAMED:
            self.assertEqual(ablit[k], stock[k], k)
        self.assertEqual(ablit["V_UNCENSORED"], "1")
        self.assertEqual(stock["V_UNCENSORED"], "0")
        self.assertEqual(ablit["V_ALIAS"], "inkling-2-mini-abliterated")

    def test_same_quants_same_bytes(self):
        # Requantized to the original types, so the files are the same
        # size, and every context number is the stock one.
        self.assertEqual(M["inkling-mini-ablit"]["quants"],
                         M["inkling-mini"]["quants"])
        for vram in (CARD_16, CARD_24, CARD_32, 49140):
            stock = hardware.recommend(vram, family="inkling-mini")
            ablit = hardware.recommend(vram, family="inkling-mini-ablit")
            if stock is None:
                self.assertIsNone(ablit, vram)
                continue
            self.assertEqual(dict(ablit, family="inkling-mini"), stock, vram)

    def test_shares_the_stock_projector(self):
        # Byte-identical to ggml-org's, so the second build downloads
        # weights only.
        self.assertEqual(M["inkling-mini-ablit"]["mmproj"],
                         M["inkling-mini"]["mmproj"])
        for p in M["inkling-mini-ablit"]["mmproj"].values():
            self.assertEqual(p.repo, hardware.INKLING_REPO)
        rec = keys(["--recommend", "--vram", str(CARD_32),
                    "--family", "inkling-mini-ablit"])
        self.assertEqual(rec["REC_REPO"], hardware.INKLING_ABLIT_REPO)
        self.assertEqual(rec["REC_MMPROJ_REPO"], hardware.INKLING_REPO)
        self.assertEqual(rec["REC_MMPROJ_LOCAL"],
                         "mmproj-Inkling-2-Mini-BF16.gguf")

    def test_files_are_told_apart(self):
        # "Inkling-2-Mini-" is a prefix of the abliterated names.
        for q, _ in M["inkling-mini"]["quants"]:
            self.assertEqual(hardware.family_of(
                "Inkling-2-Mini-abliterated-%s.gguf" % q), "inkling-mini-ablit")
            self.assertEqual(hardware.family_of(
                "Inkling-2-Mini-%s.gguf" % q), "inkling-mini")
            self.assertEqual(hardware.quant_of(
                M["inkling-mini-ablit"],
                "Inkling-2-Mini-abliterated-%s.gguf" % q), q)

    def test_sized_as_itself_on_disk(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "Inkling-2-Mini-abliterated-IQ4_NL.gguf")
            sized(path, 17627940768)
            rec = keys(["--size-model", path, "--vram", str(CARD_32)])
            self.assertEqual(rec["FAMILY"], "inkling-mini-ablit")
            self.assertEqual(rec["REC_FAMILY"], "inkling-mini-ablit")
            self.assertEqual(rec["REC_SAME"], "1")
            # On a 24 GB NVIDIA card it clears the bar too, as stock does
            # since llama.cpp stopped building the bias in full on CUDA
            # (the tests pin KILN_BACKEND=cuda).
            rec = keys(["--size-model", path, "--vram", str(CARD_24)])
            self.assertEqual(rec["REC_FAMILY"], "inkling-mini-ablit")
            self.assertEqual(rec["REC_SAME"], "1")



class DefaultModel(unittest.TestCase):
    """What a start with no model named runs: the user's own default
    (kiln default) when it is on disk, else as before."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.models = os.path.join(tmp.name, "models")
        os.makedirs(self.models)
        self.config = os.path.join(tmp.name, ".kiln", "config.json")
        patch = mock.patch.object(hardware.config, "PATH", self.config)
        patch.start()
        self.addCleanup(patch.stop)
        for fid, quant in (("base", "UD-Q5_K_XL"), ("qwen4-35b", "Q4_K"),
                           ("9b", "Q8_0")):
            self.put(fid, quant)

    def files(self, fid, quant):
        return [os.path.join(self.models, n)
                for n in hardware.weights_files(M[fid], quant)]

    def put(self, fid, quant):
        for path in self.files(fid, quant):
            put(self.models, os.path.basename(path))

    def pick(self):
        return keys(["--pick-on-disk", "--models-dir", self.models])["VARIANT"]

    def test_with_no_default_the_order_is_kilns_own(self):
        self.assertEqual(self.pick(), "qwen4-35b")
        self.assertFalse(os.path.exists(self.config))

    def test_the_default_is_what_starts(self):
        hardware.config.set_default_model("9b")
        self.assertEqual(self.pick(), "9b")
        hardware.config.set_default_model("")
        self.assertEqual(self.pick(), "qwen4-35b")

    def test_a_default_that_is_not_on_disk_is_passed_over(self):
        # Set before its download, and again after kiln rm took it.
        hardware.config.set_default_model("gemma-12b")
        self.assertEqual(self.pick(), "qwen4-35b")
        self.put("gemma-12b", "Q8_0")
        self.assertEqual(self.pick(), "gemma-12b")
        for path in self.files("gemma-12b", "Q8_0"):
            os.remove(path)
        self.assertEqual(self.pick(), "qwen4-35b")
        self.assertEqual(hardware.config.default_model(), "gemma-12b")

    def test_a_name_this_kiln_does_not_know_is_passed_over(self):
        # A newer kiln's model, or a typo made by hand in the file.
        for name in ("some-future-model", "", "BASE"):
            with self.subTest(name=name):
                os.makedirs(os.path.dirname(self.config), exist_ok=True)
                with open(self.config, "w") as fh:
                    fh.write('{"default_model": "%s"}' % name)
                self.assertEqual(self.pick(), "qwen4-35b")

    def test_nothing_on_disk_is_still_nothing(self):
        hardware.config.set_default_model("base")
        empty = os.path.join(os.path.dirname(self.models), "none")
        os.makedirs(empty)
        self.assertEqual(
            keys(["--pick-on-disk", "--models-dir", empty])["VARIANT"], "")

    def test_the_rule_itself(self):
        have = {"ablit", "9b"}.__contains__
        self.assertEqual(hardware.default_pick(have), "ablit")
        self.assertEqual(hardware.default_pick(have, "9b"), "9b")
        self.assertEqual(hardware.default_pick(have, "base"), "ablit")
        self.assertEqual(hardware.default_pick(have, "nope"), "ablit")
        self.assertEqual(hardware.default_pick(lambda f: False, "9b"), "")


class Removable(unittest.TestCase):
    """What kiln rm deletes: a family's own files, found by their exact
    registry names, and a shared head or projector only once no other
    model on disk uses it."""

    def touch(self, tmp, *names):
        for name in names:
            with open(os.path.join(tmp, name), "wb") as fh:
                fh.write(b"x")

    def test_every_part_of_every_quant_part_1_first(self):
        fam = M["qwen4-35b"]
        with tempfile.TemporaryDirectory() as tmp:
            parts = hardware.parts_of(hardware.weights_file(fam, "Q4_K"))
            self.touch(tmp, *parts)
            # A quant whose download stopped after one part.
            stray = hardware.parts_of(hardware.weights_file(fam, "Q8_0"))[1]
            self.touch(tmp, stray)
            names, kept = hardware.removable("qwen4-35b", tmp)
            self.assertEqual(sorted(names), sorted(parts + [stray]))
            self.assertEqual([n for n in names if n in parts], parts)
            self.assertEqual(kept, [])

    def test_never_the_abliterated_build_sharing_its_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            q4 = hardware.parts_of(hardware.weights_file(M["qwen4-35b"],
                                                         "Q4_K"))
            ablit = hardware.weights_file(M["qwen4-35b-ablit"], "Q4_K")
            ink = hardware.weights_file(M["inkling-mini"], "IQ4_NL")
            ink_ablit = hardware.weights_file(M["inkling-mini-ablit"],
                                              "IQ4_NL")
            self.touch(tmp, ablit, ink, ink_ablit, *q4)
            self.assertNotIn(ablit, hardware.removable("qwen4-35b", tmp)[0])
            self.assertEqual(hardware.removable("inkling-mini", tmp)[0],
                             [ink])
            self.assertEqual(hardware.removable("inkling-mini-ablit", tmp)[0],
                             [ink_ablit])

    def test_a_shared_head_stays_while_another_model_uses_it(self):
        head = "mtp-Qwen3.8-27B-Q8_0.gguf"
        proj = "mmproj-F16.gguf"
        base = hardware.weights_file(M["base"], "UD-Q5_K_XL")
        ablit = hardware.weights_file(M["ablit"], "UD-Q5_K_XL")
        with tempfile.TemporaryDirectory() as tmp:
            self.touch(tmp, base, ablit, head, proj)
            names, kept = hardware.removable("base", tmp)
            self.assertEqual(names, [base])
            self.assertEqual(kept, [(head, "ablit"), (proj, "ablit")])
            os.remove(os.path.join(tmp, ablit))
            names, kept = hardware.removable("base", tmp)
            self.assertEqual(names, [base, head, proj])
            self.assertEqual(kept, [])

    def test_nothing_on_disk_is_nothing_to_delete(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(hardware.removable("gemma-12b", tmp), ([], []))

class Sizing(unittest.TestCase):
    def plan(self, vram, fam=None):
        return hardware.recommend(vram, family=fam)

    def test_qwen_numbers_the_docs_quote(self):
        # README "What each card is recommended" (24 GB), docs/models.md's
        # Qwen3.8 tables and VRAM budget, docs/NOTES.md "114,688": the
        # 27B on a 32 GB card, which still runs it when asked.
        p = self.plan(CARD_32, "base")
        self.assertEqual((p["family"], p["quant"], p["mtp"], p["mmproj"],
                          p["ctx"]),
                         ("base", "UD-Q5_K_XL", "q8_0", "f16", 114688))
        p = self.plan(CARD_24)
        self.assertEqual((p["family"], p["quant"], p["mtp"]),
                         ("base", "UD-IQ4_XS", "q4_0"))

    def test_gemma_per_card(self):
        # docs/models.md's "if you ask for Gemma 4" table.
        # 32 GB: UD-Q5_K_XL with MTP and vision needs ~33 GB at 96K on
        # the 5090 (measured), so the smaller quant is the right answer.
        want = {CARD_32: ("gemma-31b", "UD-Q4_K_XL", "q8_0"),
                CARD_24: ("gemma-26b", "UD-Q4_K_XL", "q8_0"),
                CARD_16: ("gemma-12b", "UD-Q5_K_XL", "q8_0"),
                CARD_12: ("gemma-12b", "IQ4_XS", None)}
        for vram, expect in want.items():
            plan = next(p for p in (hardware.plan_for(vram, f)
                                    for f in hardware.SIBLINGS["gemma"]) if p)
            self.assertEqual((plan["family"], plan["quant"], plan["mtp"]),
                             expect)
            self.assertGreaterEqual(plan["ctx"], hardware.MIN_CTX)

    def test_inkling_per_card(self):
        # docs/models.md's "if you ask for Inkling 2 Mini" table, and the 256K
        # docs/NOTES.md says loaded on the 5090. On CUDA its compute buffer grows
        # only ~10 B a token per ubatch row at 1024 (#33063).
        fam = M["inkling-mini"]
        self.assertEqual(hardware.ctx_bytes(fam), 17408 + 1024 * 10)
        want = {CARD_24: ("IQ4_NL", "bf16", 106496),
                CARD_32: ("IQ4_NL", "bf16", 262144),
                49140: ("Q8_0", "bf16", 262144)}
        for vram, expect in want.items():
            plan = hardware.plan_for(vram, "inkling-mini")
            self.assertEqual((plan["quant"], plan["mmproj"], plan["ctx"]),
                             expect, vram)
            self.assertIsNone(plan["mtp"])
            self.assertFalse(plan.get("below_min"), vram)
        self.assertIsNone(hardware.recommend(CARD_16, family="inkling-mini"))

    def test_inkling_launches_with_its_own_flags(self):
        v = keys(["--variant", "inkling-mini"])
        self.assertEqual(v["V_SAMPLING"],
                         "--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0")
        self.assertEqual(v["V_REASONING"], "")
        self.assertEqual(v["V_MIN_BUILD"], "12942")
        self.assertEqual(v["V_UBATCH"], "1024")
        self.assertEqual(v["V_EFFORT"], "medium")
        self.assertEqual(v["V_MTP"], "0")
        self.assertEqual(v["V_MTP_FILES"], "")
        self.assertEqual(v["V_MMPROJ_FILES"],
                         "mmproj-Inkling-2-Mini-BF16.gguf "
                         "mmproj-Inkling-2-Mini-Q8_0.gguf")

    def test_glimmer_per_card(self):
        # docs/models.md's "if you ask for Muse Glimmer 1.5" table. 32 GB:
        # the 960K docs/NOTES.md says loaded on the 5090 at 28,706 MiB.
        # Every card that runs it keeps the drafter and the projector.
        fam = M["glimmer-30b"]
        self.assertEqual(hardware.ctx_bytes(fam), 7072 + 1024 * 3)
        want = {CARD_24: 274432, CARD_32: 983040, 49140: 1048576}
        for vram, ctx in want.items():
            plan = hardware.plan_for(vram, "glimmer-30b")
            self.assertEqual((plan["quant"], plan["mtp"], plan["mmproj"],
                              plan["ctx"]), ("Q4_K", "q4_k", "q4_1", ctx), vram)
            self.assertFalse(plan.get("below_min"), vram)
        self.assertIsNone(hardware.recommend(CARD_16, family="glimmer-30b"))

    def test_a_projector_of_any_precision_outranks_none(self):
        # Muse Glimmer's one projector is q4_1. Scored as no projector,
        # it was dropped on a 32 GB card for 40K more context.
        with_it = hardware.plan_for(CARD_32, "glimmer-30b")
        self.assertEqual(with_it["mmproj"], "q4_1")
        # The Qwen ones keep their order: f16 over q8_0 over none.
        self.assertEqual(hardware.plan_for(CARD_32, "base")["mmproj"], "f16")

    def test_glimmer_weights_leave_the_embeddings_in_ram(self):
        # token_embd: 202,048 x 6,656 at Q4_K, 4.5 bits a weight.
        fam = M["glimmer-30b"]
        table = 202048 * 6656 * 9 // 16
        (quant, nbytes), = fam["quants"]
        self.assertEqual(fam["host_bytes"][quant], table)
        self.assertEqual(hardware.gpu_mib(fam, quant, nbytes),
                         hardware.mib(nbytes - table))

    def test_glimmer_launches_with_its_own_flags(self):
        v = keys(["--variant", "glimmer-30b"])
        self.assertEqual(v["V_SAMPLING"],
                         "--temp 1.0 --top-p 0.95 --top-k 64 --min-p 0.0")
        self.assertEqual(v["V_REASONING"], "")
        self.assertEqual(v["V_EFFORT"], "")     # the template's own, xhigh
        self.assertEqual(v["V_MIN_BUILD"], "13489")
        self.assertEqual(v["V_UBATCH"], "1024")
        self.assertEqual(v["V_MTP"], "1")
        self.assertEqual(v["V_MTP_FILES"],
                         "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")
        self.assertEqual(v["V_MMPROJ_FILES"],
                         "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf")
        self.assertEqual(v["V_QUANTS"], "Q4_K")
        self.assertEqual(v["V_ALIAS"], "muse-glimmer-1.5-30b")
        self.assertEqual(hardware.weights_file(M["glimmer-30b"], "Q4_K"),
                         "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")

    def test_glimmer_table_names_its_drafter(self):
        out = output(["--table", "glimmer"])
        self.assertIn("**Muse Glimmer 1.5 30B** (with DFlash q4_k + vision "
                      "q4_1)", out)
        self.assertIn("| Card | Model | Quant | DFlash | Vision | Context |", out)
        self.assertIn("| 32 GB | Muse Glimmer 1.5 30B | `Q4_K` | q4_k | q4_1 "
                      "| 960K |", out)
        # The others keep their column.
        self.assertIn("| Card | Model | Quant | MTP | Vision | Context |",
                      output(["--table", "qwen4"]))

    def test_qwen4_per_card(self):
        # docs/models.md's "if you ask for Qwen4-35B-A3B" table. 32 GB: the
        # 228K docs/NOTES.md says loaded on the 5090 at 28,273 MiB.
        fam = M["qwen4-35b"]
        self.assertEqual(hardware.ctx_bytes(fam), 13600 + 512 * 8)
        want = {CARD_32: ("Q4_K", "q8_0", "q8_0", 233472),
                49140: ("Q8_0", "q8_0", "q8_0", 282624)}
        for vram, expect in want.items():
            plan = hardware.plan_for(vram, "qwen4-35b")
            self.assertEqual((plan["quant"], plan["mtp"], plan["mmproj"],
                              plan["ctx"]), expect, vram)
        # Q4_K puts 19,861 MiB on the GPU before any context: 24 GB gets
        # a short window, flagged, with no head and no projector.
        self.assertIsNone(hardware.plan_for(CARD_24, "qwen4-35b"))
        plan = hardware.recommend(CARD_24, family="qwen4-35b")
        self.assertEqual((plan["quant"], plan["mtp"], plan["mmproj"],
                          plan["ctx"]), ("Q4_K", None, None, 24576))
        self.assertTrue(plan["below_min"])
        self.assertIsNone(hardware.recommend(CARD_16, family="qwen4-35b"))

    def test_qwen4_weights_leave_the_ngram_table_on_disk(self):
        # per_layer_token_embd: 160,003,584 x 128 at IQ4_NL (18 bytes a
        # block of 32), in both quants.
        fam = M["qwen4-35b"]
        table = 160003584 * 128 // 32 * 18
        for quant, nbytes in fam["quants"]:
            self.assertEqual(fam["host_bytes"][quant], table)
            self.assertEqual(hardware.gpu_mib(fam, quant, nbytes),
                             hardware.mib(nbytes - table))

    def test_qwen4_window_is_not_cut_at_256k(self):
        # --size-model used to cap every family at 262144 whatever its own
        # max_ctx. Qwen4's native window is 1M.
        with tempfile.TemporaryDirectory() as tmp:
            fam = M["qwen4-35b"]
            names = sorted(hardware.weights_files(fam, "Q4_K"))
            for name in names:
                put(tmp, name)
            path = os.path.join(tmp, names[1])
            sized(path, dict(fam["quants"])["Q4_K"])
            ctx = int(keys(["--size-model", os.path.join(tmp, names[0]),
                            "--vram", "49140"])["CTX"])
            self.assertGreater(ctx, 262144)
            self.assertLessEqual(ctx, 1048576)
            # Families whose window is 256K stay there.
            path = os.path.join(tmp, "Qwen3.8-4B-Q4_K_M.gguf")
            sized(path, 2783446304)
            self.assertEqual(int(keys(["--size-model", path, "--vram",
                                       "49140"])["CTX"]), 262144)

    def test_qwen4_launches_with_its_own_flags(self):
        v = keys(["--variant", "qwen4-35b"])
        self.assertEqual(v["V_SAMPLING"],
                         "--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0")
        self.assertEqual(v["V_REASONING"], "")
        self.assertEqual(v["V_EFFORT"], "")     # the template knows no medium
        self.assertEqual(v["V_MIN_BUILD"], "13005")
        self.assertEqual(v["V_UBATCH"], "512")
        self.assertEqual(v["V_MTP"], "1")
        self.assertEqual(v["V_MTP_FILES"],
                         "mtp-Qwen4-35B-A3B-Q8_0.gguf "
                         "mtp-Qwen4-35B-A3B-Q4_0.gguf")
        self.assertEqual(v["V_MMPROJ_FILES"], "mmproj-Qwen4-35B-A3B-Q8_0.gguf")
        self.assertEqual(v["V_QUANTS"], "Q8_0 Q4_K")
        self.assertEqual(v["V_ALIAS"], "qwen4-35b-a3b")

    def test_e4b_weights_leave_the_embeddings_in_ram(self):
        fam = M["gemma-e4b"]
        q8 = dict(fam["quants"])["UD-Q8_K_XL"]
        self.assertEqual(hardware.gpu_mib(fam, "UD-Q8_K_XL", q8),
                         hardware.mib(q8) - 2856)
        self.assertEqual(hardware.gpu_mib(M["gemma-12b"], "Q8_0", 2 ** 30), 1024)

    def test_e4b_stops_at_its_window(self):
        self.assertEqual(self.plan(CARD_32, "gemma-e4b")["ctx"], 131072)

    def test_pinned_family_on_a_small_card_gets_a_plan(self):
        # 16 GB cannot hold the 31.5 GB or 20.9 GB Qwen quants, but smaller
        # ones load. Pinning the family must give the best of those, flagged,
        # rather than a refusal.
        p = self.plan(CARD_16, "base")
        self.assertIsNotNone(p)
        self.assertGreater(p["ctx"], 0)
        self.assertTrue(p.get("below_min") or p.get("below_quality"))
        self.assertLess(p["quant_bytes"], self.plan(CARD_32, "base")["quant_bytes"])

    def test_a_named_quant_below_the_floor_keeps_its_head_and_vision(self):
        # The floor is for kiln's own pick. A named quant under it was
        # never scored, so it got the roomiest plan: no head, no vision.
        p = hardware.recommend(CARD_24, "base", "UD-Q3_K_XL")
        self.assertTrue(p["mtp"])
        self.assertTrue(p["mmproj"])
        self.assertGreaterEqual(p["ctx"], hardware.MIN_CTX)
        self.assertTrue(p["below_quality"])
        self.assertNotIn("below_min", p)
        # Under the bar whatever is left out: still the roomiest.
        p = hardware.recommend(CARD_16, "base", "UD-IQ3_S")
        self.assertEqual((p["mtp"], p["mmproj"]), (None, None))
        self.assertTrue(p["below_min"])

    def test_pinned_family_at_32_gb_is_unchanged(self):
        p = self.plan(CARD_32, "base")
        self.assertEqual((p["quant"], p["mtp"], p["mmproj"], p["ctx"]),
                         ("UD-Q5_K_XL", "q8_0", "f16", 114688))
        self.assertNotIn("below_min", p)
        self.assertNotIn("below_quality", p)

    def test_pinned_family_that_nothing_loads_in_is_none(self):
        self.assertIsNone(self.plan(2000, "base"))
        r = keys(["--recommend", "--vram", "2000", "--family", "base"])
        self.assertEqual((r["REC_OK"], r["REC_REASON"]), ("0", "does-not-fit"))

    def test_pinned_quant_is_not_swapped_for_another(self):
        # Nothing loads at the pinned quant, so the answer is nothing: a
        # different quant that happens to load is not what was asked for.
        self.assertIsNone(hardware.recommend(CARD_16, family="base",
                                             quant="UD-Q5_K_XL"))

    def test_pinned_family_below_quality_is_reported(self):
        r = keys(["--recommend", "--vram", str(CARD_16), "--family", "base"])
        self.assertEqual((r["REC_OK"], r["REC_FAMILY"]), ("1", "base"))
        self.assertEqual(r["REC_BELOW_QUALITY"], "1")

    def test_a_pinned_quant_is_flagged_by_what_it_misses(self):
        # UD-IQ2_S is past the quality floor, but its window clears the bar
        # on a 32 GB card: below quality, not below the bar.
        p = hardware.recommend(CARD_32, family="base", quant="UD-IQ2_S")
        self.assertIn("below_quality", p)
        self.assertNotIn("below_min", p)
        # UD-IQ3_S gets too little window on a 16 GB card.
        p = hardware.recommend(CARD_16, family="base", quant="UD-IQ3_S")
        self.assertIn("below_min", p)
        self.assertLess(p["ctx"], hardware.MIN_CTX)

    def test_flags_say_what_a_plan_misses(self):
        # below_min exactly when the window is under the bar, and
        # below_quality exactly when the quant is past the family's floor.
        for vram in range(2048, 98304, 4096):
            plans = [hardware.recommend(vram)]
            for fid, fam in M.items():
                plans.append(hardware.recommend(vram, family=fid))
                for quant in [None] + [q for q, _ in fam["quants"]]:
                    for relaxed in (True, False):
                        plans.append(hardware.plan_for(vram, fid, quant, relaxed))
            for p in plans:
                if p is None:
                    continue
                names = [q for q, _ in M[p["family"]]["quants"]]
                floor = M[p["family"]].get("min_quality", len(names) - 1)
                where = (vram, p["family"], p["quant"])
                self.assertEqual("below_min" in p, p["ctx"] < hardware.MIN_CTX, where)
                self.assertEqual("below_quality" in p,
                                 names.index(p["quant"]) > floor, where)


class Slots(unittest.TestCase):
    """kiln slots: what kiln suggests for a window, what a client is
    told of one that is shared, the RAM for the conversations that
    wait, and the rows the start scripts read all of it from."""
    K = 1024

    def test_a_window_is_shared_once_the_main_one_keeps_its_minimum(self):
        k = self.K
        self.assertEqual((hardware.MIN_CTX, hardware.SLOT_CTX,
                          hardware.SLOTS_SUGGESTED), (96 * k, 32 * k, 4))
        for ctx, want in ((0, 1), (16 * k, 1), (96 * k, 1), (112 * k, 1),
                          (128 * k, 2), (159 * k, 2), (160 * k, 3),
                          (191 * k, 3), (192 * k, 4), (256 * k, 4),
                          (1024 * k, 4)):
            with self.subTest(ctx=ctx):
                self.assertEqual(hardware.slots_for(ctx), want)

    def test_a_client_is_told_the_window_less_the_others_share(self):
        k = self.K
        for ctx, slots, want in ((228 * k, 1, 228 * k), (228 * k, 2, 196 * k),
                                 (220 * k, 4, 124 * k), (960 * k, 4, 864 * k),
                                 # Too small to share: never under half.
                                 (64 * k, 4, 32 * k), (112 * k, 2, 80 * k),
                                 (0, 4, 0), (0, 1, 0)):
            with self.subTest(ctx=ctx, slots=slots):
                self.assertEqual(hardware.session_ctx(ctx, slots), want)

    def test_what_kiln_suggests_leaves_the_main_one_its_minimum(self):
        for ctx in range(hardware.MIN_CTX, 1100 * self.K, 4096):
            told = hardware.session_ctx(ctx, hardware.slots_for(ctx))
            self.assertGreaterEqual(told, hardware.MIN_CTX, ctx)

    def test_the_slots_table_in_the_docs_is_what_kiln_suggests(self):
        # docs/reference.md, "Agents and subagents": for each model and
        # card, the window kiln plans and the slots it suggests for it.
        # docs/NOTES.md has the same rows with the quant.
        docs = {}
        for name in ("reference.md", "NOTES.md"):
            with open(os.path.join(ROOT, "docs", name),
                      encoding="utf-8") as fh:
                docs[name] = fh.read()
        for fam_id, fam in hardware.MODELS.items():
            plain, quants = [], []
            for vram, _ in hardware.TABLE_CARDS:
                plan = hardware.recommend(vram, fam_id)
                if not plan or not plan.get("ctx"):
                    plain.append("-")
                    quants.append("-")
                    continue
                k, n = plan["ctx"] // 1024, hardware.slots_for(plan["ctx"])
                plain.append("%dK \u00b7 **%d**" % (k, n))
                quants.append("%dK `%s` **%d**" % (k, plan["quant"], n))
            with self.subTest(family=fam_id):
                self.assertIn("| %s | %s |" % (fam["label"],
                                               " | ".join(plain)),
                              docs["reference.md"])
                self.assertIn("| %s | %s |" % (fam["label"],
                                               " | ".join(quants)),
                              docs["NOTES.md"])

    def test_the_ram_cache_is_half_of_ram_less_some_and_capped(self):
        with mock.patch.dict(os.environ), \
                mock.patch.object(hardware.sys, "platform", "linux"):
            os.environ.pop("KILN_CACHE_RAM", None)
            for ram, want in ((0, 0), (16384, 0), (24576, 0), (32768, 12288),
                              (49152, 20480), (65536, 24576),
                              (262144, 24576)):
                with self.subTest(ram=ram):
                    self.assertEqual(hardware.cache_ram_mib(ram), want)
            # Read from the machine when none is given.
            with mock.patch.object(hardware, "detect_ram_mib",
                                   lambda: 32768):
                self.assertEqual(hardware.cache_ram_mib(), 12288)
            # The weights may live in the same memory: on a Mac, and
            # where kiln sized no window for a card.
            self.assertEqual(hardware.cache_ram_mib(65536, on_card=False), 0)
            with mock.patch.object(hardware.sys, "platform", "darwin"):
                self.assertEqual(hardware.cache_ram_mib(65536), 0)

    def test_kiln_cache_ram_sets_it_outright(self):
        with mock.patch.dict(os.environ), \
                mock.patch.object(hardware.sys, "platform", "darwin"):
            for text, want in (("24576", 24576), (" 4096 ", 4096),
                               ("49152", 49152), ("0", 0), ("-5", 0)):
                os.environ["KILN_CACHE_RAM"] = text
                self.assertEqual(hardware.cache_ram_mib(65536), want, text)
                self.assertEqual(
                    hardware.cache_ram_mib(65536, on_card=False), want)
        with mock.patch.dict(os.environ, {"KILN_CACHE_RAM": "lots"}), \
                mock.patch.object(hardware.sys, "platform", "linux"):
            self.assertEqual(hardware.cache_ram_mib(65536), 24576)

    def size(self, tmp, **env):
        """--size-model's rows for Qwen4 Q4_K on a 32 GB card."""
        fam = M["qwen4-35b"]
        names = sorted(hardware.weights_files(fam, "Q4_K"))
        for name in names[1:]:
            sized(os.path.join(tmp, name), 0)
        path = os.path.join(tmp, names[0])
        sized(path, dict(fam["quants"])["Q4_K"])
        with mock.patch.dict(os.environ, env):
            return keys(["--size-model", path, "--vram", str(CARD_32)])

    def test_one_slot_is_the_whole_window_and_says_what_would_share(self):
        with tempfile.TemporaryDirectory() as tmp:
            got = self.size(tmp, KILN_CACHE_RAM="24576", KILN_SLOTS="")
        ctx = int(got["CTX"])
        self.assertEqual(hardware.slots_for(ctx), 4)
        self.assertEqual((got["SLOTS"], got["SLOTS_SUGGESTED"],
                          got["SESSION_CTX"], got["CACHE_RAM"]),
                         ("1", "4", str(ctx), "24576"))

    def test_more_slots_cost_a_little_window_and_tell_a_client_less(self):
        with tempfile.TemporaryDirectory() as tmp:
            one = self.size(tmp, KILN_CACHE_RAM="0", KILN_SLOTS="1")
            four = self.size(tmp, KILN_CACHE_RAM="0", KILN_SLOTS="4")
        whole, ctx = int(one["CTX"]), int(four["CTX"])
        fam = M["qwen4-35b"]
        self.assertEqual(ctx, hardware.fam_context(
            fam, CARD_32 - 3 * hardware.SLOT_MIB, int(four["WEIGHTS_MIB"])))
        self.assertLess(ctx, whole)
        self.assertGreater(ctx, whole - 32 * self.K)
        self.assertEqual((four["SLOTS"], four["SLOTS_SUGGESTED"]), ("4", "4"))
        self.assertEqual(int(four["SESSION_CTX"]),
                         ctx - 3 * hardware.SLOT_CTX)
        # No --cache-ram: the row is there and empty, so start.bat's
        # `set` clears the variable.
        self.assertEqual((one["CACHE_RAM"], four["CACHE_RAM"]), ("", ""))

    def test_no_window_sized_for_a_card_leaves_the_ram_cache_alone(self):
        # Weights that do not fit: no window, and llama.cpp may keep
        # some of the model in system RAM.
        fam = M["qwen4-35b"]
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.dict(os.environ), \
                mock.patch.object(hardware.sys, "platform", "linux"), \
                mock.patch.object(hardware, "detect_ram_mib", lambda: 65536):
            os.environ.pop("KILN_CACHE_RAM", None)
            os.environ.pop("KILN_SLOTS", None)
            names = sorted(hardware.weights_files(fam, "Q4_K"))
            for name in names[1:]:
                sized(os.path.join(tmp, name), 0)
            path = os.path.join(tmp, names[0])
            sized(path, dict(fam["quants"])["Q4_K"])
            got = keys(["--size-model", path, "--vram", str(CARD_32)])
            self.assertEqual(got["CACHE_RAM"], "24576")
            got = keys(["--size-model", path, "--vram", str(CARD_16)])
            self.assertEqual((got["CTX"], got["CACHE_RAM"]), ("0", ""))

    def test_a_saved_setting_is_what_a_start_reads(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(hardware.config, "PATH",
                                  os.path.join(tmp, "config.json")):
            hardware.config.set_slots(2)
            got = self.size(tmp, KILN_SLOTS="")
            self.assertEqual((got["SLOTS"], got["SLOTS_SET"]), ("2", "2"))
            got = self.size(tmp, KILN_SLOTS="3")
            self.assertEqual((got["SLOTS"], got["SLOTS_SET"]), ("3", "3"))

    def test_a_start_opens_no_more_slots_than_its_window_has_room_for(self):
        k = self.K
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(hardware.config, "PATH",
                                  os.path.join(tmp, "config.json")), \
                mock.patch.dict(os.environ):
            os.environ.pop("KILN_SLOTS", None)
            self.assertEqual(hardware.slots_open(1024 * k), 1)
            hardware.config.set_slots(4)
            for whole, want in ((0, 1), (112 * k, 1), (152 * k, 2),
                                (176 * k, 3), (228 * k, 4), (1024 * k, 4)):
                with self.subTest(whole=whole):
                    self.assertEqual(hardware.slots_open(whole), want)
            hardware.config.set_slots(2)
            self.assertEqual(hardware.slots_open(1024 * k), 2)
            # For one start, as it is: more than there is room for too.
            os.environ["KILN_SLOTS"] = "4"
            self.assertEqual(hardware.slots_open(112 * k), 4)
            os.environ["KILN_SLOTS"] = "1"
            self.assertEqual(hardware.slots_open(1024 * k), 1)

    def test_a_small_window_keeps_one_slot_and_says_what_was_set(self):
        # The 27B's 112K window on a 32 GB card has no room to share.
        fam = M["base"]
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(hardware.config, "PATH",
                                  os.path.join(tmp, "config.json")), \
                mock.patch.dict(os.environ, {"KILN_CACHE_RAM": "0"}):
            os.environ.pop("KILN_SLOTS", None)
            hardware.config.set_slots(4)
            path = os.path.join(tmp, hardware.weights_file(fam, "UD-Q5_K_XL"))
            sized(path, dict(fam["quants"])["UD-Q5_K_XL"])
            head = os.path.join(tmp, "head.gguf")
            sized(head, fam["mtp_heads"]["q8_0"].bytes)
            eyes = os.path.join(tmp, "eyes.gguf")
            sized(eyes, fam["mmproj"]["f16"].bytes)
            argv = ["--size-model", path, "--mtp", head, "--mmproj", eyes,
                    "--vram", str(CARD_32)]
            got = keys(argv)
            ctx = int(got["CTX"])
            self.assertEqual(ctx, 114688)
            self.assertEqual((got["SLOTS"], got["SLOTS_SET"],
                              got["SLOTS_SUGGESTED"], got["SESSION_CTX"]),
                             ("1", "4", "1", str(ctx)))
            os.environ["KILN_SLOTS"] = "4"
            got = keys(argv)
            self.assertEqual((got["SLOTS"], got["SLOTS_SET"],
                              got["SLOTS_SUGGESTED"]), ("4", "4", "1"))
            self.assertLess(int(got["CTX"]), ctx)

    def test_the_judge_opens_a_second_slot_where_the_window_has_room(self):
        k = self.K
        fam = M["base"]
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(hardware.config, "PATH",
                                  os.path.join(tmp, "config.json")), \
                mock.patch.dict(os.environ, {"KILN_CACHE_RAM": "0"}):
            os.environ.pop("KILN_SLOTS", None)
            features.set_on("judge", True)
            self.assertEqual(hardware.slots_wanted(), 2)
            for whole, want in ((112 * k, 1), (128 * k, 2), (1024 * k, 2)):
                with self.subTest(whole=whole):
                    self.assertEqual(hardware.slots_open(whole), want)
            # Qwen4 on a 32 GB card: two, and a client is told the
            # window less the second slot's share.
            got = self.size(tmp)
            self.assertEqual((got["SLOTS"], got["SLOTS_SET"]), ("2", "2"))
            self.assertEqual(int(got["SESSION_CTX"]),
                             int(got["CTX"]) - hardware.SLOT_CTX)
            # The 27B's 112K window has no room: one, and two set.
            path = os.path.join(tmp, hardware.weights_file(fam, "UD-Q5_K_XL"))
            sized(path, dict(fam["quants"])["UD-Q5_K_XL"])
            head = os.path.join(tmp, "head.gguf")
            sized(head, fam["mtp_heads"]["q8_0"].bytes)
            eyes = os.path.join(tmp, "eyes.gguf")
            sized(eyes, fam["mmproj"]["f16"].bytes)
            got = keys(["--size-model", path, "--mtp", head, "--mmproj",
                        eyes, "--vram", str(CARD_32)])
            self.assertEqual((got["CTX"], got["SLOTS"], got["SLOTS_SET"],
                              got["SESSION_CTX"]),
                             (str(112 * k), "1", "2", str(112 * k)))
            # More saved is kept, and one start's KILN_SLOTS wins.
            hardware.config.set_slots(4)
            self.assertEqual(hardware.slots_open(1024 * k), 4)
            os.environ["KILN_SLOTS"] = "1"
            self.assertEqual(hardware.slots_open(1024 * k), 1)
            features.set_on("judge", False)
            os.environ.pop("KILN_SLOTS")
            hardware.config.set_slots(1)
            self.assertEqual(hardware.slots_open(1024 * k), 1)


class Quants(unittest.TestCase):
    def test_the_menu_default_is_the_quant_recommend_picks(self):
        # The Windows download menu marks one row as the default. Pinned to a family
        # on a small card, that must be the quant --recommend --family picks,
        # not no row at all.
        for vram in (CARD_16, CARD_32):
            rows = [line.split("|") for line in
                    output(["--quants", "base", "--vram", str(vram)]).splitlines()]
            marked = [r[0] for r in rows if r[6] == "1"]
            self.assertEqual(marked,
                             [hardware.recommend(vram, family="base")["quant"]],
                             vram)


class Backend(unittest.TestCase):
    """Which backend hardware.py sizes for. It runs on every start, so it
    decides from the environment, with no subprocess."""

    def cuda(self, env=None, hypothetical=False, platform="linux", smi=True,
             installed=()):
        # llama-bin/ is a temporary directory holding `installed`, so a
        # build in this checkout's own llama-bin/ never decides a test.
        with tempfile.TemporaryDirectory() as bindir, \
                mock.patch.dict(os.environ), \
                mock.patch.object(hardware, "LLAMA_BIN", bindir), \
                mock.patch.object(hardware.sys, "platform", platform), \
                mock.patch.object(hardware.shutil, "which",
                                  return_value="nvidia-smi" if smi else None):
            for name in installed:
                open(os.path.join(bindir, name), "w").close()
            os.environ.pop("KILN_BACKEND", None)
            if env is not None:
                os.environ["KILN_BACKEND"] = env
            return hardware.backend_is_cuda(hypothetical)

    def test_the_installed_build_beats_nvidia_smi(self):
        # The Unix installer falls back to Vulkan or the CPU build when it
        # cannot read the driver's CUDA version, with nvidia-smi on PATH.
        # Sizing Inkling for CUDA there would ask for ~50 GB at 256K.
        self.assertFalse(self.cuda(installed=["llama-server"]))
        self.assertTrue(self.cuda(installed=["llama-server", "libggml-cuda.so"],
                                  smi=False))
        self.assertFalse(self.cuda(platform="win32",
                                   installed=["llama-server.exe"]))
        self.assertTrue(self.cuda(platform="win32",
                                  installed=["llama-server.exe", "ggml-cuda.dll"]))
        # Another OS's build in llama-bin/ is not this one's: nvidia-smi
        # decides, as it does before anything is installed.
        self.assertTrue(self.cuda(installed=["llama-server.exe"]))
        self.assertFalse(self.cuda(platform="win32", smi=False,
                                   installed=["llama-server", "libggml-cuda.so"]))
        # KILN_BACKEND still wins.
        self.assertTrue(self.cuda("cuda", installed=["llama-server"]))

    def test_the_order_it_decides_in(self):
        # 1. KILN_BACKEND wins over everything: "cuda" or not.
        self.assertTrue(self.cuda("cuda", platform="darwin", smi=False))
        self.assertTrue(self.cuda("CUDA", smi=False))
        self.assertFalse(self.cuda("vulkan", hypothetical=True))
        self.assertFalse(self.cuda("metal"))
        # 2. Then a card that is not this one is an NVIDIA card.
        self.assertTrue(self.cuda(hypothetical=True, platform="darwin",
                                  smi=False))
        # 3. Then macOS is Metal or the CPU, whatever is on PATH.
        self.assertFalse(self.cuda(platform="darwin"))
        # 5. With nothing in llama-bin/, nvidia-smi on PATH decides. An
        #    empty KILN_BACKEND is unset.
        for platform in ("linux", "win32"):
            self.assertTrue(self.cuda(platform=platform))
            self.assertTrue(self.cuda("", platform=platform))
            self.assertFalse(self.cuda(platform=platform, smi=False))

    def test_a_hypothetical_card_is_sized_for_cuda(self):
        # The generated tables in README.md and docs/models.md come out the
        # same on any machine. A start, which names no card, keeps the
        # backend found at import.
        with mock.patch.dict(os.environ):
            os.environ.pop("KILN_BACKEND", None)
            self.addCleanup(hardware.set_backend, True)
            hardware.set_backend(False)     # as on a Mac
            self.assertEqual(keys(["--variant", "inkling-mini"])["V_UBATCH"],
                             "256")
            self.assertIn("| 32 GB | Inkling 2 Mini | `IQ4_NL` | off | bf16 "
                          "| 256K |", output(["--table", "inkling"]))
            hardware.set_backend(False)
            rows = output(["--quants", "inkling-mini", "--vram",
                           str(CARD_32)]).splitlines()
            self.assertIn("IQ4_NL|17.6|262144|off|bf16|1|1", rows)


class SecondCopy(unittest.TestCase):
    def test_it_keeps_the_backend_the_command_set(self):
        # Run as a command, hardware.py is loaded again when something it
        # calls imports it. Both share one registry, so the second must
        # not put back this machine's backend under --vram or --table.
        env = dict(os.environ, KILN_BACKEND="vulkan")
        code = """if 1:
            import os, runpy, sys
            sys.dont_write_bytecode = True
            sys.path.insert(0, sys.argv[1])
            first = runpy.run_module("kiln.core.hardware", run_name="first")
            first["set_backend"](True)
            from kiln.core import hardware
            assert first["MODELS"] is hardware.MODELS
            print(hardware.ON_CUDA, hardware.MODELS["inkling-mini"]["ubatch"])
            """
        r = subprocess.run([sys.executable, "-B", "-c", code, ROOT], env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           universal_newlines=True, timeout=60)
        self.assertEqual((r.returncode, r.stdout.split()), (0, ["True", "1024"]),
                         r.stderr)


class OffCuda(unittest.TestCase):
    """Every backend but CUDA still builds Inkling's position bias in full
    (llama.cpp #33063 is CUDA and HIP only), so it keeps the old sizing."""

    def setUp(self):
        env = mock.patch.dict(os.environ, {"KILN_BACKEND": "vulkan"})
        env.start()
        self.addCleanup(env.stop)
        self.addCleanup(hardware.set_backend, True)
        hardware.set_backend(hardware.backend_is_cuda())

    def test_inkling_keeps_ubatch_256(self):
        fam = M["inkling-mini"]
        self.assertEqual(hardware.ctx_bytes(fam), 17408 + 256 * 200)
        v = keys(["--variant", "inkling-mini"])
        self.assertEqual(v["V_UBATCH"], "256")
        self.assertEqual(v["V_MIN_BUILD"], "12942")
        # The 144K docs/NOTES.md says loaded on the 5090 at b12600.
        want = {CARD_32: ("IQ4_NL", "bf16", 147456),
                49140: ("Q8_0", "bf16", 233472)}
        for vram, expect in want.items():
            plan = hardware.plan_for(vram, "inkling-mini")
            self.assertEqual((plan["quant"], plan["mmproj"], plan["ctx"]),
                             expect, vram)
        # 24 GB (a 7900 XTX) loads it, but short of the bar, and says so.
        self.assertIsNone(hardware.plan_for(CARD_24, "inkling-mini"))
        plan = hardware.recommend(CARD_24, family="inkling-mini")
        self.assertEqual((plan["quant"], plan["ctx"]), ("IQ4_NL", 49152))
        self.assertTrue(plan.get("below_min"))
        self.assertIsNone(hardware.recommend(CARD_16, family="inkling-mini"))

    def test_speed_settings_fall_back_to_llama_cpps(self):
        # Measured on CUDA only: elsewhere, greedy drafts at n-max 3.
        for fid in ("base", "qwen4-35b", "qwen4-35b-ablit"):
            v = keys(["--variant", fid])
            self.assertEqual((v["V_SPEC_N"], v["V_SPEC_SAMPLING"],
                              v["V_SPEC_SAMPLING_N"]), ("3", "", ""), fid)

    def test_kiln_backend_wins_over_a_named_card(self):
        argv = ["--quants", "inkling-mini", "--vram", str(CARD_32)]
        self.assertIn("IQ4_NL|17.6|147456|off|bf16|1|1",
                      output(argv).splitlines())
        with mock.patch.dict(os.environ, {"KILN_BACKEND": "cuda"}):
            self.assertIn("IQ4_NL|17.6|262144|off|bf16|1|1",
                          output(argv).splitlines())


class Mac(unittest.TestCase):
    RAM_16 = str(16 * 2 ** 30)

    def gpu(self, sysctl):
        """detect_gpu() on a Mac whose sysctl answers are `sysctl`, a dict of
        key to output. A key not in it makes its command fail, as it does on
        an Intel Mac that lacks it."""
        def run(cmd):
            if cmd[0] == "sysctl":
                return sysctl.get(cmd[-1])
            return None   # no NVIDIA or ROCm tools on a Mac
        with mock.patch.object(hardware.sys, "platform", "darwin"), \
                mock.patch.object(hardware, "_run", run):
            return hardware.detect_gpu()

    def test_apple_silicon_keeps_the_unified_budget(self):
        self.assertEqual(self.gpu({"hw.memsize": self.RAM_16,
                                   "hw.optional.arm64": "1\n",
                                   "machdep.cpu.brand_string": "Apple M2\n"}),
                         (12288, "Apple M2 (unified memory)", "apple"))

    def test_intel_mac_is_budgeted_as_cpu(self):
        brand = "Intel(R) Core(TM) i7-9750H CPU @ 2.60GHz\n"
        for arm in (None, "", "0\n"):
            answers = {"hw.memsize": self.RAM_16, "machdep.cpu.brand_string": brand}
            if arm is not None:
                answers["hw.optional.arm64"] = arm
            self.assertEqual(
                self.gpu(answers),
                (8192, "Intel(R) Core(TM) i7-9750H CPU @ 2.60GHz (CPU only, no Metal)",
                 "cpu"), repr(arm))
        self.assertEqual(self.gpu({"hw.memsize": self.RAM_16}),
                         (8192, "Intel Mac (CPU only, no Metal)", "cpu"))


class Windows(unittest.TestCase):
    """Cores and RAM on Windows come from kernel32 through ctypes. They used
    to come from PowerShell, which took 1.3 s on every start and status, so
    nothing here may start a process."""

    @staticmethod
    def no_shell(*args, **kwargs):
        raise AssertionError("started a process: %r" % (args,))

    @unittest.skipUnless(os.name == "nt", "asks kernel32")
    def test_counts_without_a_process(self):
        with mock.patch.object(hardware, "_run", self.no_shell), \
                mock.patch.object(hardware.subprocess, "Popen", self.no_shell):
            # The helpers themselves, not the fallback: on a machine with
            # two threads per core the estimate is the same number.
            cores = hardware._windows_cores()
            ram = hardware._windows_ram_bytes()
            self.assertEqual(hardware.detect_cores(), cores)
            self.assertEqual(hardware.detect_ram_mib(), hardware.mib(ram))
        self.assertTrue(1 <= cores <= os.cpu_count(), cores)
        self.assertGreater(ram, 0)

    def test_falls_back_without_a_process(self):
        # Windows faked, so this runs everywhere. Only the two detect calls
        # sit inside it, because the os.name patch is process-wide.
        with mock.patch.object(hardware, "_windows_cores", return_value=0), \
                mock.patch.object(hardware, "_windows_ram_bytes", return_value=0), \
                mock.patch.object(hardware, "_run", self.no_shell), \
                mock.patch.object(hardware.subprocess, "Popen", self.no_shell), \
                mock.patch.object(hardware.sys, "platform", "win32"), \
                mock.patch.object(hardware.os, "name", "nt"):
            cores = hardware.detect_cores()
            ram = hardware.detect_ram_mib()
        self.assertEqual(cores, max(1, (os.cpu_count() or 2) // 2))
        self.assertEqual(ram, 0)

    def test_helpers_never_raise(self):
        # No kernel32 here, as on Linux and macOS, where WinDLL is missing.
        with mock.patch("ctypes.WinDLL", create=True,
                        side_effect=OSError("no kernel32")):
            self.assertEqual(hardware._windows_cores(), 0)
            self.assertEqual(hardware._windows_ram_bytes(), 0)


class Build(unittest.TestCase):
    @unittest.skipIf(os.name == "nt", "a shell script stands in for the binary")
    def test_both_version_formats(self):
        for text, want in (
                ("version: 0.6.0-dev (build 11624, commit af0579c78)", 11624),
                ("version: 9431 (94ca829b6)\nbuilt with Clang 20", 9431),
                ("built with Clang 20", 0)):
            with tempfile.TemporaryDirectory() as tmp:
                exe = os.path.join(tmp, "llama-server")
                with open(exe, "w") as fh:
                    fh.write("#!/bin/sh\necho '%s' >&2\n" % text)
                os.chmod(exe, 0o755)
                self.assertEqual(hardware.llama_build(exe), want, text)

    def test_missing_binary(self):
        self.assertEqual(hardware.llama_build("/no/such/llama-server"), 0)

    def test_get_stops_before_downloading_what_the_build_cannot_run(self):
        from kiln.core import download
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "llama-bin"))
            name = "llama-server.exe" if os.name == "nt" else "llama-server"
            answers = {"--variant": {"V_MIN_BUILD": "13005"},
                       "--build": {"BUILD": "12973"}}
            updates = []
            # kiln update is stubbed so the real one never runs.
            with mock.patch.object(download, "ROOT", tmp), \
                    mock.patch.object(download, "kv",
                                      lambda *a: dict(answers[a[0]])), \
                    mock.patch.object(download.subprocess, "call",
                                      lambda cmd, **kw: updates.append(cmd) or 1), \
                    contextlib.redirect_stdout(io.StringIO()) as out:
                # No llama-server yet: setup comes first, not this check.
                self.assertFalse(download.build_too_old("qwen4-35b"))
                self.assertEqual(updates, [])
                open(os.path.join(tmp, "llama-bin", name), "w").close()
                # kiln update fails, so nothing downloads.
                self.assertTrue(download.build_too_old("qwen4-35b"))
                self.assertEqual(len(updates), 1)
                self.assertIn("b13005", out.getvalue())
                answers["--build"]["BUILD"] = "13019"
                self.assertFalse(download.build_too_old("qwen4-35b"))
                answers["--build"]["BUILD"] = "0"       # unreadable
                self.assertFalse(download.build_too_old("qwen4-35b"))
                answers["--variant"]["V_MIN_BUILD"] = "0"  # Qwen3.8
                answers["--build"]["BUILD"] = "9431"
                self.assertFalse(download.build_too_old("base"))


class Report(unittest.TestCase):
    """`kiln hardware` is hardware.py --report. Each front door keeps its
    own wording: kiln.sh skips an empty GPU name and says "off" where
    kiln.bat leaves the value empty."""

    def report(self, style, vram, color=False, family=None):
        args = mock.Mock(report=style, color=color, vram=0, family=family,
                         quant=None)
        out = io.StringIO()
        with mock.patch.object(hardware, "detect_gpu", return_value=(vram, "", "")), \
                mock.patch.object(hardware, "detect_cores", return_value=12), \
                mock.patch.object(hardware, "detect_ram_mib", return_value=65536), \
                contextlib.redirect_stdout(out):
            self.assertEqual(hardware.cmd_report(args), 0)
        return out.getvalue()

    def test_unix_wording(self):
        out = self.report("unix", 8192)
        self.assertTrue(out.startswith("\n This machine\n " + "-" * 60 + "\n"))
        self.assertNotIn("  GPU ", out)
        self.assertIn("  MTP head    off\n", out)
        self.assertIn("  note        third-party distill, not a Qwen release\n", out)
        self.assertTrue(out.endswith(" ./kiln.sh get   downloads exactly this\n"
                                     " Set KILN_MIN_CTX to trade context against "
                                     "quant quality.\n\n"))

    def test_windows_wording(self):
        out = self.report("windows", 8192)
        self.assertTrue(out.startswith(" This machine\n"))
        self.assertIn("  GPU         \n", out)
        self.assertIn("  MTP head    \n", out)
        self.assertIn(" kiln get   downloads exactly this\n", out)

    def test_a_drafter_that_is_no_mtp_head_has_its_own_row(self):
        out = self.report("unix", CARD_32, family="glimmer-30b")
        self.assertIn("  model       Muse Glimmer 1.5 30B\n", out)
        self.assertIn("  drafter     q4_k\n", out)
        self.assertNotIn("MTP head", out)
        self.assertIn("  MTP head    q8_0\n", self.report("unix", CARD_32))

    def test_no_gpu_and_colour(self):
        self.assertIn("  no fit      no-gpu\n", self.report("unix", 0))
        out = self.report("windows", 0, color=True)
        self.assertIn("  \033[91mno fit     \033[0m no-gpu\n", out)
        self.assertIn("  \033[90mprofile    \033[0m \033[97mGPU memory not readable\033[0m\n", out)

    def test_no_pick_promises_no_download(self):
        for vram in (0, 2000):
            with self.subTest(vram=vram):
                out = self.report("unix", vram)
                self.assertNotIn("downloads exactly this", out)
                self.assertIn(" ./kiln.sh get NAME   downloads the model you name", out)


class Qwen4Abliterated(unittest.TestCase):
    """OpenUncensored's own GGUFs: the stock build's launch, head and
    projector, with its own single-file quants."""

    NAMED = {"V_ID", "V_LABEL", "V_REPO", "V_PREFIX", "V_ALIAS",
             "V_UNCENSORED", "V_QUANTS", "V_SPLIT"}
    # Measured at n-max 3; stock drafts 2 ahead on CUDA.
    OWN = {"V_SPEC_N"}
    fam = M["qwen4-35b-ablit"]

    def test_launches_as_stock_but_for_its_files(self):
        stock = keys(["--variant", "qwen4-35b"])
        ablit = keys(["--variant", "qwen4-35b-ablit"])
        self.assertEqual(set(stock), set(ablit))
        for k in set(stock) - self.NAMED - self.OWN:
            self.assertEqual(ablit[k], stock[k], k)
        self.assertEqual((stock["V_SPEC_N"], ablit["V_SPEC_N"]), ("2", "3"))
        self.assertEqual(ablit["V_UNCENSORED"], "1")
        self.assertEqual(stock["V_UNCENSORED"], "0")
        self.assertEqual(ablit["V_ALIAS"], "qwen4-35b-a3b-abliterated")
        self.assertEqual(ablit["V_QUANTS"], "Q8_0 Q6_K Q4_K_M")
        # One file a quant, not three parts.
        self.assertEqual(ablit["V_SPLIT"], "")
        self.assertEqual(hardware.weights_files(self.fam, "Q4_K_M"),
                         ["Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf"])

    def test_shares_the_stock_head_and_projector(self):
        # The ablation leaves the MTP layer and the vision tower alone,
        # so the second Qwen4 build downloads weights only.
        self.assertEqual(self.fam["mtp_heads"], M["qwen4-35b"]["mtp_heads"])
        self.assertEqual(self.fam["mmproj"], M["qwen4-35b"]["mmproj"])
        rec = keys(["--recommend", "--vram", str(CARD_32),
                    "--family", "qwen4-35b-ablit"])
        self.assertEqual(rec["REC_REPO"], hardware.QWEN4_ABLIT_REPO)
        self.assertEqual(rec["REC_MTP_REPO"], hardware.QWEN4_REPO)
        self.assertEqual(rec["REC_MTP_LOCAL"], "mtp-Qwen4-35B-A3B-Q8_0.gguf")
        self.assertEqual(rec["REC_MMPROJ_REPO"], hardware.QWEN4_REPO)
        self.assertEqual(rec["REC_MMPROJ_LOCAL"], "mmproj-Qwen4-35B-A3B-Q8_0.gguf")

    def test_files_are_told_apart(self):
        # "Qwen4-35B-A3B-" is a prefix of the abliterated names.
        for q, _ in self.fam["quants"]:
            name = "Qwen4-35B-A3B-Uncensored-%s.gguf" % q
            self.assertEqual(hardware.family_of(name), "qwen4-35b-ablit")
            self.assertEqual(hardware.quant_of(self.fam, name), q)
        for q, _ in M["qwen4-35b"]["quants"]:
            self.assertEqual(hardware.family_of(
                hardware.weights_file(M["qwen4-35b"], q)), "qwen4-35b")

    def test_the_ngram_table_stays_on_disk(self):
        # per_layer_token_embd, 160,003,584 x 128: Q8_0 (34 bytes a block
        # of 32) in Q8_0 and Q6_K, Q5_0 (22) in Q4_K_M.
        n = 160003584 * 128 // 32
        self.assertEqual(self.fam["host_bytes"],
                         {"Q8_0": n * 34, "Q6_K": n * 34, "Q4_K_M": n * 22})
        q4 = dict(self.fam["quants"])["Q4_K_M"]
        self.assertEqual(hardware.gpu_mib(self.fam, "Q4_K_M", q4), 20912)

    def test_per_card(self):
        # 525 MiB more weights than stock Q4_K: 208K at 32 GB, not 228K.
        want = {CARD_32: ("Q4_K_M", "q8_0", "q8_0", 212992),
                49140: ("Q8_0", "q8_0", "q8_0", 274432)}
        for vram, expect in want.items():
            plan = hardware.plan_for(vram, "qwen4-35b-ablit")
            self.assertEqual((plan["quant"], plan["mtp"], plan["mmproj"],
                              plan["ctx"]), expect, vram)
        self.assertIsNone(hardware.plan_for(CARD_24, "qwen4-35b-ablit"))
        self.assertIsNone(hardware.recommend(CARD_16, family="qwen4-35b-ablit"))

    def test_sized_as_itself_on_disk(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf")
            sized(path, dict(self.fam["quants"])["Q4_K_M"])
            rec = keys(["--size-model", path, "--vram", str(CARD_32)])
            self.assertEqual(rec["FAMILY"], "qwen4-35b-ablit")
            self.assertEqual(rec["WEIGHTS_MIB"], "20912")
            self.assertEqual(rec["REC_FAMILY"], "qwen4-35b-ablit")
            self.assertEqual(rec["REC_SAME"], "1")


class Bandwidth(unittest.TestCase):
    """The memory bandwidth the benchmark's speed limit divides by, from
    the names detect_gpu() reports. A card kiln does not know gets 0, so
    no limit is shown, rather than a guess."""

    def test_the_longest_name_wins(self):
        for name, gbs in (("NVIDIA GeForce RTX 5090", 1792),
                          ("NVIDIA GeForce RTX 4090 Laptop GPU", 576),
                          ("NVIDIA GeForce RTX 4080 SUPER", 736),
                          ("NVIDIA GeForce RTX 4080", 717),
                          ("NVIDIA GeForce RTX 4070 Ti SUPER", 672),
                          ("NVIDIA GeForce RTX 5070 Ti Laptop GPU", 672),
                          ("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", 1792),
                          ("NVIDIA A100-SXM4-80GB", 2039),
                          ("NVIDIA A100-PCIE-80GB", 1935),
                          ("NVIDIA L40S", 864), ("NVIDIA L4", 300),
                          ("Apple M1 Pro (unified memory)", 200),
                          ("Apple M1 (unified memory)", 68),
                          ("Apple M4 Pro (unified memory)", 273)):
            with self.subTest(name=name):
                self.assertEqual(hardware.memory_bandwidth(name), gbs)

    def test_an_unknown_card_is_not_guessed(self):
        # The 10 GB and 12 GB RTX 3080 read at different rates.
        for name in ("NVIDIA GeForce RTX 3080", "AMD GPU (ROCm)", "Apple M7",
                     "Apple M4 Ultra", "NVIDIA GeForce RTX 3080 Ti Laptop GPU",
                     "", None):
            with self.subTest(name=name):
                self.assertEqual(hardware.memory_bandwidth(name), 0)

    def test_an_m3_or_m4_max_is_told_apart_by_its_cpu_cores(self):
        for cores, gbs in (("14", 410), ("16", 546), ("12", 0)):
            with self.subTest(cores=cores), \
                    mock.patch.object(hardware, "_run", lambda argv: cores + "\n"):
                self.assertEqual(
                    hardware.memory_bandwidth("Apple M4 Max (unified memory)"), gbs)


class GpuNow(unittest.TestCase):
    """The dashboard's GPU line: one nvidia-smi query, read field by
    field. nvidia-smi itself is never run here."""

    def test_every_field_a_card_reports(self):
        self.assertEqual(hardware.parse_gpu_now("97, 29400, 32607, 412.35, 64\n"),
                         {"util": 97.0, "used_mib": 29400.0,
                          "total_mib": 32607.0, "watts": 412.35, "temp": 64.0})

    def test_a_field_the_card_does_not_report_is_left_out(self):
        got = hardware.parse_gpu_now("12, 900, 8192, [N/A], [Not Supported]\n")
        self.assertEqual(got, {"util": 12.0, "used_mib": 900.0,
                               "total_mib": 8192.0})

    def test_with_two_cards_the_one_kiln_sizes_for(self):
        # detect_gpu budgets the card with the most memory.
        got = hardware.parse_gpu_now("5, 100, 12288, 30, 40\n"
                                     "90, 20000, 24576, 300, 70\n")
        self.assertEqual(got["total_mib"], 24576.0)
        self.assertEqual(hardware.parse_gpu_now("garbage\n\n"), {})

    def test_no_nvidia_smi_means_nothing_to_ask(self):
        with mock.patch.object(hardware.shutil, "which", return_value=None), \
                mock.patch.object(hardware.probes, "ask") as ask:
            self.assertIsNone(hardware.gpu_now())
        ask.assert_not_called()

    def test_a_query_that_fails_or_hangs_is_an_empty_answer(self):
        with mock.patch.object(hardware.shutil, "which",
                               return_value="/x/nvidia-smi"):
            with mock.patch.object(hardware.probes, "ask", side_effect=
                                   subprocess.TimeoutExpired("nvidia-smi", 2)):
                self.assertEqual(hardware.gpu_now(), {})
            failed = mock.Mock(returncode=9, stdout="")
            with mock.patch.object(hardware.probes, "ask",
                                   return_value=failed):
                self.assertEqual(hardware.gpu_now(), {})

    def test_one_query_with_a_short_timeout_and_no_window(self):
        done = mock.Mock(returncode=0, stdout="50, 1000, 32607, 100, 50\n")
        with mock.patch.object(hardware.shutil, "which",
                               return_value="/x/nvidia-smi"), \
                mock.patch.object(hardware.probes, "ask",
                                  return_value=done) as ask:
            self.assertEqual(hardware.gpu_now()["util"], 50.0)
        argv, timeout = ask.call_args[0]
        self.assertEqual(argv[0], "/x/nvidia-smi")
        self.assertIn("--query-gpu=utilization.gpu,memory.used,memory.total,"
                      "power.draw,temperature.gpu", argv)
        self.assertEqual(timeout, 2)
        self.assertEqual(ask.call_args[1]["creationflags"],
                         0x08000000 if os.name == "nt" else 0)


class Unkillable:
    """A program waiting on a driver that hangs: no kill ends it."""
    returncode = None

    def __init__(self, started):
        started.append(self)
        self.killed, self.gone = False, False

    def communicate(self, timeout=None):
        raise subprocess.TimeoutExpired("nvidia-smi", timeout)

    def kill(self):
        self.killed = True

    def poll(self):
        return -9 if self.gone else None


class Ask(unittest.TestCase):
    """On 2026-12-23 a GPU driver hung under WSL. Every nvidia-smi after
    that stayed in the kernel, 54 of them, and kiln waited for its own."""

    def setUp(self):
        for name, value in (("_stuck", {}), ("hung", lambda name: False)):
            p = mock.patch.object(hardware.probes, name, value)
            p.start()
            self.addCleanup(p.stop)

    def test_the_answer_and_the_exit_code(self):
        got = hardware.probes.ask([sys.executable, "-c", "import sys; print('out'); "
                                   "sys.stderr.write('err'); sys.exit(3)"])
        self.assertEqual((got.returncode, got.stdout, got.stderr), (3, "out\n", "err"))
        with self.assertRaises(OSError):
            hardware.probes.ask(["no-such-program-of-kilns"])

    def test_a_slow_one_is_ended_at_its_timeout(self):
        slow = [sys.executable, "-c", "import time; time.sleep(60)"]
        begun = time.monotonic()
        with self.assertRaises(subprocess.TimeoutExpired):
            hardware.probes.ask(slow, 0.3)
        self.assertLess(time.monotonic() - begun, 20)
        # It could be ended, so the next question is asked.
        self.assertEqual(hardware.probes._stuck, {})

    def test_one_that_cannot_be_ended_is_left_and_not_joined_by_another(self):
        started = []
        with mock.patch.object(hardware.probes.subprocess, "Popen",
                               lambda argv, **kw: Unkillable(started)):
            for _ in range(5):
                self.assertIsNone(hardware._run(["nvidia-smi"]))
            self.assertEqual(len(started), 1)
            self.assertTrue(started[0].killed)
            # Another program is still asked, and so is this one again
            # once the driver has let go of it.
            hardware._run(["rocm-smi"])
            self.assertEqual(len(started), 2)
            started[0].gone = True
            hardware._run(["nvidia-smi"])
            self.assertEqual(len(started), 3)

    def test_none_is_started_while_another_programs_hangs(self):
        def ran():
            with mock.patch.object(hardware.probes, "hung", lambda name: True), \
                    mock.patch.object(hardware.shutil, "which", lambda name: exe), \
                    mock.patch.object(hardware.probes.subprocess, "Popen",
                                      side_effect=FileNotFoundError) as popen:
                self.assertIsNone(hardware._run(["nvidia-smi"]))
            return popen.called
        with tempfile.TemporaryDirectory() as tmp:
            exe = os.path.join(tmp, "nvidia-smi")
            for head, want in ((b"\x7fELF", False), (b"#!/bin/sh\n", True)):
                with self.subTest(head=head):
                    with open(exe, "wb") as fh:
                        fh.write(head)
                    self.assertIs(ran(), want)


@unittest.skipUnless(hasattr(os, "sysconf"), "/proc is Linux's")
class Hung(unittest.TestCase):
    def test_only_one_long_in_the_kernel_counts(self):
        tick = os.sysconf("SC_CLK_TCK")
        for comm, state, age, want in (("nvidia-smi", "D", 600, True),
                                       ("nvidia-smi", "D", 2, False),
                                       ("nvidia-smi", "S", 600, False),
                                       ("a (b) c", "D", 600, False)):
            with self.subTest(comm=comm, state=state, age=age), \
                    tempfile.TemporaryDirectory() as proc:
                with open(os.path.join(proc, "uptime"), "w") as fh:
                    fh.write("1000.50 9000.00\n")
                os.makedirs(os.path.join(proc, "self"))
                os.makedirs(os.path.join(proc, "12"))       # already gone
                os.makedirs(os.path.join(proc, "34"))
                with open(os.path.join(proc, "34", "stat"), "w") as fh:
                    fh.write("34 (%s) %s %s%d 0 0\n" % (
                        comm, state, "0 " * 18, (1000 - age) * tick))
                self.assertIs(hardware.probes.hung("nvidia-smi", proc), want)

    def test_no_proc_is_no_answer(self):
        self.assertFalse(hardware.probes.hung("nvidia-smi", "/no/such/proc"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
