#!/usr/bin/env python3
"""Tests for kiln/features/bench.py, the benchmark behind kiln tui.

The run itself is what is worth pinning down: every setup is started
through `kiln start` with the tunnel switched off, the previous server
is gone before the next is timed, a setup that fails to load is
recorded and the run moves on, and the GPU is freed at the end however
the run ends. The recommendation is pinned too, since it is what the
user acts on.

Hermetic: kiln is replaced by a Python one-liner, and llama-server by a
fake that answers /health, /props, /tokenize and /completion the way
the real one does.
"""
import hermetic  # noqa: F401  (first: moves this to a private copy)
import contextlib
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True
# One slot, whatever `kiln slots` saved in this checkout: the windows
# these tests expect are a whole one (config.slots).
os.environ["KILN_SLOTS"] = "1"
from kiln.features import bench  # noqa: E402
from kiln.core import control  # noqa: E402
# As core_server: the tests below call their fake llama-server `server`.
from kiln.core import server as core_server  # noqa: E402


def model(fam, quant="UD-Q5_K_XL", head=True, ctx=114688, ctx_no_mtp=204800):
    return {"id": fam, "label": "Label " + fam, "alias": "alias-" + fam,
            "quant": quant, "has_mtp_head": head, "ctx": ctx,
            "ctx_no_mtp": ctx_no_mtp if head else 0,
            "uncensored": fam == "ablit"}


def status(models, installed=True, mtp=True, plat="linux"):
    return {"llama": {"installed": installed, "mtp": mtp, "build": "1"},
            "models": models, "platform": plat}


class Setups(unittest.TestCase):
    def test_with_and_without_the_head(self):
        found = bench.setups(status([model("ablit"), model("base"),
                                     model("9b", quant="", head=False)]))
        # Stock before abliterated, MTP before not; nothing undownloaded.
        self.assertEqual([s.id for s in found],
                         ["base", "base-nomtp", "ablit", "ablit-nomtp"])
        self.assertEqual(found[0].args, ["start", "base"])
        self.assertEqual(found[1].args, ["start", "base", "--no-mtp"])
        self.assertEqual((found[0].ctx, found[1].ctx), (114688, 204800))
        self.assertEqual([s.uncensored for s in found],
                         [False, False, True, True])

    def test_each_installed_quant_has_distinct_rows_and_real_window(self):
        m = model("base")
        m["quant_options"] = [{"quant": m["quant"], "ctx": 114688, "ctx_no_mtp": 204800},
                              {"quant": "Q4_K_M", "ctx": 131072, "ctx_no_mtp": 262144}]
        found = bench.setups(status([m]))
        self.assertEqual([s.id for s in found], [
            "base", "base-nomtp", "base:Q4_K_M", "base:Q4_K_M-nomtp"])
        self.assertEqual([s.ctx for s in found[2:]], [131072, 262144])
        self.assertEqual(bench.default_setups(found, False), found[:2])

    def test_no_head_means_one_setup_and_no_flag(self):
        found = bench.setups(status([model("9b", quant="Q8_0", head=False,
                                           ctx=262144)]))
        self.assertEqual([(s.id, s.args) for s in found],
                         [("9b", ["start", "9b"])])

    def test_head_the_build_cannot_use(self):
        m = model("base")
        win = bench.setups(status([m], mtp=False, plat="windows"))
        nix = bench.setups(status([m], mtp=False, plat="linux"))
        self.assertEqual([s.id for s in win], ["base"])
        self.assertEqual(win[0].ctx, 204800)     # start.bat sizes without it
        self.assertEqual(nix[0].ctx, 114688)     # lib_select.sh with it

    def test_by_default_only_the_kind_of_build_you_run(self):
        st = dict(status([model("base"), model("ablit")]),
                  start_default="base")
        saved = bench.load
        self.addCleanup(setattr, bench, "load", saved)
        bench.load = lambda: None
        self.assertFalse(bench.runs_uncensored(st))
        self.assertTrue(bench.runs_uncensored(st, "ablit"))
        # The one you run is your default model, which is what kiln
        # start would pick. A setup once taken from the benchmark for
        # another model says nothing on its own.
        bench.load = lambda: {"chosen": {"variant": "ablit"}}
        self.assertFalse(bench.runs_uncensored(st))
        self.assertTrue(bench.runs_uncensored(dict(st,
                                                   start_default="ablit")))

        found = bench.setups(st)
        self.assertEqual([s.id for s in bench.default_setups(found, False)],
                         ["base", "base-nomtp"])
        self.assertEqual([s.id for s in bench.default_setups(found, True)],
                         ["ablit", "ablit-nomtp"])
        # Nothing of that kind on disk: measure what there is.
        only = bench.setups(status([model("ablit")]))
        self.assertEqual(bench.default_setups(only, False), only)

    def test_nothing_without_llama_cpp(self):
        self.assertEqual(bench.setups(status([model("base")],
                                             installed=False)), [])

    def test_gemma_needs_its_build(self):
        models = [model("base"), dict(model("gemma-12b"), min_build=11059)]
        old = status(models)
        old["llama"]["build"] = "10901"
        self.assertEqual([s.variant for s in bench.setups(old)],
                         ["base", "base"])
        new = status(models)
        new["llama"]["build"] = "11624"
        self.assertIn("gemma-12b", [s.variant for s in bench.setups(new)])

    def test_inkling_needs_its_build_and_has_no_head_to_drop(self):
        ink = dict(model("inkling-mini", quant="IQ4_NL", head=False,
                         ctx=262144), min_build=12600)
        old = status([model("base"), ink])
        old["llama"]["build"] = "11669"
        self.assertNotIn("inkling-mini",
                         [s.variant for s in bench.setups(old)])
        new = status([model("base"), ink])
        new["llama"]["build"] = "12600"
        found = [s for s in bench.setups(new) if s.variant == "inkling-mini"]
        self.assertEqual([(s.id, s.args) for s in found],
                         [("inkling-mini", ["start", "inkling-mini"])])


class Lines(unittest.TestCase):
    """Qwen or Gemma is a choice about the model, like abliterated: the
    benchmark measures and picks within the line you run, and never
    picks Gemma 4 E4B while anything else measured."""

    def found(self, *fams):
        st = status([model(f) for f in fams])
        st["llama"]["build"] = "11624"
        return bench.setups(st)

    def test_by_default_only_your_model_line(self):
        found = self.found("base", "gemma-12b", "gemma-e4b")
        self.assertEqual(
            [s.id for s in bench.default_setups(found, False)],
            ["base", "base-nomtp"])
        self.assertEqual(
            [s.id for s in bench.default_setups(found, False, "gemma")],
            ["gemma-12b", "gemma-12b-nomtp"])
        only = self.found("base", "gemma-e4b")
        self.assertEqual(
            [s.id for s in bench.default_setups(only, False, "gemma")],
            ["gemma-e4b", "gemma-e4b-nomtp"])

    def test_runs_line(self):
        saved = bench.load
        self.addCleanup(setattr, bench, "load", saved)
        bench.load = lambda: None
        st = dict(status([]), start_default="base")
        self.assertEqual(bench.runs_line(st), "qwen")
        self.assertEqual(bench.runs_line(st, "gemma-26b"), "gemma")
        bench.load = lambda: {"chosen": {"variant": "gemma-31b"}}
        self.assertEqual(bench.runs_line(st), "qwen")
        self.assertEqual(bench.runs_line(dict(st, start_default="gemma-31b")),
                         "gemma")
        self.assertEqual(bench.runs_line(st, "inkling-mini"), "inkling")

    def test_pick_stays_on_your_line(self):
        results = [result("base", 85.0, 114688),
                   result("gemma-12b", 200.0, 262144, variant="gemma-12b"),
                   result("gemma-e4b", 275.0, 131072, variant="gemma-e4b")]
        rec = bench.recommend(results, min_ctx=98304)
        self.assertEqual(rec["pick"]["id"], "base")
        self.assertIn("other model line", bench.set_aside_note(rec))
        rec = bench.recommend(results, min_ctx=98304, line="gemma")
        self.assertEqual(rec["pick"]["id"], "gemma-12b")

    def test_e4b_is_picked_only_when_alone(self):
        both = [result("gemma-12b", 200.0, 262144, variant="gemma-12b"),
                result("gemma-e4b", 275.0, 131072, variant="gemma-e4b")]
        rec = bench.recommend(both, min_ctx=98304, line="gemma")
        self.assertEqual(rec["pick"]["id"], "gemma-12b")
        self.assertIn("E4B", bench.set_aside_note(rec, line="gemma"))
        rec = bench.recommend(both[1:], min_ctx=98304, line="gemma")
        self.assertEqual(rec["pick"]["id"], "gemma-e4b")

    def test_abliterated_qwen4_is_compared_not_picked(self):
        # In the Qwen4 line, and marked uncensored: picked only by
        # someone who runs it.
        both = [result("qwen4-35b", 186.0, 233472, variant="qwen4-35b"),
                result("qwen4-35b-ablit", 190.0, 212992, variant="qwen4-35b-ablit")]
        self.assertEqual(bench.line_of("qwen4-35b-ablit"), "qwen4")
        rec = bench.recommend(both, min_ctx=98304, line="qwen4")
        self.assertEqual(rec["pick"]["id"], "qwen4-35b")
        rec = bench.recommend(both, min_ctx=98304, uncensored=True, line="qwen4")
        self.assertEqual(rec["pick"]["id"], "qwen4-35b-ablit")

    def test_abliterated_inkling_is_compared_not_picked(self):
        # Inkling's abliterated build is in the Inkling line, and the
        # registry marks it uncensored: picked only by someone who runs it.
        both = [result("inkling-mini", 74.0, 147456, variant="inkling-mini"),
                result("inkling-mini-ablit", 76.0, 147456,
                       variant="inkling-mini-ablit")]
        self.assertEqual(bench.line_of("inkling-mini-ablit"), "inkling")
        rec = bench.recommend(both, min_ctx=98304, line="inkling")
        self.assertEqual(rec["pick"]["id"], "inkling-mini")
        self.assertIn("Abliterated rows are compared",
                      bench.set_aside_note(rec, line="inkling"))
        rec = bench.recommend(both, min_ctx=98304, uncensored=True,
                              line="inkling")
        self.assertEqual(rec["pick"]["id"], "inkling-mini-ablit")


def result(rid, gen, ctx, error=None, **kw):
    r = {"id": rid, "variant": rid.split("-")[0], "label": "L", "quant": "Q",
         "mtp": not rid.endswith("nomtp"), "no_mtp": rid.endswith("nomtp"),
         "ctx": ctx, "gen_tps": gen, "ctx_expected": ctx}
    if error:
        r = dict(r, error=error, gen_tps=None)
    r.update(kw)
    return r


class Recommend(unittest.TestCase):
    def test_fastest_that_clears_the_context_bar(self):
        rec = bench.recommend([result("base", 85.0, 114688),
                               result("base-nomtp", 45.0, 204800),
                               result("9b", 140.0, 65536)], min_ctx=98304)
        self.assertEqual(rec["pick"]["id"], "base")
        self.assertEqual(rec["fastest"]["id"], "9b")
        self.assertEqual(rec["roomiest"]["id"], "base-nomtp")
        self.assertIn("96K", rec["reason"])

    def test_a_near_tie_is_called_a_tie(self):
        rec = bench.recommend([result("base", 100.0, 114688),
                               result("9b", 95.0, 131072),
                               result("base-nomtp", 60.0, 204800)],
                              min_ctx=98304)
        self.assertEqual(rec["pick"]["id"], "base")
        self.assertEqual([r["id"] for r in rec["close"]], ["9b"])

    def test_overlapping_runs_are_a_tie_whatever_the_medians(self):
        # MTP's runs swing more than 10%; 80 is 14% below 92.8, but one
        # of the pick's own runs was slower than 80's fastest.
        rec = bench.recommend([
            result("base", 92.8, 114688, gen_runs=[123.7, 81.1, 92.8]),
            result("9b", 80.0, 131072, gen_runs=[78.0, 80.0, 85.0]),
            result("base-nomtp", 62.6, 204800, gen_runs=[62.6, 62.5, 62.6]),
        ], min_ctx=98304)
        self.assertEqual([r["id"] for r in rec["close"]], ["9b"])

    def test_real_5090_run(self):
        # kiln tui on an RTX 5090, llama.cpp build 10901, quick depth.
        results = [
            result("base", 92.8, 114688, gen_runs=[123.7, 81.1, 92.8]),
            result("base-nomtp", 62.6, 204800, gen_runs=[62.6, 62.5, 62.6]),
            result("ablit", 115.6, 118784, gen_runs=[115.6, 116.0, 107.2]),
            result("ablit-nomtp", 63.5, 208896, gen_runs=[63.4, 63.5, 63.9]),
        ]
        rec = bench.recommend(results, min_ctx=98304)
        self.assertEqual(rec["pick"]["id"], "base")
        self.assertEqual(rec["fastest"]["id"], "base")
        self.assertEqual(rec["roomiest"]["id"], "base-nomtp")
        self.assertEqual(rec["close"], [])
        self.assertEqual([r["id"] for r in rec["set_aside"]],
                         ["ablit", "ablit-nomtp"])

    def test_abliterated_is_compared_not_picked(self):
        both = [result("base", 90.0, 114688, uncensored=False),
                result("ablit", 120.0, 118784, uncensored=True)]
        rec = bench.recommend(both, min_ctx=98304)
        self.assertEqual(rec["pick"]["id"], "base")
        self.assertIn("not picked", bench.set_aside_note(rec))
        # Someone who runs the abliterated build gets the reverse.
        rec = bench.recommend(both, min_ctx=98304, uncensored=True)
        self.assertEqual(rec["pick"]["id"], "ablit")
        self.assertEqual([r["id"] for r in rec["set_aside"]], ["base"])
        # With nothing else measured it is picked, and nothing is set
        # aside to explain.
        rec = bench.recommend(both[1:], min_ctx=98304)
        self.assertEqual(rec["pick"]["id"], "ablit")
        self.assertEqual(bench.set_aside_note(rec), "")

    def test_files_saved_before_the_flag_use_the_registry(self):
        self.assertTrue(bench.is_uncensored({"variant": "ablit"}))
        self.assertFalse(bench.is_uncensored({"variant": "base"}))
        self.assertFalse(bench.is_uncensored({"variant": "ablit",
                                              "uncensored": False}))

    def test_nothing_clears_the_bar(self):
        rec = bench.recommend([result("a", 90.0, 32768),
                               result("b", 50.0, 65536)], min_ctx=98304)
        self.assertEqual(rec["pick"]["id"], "b")
        self.assertIn("most room", rec["reason"])

    def test_failures_are_never_picked(self):
        self.assertIsNone(bench.recommend([result("a", None, 0, "oom")]))
        rec = bench.recommend([result("a", None, 0, "oom"),
                               result("b", 10.0, 131072)], min_ctx=98304)
        self.assertEqual(rec["pick"]["id"], "b")


class Parsing(unittest.TestCase):
    def test_acceptance(self):
        self.assertEqual(bench.acceptance({"draft_n": 200,
                                           "draft_n_accepted": 150}), 0.75)
        self.assertIsNone(bench.acceptance({"predicted_n": 10}))

    def test_missing_timings_fail_the_setup(self):
        with self.assertRaises(bench.Failed):
            bench.timings({"content": "x"})

    def test_report_is_a_table_with_the_failures_in_it(self):
        doc = {"depth": "quick", "machine": {"gpu": "GPU", "vram_mib": 1,
                                             "llama_build": "9", "kiln": "v"},
               "results": [result("base", 85.25, 114688, prefill_tps=3100.4,
                                  accept_pct=72.0, load_s=40.0,
                                  vram_used_mib=30720),
                           result("ablit", None, 0, "kiln start failed")]}
        text = bench.report(doc)
        # No limit (an unknown card) and no fidelity (no reference): dashes.
        self.assertIn("| L Q, MTP | 112K | 40 s | 3100 | 85.2 | - | 72% | - | - | "
                      "30.0 GB |", text)
        self.assertIn("failed: kiln start failed", text)
        self.assertNotIn("Reference:", text)
        self.assertNotIn("fidelity", text)
        self.assertNotIn("Limit:", text)
        self.assertIn("Pick: L Q, MTP", text)
        self.assertIn(" | MTP accept | ", text)

    def test_a_result_names_its_own_draft_model(self):
        # Muse Glimmer drafts with DFlash, not an MTP head; the family
        # says which, so the results already saved need no new field.
        glim = result("glimmer-30b", 170.0, 983040, variant="glimmer-30b",
                      accept_pct=60.0)
        slow = result("glimmer-30b-nomtp", 85.0, 1048576,
                      variant="glimmer-30b")
        self.assertEqual(bench.setup_title(glim), "L Q, DFlash")
        self.assertEqual(bench.setup_title(slow), "L Q, no DFlash")
        self.assertEqual(bench.setup_title(result("base-nomtp", 1.0, 1)),
                         "L Q, no MTP")
        self.assertEqual(bench.accept_header([glim, slow]), "DFlash accept")
        self.assertEqual(bench.accept_header([glim, result("base", 1.0, 1)]),
                         "Draft accept")
        self.assertEqual(bench.accept_header([]), "MTP accept")
        self.assertEqual(bench.accept_header([{"id": "old"}]), "MTP accept")
        text = bench.report({"depth": "quick", "machine": {},
                             "results": [glim, slow]})
        self.assertIn(" | DFlash accept | ", text)
        self.assertIn("| L Q, DFlash | 960K |", text)
        self.assertIn("| L Q, no DFlash | 1024K |", text)


class Files(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.saved = (bench.RESULTS_FILE, bench.machine)
        bench.RESULTS_FILE = os.path.join(self.tmp.name, "b.json")
        bench.machine = lambda: {"gpu": "test"}

    def tearDown(self):
        bench.RESULTS_FILE, bench.machine = self.saved
        self.tmp.cleanup()

    def test_choice_survives_a_rerun_only_if_it_still_works(self):
        bench.record([result("base", 80.0, 114688)], "quick")
        self.assertEqual(bench.choose("base")["chosen"],
                         {"id": "base", "variant": "base", "quant": "Q", "no_mtp": False})
        self.assertIsNone(bench.choose("nope"))
        doc = bench.record([result("base", 81.0, 114688)], "quick")
        self.assertEqual(doc["chosen"]["id"], "base")
        doc = bench.record([result("base", None, 0, "oom")], "quick")
        self.assertIsNone(doc["chosen"])

    def test_a_run_of_another_model_leaves_the_choice_alone(self):
        bench.record([result("base", 80.0, 114688),
                      result("base-nomtp", 40.0, 204800, no_mtp=True)], "quick")
        bench.choose("base-nomtp")
        # Nor does the same model's other setup failing undo it.
        doc = bench.record([result("ablit", 75.0, 118784),
                            result("base", None, 0, "oom", no_mtp=False)], "quick")
        self.assertEqual(doc["chosen"]["id"], "base-nomtp")
        # The setup itself failing does, whatever id it has by then.
        doc = bench.record([result("base:Q-nomtp", None, 0, "oom", variant="base",
                                   no_mtp=True)], "quick")
        self.assertIsNone(doc["chosen"])

    def test_what_kiln_did_not_write_is_left_out(self):
        good = dict(result("base", 80.0, 114688), when="2026-12-01 10:00")
        score = {"top1": 92.0, "kld": 0.07, "n": 128}
        bad = [7, None, [], {}, dict(good, gen_tps="fast"), dict(good, ctx=[1]),
               dict(good, prefill_tps=float("nan")), dict(good, ctx=float("inf")),
               dict(good, variant=None), dict(good, quant=3),
               dict(good, fidelity="good"), dict(good, fidelity={"top1": 92.0}),
               dict(good, fidelity=dict(score, reference=[1])),
               dict(good, gen_runs=["x"])]
        doc = {"results": bad + [dict(good, id=[1]), dict(good, label=None), good],
               "speeds": dict({str(i): r for i, r in enumerate(bad)}, base=good,
                              none=dict(good, gen_tps=None), when=dict(good, when=5)),
               "quality_history": bad + [good, dict(good, fidelity=score)],
               "chosen": "base", "machine": "mine", "when": 20261201}
        with open(bench.RESULTS_FILE, "w") as fh:
            json.dump(doc, fh)
        got = bench.load()
        self.assertEqual(got["results"], [good])
        self.assertEqual(got["speeds"], {"base": good})
        self.assertEqual(got["quality_history"], [dict(good, fidelity=score)])
        self.assertIsNone(got["chosen"])
        self.assertEqual(got["machine"], {})
        self.assertNotIn("when", got)
        # What is left is enough for the next run to build on.
        bench.record([result("ablit", 75.0, 118784)], "quick")
        # And nothing to read at all is no results.
        for text in ('{"results": 5}', '{"results": [{}]}', "[" * 100000):
            with self.subTest(text[:20]):
                with open(bench.RESULTS_FILE, "w") as fh:
                    fh.write(text)
                self.assertIsNone(bench.load())

    def test_speeds_of_setups_a_run_skipped_are_kept(self):
        bench.machine = lambda: {"gpu": "test", "llama_build": "13019"}
        bench.record([result("base", 80.0, 114688),
                      result("base-nomtp", 40.0, 204800)], "quick")
        doc = bench.record([result("ablit", 75.0, 118784)], "quick")
        # The verdict still compares only this run...
        self.assertEqual([r["id"] for r in doc["results"]], ["ablit"])
        # ...and every setup keeps its last clean speed, stamped.
        speeds = bench.speeds(bench.load())
        self.assertEqual(sorted(speeds), ["ablit", "base", "base-nomtp"])
        self.assertEqual(speeds["base"]["gen_tps"], 80.0)
        self.assertEqual(speeds["base"]["llama_build"], "13019")
        self.assertTrue(speeds["base"]["when"])

    def test_a_setup_that_now_fails_loses_its_old_speed(self):
        bench.record([result("base", 80.0, 114688)], "quick")
        bench.record([result("base", None, 0, "oom")], "quick")
        self.assertEqual(bench.speeds(bench.load()), {})

    def test_a_setup_measured_again_under_another_id_has_one_speed(self):
        # Its id names the quant once another quant is the one installed.
        bench.record([result("base", 80.0, 114688, quant="UD-Q5_K_XL"),
                      result("base-nomtp", 40.0, 204800, quant="UD-Q5_K_XL")], "quick")
        bench.record([result("base:UD-Q5_K_XL", 82.0, 114688, variant="base",
                             quant="UD-Q5_K_XL")], "quick")
        speeds = bench.speeds(bench.load())
        self.assertEqual(sorted(speeds), ["base-nomtp", "base:UD-Q5_K_XL"])
        self.assertEqual(speeds["base:UD-Q5_K_XL"]["gen_tps"], 82.0)

    def test_speeds_from_another_gpu_are_dropped(self):
        bench.record([result("base", 80.0, 114688)], "quick")
        bench.machine = lambda: {"gpu": "other"}
        bench.record([result("ablit", 75.0, 118784)], "quick")
        self.assertEqual(list(bench.speeds(bench.load())), ["ablit"])

    def test_a_file_from_before_speeds_were_kept_gives_its_results(self):
        doc = {"when": "2026-10-15 18:36", "machine": {"llama_build": "11669"},
               "results": [result("ablit", 116.9, 118784),
                           result("base", None, 0, "oom")]}
        speeds = bench.speeds(doc)
        self.assertEqual(list(speeds), ["ablit"])
        self.assertEqual(speeds["ablit"]["when"], "2026-10-15 18:36")
        self.assertEqual(speeds["ablit"]["llama_build"], "11669")

    def test_unreadable_file_is_no_results(self):
        with open(bench.RESULTS_FILE, "w") as fh:
            fh.write("{not json")
        self.assertIsNone(bench.load())


# ---------------------------------------------------------------
#  A whole run, against a fake llama-server
# ---------------------------------------------------------------

class FakeServer:
    """What /health, /props, /tokenize and /completion would say."""

    def __init__(self, fail=(), root="http://127.0.0.1:8081"):
        self.root = root
        self.state = "stopped"
        self.setup = None
        self.alias = None       # another program's, when set
        self.window = None      # its own size, enforced, when set
        self.polls = 0
        self.fail = set(fail)
        self.requests = []
        self.urls = []
        self.lock = threading.Lock()

    def started(self, args, env):
        with self.lock:
            self.setup = args
            self.state = "stopped" if args[1] in self.fail else "loading"
            self.polls = 0

    def stopped(self):
        with self.lock:
            self.state = "stopped"

    def locate(self, plat, port, key):
        with self.lock:
            if self.state == "loading":
                self.polls += 1
                if self.polls >= 2:
                    self.state = "ready"
                return self.root, 503
            return self.root, 200 if self.state == "ready" else 0

    def probe(self, base, key):
        no_mtp = "--no-mtp" in self.setup
        return {"auth": True, "alias": self.alias or "alias-" + self.setup[1],
                "ctx": self.window or (204800 if no_mtp else 114688)}

    # What the fidelity step's questions get: the same two tokens at every
    # position, the likelier one first. None: a llama-server too old to
    # report them by id.
    probs = [{"id": 1, "logprob": -0.1}, {"id": 2, "logprob": -2.4}]

    def post(self, url, body, key, timeout=None):
        self.urls.append(url)
        self.requests.append((url.rsplit("/", 1)[-1], body))
        if url.endswith("/tokenize"):
            return {"tokens": list(range(3000))}
        assert self.state == "ready", "request to a server that is not up"
        if "n_probs" in body:
            if self.probs is None:
                return {"content": ""}
            return {"completion_probabilities": [{"top_logprobs": self.probs}]}
        if self.window and len(body["prompt"]) + body["n_predict"] > self.window:
            raise bench.Failed("completion answered 400: exceeds the available context")
        no_mtp = "--no-mtp" in self.setup
        t = {"prompt_n": len(body["prompt"]), "prompt_per_second": 3000.0,
             "predicted_n": body["n_predict"],
             "predicted_per_second": 45.0 if no_mtp else 85.0}
        if not no_mtp:
            t.update(draft_n=100, draft_n_accepted=70)
        return {"content": "", "timings": t}


class FakeControl(control.Control):
    def __init__(self, server, start_exit=0, says="kiln says hi"):
        control.Control.__init__(self)
        self.server = server
        self.calls = []
        self.start_exit = start_exit
        self.says = says

    def spawn(self, action, title, args, env=None):
        self.calls.append((action, list(args), dict(env or {})))
        if action == "start":
            self.server.started(args, env or {})
            code = 1 if args[1] in self.server.fail else self.start_exit
        else:
            self.server.stopped()
            code = 0
        self.command = lambda a, code=code: [
            sys.executable, "-c", "import sys; print(%r); sys.exit(%d)"
            % (self.says, code)]
        job = control.Control.spawn(self, action, title, args, env)
        # The fake server advances on polls, independent of the child.
        # Have its output ready before the first poll, even on a busy VM.
        if action == "start":
            job.wait(timeout=10)
        return job


# Run in a child process: the command line's benchmark against the fakes,
# which writes what it has got to in a file and never gets an answer to its
# first timed request.
SIGNAL_HARNESS = """
import sys, time
sys.path[:0] = %r
import test_bench as t
from test_bench import bench, control, core_server

def say(word, path=%r):
    with open(path, "a") as fh:
        fh.write(word + "\\n")

server = t.FakeServer()
post = server.post
def never(url, body, key, timeout=None):
    if url.endswith("/tokenize"):
        return post(url, body, key)
    say("measuring")
    time.sleep(60)

class Ctl(t.FakeControl):
    def spawn(self, action, *a, **kw):
        if action == "stop" and server.state != "stopped":
            say("stopping")
            time.sleep(0.5)     # a second signal lands here
            say("stopped")
        return t.FakeControl.spawn(self, action, *a, **kw)

bench._post, control.locate, core_server.probe = never, server.locate, server.probe
clock = t.mock.Mock(wraps=time)
clock.sleep = lambda delay: time.sleep(min(delay, 0.01))
bench.time = control.time = clock
bench.vram_used_mib = lambda: 0
ctl = Ctl(server)
ctl.status = lambda: t.status([t.model("base")])
control.Control = type("P", (control.Control,), {"__new__": lambda c: ctl})
bench.main(["base"])
"""


class Run(unittest.TestCase):
    def setUp(self):
        # Keep real subprocesses, deadlines and log reads. Only shorten
        # polling sleeps in these two modules while running fake jobs.
        clock = mock.Mock(wraps=time)
        clock.sleep = lambda delay: time.sleep(min(delay, 0.01))
        for module in (bench, control):
            patch = mock.patch.object(module, "time", clock)
            patch.start()
            self.addCleanup(patch.stop)
        self.tmp = tempfile.TemporaryDirectory()
        self.saved = (bench.RESULTS_FILE, bench.machine, bench._post,
                      bench.vram_used_mib, control.locate, core_server.probe)
        bench.RESULTS_FILE = os.path.join(self.tmp.name, "b.json")
        bench.machine = lambda: {"gpu": "test"}
        bench.vram_used_mib = lambda: 30000

    def tearDown(self):
        (bench.RESULTS_FILE, bench.machine, bench._post, bench.vram_used_mib,
         control.locate, core_server.probe) = self.saved
        self.tmp.cleanup()

    def run_bench(self, server, setups, depth="quick", cancel_after=None,
                  says="kiln says hi", fidelity=False):
        bench._post = server.post
        control.locate = server.locate
        core_server.probe = server.probe
        ctl = FakeControl(server, says=says)
        events = []

        def emit(kind, *a):
            events.append((kind,) + a)
            if cancel_after and kind == "result" and len(
                    [e for e in events if e[0] == "result"]) == cancel_after:
                runner.cancel()

        runner = bench.Runner(ctl, setups, depth, emit, fidelity=fidelity)
        doc = runner.run()
        return ctl, events, doc

    def setups(self):
        return bench.setups(status([model("base"), model("9b", quant="Q8_0",
                                                          head=False)]))

    def test_each_setup_started_by_kiln_with_the_tunnel_off(self):
        server = FakeServer()
        ctl, events, doc = self.run_bench(server, self.setups())
        starts = [c for c in ctl.calls if c[0] == "start"]
        self.assertEqual([c[1] for c in starts],
                         [["start", "base"], ["start", "base", "--no-mtp"],
                          ["start", "9b"]])
        for c, setup in zip(starts, self.setups()):
            # One slot, whatever kiln slots says: the figures compare.
            self.assertEqual(c[2], {"QUANT": setup.quant, "KILN_NO_TUNNEL": "1",
                                    "KILN_NO_CLIENTS": "1", "KILN_SLOTS": "1",
                                    "KILN_NO_OPTIMIZE": "1", "KILN_BENCHMARK": "1"})
        # A stop before every start, and one at the end.
        actions = [c[0] for c in ctl.calls]
        self.assertEqual(actions, ["stop", "start"] * 3 + ["stop"])
        self.assertEqual(server.state, "stopped")

        by_id = {r["id"]: r for r in doc["results"]}
        self.assertEqual(by_id["base"]["gen_tps"], 85.0)
        self.assertEqual(by_id["base"]["accept_pct"], 70.0)
        self.assertEqual(by_id["base-nomtp"]["gen_tps"], 45.0)
        self.assertIsNone(by_id["base-nomtp"]["accept_pct"])
        self.assertEqual(by_id["base-nomtp"]["ctx"], 204800)
        self.assertEqual(by_id["base"]["vram_used_mib"], 30000)
        self.assertNotIn("deep_gen_tps", by_id["base"])   # quick
        self.assertEqual(bench.load()["results"], doc["results"])
        self.assertEqual(events[-1][0], "done")
        self.assertIn(("log", ), [e[:1] for e in events])

    def test_requests_are_cold_and_sized(self):
        server = FakeServer()
        self.run_bench(server, self.setups()[:1])
        completions = [b for name, b in server.requests
                       if name == "completion"]
        self.assertTrue(all(b["cache_prompt"] is False for b in completions))
        # Seeded, so a rerun of the same setup samples the same tokens.
        self.assertTrue(all("seed" in b for b in completions))
        lengths = sorted({len(b["prompt"]) for b in completions})
        self.assertIn(bench.PREFILL_TOKENS, lengths)
        self.assertIn(bench.GEN_PROMPT_TOKENS, lengths)

    def test_thorough_adds_the_deep_test(self):
        server = FakeServer()
        _, _, doc = self.run_bench(server, self.setups()[:1], "thorough")
        r = doc["results"][0]
        self.assertEqual(r["deep_gen_tps"], 85.0)
        deep = [b for name, b in server.requests if name == "completion"
                and len(b["prompt"]) == bench.DEEP_TOKENS]
        self.assertEqual(len(deep), 1)

    def test_a_window_of_8k_is_measured_with_a_prompt_that_fits(self):
        server = FakeServer()
        server.window = 8192
        _, events, doc = self.run_bench(server, self.setups()[:1])
        r = doc["results"][0]
        self.assertNotIn("error", r)
        self.assertEqual(r["gen_tps"], 85.0)
        self.assertEqual(r["prefill_tokens"], 8192 - 64)
        self.assertIn(("step", "Prefill: 8,128-token prompt (1/3)"), events)
        self.assertIn("prefill timed on a 8,128-token prompt", bench.report(doc))

    def test_another_programs_server_is_not_measured(self):
        # kiln stop leaves a llama-server that is not kiln's, and it
        # answers /health while kiln start is still being refused the port.
        server = FakeServer()
        server.alias = "someone-elses-70b"
        _, _, doc = self.run_bench(server, self.setups()[:1])
        r = doc["results"][0]
        self.assertIn("another program answers on port", r["error"])
        self.assertNotIn("gen_tps", r)
        self.assertEqual(bench.speeds(bench.load()), {})

    def test_a_setup_that_will_not_load_is_recorded_and_skipped(self):
        server = FakeServer(fail={"base"})
        ctl, _, doc = self.run_bench(server, self.setups())
        by_id = {r["id"]: r for r in doc["results"]}
        self.assertIn("kiln start failed", by_id["base"]["error"])
        self.assertIn("kiln says hi", by_id["base"]["log_tail"])
        self.assertEqual(by_id["9b"]["gen_tps"], 85.0)

    def test_the_key_stays_out_of_a_failed_setups_log(self):
        # start.bat prints the key, and the failing setup's last lines are
        # saved to disk and can be copied from the benchmark screen.
        saved = core_server.KEY_FILE
        self.addCleanup(setattr, core_server, "KEY_FILE", saved)
        core_server.KEY_FILE = os.path.join(self.tmp.name, "api_key.txt")
        secret = "a1b2c3d4e5f60718293a4b5c6d7e8f90"
        with open(core_server.KEY_FILE, "w") as fh:
            fh.write(secret)
        server = FakeServer(fail={"base"})
        _, _, doc = self.run_bench(server, self.setups()[:1],
                                   says="API key : " + secret)
        tail = doc["results"][0]["log_tail"]
        self.assertIn("API key : <api key>", tail)
        self.assertFalse(secret in tail, "the key reached the log tail")
        with open(bench.RESULTS_FILE, encoding="utf-8") as fh:
            self.assertFalse(secret in fh.read(),
                             "the key reached the saved results")

    def test_requests_go_where_llama_server_answered(self):
        # Windows with a WSL or Docker forward holding 127.0.0.1:8080:
        # llama-server is found by the machine's name, and every timed
        # request must go there rather than to the other program.
        server = FakeServer(root="http://desktop-test:8080")
        self.run_bench(server, self.setups()[:1])
        self.assertTrue(server.urls)
        self.assertTrue(all(u.startswith("http://desktop-test:8080/")
                            for u in server.urls), server.urls)

    def test_cancel_stops_the_server_and_keeps_what_finished(self):
        server = FakeServer()
        ctl, events, doc = self.run_bench(server, self.setups(),
                                          cancel_after=1)
        self.assertEqual([r["id"] for r in doc["results"]], ["base"])
        self.assertEqual(ctl.calls[-1][0], "stop")
        self.assertEqual(server.state, "stopped")
        self.assertEqual(events[-1], ("done", doc, True))

    def test_cancel_mid_request_is_not_recorded_as_a_failure(self):
        # Cancelling kills the start job and the server with it, so the
        # request in flight fails. The setup did not.
        server = FakeServer()
        post = server.post

        def dies_under_cancel(url, body, key, timeout=None):
            if url.endswith("/completion") and len(server.requests) > 3:
                runner.cancel()
                server.stopped()
                raise bench.Failed("request to completion failed: reset")
            return post(url, body, key, timeout)

        bench._post = dies_under_cancel
        control.locate = server.locate
        core_server.probe = server.probe
        ctl = FakeControl(server)
        runner = bench.Runner(ctl, self.setups(), "quick")
        self.assertIsNone(runner.run())
        self.assertIsNone(bench.load())
        self.assertEqual(ctl.calls[-1][0], "stop")

    def test_the_key_is_read_after_the_first_start_makes_it(self):
        saved = core_server.KEY_FILE
        self.addCleanup(setattr, core_server, "KEY_FILE", saved)
        core_server.KEY_FILE = os.path.join(self.tmp.name, "api_key.txt")
        server = FakeServer()
        started, post = server.started, server.post

        def makes_the_key(args, env):
            if not os.path.exists(core_server.KEY_FILE):
                with open(core_server.KEY_FILE, "w") as fh:
                    fh.write("k3y")
            started(args, env)

        def wants_the_key(url, body, key, timeout=None):
            if key != "k3y":
                raise bench.Failed("%s answered 401" % url.rsplit("/", 1)[-1])
            return post(url, body, key, timeout)

        server.started, server.post = makes_the_key, wants_the_key
        _, _, doc = self.run_bench(server, self.setups()[:1])
        self.assertNotIn("error", doc["results"][0])
        self.assertEqual(doc["results"][0]["gen_tps"], 85.0)

    def test_the_server_is_stopped_after_the_front_end_has_gone(self):
        # A front end that quit mid-run fails every emit after it.
        server = FakeServer()
        bench._post = server.post
        control.locate = server.locate
        core_server.probe = server.probe
        ctl = FakeControl(server)

        def gone(kind, *a):
            if kind == "step" and a[0] == "Stopping the server":
                raise RuntimeError("App is not running")

        with self.assertRaises(RuntimeError):
            bench.Runner(ctl, self.setups()[:1], "quick", gone).run()
        self.assertEqual(ctl.calls[-1][0], "stop")
        self.assertEqual(server.state, "stopped")


    def test_ctrl_c_on_the_command_line_keeps_what_finished(self):
        server = FakeServer()
        post = server.post

        def interrupted(url, body, key, timeout=None):
            # Ctrl+C while the second setup is being measured.
            if len([c for c in ctl.calls if c[0] == "start"]) == 2:
                raise KeyboardInterrupt
            return post(url, body, key, timeout)

        bench._post = interrupted
        control.locate = server.locate
        core_server.probe = server.probe
        ctl = FakeControl(server)
        ctl.status = lambda: status([model("base")])
        real = control.Control
        self.addCleanup(setattr, control, "Control", real)
        control.Control = type("Patched", (real,), {"__new__": lambda c: ctl})
        with contextlib.redirect_stdout(io.StringIO()):
            code = bench.main(["base", "base-nomtp"])
        self.assertEqual(code, 130)
        self.assertEqual([r["id"] for r in bench.load()["results"]], ["base"])
        self.assertEqual(ctl.calls[-1][0], "stop")
        self.assertEqual(server.state, "stopped")

    @unittest.skipIf(os.name == "nt", "SIGHUP and SIGTERM are Unix signals")
    def test_a_closed_terminal_or_a_kill_stops_the_server(self):
        import pty
        here = os.path.dirname(os.path.abspath(__file__))
        for sig, nohup in ((signal.SIGHUP, False), (signal.SIGTERM, False),
                           (signal.SIGHUP, True)):
            with self.subTest(signal=sig.name, nohup=nohup):
                calls = os.path.join(self.tmp.name, "calls-%d-%d" % (sig, nohup))
                master, slave = pty.openpty()
                proc = subprocess.Popen(
                    [sys.executable, "-c", SIGNAL_HARNESS % ([here, ROOT], calls)],
                    stdout=slave, stderr=subprocess.PIPE, universal_newlines=True,
                    preexec_fn=(lambda: signal.signal(signal.SIGHUP, signal.SIG_IGN))
                    if nohup else None)
                os.close(slave)
                watchdog = threading.Timer(60, proc.kill)
                watchdog.start()

                def said():
                    try:
                        with open(calls) as fh:
                            return fh.read().split()
                    except OSError:
                        return []
                try:
                    while "measuring" not in said() and proc.poll() is None:
                        time.sleep(0.02)
                    if proc.poll() is not None:
                        self.fail("harness did not start: " + proc.communicate()[1])
                    # The terminal goes, so printing to it fails from here on.
                    os.close(master)
                    os.kill(proc.pid, sig)
                    if nohup:
                        time.sleep(0.3)
                        self.assertIsNone(proc.poll())
                        os.kill(proc.pid, signal.SIGKILL)
                    else:
                        # Again, as a shell does: the stop is not cut short.
                        while said()[-1] != "stopping" and proc.poll() is None:
                            time.sleep(0.02)
                        os.kill(proc.pid, sig)
                    _, err = proc.communicate(timeout=60)
                finally:
                    watchdog.cancel()
                    proc.kill()
                if nohup:
                    self.assertEqual(said()[-1], "measuring")
                else:
                    self.assertEqual(said()[-2:], ["stopping", "stopped"], err)

    def test_the_command_line_says_what_is_missing(self):
        ctl = FakeControl(FakeServer())
        real = control.Control
        self.addCleanup(setattr, control, "Control", real)
        control.Control = type("Patched", (real,), {"__new__": lambda c: ctl})
        old = status([dict(model("base"), min_build=99999)])
        for st, says in ((status([model("base")], installed=False), "kiln setup"),
                         (old, "kiln update"),
                         (status([model("base", quant="")]), "kiln get")):
            with self.subTest(says):
                ctl.status = lambda st=st: st
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    self.assertEqual(bench.main([]), 1)
                self.assertIn("Run: %s\n" % says, out.getvalue())

    def locked(self, doc):
        # What Windows says when OneDrive or antivirus holds the file.
        raise PermissionError(13, "Permission denied", "kiln-benchmark.json")

    def test_a_file_that_cannot_be_written_keeps_the_run(self):
        saved = bench.write
        self.addCleanup(setattr, bench, "write", saved)
        bench.write = self.locked
        server = FakeServer()
        ctl, events, doc = self.run_bench(server, self.setups())
        # Nothing escapes; the run is emitted and returned with what it
        # measured, and the reason it was not saved.
        self.assertEqual(events[-1], ("done", doc, False))
        self.assertEqual([r["id"] for r in doc["results"]],
                         ["base", "base-nomtp", "9b"])
        self.assertEqual(doc["results"][0]["gen_tps"], 85.0)
        self.assertIn("could not save", doc["save_error"])
        self.assertIn("Permission denied", doc["save_error"])
        self.assertFalse(os.path.exists(bench.RESULTS_FILE))
        self.assertEqual(ctl.calls[-1][0], "stop")

    def test_the_command_line_flag_is_fidelity(self):
        # `bench --fidelity` turns the check on. There is no --quality:
        # `kiln quality` is the separate KL-divergence check.
        seen = []

        class Stop(Exception):
            pass

        def runner(ctl, chosen, depth, emit, fidelity=False):
            seen.append(fidelity)
            raise Stop
        self.addCleanup(setattr, bench, "Runner", bench.Runner)
        bench.Runner = runner
        ctl = FakeControl(FakeServer())
        ctl.status = lambda: status([model("base")])
        real = control.Control
        self.addCleanup(setattr, control, "Control", real)
        control.Control = type("Patched", (real,), {"__new__": lambda c: ctl})
        for argv, on in ((["base"], False), (["--fidelity", "base"], True)):
            with contextlib.redirect_stdout(io.StringIO()), \
                    self.assertRaises(Stop):
                bench.main(argv)
            self.assertEqual(seen.pop(), on)
        with contextlib.redirect_stderr(io.StringIO()), \
                self.assertRaises(SystemExit) as refused:
            bench.main(["--quality", "base"])
        self.assertEqual(refused.exception.code, 2)

    def test_the_command_line_says_the_file_was_not_written(self):
        saved = bench.write
        self.addCleanup(setattr, bench, "write", saved)
        bench.write = self.locked
        server = FakeServer()
        bench._post = server.post
        control.locate = server.locate
        core_server.probe = server.probe
        ctl = FakeControl(server)
        ctl.status = lambda: status([model("base")])
        real = control.Control
        self.addCleanup(setattr, control, "Control", real)
        control.Control = type("Patched", (real,), {"__new__": lambda c: ctl})
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = bench.main(["base"])
        self.assertEqual(code, 1)
        self.assertIn("could not save", out.getvalue())
        self.assertIn("Permission denied", out.getvalue())
        self.assertNotIn("Saved to", out.getvalue())

    # ---- fidelity and the speed limit -------------------------

    def with_reference(self, top=((1, -0.1), (2, -2.4))):
        """base scored against a four-position reference whose full model
        answers top at every position."""
        ref = {"label": "the full test model", "ids": list(range(3000)),
               "positions": [10, 20, 30, 40],
               "top": [[list(t) for t in top]] * 4,
               "floor": {"top1": 97.0, "kld": 0.02, "n": 4}, "files": {}}
        saved = (bench.fidelity.line_of, bench.fidelity.load)
        self.addCleanup(setattr, bench.fidelity, "line_of", saved[0])
        self.addCleanup(setattr, bench.fidelity, "load", saved[1])
        bench.fidelity.line_of = lambda v: "t" if v == "base" else ""
        bench.fidelity.load = lambda line: ref if line == "t" else None
        return ref

    def test_a_line_with_a_reference_is_scored_after_its_speed(self):
        self.with_reference()
        server = FakeServer()
        ctl, events, doc = self.run_bench(server, self.setups(), fidelity=True)
        by_id = {r["id"]: r for r in doc["results"]}
        self.assertEqual(by_id["base"]["fidelity"], {"top1": 100.0, "kld": 0.0, "n": 4,
                                                    "reference": "the full test model", "recorded": None})
        self.assertEqual(by_id["base-nomtp"]["fidelity"]["top1"], 100.0)
        self.assertNotIn("fidelity", by_id["9b"])       # no reference
        asked = [b for name, b in server.requests if "n_probs" in b]
        self.assertEqual(len(asked), 8)                  # 4 positions, 2 setups
        self.assertEqual([len(b["prompt"]) for b in asked[:4]], [10, 20, 30, 40])
        self.assertTrue(all(b["cache_prompt"] is False for b in asked))
        steps = [e[1] for e in events if e[0] == "step"]
        self.assertIn("Fidelity: comparing with the reference (0/4)", steps)
        # Kept for Estimated speed, with the speed.
        self.assertEqual(bench.speeds(doc)["base"]["fidelity"]["top1"], 100.0)

    def test_a_model_that_differs_from_the_full_one_scores_lower(self):
        self.with_reference(top=((2, -0.2), (1, -1.8)))
        doc = self.run_bench(FakeServer(), self.setups()[:1], fidelity=True)[2]
        f = doc["results"][0]["fidelity"]
        self.assertEqual(f["top1"], 0.0)
        self.assertGreater(f["kld"], 0.5)

    def test_a_server_that_cannot_be_scored_still_has_its_speed(self):
        self.with_reference()
        server = FakeServer()
        server.probs = None
        doc = self.run_bench(server, self.setups()[:1], fidelity=True)[2]
        r = doc["results"][0]
        self.assertNotIn("error", r)
        self.assertEqual(r["gen_tps"], 85.0)
        self.assertNotIn("fidelity", r)
        self.assertIn("does not report token probabilities", r["fidelity_error"])

    def test_the_report_says_what_fidelity_and_the_limit_are_against(self):
        self.with_reference()
        saved = bench.speed_limit
        self.addCleanup(setattr, bench, "speed_limit", saved)
        bench.speed_limit = lambda v, q, gpu: 170
        doc = self.run_bench(FakeServer(), self.setups()[:2], fidelity=True)[2]
        text = bench.report(doc)
        self.assertIn("| Of bandwidth estimate |", text)
        self.assertIn("| Agreement |", text)
        self.assertIn("| 26% |", text)                  # 45 of 170, no MTP
        self.assertIn("100.0%, drift 0.0000", text)
        self.assertIn("Reference: the full test model", text)
        self.assertIn("Bandwidth estimate", text)

    def test_default_run_skips_fidelity_requests(self):
        self.with_reference()
        server = FakeServer()
        self.run_bench(server, self.setups()[:1])
        self.assertFalse(any("n_probs" in body for _, body in server.requests))

    def test_previous_quant_and_window_available_after_rebenchmarking(self):
        self.with_reference()
        setups = self.setups()[:1]
        first = self.run_bench(FakeServer(), setups, fidelity=True)[2]["results"][0]
        setups[0].quant = "another-quant"
        doc = self.run_bench(FakeServer(), setups, fidelity=True)[2]
        self.assertIn(first["quant"], bench.previous_fidelity(doc, doc["results"])[0])
        self.assertIn(bench.kctx(first["ctx"]), bench.report(doc))
        self.assertEqual(len(doc["quality_history"]), 2)
        speed_only = self.run_bench(FakeServer(), setups)[2]
        self.assertEqual(len(bench.previous_fidelity(speed_only, speed_only["results"])), 2)
        bench.machine = lambda: {"gpu": "other"}
        other = self.run_bench(FakeServer(), setups)[2]
        self.assertFalse(other["quality_history"])


class SpeedLimit(unittest.TestCase):
    """Memory bandwidth over the bytes a token reads, from the model's own
    GGUF header: a made-up file of a known size here."""

    def setUp(self):
        import test_gguf
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        os.makedirs(os.path.join(tmp.name, "models"))
        saved = bench.ROOT
        self.addCleanup(setattr, bench, "ROOT", saved)
        bench.ROOT = tmp.name
        name = bench.hardware.weights_files(bench.hardware.MODELS["9b"], "Q8_0")[0]
        test_gguf.write_gguf(os.path.join(tmp.name, "models", name),
                             {"general.architecture": "x"},
                             [("blk.0.attn_q.weight", 2 ** 20),
                              ("output.weight", 2 ** 20)])
        self.per_token = 2 * 2 ** 20

    def test_bandwidth_over_the_bytes_a_token_reads(self):
        self.assertEqual(bench.speed_limit("9b", "Q8_0", "NVIDIA GeForce RTX 5090"),
                         round(1792e9 / self.per_token))
        self.assertEqual(bench.speed_limit("9b", "Q8_0", "Apple M4 Pro (unified memory)"),
                         round(273e9 / self.per_token))

    def test_nothing_is_guessed(self):
        self.assertEqual(bench.speed_limit("9b", "Q8_0", "Some Future GPU"), 0)
        self.assertEqual(bench.speed_limit("9b", "Q4_K_M", "NVIDIA GeForce RTX 5090"), 0)
        self.assertEqual(bench.speed_limit("nope", "Q8_0", "NVIDIA GeForce RTX 5090"), 0)

    def test_a_share_of_it_needs_both_numbers(self):
        self.assertEqual(bench.limit_pct({"gen_tps": 50.0, "limit_tps": 200}), 25.0)
        self.assertIsNone(bench.limit_pct({"gen_tps": 50.0}))


if __name__ == "__main__":
    unittest.main(verbosity=2)
