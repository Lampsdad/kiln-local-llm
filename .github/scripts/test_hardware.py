#!/usr/bin/env python3
"""Tests for scripts/hardware.py, the model registry and the sizing
arithmetic every launch goes through.

What is worth pinning down is what the scripts trust it for: that two
families never fight over one file in models/, that a weights file is
recognised as the family it belongs to, that the opt-in families stay
opt-in, and that the flags it hands to the start scripts are safe to
splice into a command line unquoted. The Qwen numbers the README and
NOTES.md quote are pinned too, so a registry change that moves them
has to say so.

Hermetic: no GPU, no network; VRAM is passed in.
"""
import contextlib
import io
import os
import re
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.dont_write_bytecode = True
import hardware  # noqa: E402

M = hardware.MODELS
CARD_32 = 32607
CARD_24 = 24564
CARD_16 = 16384
CARD_12 = 12288
GEMMA = [f for f in M if M[f]["group"] == "gemma"]
INKLING = ["inkling-mini", "inkling-mini-ablit"]
OPT_IN = [f for f in M if M[f]["group"] != "qwen"]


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
                name = "%s-%s.gguf" % (fam["prefix"], q)
                self.assertNotIn(name, names)
                names[name] = fid

    def test_weights_are_recognised_as_their_family(self):
        for fid, fam in M.items():
            for q, _ in fam["quants"]:
                self.assertEqual(
                    hardware.family_of("%s-%s.gguf" % (fam["prefix"], q)), fid)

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
                      "V_MMPROJ_FILES", "V_SPEC_N", "V_MIN_BUILD",
                      "V_UBATCH", "V_NGRAM", "V_EFFORT"):
                self.assertRegex(v[k], self.SAFE, "%s %s" % (fid, k))

    def test_aliases_are_distinct(self):
        aliases = [fam["alias"] for fam in M.values()]
        self.assertEqual(len(aliases), len(set(aliases)))

    def test_orders_cover_the_registry(self):
        self.assertEqual(sorted(hardware.DISK_ORDER), sorted(M))
        for order in hardware.SIBLINGS.values():
            self.assertTrue(set(order) <= set(M))

    def test_qwen_launches_as_before(self):
        for fid in ("base", "ablit", "9b", "4b"):
            v = keys(["--variant", fid])
            self.assertEqual(v["V_SAMPLING"],
                             "--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0")
            self.assertEqual(v["V_SPEC_N"], "3")
            self.assertEqual(v["V_REASONING"], "")
            self.assertEqual(v["V_MIN_BUILD"], "0")
            self.assertEqual(v["V_UBATCH"], "")
            self.assertEqual(v["V_NGRAM"], "")
            self.assertEqual(v["V_EFFORT"], "")

    def test_ngram_only_where_there_is_no_head(self):
        # A family with an MTP head drafts with that. N-gram speculation
        # is for one that has none.
        for fid, fam in M.items():
            if fam.get("ngram"):
                self.assertEqual(fam["mtp_heads"], {}, fid)
        self.assertEqual([f for f in M if M[f].get("ngram")], INKLING)

    def test_only_inkling_pins_a_ubatch(self):
        # Everything else launches at the start script's own ubatch, which
        # its sizing (COMPUTE_BUF_MIB) already assumes.
        pinned = [f for f in M if keys(["--variant", f])["V_UBATCH"]]
        self.assertEqual(pinned, INKLING)
        for fid in M:
            if fid not in INKLING:
                self.assertEqual(hardware.ctx_bytes(M[fid]), M[fid]["kv_bytes"])


class OptIn(unittest.TestCase):
    def test_opt_in_lines_are_never_picked_for_you(self):
        self.assertTrue(set(GEMMA) | set(INKLING) <= set(OPT_IN))
        for vram in range(6000, 98000, 1024):
            plan = hardware.recommend(vram)
            if plan:
                self.assertNotIn(plan["family"], OPT_IN, vram)

    def test_e4b_is_never_suggested(self):
        quiet = [f for f in M if not M[f].get("suggest", True)]
        self.assertEqual(quiet, ["gemma-e4b"])
        for order in [hardware.FAMILY_ORDER] + list(hardware.SIBLINGS.values()):
            self.assertFalse(set(quiet) & set(order))
        with tempfile.TemporaryDirectory() as tmp:
            # A 31B on cards too small for it points at a sibling.
            path = os.path.join(tmp, "gemma-4-31B-it-UD-Q5_K_XL.gguf")
            with open(path, "wb") as fh:
                fh.truncate(21890429888)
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
            open(os.path.join(tmp, "gemma-4-E4B-it-Q8_0.gguf"), "w").close()
            self.assertEqual(pick(), "gemma-e4b")
            open(os.path.join(tmp, "gemma-4-12b-it-IQ4_XS.gguf"), "w").close()
            self.assertEqual(pick(), "gemma-12b")
            open(os.path.join(tmp, "Qwen3.8-9B-Q8_0.gguf"), "w").close()
            self.assertEqual(pick(), "9b")

    def test_disk_pick_runs_inkling_only_when_alone(self):
        with tempfile.TemporaryDirectory() as tmp:
            def pick():
                return keys(["--pick-on-disk", "--models-dir", tmp])["VARIANT"]
            # Its projector is not weights.
            open(os.path.join(tmp, "mmproj-Inkling-2-Mini-BF16.gguf"), "w").close()
            self.assertEqual(pick(), "")
            open(os.path.join(tmp, "Inkling-2-Mini-IQ4_NL.gguf"), "w").close()
            self.assertEqual(pick(), "inkling-mini")
            open(os.path.join(tmp, "Qwen3.8-4B-Q8_0.gguf"), "w").close()
            self.assertEqual(pick(), "4b")

    def test_disk_pick_takes_stock_inkling_over_abliterated(self):
        # As for Qwen: stock first. The abliterated file starts with the
        # stock prefix, so on its own it must not read as stock.
        with tempfile.TemporaryDirectory() as tmp:
            def pick():
                return keys(["--pick-on-disk", "--models-dir", tmp])["VARIANT"]
            open(os.path.join(tmp, "Inkling-2-Mini-abliterated-IQ4_NL.gguf"),
                 "w").close()
            self.assertEqual(hardware.on_disk("inkling-mini", tmp), "")
            self.assertEqual(pick(), "inkling-mini-ablit")
            open(os.path.join(tmp, "Inkling-2-Mini-Q8_0.gguf"), "w").close()
            self.assertEqual(pick(), "inkling-mini")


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
            with open(path, "wb") as fh:
                fh.truncate(17627940768)
            rec = keys(["--size-model", path, "--vram", str(CARD_32)])
            self.assertEqual(rec["FAMILY"], "inkling-mini-ablit")
            self.assertEqual(rec["REC_FAMILY"], "inkling-mini-ablit")
            self.assertEqual(rec["REC_SAME"], "1")
            # On 24 GB nothing in its line clears the bar, and kiln points
            # at what would, as it does for stock.
            rec = keys(["--size-model", path, "--vram", str(CARD_24)])
            self.assertEqual(rec["REC_SAME"], "0")
            self.assertNotIn(rec["REC_FAMILY"], INKLING)


class Sizing(unittest.TestCase):
    def plan(self, vram, fam=None):
        return hardware.recommend(vram, family=fam)

    def test_qwen_numbers_the_docs_quote(self):
        # README "What each card is recommended", NOTES.md "114,688".
        p = self.plan(CARD_32)
        self.assertEqual((p["family"], p["quant"], p["mtp"], p["mmproj"],
                          p["ctx"]),
                         ("base", "UD-Q5_K_XL", "q8_0", "f16", 114688))
        p = self.plan(CARD_24)
        self.assertEqual((p["family"], p["quant"], p["mtp"]),
                         ("base", "UD-IQ4_XS", "q4_0"))

    def test_gemma_per_card(self):
        # The README's "if you ask for Gemma 4" table.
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
        # The README's "if you ask for Inkling 2 Mini" table, and the 144K
        # NOTES.md says loaded on the 5090. Its compute buffer grows with
        # context x ubatch, so the windows are far smaller than its 17 KB
        # of KV a token suggests.
        fam = M["inkling-mini"]
        self.assertEqual(hardware.ctx_bytes(fam), 17408 + 256 * 200)
        want = {CARD_32: ("IQ4_NL", "bf16", 147456),
                49140: ("Q8_0", "bf16", 233472)}
        for vram, expect in want.items():
            plan = hardware.plan_for(vram, "inkling-mini")
            self.assertEqual((plan["quant"], plan["mmproj"], plan["ctx"]),
                             expect, vram)
            self.assertIsNone(plan["mtp"])
        # 24 GB loads it, but short of the bar, and says so.
        self.assertIsNone(hardware.plan_for(CARD_24, "inkling-mini"))
        plan = hardware.recommend(CARD_24, family="inkling-mini")
        self.assertEqual(plan["quant"], "IQ4_NL")
        self.assertTrue(plan.get("below_min"))
        self.assertIsNone(hardware.recommend(CARD_16, family="inkling-mini"))

    def test_inkling_launches_with_its_own_flags(self):
        v = keys(["--variant", "inkling-mini"])
        self.assertEqual(v["V_SAMPLING"],
                         "--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0")
        self.assertEqual(v["V_REASONING"], "")
        self.assertEqual(v["V_MIN_BUILD"], "12600")
        self.assertEqual(v["V_UBATCH"], "256")
        self.assertEqual(v["V_NGRAM"], "ngram-mod")
        self.assertEqual(v["V_EFFORT"], "medium")
        self.assertEqual(v["V_MTP"], "0")
        self.assertEqual(v["V_MTP_FILES"], "")
        self.assertEqual(v["V_MMPROJ_FILES"],
                         "mmproj-Inkling-2-Mini-BF16.gguf "
                         "mmproj-Inkling-2-Mini-Q8_0.gguf")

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
        self.assertTrue(p["forced"])
        self.assertGreater(p["ctx"], 0)
        self.assertTrue(p.get("below_min") or p.get("below_quality"))
        self.assertLess(p["quant_bytes"], self.plan(CARD_32, "base")["quant_bytes"])

    def test_pinned_family_at_32_gb_is_unchanged(self):
        p = self.plan(CARD_32, "base")
        self.assertEqual((p["quant"], p["mtp"], p["mmproj"], p["ctx"]),
                         ("UD-Q5_K_XL", "q8_0", "f16", 114688))
        self.assertTrue(p["forced"])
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


class Quants(unittest.TestCase):
    def test_the_menu_default_is_the_quant_recommend_picks(self):
        # download.bat's menu marks one row as the default. Pinned to a family
        # on a small card, that must be the quant --recommend --family picks,
        # not no row at all.
        for vram in (CARD_16, CARD_32):
            rows = [line.split("|") for line in
                    output(["--quants", "base", "--vram", str(vram)]).splitlines()]
            marked = [r[0] for r in rows if r[6] == "1"]
            self.assertEqual(marked,
                             [hardware.recommend(vram, family="base")["quant"]],
                             vram)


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


if __name__ == "__main__":
    unittest.main(verbosity=2)
