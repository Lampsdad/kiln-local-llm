#!/usr/bin/env python3
"""Tests for kiln/features/fidelity.py, which scores how close a setup comes to
the full model, and for the references it ships.

What is worth pinning down: a model scored against its own reference
comes back at 100% and no drift; drift never reads higher than the true
KL divergence when the full model's tokens are all in the answer; the
tokenizer must match the reference; kiln's own score of a
file counts only for a file of the same size; and every model line
that names a reference has a complete one. The server is a function
here: a made-up model whose next-token distribution depends on the
text before it.
"""
import hermetic  # noqa: F401  (first: moves this to a private copy)
import json
import math
import os
import random
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True

from kiln.core import hardware  # noqa: E402
from kiln.features import fidelity  # noqa: E402

VOCAB = 64


def distribution(prefix, noise=0.0, seed=0):
    """Log-probabilities over VOCAB tokens after prefix, from a fixed
    function of it, with noise added the way a quant perturbs logits."""
    rng = random.Random(hash(tuple(prefix[-3:])) & 0xffffffff)
    logits = [rng.gauss(0, 2) for _ in range(VOCAB)]
    if noise:
        jitter = random.Random(seed * 7919 + len(prefix))
        logits = [x + jitter.gauss(0, noise) for x in logits]
    top = max(logits)
    z = math.log(sum(math.exp(x - top) for x in logits)) + top
    return [x - z for x in logits]


def server(noise=0.0, seed=0, calls=None):
    """post(path, body) for a llama-server running that model."""
    def post(path, body):
        if calls is not None:
            calls.append((path, body))
        if path == "/tokenize":
            return {"tokens": [(i * 37) % VOCAB for i in range(400)]}
        lp = distribution(body["prompt"], noise, seed)
        order = sorted(range(VOCAB), key=lambda t: -lp[t])[:body["n_probs"]]
        top = [{"id": t, "token": "t%d" % t, "logprob": lp[t]} for t in order]
        return {"completion_probabilities": [{"id": order[0],
                                              "top_logprobs": top}]}
    return post


class Score(unittest.TestCase):
    def setUp(self):
        self.ref = fidelity.record(server(), "text", "the test model")

    def test_a_model_against_its_own_reference_is_exact(self):
        got = fidelity.score(server(), self.ref)
        self.assertEqual(got, {"top1": 100.0, "kld": 0.0, "n": len(self.ref["positions"])})

    def test_more_noise_reads_further_from_the_full_model(self):
        mild = fidelity.score(server(0.3), self.ref)
        heavy = fidelity.score(server(1.5), self.ref)
        self.assertLess(heavy["top1"], mild["top1"])
        self.assertGreater(mild["kld"], 0)
        self.assertGreater(heavy["kld"], mild["kld"])

    def test_the_reference_is_the_positions_it_names(self):
        ref = self.ref
        self.assertEqual(len(ref["positions"]), fidelity.POSITIONS)
        self.assertEqual(ref["positions"], sorted(ref["positions"]))
        self.assertEqual(ref["positions"][0], fidelity.FIRST)
        self.assertEqual(ref["positions"][-1], len(ref["ids"]) - 1)
        self.assertTrue(all(len(t) == fidelity.REF_TOP for t in ref["top"]))

    def test_each_question_is_cold_and_unsampled(self):
        calls = []
        fidelity.score(server(calls=calls), self.ref)
        bodies = [b for p, b in calls if p == "/completion"]
        self.assertEqual(len(bodies), fidelity.POSITIONS)
        for b in bodies:
            # Prompt caching made the same model disagree with itself.
            self.assertIs(b["cache_prompt"], False)
            self.assertEqual(b["n_predict"], 1)
            self.assertEqual(b["n_probs"], fidelity.SCORE_TOP)
            self.assertIs(b["ignore_eos"], True)
        self.assertEqual([len(b["prompt"]) for b in bodies], self.ref["positions"])

    def test_tokenizer_mismatch_stops_before_scoring(self):
        ref = dict(self.ref, ids=[1, 2, 3])
        calls = []
        with self.assertRaisesRegex(fidelity.Unavailable, "tokenizer"):
            fidelity.score(server(calls=calls), ref)
        self.assertEqual([p for p, _ in calls], ["/tokenize"])

    def test_published_sample_uses_its_own_text_offline(self):
        calls = []
        ref = dict(self.ref, text="a different sample")
        with mock.patch.object(fidelity, "CORPUS", "absent-corpus"):
            self.assertEqual(fidelity.score(server(calls=calls), ref)["top1"], 100)
        self.assertEqual(calls[0], ("/tokenize", {"content": ref["text"]}))

    def test_either_top_token_matches_when_reference_probabilities_tie(self):
        ref = dict(self.ref, positions=self.ref["positions"][:1])
        first, second = self.ref["top"][0][:2]
        ref["top"] = [[[second[0], -1.0], [first[0], -1.0]]]
        self.assertEqual(fidelity.score(server(), ref)["top1"], 100)

    def test_a_short_text_is_refused(self):
        def short(path, body):
            return {"tokens": [1, 2, 3]}
        with self.assertRaises(fidelity.Unavailable):
            fidelity.record(short, "text", "x")


class Drift(unittest.TestCase):
    def test_no_higher_than_the_true_kl_divergence(self):
        for seed in range(20):
            p = distribution([seed])
            q = distribution([seed], noise=1.0, seed=seed)
            true = sum(math.exp(a) * (a - b) for a, b in zip(p, q))
            ref = sorted(enumerate(p), key=lambda t: -t[1])[:10]
            got = sorted(enumerate(q), key=lambda t: -t[1])[:40]
            self.assertLessEqual(fidelity.drift(ref, got), true + 1e-9)

    def test_identical_is_zero_and_never_negative(self):
        p = sorted(enumerate(distribution([1])), key=lambda t: -t[1])
        self.assertAlmostEqual(fidelity.drift(p[:10], p[:20]), 0.0, places=9)
        self.assertGreaterEqual(fidelity.drift(p[:10], p[5:25]), 0.0)


class Ask(unittest.TestCase):
    def test_a_server_without_probabilities_by_id_is_unavailable(self):
        for answer in ({}, {"completion_probabilities": []},
                       {"completion_probabilities": [{"probs": [{"tok_str": "a",
                                                                  "prob": 0.5}]}]}):
            with self.subTest(answer=answer):
                with self.assertRaises(fidelity.Unavailable):
                    fidelity.ask(lambda path, body: answer, [1, 2], 5)


class Files(unittest.TestCase):
    def test_kilns_score_counts_only_for_a_file_of_its_size(self):
        ref = {"files": {"qwen4-35b:Q4_K": {"kld": 0.04, "top1": 93.8,
                                             "bytes": 1000}}}
        self.assertTrue(fidelity.expected(ref, "qwen4-35b", "Q4_K", 1000))
        # Requantized under the same name: not the file kiln measured.
        self.assertIsNone(fidelity.expected(ref, "qwen4-35b", "Q4_K", 999))
        self.assertIsNone(fidelity.expected(ref, "qwen4-35b", "Q4_K", 0))
        # Not on disk: the file kiln downloads.
        self.assertTrue(fidelity.expected(ref, "qwen4-35b", "Q4_K"))
        self.assertIsNone(fidelity.expected(ref, "qwen4-35b", "Q8_0"))

    def test_the_size_of_a_split_file_is_every_part(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        os.makedirs(os.path.join(tmp.name, "models"))
        names = hardware.weights_files(hardware.MODELS["qwen4-35b"], "Q4_K")
        for i, name in enumerate(names):
            with open(os.path.join(tmp.name, "models", name), "wb") as fh:
                fh.write(b"x" * (i + 1))
        with mock.patch.object(fidelity, "ROOT", tmp.name):
            self.assertEqual(fidelity.file_bytes("qwen4-35b", "Q4_K"),
                             sum(range(1, len(names) + 1)))
            os.remove(os.path.join(tmp.name, "models", names[0]))
            self.assertEqual(fidelity.file_bytes("qwen4-35b", "Q4_K"), 0)

    def test_save_writes_what_load_reads(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        ref = fidelity.record(server(), "text", "the test model")
        ref["floor"] = {"top1": 97.0, "kld": 0.02, "n": 128}
        with mock.patch.object(fidelity, "REF_DIR", tmp.name):
            fidelity.save("t", ref)
            self.assertEqual(fidelity.load("t"), ref)
            with open(fidelity.path_of("t")) as fh:
                # One position to a line, so a rescore diffs small.
                self.assertGreater(fh.read().count("\n"), fidelity.POSITIONS)


class Shipped(unittest.TestCase):
    """The references in kiln/features/fidelity_data/, as the benchmark reads them."""

    def lines(self):
        return sorted({f["fidelity"] for f in hardware.MODELS.values()
                       if f.get("fidelity")})

    def test_every_line_named_has_a_complete_reference(self):
        for line in self.lines():
            with self.subTest(line=line):
                ref = fidelity.load(line)
                self.assertIsNotNone(ref)
                self.assertEqual(len(ref["positions"]), fidelity.POSITIONS)
                self.assertEqual(len(ref["top"]), len(ref["positions"]))
                self.assertLess(ref["positions"][-1], len(ref["ids"]))
                self.assertTrue(ref["label"])
                self.assertEqual(ref["positions"], sorted(set(ref["positions"])))
                for row in ref["top"]:
                    self.assertEqual(len({t for t, lp in row}), fidelity.REF_TOP)
                    probs = [lp for t, lp in row]
                    self.assertEqual(probs, sorted(probs, reverse=True))
                    self.assertTrue(all(math.isfinite(lp) and lp <= 0 for lp in probs))
                    self.assertLessEqual(sum(math.exp(lp) for lp in probs), 1.00001)
                for key, entry in ref["files"].items():
                    variant, quant = key.split(":")
                    self.assertIn(quant, [q for q, _ in
                                          hardware.MODELS[variant]["quants"]])
                    self.assertGreater(entry["bytes"], 0)
                    self.assertIn("top1", entry)
                # Small enough to ship in the repo.
                self.assertLess(os.path.getsize(fidelity.path_of(line)), 200000)

    def test_published_captures_are_bound_to_their_stock_model(self):
        for variants, line in [
                (("qwen4-35b", "qwen4-35b-ablit"), "qwen4-bf16"),
                (("base", "ablit"), "qwen38-27b-bf16")]:
            self.assertEqual({v for v in hardware.MODELS if fidelity.line_of(v) == line},
                             set(variants))
            ref = fidelity.load(line)
            self.assertTrue(ref["text"])
            self.assertRegex(ref["source"], r"/tree/[a-f0-9]{40}$")

    def test_qwen4_has_kilns_score_of_the_files_it_downloads(self):
        files = fidelity.load("qwen4")["files"]
        for key in ("qwen4-35b:Q4_K", "qwen4-35b:Q8_0", "qwen4-35b-ablit:Q4_K_M"):
            self.assertIn(key, files)
        # Q8_0, the reference itself, scores within the noise.
        ref = fidelity.load("qwen4")
        self.assertLess(files["qwen4-35b:Q8_0"]["kld"], ref["floor"]["kld"])

    def test_the_corpus_is_the_one_the_reference_was_read_from(self):
        with open(fidelity.CORPUS, encoding="utf-8") as fh:
            text = fh.read()
        self.assertIn('"name": "write_file"', text)    # a tool call
        self.assertIn("def merge(", text)              # code
        json.dumps(fidelity.load("qwen4")["ids"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
