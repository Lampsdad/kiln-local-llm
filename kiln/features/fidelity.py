#!/usr/bin/env python3
"""Compare a running model's next-token predictions with a recorded reference.

    python kiln/__main__.py fidelity score  --url URL --line LINE
    python kiln/__main__.py fidelity record --url URL --line LINE --label TEXT

The optional benchmark check uses the server Kiln just started. At each
of 128 fixed prefixes it asks for a single prediction with prompt caching
off. The compact reference stores token IDs and the top ten predictions.

Agreement counts identical top tokens. Drift approximates KL divergence
on the reference's top ten tokens, with all other tokens pooled. Missing
candidate probabilities are estimated from the last returned logprob.
These statistics describe the short sample bundled with each reference.

Part of the bench feature: bench.py runs it for `bench --fidelity` and
the benchmark's `v` in kiln tui. The references are in fidelity_data/.
"""
import argparse
import http.client
import json
import math
import os
import re
import sys
import tempfile
import time
import urllib.request

from kiln.core import hardware, server
from kiln.core.paths import ROOT

REF_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "fidelity_data")
CORPUS = os.path.join(REF_DIR, "corpus.txt")

POSITIONS = 128
FIRST = 48          # the first position scored: some text to go on
REF_TOP = 10        # tokens a reference keeps for each position
SCORE_TOP = 20      # asked of a setup, to look for the reference's ten


class Unavailable(Exception):
    """This server cannot be scored: an old llama.cpp, or no answer."""


def line_of(variant):
    """The reference line a model is scored against, or ""."""
    return (hardware.MODELS.get(variant) or {}).get("fidelity") or ""


def path_of(line):
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", line):
        raise ValueError("invalid reference name")
    return os.path.join(REF_DIR, line + ".json")


def load(line):
    """A line's reference, or None."""
    if not line:
        return None
    try:
        with open(path_of(line), encoding="utf-8") as fh:
            ref = json.load(fh)
    except (OSError, ValueError):
        return None
    if not isinstance(ref, dict) or ref.get("version") != 1 or not ref.get("label"):
        return None
    ids, positions, top = (ref.get(k) for k in ("ids", "positions", "top"))
    if not all(isinstance(a, list) and a for a in (ids, positions, top)):
        return None
    if len(positions) != len(top) or not all(isinstance(i, int) and 0 < i <= len(ids)
                                             for i in positions):
        return None
    return ref


def save(line, ref):
    path = path_of(line)
    fd, tmp = tempfile.mkstemp(dir=REF_DIR)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            # One position per line keeps reference updates reviewable.
            fh.write("{\n")
            for key, value in ref.items():
                if key != "top":
                    fh.write("  %s: %s,\n" % (json.dumps(key), json.dumps(value)))
            rows = [json.dumps(row, separators=(",", ":"), allow_nan=False) for row in ref["top"]]
            fh.write('  "top": [\n    ' + ",\n    ".join(rows) + "\n  ]\n}\n")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def poster(url, key=""):
    """post(path, body) -> the server's JSON answer."""
    def post(path, body):
        req = urllib.request.Request(url.rstrip("/") + path,
                                     data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        if key:
            req.add_header("Authorization", "Bearer " + key)
        try:
            with server.urlopen(req, timeout=300) as r:
                return json.loads(r.read().decode("utf-8", "replace"))
        except (OSError, ValueError, http.client.HTTPException) as e:
            raise Unavailable("%s failed: %s" % (path, e))
    return post


def ask(post, ids, k):
    """The server's k likeliest next tokens after ids, as (id, logprob),
    from the model's own distribution: n_probs reports it before any
    sampler. ignore_eos keeps a position where the likeliest token ends
    the text from coming back with no answer."""
    r = post("/completion", {"prompt": ids, "n_predict": 1, "n_probs": k,
                             "temperature": 0, "cache_prompt": False,
                             "ignore_eos": True})
    try:
        top = r["completion_probabilities"][0]["top_logprobs"]
        if not top:
            raise ValueError()
        pairs = [(int(t["id"]), float(t["logprob"])) for t in top]
        if any(not math.isfinite(lp) or lp > 0 for _, lp in pairs):
            raise ValueError()
        return pairs
    except (KeyError, IndexError, TypeError, ValueError, OverflowError):
        raise Unavailable("this llama-server does not report token probabilities by id")


def drift(ref, got):
    """KL divergence of got from ref, over ref's tokens and everything
    else taken together. A token got did not list is given got's last
    listed probability, which it cannot exceed."""
    q = dict((t, lp) for t, lp in got)
    floor = got[-1][1]
    kl, p_rest, q_rest = 0.0, 1.0, 1.0
    for tok, lp in ref:
        lq = q.get(tok, floor)
        p = math.exp(lp)
        kl += p * (lp - lq)
        p_rest -= p
        q_rest -= math.exp(lq)
    if p_rest > 1e-9:
        kl += p_rest * math.log(p_rest / max(q_rest, 1e-9))
    return max(kl, 0.0)


def score(post, ref, step=None):
    """{"top1": % same top token, "kld": mean drift, "n": positions}."""
    ids, positions, tops = ref["ids"], ref["positions"], ref["top"]
    text = ref.get("text")
    if text is None:
        try:
            with open(CORPUS, encoding="utf-8") as fh:
                text = fh.read()
        except OSError as e:
            raise Unavailable("cannot read the fidelity corpus: %s" % e)
    tokens = post("/tokenize", {"content": text})
    if not isinstance(tokens, dict) or tokens.get("tokens") != ids:
        raise Unavailable("the server tokenizer differs from the reference")
    same, kl = 0, 0.0
    for i, (pos, want) in enumerate(zip(positions, tops)):
        if step:
            step(i, len(positions))
        got = ask(post, ids[:pos], SCORE_TOP)
        # Some published BF16 logits tie exactly at the maximum.
        same += any(tok == got[0][0] and lp == want[0][1] for tok, lp in want)
        kl += drift(want, got)
    n = len(positions)
    return {"top1": round(100.0 * same / n, 1), "kld": round(kl / n, 4), "n": n}


def record(post, text, label, positions=POSITIONS):
    ids = post("/tokenize", {"content": text}).get("tokens") or []
    if len(ids) < FIRST + positions:
        raise Unavailable("the corpus is %d tokens, too short" % len(ids))
    last = len(ids) - 1
    pos = sorted({FIRST + (last - FIRST) * i // (positions - 1)
                  for i in range(positions)})
    top = [[[t, round(lp, 5)] for t, lp in ask(post, ids[:p], REF_TOP)]
           for p in pos]
    return {"version": 1, "label": label,
            "recorded": time.strftime("%Y-%m-%d"),
            "ids": ids, "positions": pos, "floor": None, "files": {},
            "top": top}


def file_bytes(variant, quant):
    """Combined size of the installed weights, or zero for an incomplete set."""
    fam = hardware.MODELS.get(variant)
    if not fam or not quant:
        return 0
    try:
        return hardware.weights_bytes(os.path.join(
            ROOT, "models", hardware.weights_file(fam, quant)))
    except OSError:
        return 0


def expected(ref, variant, quant, size=None):
    """kiln's own score of this exact file, or None. The same name can
    hold a requantized file, so a file on disk counts only at the same
    size. size None: the file kiln downloads, for a model not on disk."""
    entry = ((ref or {}).get("files") or {}).get("%s:%s" % (variant, quant))
    if entry and (size is None or (size and entry.get("bytes") == size)):
        return entry
    return None


def main(argv=None):
    p = argparse.ArgumentParser(prog="fidelity.py", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("score", "record"):
        s = sub.add_parser(name)
        s.add_argument("--url", required=True, help="llama-server, e.g. "
                       "http://127.0.0.1:8080")
        s.add_argument("--line", required=True, help="e.g. qwen4")
        s.add_argument("--key", default="", help="its API key, if any")
    sub.choices["record"].add_argument("--label", required=True,
                                       help="model and settings used as the reference")
    sc = sub.choices["score"]
    sc.add_argument("--save-floor", action="store_true",
                    help="store this score as the reference repeat with a changed batch size")
    sc.add_argument("--save-file", nargs=2, metavar=("VARIANT", "QUANT"),
                    help="store this score as kiln's own for that file")
    sc.add_argument("--gguf", nargs="+", default=[],
                    help="with --save-file: the file's parts, for its size")
    sc.add_argument("--on", default="", help="with --save-file: the machine")
    args = p.parse_args(argv)
    post = poster(args.url, args.key)

    if args.cmd == "record":
        with open(CORPUS, encoding="utf-8") as fh:
            ref = record(post, fh.read(), args.label)
        save(args.line, ref)
        print("recorded %d positions over %d tokens into %s"
              % (len(ref["positions"]), len(ref["ids"]), path_of(args.line)))
        return 0

    ref = load(args.line)
    if not ref:
        print("no reference at %s" % path_of(args.line))
        return 1
    t0 = time.time()
    got = score(post, ref)
    print("same top token %.1f%%  drift %.4f  (%d positions, %.0f s)"
          % (got["top1"], got["kld"], got["n"], time.time() - t0))
    if args.save_floor:
        ref["floor"] = got
        save(args.line, ref)
    if args.save_file:
        size = sum(os.path.getsize(g) for g in args.gguf)
        if not size:
            print("--save-file needs --gguf with the file's parts")
            return 1
        ref["files"]["%s:%s" % tuple(args.save_file)] = dict(
            got, bytes=size, measured=time.strftime("%Y-%m-%d"), on=args.on)
        save(args.line, ref)
    return 0


if __name__ == "__main__":
    sys.exit(main())
