#!/usr/bin/env python3
"""Tests for kiln/backends/gguf.py, which reads a model's tensors from the GGUF
header for the benchmark's speed limit.

What is worth pinning down is which bytes a token reads: every weight,
but only expert_used_count of expert_count routed experts, and of the
lookup tables (the token embedding, Qwen4's per-layer n-gram table) a
few rows, unless the output layer is the embedding itself. Sizes come
from where the next tensor starts, so the files built here hold tensors
of made-up types and sizes, and metadata of every kind the reader has
to step over, vocabulary-style string arrays among them.
"""
import hermetic  # noqa: F401  (first: moves this to a private copy)
import os
import struct
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True

from kiln.backends import gguf  # noqa: E402


def _str(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _kv(key, value):
    out = _str(key)
    if isinstance(value, str):
        return out + struct.pack("<I", 8) + _str(value)
    if isinstance(value, list) and value and isinstance(value[0], str):
        return (out + struct.pack("<IIQ", 9, 8, len(value))
                + b"".join(_str(v) for v in value))
    if isinstance(value, list):
        return (out + struct.pack("<IIQ", 9, 5, len(value))
                + b"".join(struct.pack("<i", v) for v in value))
    if isinstance(value, float):
        return out + struct.pack("<If", 6, value)
    return out + struct.pack("<II", 4, value)


def write_gguf(path, meta, tensors, align=32):
    """A GGUF v3 file with this metadata and (name, bytes) tensors, each
    padded to the alignment as llama.cpp writes them."""
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta))
    head += b"".join(_kv(k, v) for k, v in meta.items())
    offset, infos, data = 0, b"", b""
    for name, size in tensors:
        infos += _str(name) + struct.pack("<IQQ", 2, 4, size // 4) \
            + struct.pack("<IQ", 0, offset)
        pad = -size % align
        data += b"\x01" * size + b"\x00" * pad
        offset += size + pad
    head += infos
    head += b"\x00" * (-len(head) % align)
    with open(path, "wb") as fh:
        fh.write(head + data)


MOE = {"general.architecture": "testarch", "general.name": "a test",
       "tokenizer.ggml.tokens": ["<s>", "hello", "world"] * 50,
       "tokenizer.ggml.token_type": [1, 2, 3] * 50,
       "testarch.rope.freq_base": 10000.0,
       "testarch.expert_count": 256, "testarch.expert_used_count": 8}
TENSORS = [("token_embd.weight", 4000), ("per_layer_token_embd.weight", 64000),
           ("blk.0.attn_q.weight", 1000), ("blk.0.ffn_up_exps.weight", 25600),
           ("blk.0.ffn_down_exps.weight", 25600),
           ("blk.0.ffn_up_shexp.weight", 100), ("output.weight", 2000)]


class Read(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name

    def path(self, name="m.gguf", meta=MOE, tensors=TENSORS):
        p = os.path.join(self.dir, name)
        write_gguf(p, meta, tensors)
        return p

    def test_each_tensor_is_its_padded_size_from_the_next_offset(self):
        meta, tensors = gguf.read(self.path())
        self.assertEqual(meta["testarch.expert_count"], 256)
        self.assertEqual(meta["general.name"], "a test")
        self.assertNotIn("tokenizer.ggml.tokens", [k for k, v in meta.items() if v])
        sizes = dict(tensors)
        self.assertEqual(sizes["blk.0.attn_q.weight"], 1000 + 24)
        # The last runs to the end of the file, its padding included.
        self.assertEqual(sizes["output.weight"], 2000 + 16)
        self.assertEqual(sum(sizes.values()),
                         sum(s + (-s % 32) for _, s in TENSORS))

    def test_a_token_reads_its_share_of_the_experts_and_no_lookup_table(self):
        per = gguf.bytes_per_token([self.path()])
        sizes = dict(gguf.read(self.path())[1])
        want = (sizes["blk.0.attn_q.weight"] + sizes["blk.0.ffn_up_shexp.weight"]
                + sizes["output.weight"]
                + (sizes["blk.0.ffn_up_exps.weight"]
                   + sizes["blk.0.ffn_down_exps.weight"]) * 8 / 256)
        self.assertEqual(per, int(want))

    def test_a_tied_output_reads_the_embedding_whole(self):
        tensors = [(name.replace("_exps.", "."), size) for name, size in TENSORS
                   if name != "output.weight"]
        meta = dict(MOE)
        del meta["testarch.expert_count"], meta["testarch.expert_used_count"]
        p = self.path(meta=meta, tensors=tensors)
        sizes = dict(gguf.read(p)[1])
        self.assertEqual(gguf.bytes_per_token([p]), sum(
            s for n, s in sizes.items() if n != "per_layer_token_embd.weight"))

    def test_the_parts_of_a_split_file_add_up(self):
        one = self.path("a-00001-of-00002.gguf", tensors=TENSORS[:3])
        two = self.path("a-00002-of-00002.gguf", meta={"split.count": 2},
                        tensors=TENSORS[3:])
        whole = self.path("whole.gguf")
        self.assertEqual(gguf.bytes_per_token([one, two]),
                         gguf.bytes_per_token([whole]))

    def test_anything_unreadable_is_zero(self):
        bad = os.path.join(self.dir, "bad.gguf")
        with open(bad, "wb") as fh:
            fh.write(b"not a gguf at all")
        self.assertEqual(gguf.bytes_per_token([bad]), 0)
        short = os.path.join(self.dir, "short.gguf")
        with open(self.path(), "rb") as fh:
            head = fh.read(40)
        with open(short, "wb") as fh:
            fh.write(head)
        self.assertEqual(gguf.bytes_per_token([short]), 0)
        self.assertEqual(gguf.bytes_per_token([os.path.join(self.dir, "none")]), 0)

    def test_the_command_line_prints_the_bytes_a_token_reads(self):
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(gguf.main([self.path()]), 0)
        self.assertIn("experts: 8 of 256", out.getvalue())
        self.assertIn("bytes per token", out.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=2)
