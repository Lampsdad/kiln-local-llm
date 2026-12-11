#!/usr/bin/env python3
"""What a GGUF file holds, read from its header: the metadata, and each
tensor's name and size. Nothing past the header is read, so even a 50 GB
file takes milliseconds.

    python kiln/__main__.py gguf FILE...
        a model's tensors (every part of a split one), and the bytes it
        reads to write one token

A tensor's size comes from where the next one starts, so no table of
quant types is needed and a type added later is read the same way.
"""
import os
import struct
import sys

MAGIC = b"GGUF"
# Metadata value types, as the GGUF spec numbers them.
_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
            6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
STRING, ARRAY = 8, 9
ALIGNMENT = 32


class Reader:
    def __init__(self, fh):
        self.fh = fh

    def take(self, fmt):
        size = struct.calcsize(fmt)
        raw = self.fh.read(size)
        if len(raw) != size:
            raise ValueError("the header ends early")
        return struct.unpack(fmt, raw)[0]

    def string(self):
        n = self.take("<Q")
        if n > 1 << 24:
            raise ValueError("a string of %d bytes in the header" % n)
        raw = self.fh.read(n)
        if len(raw) != n:
            raise ValueError("truncated string in GGUF header")
        return raw.decode("utf-8", "replace")

    def value(self, kind):
        if kind == STRING:
            return self.string()
        if kind == ARRAY:
            inner, n = self.take("<I"), self.take("<Q")
            # Arrays of strings (the vocabulary) are skipped item by item;
            # the rest are skipped in one seek. Neither is kept.
            if inner == STRING:
                for _ in range(n):
                    self.fh.seek(self.take("<Q"), 1)
            elif inner in _SCALARS:
                self.fh.seek(n * struct.calcsize(_SCALARS[inner]), 1)
            else:
                raise ValueError("unsupported GGUF array element type")
            return None
        if kind not in _SCALARS:
            raise ValueError("unknown metadata type %d" % kind)
        return self.take(_SCALARS[kind])


def read(path):
    """(metadata, [(tensor name, bytes)]) for one GGUF file."""
    with open(path, "rb") as fh:
        if fh.read(4) != MAGIC:
            raise ValueError("%s is not a GGUF file" % path)
        r = Reader(fh)
        version = r.take("<I")
        if version not in (2, 3):
            raise ValueError("unsupported GGUF version %d" % version)
        n_tensors, n_kv = r.take("<Q"), r.take("<Q")
        meta = {}
        for _ in range(n_kv):
            key = r.string()
            meta[key] = r.value(r.take("<I"))
        infos = []
        for _ in range(n_tensors):
            name = r.string()
            dims = r.take("<I")
            fh.seek(8 * dims, 1)
            r.take("<I")                     # the quant type
            infos.append((name, r.take("<Q")))
        align = meta.get("general.alignment") or ALIGNMENT
        if not isinstance(align, int) or align <= 0:
            raise ValueError("invalid GGUF alignment")
        data = -(-fh.tell() // align) * align
    end = os.path.getsize(path) - data
    order = sorted(infos, key=lambda t: t[1])
    sizes = {}
    for (name, off), nxt in zip(order, [o for _, o in order[1:]] + [end]):
        if not 0 <= off <= nxt <= end:
            raise ValueError("tensor offset outside GGUF data")
        sizes[name] = nxt - off
    return meta, [(name, sizes[name]) for name, _ in infos]


def model(paths):
    """The metadata of the first part, and every part's tensors."""
    meta, tensors = {}, []
    for i, path in enumerate(paths):
        m, t = read(path)
        if i == 0:
            meta = m
        tensors += t
    return meta, tensors


def bytes_per_token(paths):
    """The weight bytes a model reads to write one token, or 0 when the
    file cannot be read. Every tensor counts, except:

    - routed experts, of which only expert_used_count of expert_count
      run for each token;
    - lookup tables, of which a token reads a few rows: the token
      embedding, unless the output layer is the embedding itself and
      so read whole, and per-layer embeddings (Qwen4's n-gram table,
      per_layer_token_embd, 14 GB of a 36 GB Q4_K_M).
    """
    try:
        meta, tensors = model(paths)
    except (OSError, ValueError, OverflowError, struct.error):
        return 0
    arch = meta.get("general.architecture") or ""
    if not isinstance(arch, str):
        return 0
    used = meta.get(arch + ".expert_used_count") or 0
    count = meta.get(arch + ".expert_count") or 0
    if not isinstance(count, int) or not isinstance(used, int) or not 0 <= used <= count:
        return 0
    names = {n for n, _ in tensors}
    tied = "output.weight" not in names
    total = 0.0
    for name, size in tensors:
        if "_exps." in name:
            if not used:
                return 0
            total += size * used / count
        elif name.startswith("token_embd.") and not tied:
            continue
        elif name.startswith("per_layer_token_embd."):
            continue
        else:
            total += size
    return int(total)


def main(argv):
    if not argv:
        print(__doc__.strip())
        return 2
    meta, tensors = model(argv)
    arch = meta.get("general.architecture")
    print("architecture: %s, experts: %s of %s" % (
        arch, meta.get("%s.expert_used_count" % arch),
        meta.get("%s.expert_count" % arch)))
    print("tensors: %d, %.2f GB" % (len(tensors), sum(s for _, s in tensors) / 1e9))
    print("bytes per token: %.2f GB" % (bytes_per_token(argv) / 1e9))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
