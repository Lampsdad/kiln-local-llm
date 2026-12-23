"""What other people's machines measured: the community table.

`kiln share` (kiln/features/community.py) turns this machine's benchmark
results into a report. The user reads it and posts it as a GitHub issue
themselves: kiln sends nothing. A maintainer adds the reports they
accept with .github/scripts/community_table.py, which writes
community.json beside this file. kiln hardware and kiln tui show its
rows for the GPU in use. The file ships with kiln and is only ever read
from disk.

Reports are other people's input. validate() keeps the known fields
only, known models and quants only, and numbers inside plain bounds,
and both kiln share and the maintainer's script go through it, so the
two cannot disagree about what a report is.

A row of the table is one GPU (its name and its memory to the GB: an
RTX 4060 Ti comes with 8 or 16), model, quant and draft setting,
counted over machines (a report's random id), each machine's latest
figures only. A range is never shown from one machine.
"""
import datetime
import json
import math
import os
import re

from kiln.core import hardware

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "community.json")
SCHEMA = 1
PLATFORMS = ("linux", "wsl", "windows", "mac")
MAX_SETUPS = 64
MAX_TEXT = 64 * 1024

# name: (type, lowest, highest). Speeds are optional: a setup that did
# not load has none.
NUMBERS = {
    "ctx": (int, 1024, 10 ** 7),
    "gen_tps": (float, 0.1, 5000.0),
    "prefill_tps": (float, 0.1, 10 ** 6),
    "deep_gen_tps": (float, 0.1, 5000.0),
    "accept_pct": (float, 0.0, 100.0),
}
DATE = re.compile(r"\d{4}-\d{2}-\d{2}\Z")
ID = re.compile(r"[0-9a-f]{8,32}\Z")
VERSION = re.compile(r"v\d+(?:\.\d+){1,3}\Z")


def is_date(text):
    """A day that exists, as YYYY-MM-DD."""
    if not isinstance(text, str) or not DATE.match(text):
        return False
    try:
        datetime.date.fromisoformat(text)
    except ValueError:
        return False
    return True


def gpu_name(raw):
    """RTX 5090 for "NVIDIA GeForce RTX 5090": the name people know,
    and what the table groups by. Letters, digits and a little
    punctuation only, 40 characters at most."""
    name = re.sub(r"\s+", " ", raw if isinstance(raw, str) else "").strip()
    for prefix in ("NVIDIA ", "GeForce "):
        if name.startswith(prefix):
            name = name[len(prefix):]
    return re.sub(r"[^A-Za-z0-9 ._()+-]", "", name)[:40].strip()


def gb(vram_mib):
    """A card's memory to the nearest GB, as its box says: 32 for the
    32607 MiB nvidia-smi reports for an RTX 5090. 0 for none."""
    try:
        _finite(vram_mib)
    except ValueError:
        return 0
    return max(0, int(round(vram_mib / 1024.0)))


def card(gpu, vram_mib):
    """What the table calls a GPU: "RTX 5090 32 GB"."""
    return "%s %d GB" % (gpu_name(gpu), gb(vram_mib))


def _finite(value):
    """ValueError unless value is a number a float can hold."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("not a number")
    try:
        ok = math.isfinite(value)
    except OverflowError:       # an int of more than 308 digits
        ok = False
    if not ok:
        raise ValueError("not a finite number")


def _number(value, kind, low, high):
    _finite(value)
    if kind is int and value != int(value):
        raise ValueError("not a whole number")
    if not low <= value <= high:
        raise ValueError("out of range")
    return int(value) if kind is int else round(float(value), 1)


def _build(value):
    if value in (None, ""):
        return None
    if isinstance(value, str) and value.isdigit():
        value = int(value)
    return _number(value, int, 1, 10 ** 6)


def _known(variant, quant):
    """Whether this kiln lists the model and that quant of it."""
    return (isinstance(variant, str) and isinstance(quant, str)
            and variant in hardware.MODELS
            and quant in dict(hardware.MODELS[variant]["quants"]))


def check_setup(raw):
    """One measured setup as a report holds it, or ValueError."""
    if not isinstance(raw, dict):
        raise ValueError("a setup is not an object")
    v, q = raw.get("variant"), raw.get("quant")
    if not _known(v, q):
        raise ValueError("a model or quant this kiln does not list")
    if not isinstance(raw.get("draft"), bool) or not isinstance(raw.get("ok"), bool):
        raise ValueError("draft and ok must be true or false")
    out = {"variant": v, "quant": q, "draft": raw["draft"], "ok": raw["ok"]}
    for name, (kind, low, high) in NUMBERS.items():
        # A setup that did not load has no figures to show.
        if out["ok"] and raw.get(name) is not None:
            out[name] = _number(raw[name], kind, low, high)
    if out["ok"] and "gen_tps" not in out:
        raise ValueError("a setup that worked has no speed")
    measured = raw.get("measured")
    if measured not in (None, ""):
        if not is_date(measured):
            raise ValueError("bad date")
        out["measured"] = measured
    build = _build(raw.get("llama_build"))
    if build:
        out["llama_build"] = build
    return out


def validate(raw):
    """The report with only what kiln reads, or ValueError saying why
    it was refused."""
    if not isinstance(raw, dict) or raw.get("kiln_report") != SCHEMA:
        raise ValueError("not a kiln report (version %d)" % SCHEMA)
    rid, date = raw.get("id"), raw.get("date")
    if not isinstance(rid, str) or not ID.match(rid):
        raise ValueError("bad id")
    if not is_date(date):
        raise ValueError("bad date")
    gpu = gpu_name(raw.get("gpu"))
    if not gpu:
        raise ValueError("no GPU name")
    platform = raw.get("platform")
    if not isinstance(platform, str) or platform not in PLATFORMS:
        raise ValueError("unknown platform")
    kiln = raw.get("kiln") or ""
    if kiln and not (isinstance(kiln, str) and VERSION.match(kiln)):
        raise ValueError("bad kiln version")
    setups = raw.get("setups")
    if not isinstance(setups, list) or not setups or len(setups) > MAX_SETUPS:
        raise ValueError("no setups, or too many")
    return {"kiln_report": SCHEMA, "id": rid, "date": date, "gpu": gpu,
            "vram_mib": _number(raw.get("vram_mib"), int, 512, 2 ** 21),
            "platform": platform, "kiln": kiln,
            "llama_build": _build(raw.get("llama_build")),
            "setups": [check_setup(s) for s in setups]}


def _median(xs):
    xs = sorted(xs)
    n = len(xs)
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2


def aggregate(reports):
    """The table from validated reports: per GPU and its GB, model,
    quant and draft, each machine's latest setup. Built only from the
    reports, so building it twice gives the same file."""
    latest = {}
    for r in sorted(reports, key=lambda r: r["date"]):
        for s in r["setups"]:
            key = (r["gpu"], gb(r["vram_mib"]), s["variant"], s["quant"], s["draft"])
            latest[key + (r["id"],)] = (r, s)
    groups = {}
    for key, pair in latest.items():
        groups.setdefault(key[:-1], []).append(pair)
    rows = []
    for (gpu, size, v, q, d), pairs in sorted(groups.items()):
        worked = [s for _, s in pairs if s["ok"]]
        gen = [s["gen_tps"] for s in worked]
        row = {"gpu": gpu, "gb": size, "variant": v, "quant": q, "draft": d,
               "machines": len(pairs), "worked": len(worked),
               "updated": max(r["date"] for r, _ in pairs)}
        if gen:
            row["gen_tps"] = [round(min(gen), 1), round(_median(gen), 1),
                              round(max(gen), 1)]
        pre = [s["prefill_tps"] for s in worked if "prefill_tps" in s]
        if pre:
            row["prefill_tps"] = round(_median(pre))
        ctx = [s["ctx"] for s in worked if "ctx" in s]
        if ctx:
            row["ctx"] = [min(ctx), max(ctx)]
        rows.append(row)
    return {"kiln_community": SCHEMA,
            "updated": max((r["date"] for r in reports), default=None),
            "reports": len(reports),
            "machines": len({r["id"] for r in reports}),
            "rows": rows}


def empty():
    return aggregate([])


_loaded = {}


def load(path=None):
    """The shipped table, or an empty one when it is missing or not
    one kiln can read. Read again only when the file changes: kiln tui
    asks on every redraw."""
    path = path or PATH
    try:
        stamp = os.stat(path).st_mtime_ns
    except OSError:
        return empty()
    if path in _loaded and _loaded[path][0] == stamp:
        return _loaded[path][1]
    try:
        with open(path, encoding="utf-8") as fh:
            doc = json.load(fh)
    except (OSError, ValueError, RecursionError):
        doc = None
    if not isinstance(doc, dict) or doc.get("kiln_community") != SCHEMA \
            or not isinstance(doc.get("rows"), list):
        doc = empty()
    _loaded[path] = (stamp, doc)
    return doc


def _numbers(xs, n):
    return xs is None or (isinstance(xs, list) and len(xs) == n and all(
        isinstance(x, (int, float)) and not isinstance(x, bool) for x in xs))


def _row_ok(r):
    machines, worked = r.get("machines"), r.get("worked")
    return (_known(r.get("variant"), r.get("quant"))
            and isinstance(r.get("draft"), bool)
            and isinstance(machines, int) and isinstance(worked, int)
            and 0 <= worked <= machines and machines > 0
            and (r.get("gen_tps") is not None) == (worked > 0)
            and _numbers(r.get("gen_tps"), 3) and _numbers(r.get("ctx"), 2))


def rows_for(table, gpu, vram_mib):
    """The table's rows for this GPU and its memory. A row this kiln
    cannot read, or of a model it does not list, is passed over."""
    name, size = gpu_name(gpu), gb(vram_mib)
    if not name or not size:
        return []
    return [r for r in table.get("rows", ()) if isinstance(r, dict)
            and r.get("gpu") == name and r.get("gb") == size and _row_ok(r)]


def draft_label(variant, draft):
    noun = hardware.draft_name(hardware.MODELS.get(variant, {}))
    return "%s %s" % (noun, "on" if draft else "off")


def kctx(n):
    return "%dK" % (n // 1024)


def _machines(n):
    return "%d machine%s" % (n, "" if n == 1 else "s")


def describe(row):
    """One row in words: the median speed, its range across machines
    and how many it is from, the windows that loaded, and how many
    machines it failed to load on."""
    worked, failed = row["worked"], row["machines"] - row["worked"]
    gen = row.get("gen_tps")
    if not gen:
        return "did not load (%s)" % _machines(failed)
    parts = ["%.0f t/s" % gen[1]]
    if worked > 1 and gen[0] != gen[2]:
        parts[0] += " (%.0f-%.0f)" % (gen[0], gen[2])
    parts.append(_machines(worked))
    ctx = row.get("ctx")
    if ctx:
        parts.append(kctx(ctx[0]) if ctx[0] == ctx[1]
                     else "%s-%s" % (kctx(ctx[0]), kctx(ctx[1])))
    if failed:
        parts.append("failed on %d more" % failed)
    return ", ".join(parts)


def _sorted(rows, first=None):
    """The model kiln recommends first, then the most reported."""
    return sorted(rows, key=lambda r: (r["variant"] != first, -r["machines"],
                                       r["variant"], r["quant"], not r["draft"]))


def hardware_section(gpu, vram_mib, first=None, table=None, limit=6):
    """What kiln hardware prints of the table: (title, [(setup, what
    others measured)]), or (the line saying there is none yet, []).
    None with no GPU name or memory, or with the community feature
    off."""
    from kiln.core import features
    if not gpu_name(gpu) or not gb(vram_mib) or not features.is_on("community"):
        return None
    rows = rows_for(load() if table is None else table, gpu, vram_mib)
    if not rows:
        return "No reports for the %s yet." % card(gpu, vram_mib), []
    return ("Reported for the %s (kiln share)" % card(gpu, vram_mib),
            [("%s %s, %s" % (r["variant"], r["quant"],
                             draft_label(r["variant"], r["draft"])), describe(r))
             for r in _sorted(rows, first)[:limit]])


def speed_line(gpu, vram_mib, variant, quant, table=None):
    """kiln tui's line for one model and quant on this GPU: what other
    machines measured, draft model on first. "" when none did."""
    rows = [r for r in rows_for(load() if table is None else table, gpu, vram_mib)
            if r["variant"] == variant and r["quant"] == quant]
    if not rows:
        return ""
    parts = []
    for r in sorted(rows, key=lambda r: not r["draft"]):
        label = draft_label(variant, r["draft"])
        failed = r["machines"] - r["worked"]
        if r["worked"]:
            parts.append("%.0f t/s %s (%s%s)" % (
                r["gen_tps"][1], label, _machines(r["worked"]),
                ", failed on %d more" % failed if failed else ""))
        else:
            parts.append("%s did not load (%s)" % (label, _machines(failed)))
    return "Reported for the %s: %s" % (card(gpu, vram_mib), "; ".join(parts))
