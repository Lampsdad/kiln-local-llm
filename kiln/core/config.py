"""kiln's own settings, in .kiln/config.json:

    {"features": {"cursor": false, "tunnel": true},
     "default_model": "qwen4-35b",
     "slots": 4}

`kiln enable` and `kiln disable` write the features, `kiln default`
(or f in kiln tui) the default model: the one `kiln start` runs when no
model is named, and `kiln slots` how many conversations the server
runs at once. With no file, an empty one or one that cannot be read,
kiln runs on its defaults, which keep every feature on, start the
first model on disk and run one conversation at a time. A file that is
there but is not a JSON object is named once on stderr and otherwise
ignored, so a broken edit never stops kiln from starting.

Keys this kiln does not know, written by a newer kiln or by hand, are
skipped when read and kept when written. A feature's value counts only
when it is true or false.

The file is written whole and then renamed over the old one, so a
reader sees either the old settings or the new ones, never half.
"""
import json
import os
import sys
import tempfile

from kiln.core.paths import ROOT, STATE_DIR

PATH = os.path.join(STATE_DIR, "config.json")

# Each file is complained about once per process, however often it is read.
_warned = set()


def shown(path):
    """The path as a user would type it from the checkout."""
    try:
        rel = os.path.relpath(path, ROOT)
    except ValueError:      # another drive, on Windows
        return path
    return path if rel.startswith("..") else rel


def _warn(path, why):
    if path in _warned:
        return
    _warned.add(path)
    sys.stderr.write("kiln: %s cannot be used (%s), so kiln runs on its "
                     "defaults.\n" % (shown(path), why))


def read(path=None):
    """The whole file as a dict: {} when it is missing, empty or unreadable."""
    path = path or PATH
    try:
        # -sig: an editor on Windows may save it with a byte order mark.
        with open(path, encoding="utf-8-sig") as fh:
            text = fh.read()
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:  # ValueError: not UTF-8
        _warn(path, getattr(e, "strerror", None) or str(e))
        return {}
    if not text.strip():
        return {}
    try:
        doc = json.loads(text)
    except (ValueError, RecursionError) as e:
        _warn(path, "not valid JSON: %s" % e)
        return {}
    if not isinstance(doc, dict):
        _warn(path, "not a JSON object")
        return {}
    return doc


def not_saved(e):
    """What to say when write raised e, an OSError: .kiln/ is read-only or
    another user's, or the disk is full."""
    return "kiln: could not save %s: %s" % (shown(PATH), e.strerror or e)


def load(path=None):
    """The settings this kiln understands: {"features": {name: bool}}."""
    return {"features": _features(read(path))}


def _features(doc):
    feats = doc.get("features")
    out = {}
    if isinstance(feats, dict):
        for name, on in feats.items():
            if isinstance(on, bool):
                out[name] = on
    return out


def set_enabled(name, on, path=None):
    """Write feature name as on or off, keeping everything else the file
    holds. A file that could not be read is replaced."""
    path = path or PATH
    doc = read(path)
    feats = doc.get("features")
    if not isinstance(feats, dict):
        feats = {}
    feats[name] = bool(on)
    doc["features"] = feats
    write(doc, path)


def default_model(path=None):
    """The model the user made their default, as written: "" when the
    file names none. Whether it is a model this kiln knows, and whether
    it is on disk, is for the reader to check (hardware.default_pick)."""
    return _default_model(read(path))


def _default_model(doc):
    name = doc.get("default_model")
    return name if isinstance(name, str) else ""


def set_default_model(name, path=None):
    """Write name as the default model, or with "" take the setting out,
    keeping everything else the file holds."""
    path = path or PATH
    doc = read(path)
    if name:
        doc["default_model"] = name
    elif "default_model" not in doc:
        return
    else:
        del doc["default_model"]
    write(doc, path)


# The most slots `kiln slots` takes. kiln suggests four at most
# (hardware.slots_for); past eight nothing has been tried.
SLOTS_MAX = 8


def slot_count(value):
    """value as a slot count, or 0 when it is not one."""
    if isinstance(value, bool):
        return 0
    try:
        n = int(value)
    except (TypeError, ValueError, OverflowError):  # 1e999 is infinite
        return 0
    return n if 1 <= n <= SLOTS_MAX and str(value).strip() == str(n) else 0


def slots(path=None):
    """What `kiln slots N` saved: the most conversations `kiln start`
    has the server run at once, or one. A model whose window has room
    for fewer starts with fewer (hardware.slots_open). A value that is
    not a whole number from 1 to SLOTS_MAX counts as not there."""
    return slot_count(read(path).get("slots")) or 1


def snapshot(path=None):
    """Read the feature switches, default model and slot limit together."""
    doc = read(path)
    return {"features": _features(doc), "default_model": _default_model(doc),
            "slots": slot_count(doc.get("slots")) or 1}


def slots_forced():
    """KILN_SLOTS, for one start: the slots it opens whatever is saved
    and whatever the window has room for. 0 when it is not set, or is
    not a whole number from 1 to SLOTS_MAX."""
    return slot_count(os.environ.get("KILN_SLOTS"))


def set_slots(n, path=None):
    """Save n as the slot count, or with 1 take the setting out, keeping
    everything else the file holds."""
    path = path or PATH
    doc = read(path)
    if n > 1:
        doc["slots"] = n
    elif "slots" not in doc:
        return
    else:
        del doc["slots"]
    write(doc, path)


def write(doc, path=None):
    """doc as the whole file, atomically: a temporary file in the same
    folder, then a rename over the old one."""
    path = path or PATH
    folder = os.path.dirname(path)
    os.makedirs(folder, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".config-", suffix=".tmp", dir=folder)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(doc, fh, indent=2, sort_keys=True)
            fh.write("\n")
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
