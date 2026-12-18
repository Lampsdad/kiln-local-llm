"""kiln's own settings, in .kiln/config.json:

    {"features": {"cursor": false, "tunnel": true}}

Only `kiln enable` and `kiln disable` write it. With no file, an empty
one or one that cannot be read, kiln runs on its defaults, which keep
every feature on. A file that is there but is not a JSON object is
named once on stderr and otherwise ignored, so a broken edit never
stops kiln from starting.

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
    except ValueError as e:
        _warn(path, "not valid JSON: %s" % e)
        return {}
    if not isinstance(doc, dict):
        _warn(path, "not a JSON object")
        return {}
    return doc


def load(path=None):
    """The settings this kiln understands: {"features": {name: bool}}."""
    feats = read(path).get("features")
    out = {}
    if isinstance(feats, dict):
        for name, on in feats.items():
            if isinstance(on, bool):
                out[name] = on
    return {"features": out}


def enabled(name, default=True, path=None):
    """Whether feature name is switched on in the file, or default when
    the file does not say."""
    return load(path)["features"].get(name, default)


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
