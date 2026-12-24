"""The part of `kiln opencode` and `kiln pi` that is the same for both:
reading and writing a client's JSON config safely, on each side of a
WSL machine, and the command line around it.

Each function that takes cli is handed the client's own module
(opencode or pi_agent), which supplies its names and messages (NAME,
COMMAND, KEY, PROVIDER_ID, WHAT, CONFIG_HELP, NO_KEY, NOT_INSTALLED,
CLOSING, AFTER_REMOVE, side_note) and its config_path, config_paths,
load_config, provider_block, put and take_out.
"""
import argparse
import json
import os
import re
import shutil
import stat
import sys

from kiln.core import config, features, plan, platform, server, util


def key_path(side=None):
    """api_key.txt as side's programs name it, with forward slashes:
    Windows programs take them, and JSON leaves them alone. From WSL,
    Windows names a file in WSL //wsl.localhost/<distro>/..."""
    side = side or platform.here()
    return side.client(os.path.abspath(server.KEY_FILE)).replace("\\", "/")


def check_url(url):
    url = url.strip().rstrip("/")
    if not url.lower().startswith(("http://", "https://")):
        raise util.Refused("--url must start with http:// or https:// (got %r)"
                           % url)
    return url


def check_provider(ctx, command, url, key, expected_key, models, default):
    """Check the local provider without contacting its URL or evaluating
    its key reference. A pinned remote URL can be intentional."""
    fix = "kiln " + command
    if key != expected_key:
        return ("warn", "Key reference differs from this checkout",
                "To use this checkout, run " + fix)
    if not isinstance(url, str) or not url:
        return "warn", "Missing provider URL", fix
    local = ("http://127.0.0.1:%d/v1" % ctx["port"],
             "http://localhost:%d/v1" % ctx["port"])
    if url.rstrip("/") not in local:
        return ("warn", "Provider uses a different endpoint, untested",
                "If you want this local server, run " + fix)
    alias = ctx["alias"]
    if not models or (alias and alias not in models):
        return "warn", "Model missing from the provider", fix
    if (alias and isinstance(default, str) and default.startswith("kiln/")
            and default != "kiln/" + alias):
        return "warn", "Default is a different kiln model", fix
    return "ok", "Local provider and key reference match" + (
        ", served model listed" if alias else ""), ""


# ---------------------------------------------------------------
#  The config file
# ---------------------------------------------------------------

def _scan(text, on_char):
    """Walk text, copying strings verbatim and handing every other
    character to on_char(text, i) -> (replacement, next index)."""
    out = []
    i, n = 0, len(text)
    while i < n:
        if text[i] == '"':
            j = i + 1
            while j < n and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            out.append(text[i:j + 1])
            i = j + 1
        else:
            s, i = on_char(text, i)
            out.append(s)
    return "".join(out)


def _drop_comment(text, i):
    if text.startswith("//", i):
        end = text.find("\n", i)
        return "", len(text) if end < 0 else end
    if text.startswith("/*", i):
        end = text.find("*/", i + 2)
        return " ", len(text) if end < 0 else end + 2
    return text[i], i + 1


def _drop_trailing_comma(text, i):
    if text[i] == ",":
        j = i + 1
        while j < len(text) and text[j] in " \t\r\n":
            j += 1
        if j < len(text) and text[j] in "}]":
            return "", i + 1
    return text[i], i + 1


def strip_jsonc(text):
    """JSONC to JSON. Comments go first, so a comma followed by a comment
    and then a closing brace is still seen as trailing."""
    return _scan(_scan(text, _drop_comment), _drop_trailing_comma)


def load_config(path, fresh, key=None,
                fix=" Fix it, or point --config at another file."):
    """(config dict, raw text or None when the file does not exist).
    fresh is what a missing or empty file reads as. key, where the
    client keeps its providers, say, must be an object if present. fix
    ends the message for a file that is not JSON."""
    if not os.path.isfile(path):
        if os.path.exists(path):
            raise util.Refused("%s exists but is not a file" % path)
        return fresh, None
    try:
        with open(path, encoding="utf-8-sig") as fh:
            raw = fh.read()
    except (OSError, ValueError) as e:
        raise util.Refused("cannot read %s (%s)" % (path, e)) from None
    if not raw.strip():
        return fresh, raw
    try:
        doc = json.loads(strip_jsonc(raw))
    except ValueError as e:
        raise util.Refused("cannot parse %s (%s).%s"
                           % (path, e, fix)) from None
    if not isinstance(doc, dict):
        raise util.Refused("%s does not hold a JSON object" % path)
    if key and not isinstance(doc.get(key), (dict, type(None))):
        raise util.Refused("\"%s\" in %s is not an object; kiln will not"
                           " overwrite it" % (key, path))
    return doc, raw


def _makedirs(d, mode):
    """os.makedirs, with mode on every directory it creates rather than
    only the last one."""
    missing = []
    while not os.path.isdir(d):
        missing.append(d)
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    for p in reversed(missing):
        try:
            os.mkdir(p, mode)
        except FileExistsError:
            pass


def _create(path, mode, newline):
    """Open path for writing, created with mode from the start."""
    if os.path.exists(path):
        os.remove(path)
    # O_BINARY: without it Windows turns every \n into \r\n below the
    # newline= that open() is given.
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0)
    fd = os.open(path, flags, mode)
    return open(fd, "w", encoding="utf-8", newline=newline)


def _backup_path(first, raw):
    """Where a copy of raw goes before kiln rewrites it, or None when it
    needs none: there is a copy already, or nothing would be lost."""
    if not os.path.exists(first):
        return first
    if _scan(raw, _drop_comment) == raw:
        return None
    n, path = 1, first
    while os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as fh:
                if fh.read() == raw:
                    return None
        except (OSError, ValueError):
            pass
        n += 1
        path = "%s%d" % (first, n)
    return path


def save_config(path, doc, raw, private=False):
    """Write doc to path, atomically. Returns the backup made, if any:
    PATH.kiln.bak, the file as it was before kiln first touched it. Your
    comments do not survive a JSON round-trip, so ones added since get a
    copy of their own, PATH.kiln.bak2 and on.

    private creates missing directories 0700 and a new file 0600, as pi
    does for its agent directory. OpenCode's are left to the umask.
    """
    text = json.dumps(doc, indent=2, ensure_ascii=False) + "\n"
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:      # half of an emoji, as "\ud83d"
        text = json.dumps(doc, indent=2) + "\n"
    if raw is not None and text == raw:
        return None
    # A dotfiles symlink stays a symlink: write through it, not over it.
    real = os.path.realpath(path)
    d = os.path.dirname(real)
    try:
        # The backup and the temporary file start with the file's own
        # mode: a config locked to its owner can hold other providers'
        # keys, and must not sit in a readable copy even briefly. On
        # Windows the only mode bit is read-only.
        if raw is not None and os.name != "nt":
            mode = stat.S_IMODE(os.stat(real).st_mode)
        else:
            mode = 0o600 if private else 0o666
        _makedirs(d, 0o700 if private else 0o777)
        backup = None
        if raw is not None:
            backup = _backup_path(real + ".kiln.bak", raw)
        if backup:
            with _create(backup, mode, "") as fh:
                fh.write(raw)
        tmp = real + ".kiln.tmp"
        try:
            with _create(tmp, mode, "\n") as fh:
                fh.write(text)
            # On Windows the only mode bit is read-only, which would make
            # the replace below fail rather than preserve anything.
            if raw is not None and os.name != "nt":
                shutil.copymode(real, tmp)
            os.replace(tmp, real)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
    except OSError as e:
        raise util.Refused("cannot write %s (%s)" % (path, e)) from None
    return backup


# ---------------------------------------------------------------
#  The default model a connection displaced
# ---------------------------------------------------------------

def displaced_path(path):
    """Where the default model kiln took over is kept: beside the file
    that held it, through a dotfiles symlink, as the backup is."""
    return os.path.realpath(path) + ".kiln.model"


def read_displaced(path, keys):
    """What keep_displaced kept: {} when an older kiln connected and kept
    nothing, None when the record is damaged."""
    try:
        with open(displaced_path(path), encoding="utf-8") as fh:
            kept = json.load(fh)
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, RecursionError):
        return None
    return kept if isinstance(kept, dict) and set(kept) <= set(keys) else None


def keep_displaced(path, doc, keys):
    """Remember what doc has in keys, which kiln is about to replace. A
    damaged record is set aside rather than written over."""
    real = displaced_path(path)
    try:
        if read_displaced(path, keys) is None:
            os.replace(real, real + ".damaged")
        config.write({k: doc[k] for k in keys if k in doc}, real)
    except OSError as e:
        raise util.Refused("cannot write %s (%s)" % (real, e)) from None


def give_back(path, doc, keys, is_kilns, notes):
    """Put back in doc what kiln displaced, if kiln's default, which
    is_kilns(dict) tells, is still the one selected: one picked by hand
    since then stays. With nothing kept, or a damaged record, kiln's is
    only taken out. Returns True when doc changed."""
    if not is_kilns(doc):
        return False
    kept = read_displaced(path, keys)
    if kept is None:
        notes.append("%s is damaged, so the default model it kept was not"
                     " put back. kiln left that file there."
                     % displaced_path(path))
    if not kept or is_kilns(kept):
        kept = {}
    for k in keys:
        if k in kept:
            doc[k] = kept[k]
        else:
            doc.pop(k, None)
    return True


def forget_displaced(path, keys, notes):
    """Take the record away once the config is without kiln. A damaged
    one stays: it may be all there is of the user's default."""
    if read_displaced(path, keys) is None:
        return
    try:
        os.remove(displaced_path(path))
    except FileNotFoundError:
        pass
    except OSError as e:
        notes.append("cannot remove %s (%s)" % (displaced_path(path), e))


# ---------------------------------------------------------------
#  One config
# ---------------------------------------------------------------

def wired_path(cli, side=None):
    """The config of side's client that has a kiln provider, the one it
    ranks highest, or "". The client reads all of them, so a file made
    after kiln wrote to another does not hide it."""
    for path in cli.config_paths(None, side):
        if cli.PROVIDER_ID in (cli.load_config(path)[0].get(cli.KEY) or {}):
            return path
    return ""


def follow_config(cli, side, url, local, alias, notes):
    """What kiln start does on side: rewrite the kiln provider for the
    server now running, and start the client on alias. A config with no
    kiln provider is left alone. Returns the path written, or ""."""
    path = wired_path(cli, side)
    if path:
        cli.put(path, cli.provider_block(url, local, side), alias, notes)
    return path


def shown(side, path):
    """path as side's own programs, and so its user, name it."""
    return side.to_client(path) or path


def also(cli, fn):
    """fn(side, path) for the other side, Windows from WSL, where
    the client's config folder is there: the program makes
    it the first time it runs. A failure there is told, and stops
    nothing. Returns the exit status."""
    status = 0
    for side in platform.sides()[1:]:
        try:
            path = cli.config_path(None, side)
            if not os.path.isdir(os.path.dirname(path)):
                continue
            fn(side, path)
        except util.Refused as e:
            print("kiln: %s" % e, file=sys.stderr)
            print("kiln: %s on %s was not changed." % (cli.WHAT, side.label),
                  file=sys.stderr)
            status = 1
    return status


# ---------------------------------------------------------------
#  Commands
# ---------------------------------------------------------------

def remove_from(cli, side, override=None):
    """Take kiln out of every config side's client reads: kiln wrote the
    one it read first, and another may have come before it since. One
    that cannot be read does not keep kiln in the rest."""
    found, unread = False, []
    paths = cli.config_paths(override, side)
    for path in paths:
        notes = []
        try:
            if not cli.take_out(path, notes):
                continue
        except util.Refused as e:
            unread.append(e)
            continue
        found = True
        print("\n Removed the kiln provider from %s" % shown(side, path))
        for n in notes:
            print(" note: " + n)
    if unread and not found:
        raise unread[0]
    if not found:
        print("\n %s has no kiln provider in %s"
              % (cli.NAME, shown(side, paths[0])))
    elif cli.AFTER_REMOVE:
        print(cli.AFTER_REMOVE)
    print()
    for e in unread:
        print("kiln: %s" % e, file=sys.stderr)
    return 1 if unread else 0


def cmd_remove(cli, override):
    status = [remove_from(cli, platform.here(), override)]
    if not override:
        status.append(also(cli, lambda side, path: status.append(
            remove_from(cli, side))))
    return max(status)


def write_to(cli, side, path, url, live, local, notes):
    block = cli.provider_block(url, local, side)
    alias = plan.served_alias(live)
    backup, visible = cli.put(path, block, alias, notes)
    if cli.side_note and side.env == "windows":
        note = cli.side_note(side)
        if note:
            notes.append(note)
    report(cli, side, path, url, live, local, backup, alias if visible else "", notes)
    return visible


def cmd_write(cli, override, url, dry):
    side = platform.here()
    notes = []

    key = server.read_key()
    if not key and not dry:
        raise util.Refused(cli.NO_KEY % server.KEY_FILE)

    pinned = bool(url)
    if url:
        url = check_url(url)
        live = server.probe(url, key)
        if not url.endswith("/v1"):
            notes.append("%s does not end in /v1; llama-server serves the"
                         " OpenAI API under /v1." % url)
    else:
        url, live = server.choose_url(side.env, key, notes, client=cli.NAME)
    if live and not live["auth"]:
        notes.append("llama-server at %s rejected api_key.txt. Restart it"
                     " so it loads the current key." % url)

    local = plan.local_models(live, notes)
    if dry:
        block = cli.provider_block(url, local, side)
        print(json.dumps({cli.KEY: {cli.PROVIDER_ID: block}}, indent=2))
        return 0

    if cli.NOT_INSTALLED and not shutil.which(cli.COMMAND):
        notes.append(cli.NOT_INSTALLED)
    visible = write_to(cli, side, cli.config_path(override, side), url, live, local, notes)
    status = 0
    if not (override or pinned):
        status = also(cli, lambda s, p: write_to(cli, s, p,
                                                server.windows_url(),
                                                live, local, []))
    if visible:
        closing(cli, local, plan.served_alias(live))
    return status


def report(cli, side, path, url, live, local, backup, alias, notes):
    if live and live["auth"]:
        state = "running, serving %s" % live["alias"]
    elif live:
        state = "running, but rejected the key"
    else:
        state = "not running"

    print()
    print(" %s (%s)" % (cli.NAME, side.label))
    print(" ------------------------------------------------------------")
    print("  %-10s %s" % ("config", shown(side, path)))
    print("  %-10s %s" % ("server", url))
    print("  %-10s %s" % ("status", state))
    for m in local:
        extra = "  vision" if m["vision"] else ""
        extra += "  starts on this" if m["alias"] == alias else ""
        print("  %-10s %s/%s  %dK ctx%s" % (
            "model", cli.PROVIDER_ID, m["alias"], m["ctx"] // 1024, extra))
    if backup:
        print("  %-10s %s" % ("backup", shown(side, backup)))
    print(" ------------------------------------------------------------")
    for n in notes:
        print(" note: " + n)


def closing(cli, local, alias):
    intro, starts, pick, command = cli.CLOSING
    print()
    print(intro)
    if any(m["alias"] == alias for m in local):
        print(starts % (cli.PROVIDER_ID, alias))
    else:
        print(pick)
        print(command % (cli.PROVIDER_ID, local[0]["alias"]))
    print(" Only the model `kiln start` is serving answers; the others")
    print(" are listed so switching builds needs no re-run. Each")
    print(" `kiln start` from now on moves %s to the model it serves." % cli.NAME)
    print()


def client_main(cli, argv):
    util.utf8_stdout()

    p = argparse.ArgumentParser(
        prog="kiln " + cli.COMMAND, description=cli.__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", help="base URL ending in /v1, used as-is")
    p.add_argument("--config", help=cli.CONFIG_HELP)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--print", dest="dry", action="store_true",
                      help="print the provider block and write nothing")
    mode.add_argument("--remove", action="store_true",
                      help="remove the kiln provider")
    args = p.parse_args(argv)

    try:
        if args.remove:
            return cmd_remove(cli, args.config)
        return cmd_write(cli, args.config, args.url, args.dry)
    except util.Refused as e:
        print("kiln: %s" % e, file=sys.stderr)
        print("kiln: %s was not changed." % cli.WHAT, file=sys.stderr)
        return 1


# ---------------------------------------------------------------
#  What the boards show
# ---------------------------------------------------------------

def read_or_empty(load, path):
    """A config, or {} when it is missing or unreadable. The TUI's status
    poll only reports; kiln opencode and kiln pi say what is wrong."""
    try:
        return load(path)[0]
    except Exception:  # noqa: BLE001 -- a broken file is not wired
        return {}


# The status board asked with a grep, not a parse: it only suggests, and
# kiln opencode and kiln pi check. kiln.sh used grep's [[:space:]]*, and
# kiln.bat findstr's " *", one line at a time.
BOARD_WIRED = {"sh": re.compile(rb'"kiln"[ \t\v\f\r]*:'),
               "bat": re.compile(rb'"kiln" *:')}


def next_hint(cli, front):
    """The status board's hint: the client is on PATH, and no config it
    has names a kiln provider."""
    if not shutil.which(cli.COMMAND):
        return None
    try:
        for path in cli.config_paths(None):
            with open(path, "rb") as fh:
                if BOARD_WIRED[front].search(fh.read()):
                    return None
    except (OSError, util.Refused):    # no config, or none readable
        pass
    return {"verb": cli.COMMAND,
            "text": "connect %s (installed here)" % cli.NAME}


FEATURE = features.Feature(
    "client_config",
    "the config reading and writing kiln opencode and kiln pi share",
    shared=True)
