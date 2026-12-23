#!/usr/bin/env python3
"""
kiln cursor -- point Cursor at the model kiln serves, and keep it there.

Cursor sends a custom model's requests from its own servers, not from
your machine, so it can reach llama-server only through the public
tunnel `kiln start` opens -- and that address changes every time the
tunnel starts. This writes it into Cursor's "Override OpenAI Base URL",
turns on "Use OpenAI API Key", lists the downloaded models in Cursor's
model picker, and picks the one being served for Cursor's chat. Run it
once. After that `kiln start` points Cursor at each new tunnel and the
model it serves, and `kiln stop` turns the override off again and gives
the chat back the model it had, so Cursor's own models work while no
tunnel is up.

WHAT IT CHANGES
---------------
Four things in Cursor's settings and nothing else: the base URL, that
toggle, the model names with their on/off switches, and the model the
chat (Agent) starts on. What the base URL, the toggle, each switch kiln
flips and the chat's model were is recorded in .kiln/cursor.json in
this checkout before anything changes, and `kiln cursor --off` puts
them back -- a base URL of your own, for OpenRouter say, included, and
a model you had switched off -- and takes out the models it added. A
chat model you pick, or a switch you flip, yourself while kiln's is up
is left alone; so is "Use OpenAI API Key" once you switch it off, until
you run `kiln cursor` again.

CURSOR HAS TO BE CLOSED
-----------------------
Cursor keeps these settings in memory and writes them back when it
quits, so a change made while it is open is lost. `kiln cursor` waits
for you to quit it. From `kiln start`, `kiln stop` and `kiln tui`
nothing waits: the change is made in the background the moment Cursor
closes, so it is right the next time you open it.

THE KEY IS PASTED ONCE
----------------------
Cursor encrypts its OpenAI key with the desktop's credential store, so
kiln does not write it. It puts api_key.txt on the clipboard instead:
paste it into Settings > Models > OpenAI API Key once. kiln asks again
only after `kiln key rotate`.

WSL
---
From WSL this edits the Cursor installed on Windows, the one you run.
The tunnel is the same whichever side the server is on.

Usage:
    cursor.py                 point Cursor at the tunnel, and follow it
    cursor.py --url URL       use this address, a named tunnel of yours,
                              and stay on it, whatever kiln start opens
    cursor.py --print         show what would change, change nothing
    cursor.py --status        what Cursor points at now
    cursor.py --off           put Cursor's own settings back, stop following
    cursor.py --no-wait       if Cursor is open, change it once it closes
    cursor.py --db PATH       edit this state.vscdb instead

    cursor.py --follow URL    what kiln start runs with each new tunnel
    cursor.py --unfollow      what kiln stop runs
Both do nothing until `kiln cursor` has been run in this checkout.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

sys.dont_write_bytecode = True
from kiln.core.paths import ENTRY, ROOT  # noqa: E402
# platform: where this runs. server: the key and what answers.
# plan: the models on disk. util: UTF-8 output.
from kiln.core import config, features, plan, platform  # noqa: E402
from kiln.core import server, util  # noqa: E402

# Cursor's settings live in one JSON value of this row in state.vscdb.
KEY = ("src.vs.platform.reactivestorage.browser."
       "reactiveStorageServiceImpl.persistentStorage.applicationUser")
# The alias older kiln served the 27B as. It never answers now.
STALE_MODEL = "qwen3.8-27b-local"
# The mode in aiSettings.modelConfig whose model kiln picks: the chat,
# Agent and Ask, which Cursor calls the composer. Inline edit keeps its own.
CHAT = "composer"

STATE = os.path.join(ROOT, ".kiln")
RECORD = os.path.join(STATE, "cursor.json")
PENDING = os.path.join(STATE, "cursor-pending.json")
HEARTBEAT = os.path.join(STATE, "cursor-waiter.alive")
BACKUP = os.path.join(STATE, "cursor-settings.bak.json")

# How long `kiln cursor` waits for Cursor to close, and how long the
# background change waits before giving up.
WAIT_HERE = 20 * 60
WAIT_BEHIND = 12 * 3600
POLL = 1
# Two seconds behind the scenes: tasklist.exe runs on every check from WSL,
# and quitting and reopening Cursor takes longer than that.
POLL_BEHIND = 2


class Refused(Exception):
    """Changing Cursor's settings would not be safe or would not work."""


# ---------------------------------------------------------------
#  Where Cursor is
# ---------------------------------------------------------------

def _db_under(folder):
    return os.path.join(folder, "Cursor", "User", "globalStorage",
                        "state.vscdb")


def windows_appdata():
    """%APPDATA% on the Windows side, as a WSL path, or ""."""
    # Not `echo %APPDATA%`: that comes out in the console's code page,
    # which a user name outside ASCII does not survive. platform reads
    # the environment as UTF-16.
    win = platform.windows_environ().get("APPDATA", "")
    return platform.wslpath("-u", win) if win else ""


def find_db():
    """Cursor's state.vscdb, or "" when Cursor has never run here."""
    env = platform.environment()
    home = os.path.expanduser("~")
    if env == "windows":
        folders = [os.environ.get("APPDATA")
                   or os.path.join(home, "AppData", "Roaming")]
    elif env == "mac":
        folders = [os.path.join(home, "Library", "Application Support")]
    else:
        folders = []
        if env == "wsl":
            # The Cursor you run from WSL is the Windows one: it opens
            # WSL folders through its remote extension.
            appdata = windows_appdata()
            if appdata:
                folders.append(appdata)
        folders.append(os.environ.get("XDG_CONFIG_HOME")
                       or os.path.join(home, ".config"))
    for folder in folders:
        if os.path.isfile(_db_under(folder)):
            return _db_under(folder)
    return ""


def local_path(db):
    """db as this side of a WSL machine names it. A checkout shared by
    Windows and WSL keeps one record, written by whichever side ran
    `kiln cursor`, so a path in it may be in the other side's form."""
    if os.name == "nt":
        return platform.windows_shell_path(db, wsl_only=True)
    if platform.environment() == "wsl":
        m = re.match(r"^([a-zA-Z]):[\\/](.*)$", db)
        if m:
            return "/mnt/%s/%s" % (m.group(1).lower(),
                                   m.group(2).replace("\\", "/"))
    return db


def on_windows(db):
    """True when the Cursor that owns db is the Windows program, which
    from WSL is any database under /mnt/<drive>/."""
    return os.name == "nt" or db.startswith("/mnt/")


def _output(argv):
    try:
        # tasklist writes in the console's code page, which is neither
        # UTF-8 nor Python's ANSI one, so a Windows in another language
        # can print a byte that neither decodes.
        out = subprocess.run(argv, capture_output=True, text=True,
                             errors="replace", timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    return out


def _linux_cursor_running():
    proc = "/proc"
    if not os.path.isdir(proc):
        return False
    for pid in os.listdir(proc):
        if not pid.isdigit():
            continue
        try:
            with open(os.path.join(proc, pid, "cmdline"), "rb") as fh:
                raw = fh.read()
        except OSError:
            continue
        cmd = raw.replace(b"\x00", b" ").decode("utf-8", "replace")
        # cursor-agent is a different program and does not hold the file,
        # and neither does kiln's own cursor.py, run by either name.
        if (not cmd or "cursor-agent" in cmd or "cursor.py" in cmd
                or "__main__.py cursor" in cmd):
            continue
        name = os.path.basename(cmd.split(" ", 1)[0])
        if name in ("cursor", "Cursor", "cursor.AppImage"):
            return True
    return False


def cursor_running(db):
    """True while the Cursor app that owns db is open. When that cannot
    be told, False: the cost is a change Cursor may undo, not a wait
    that never ends."""
    if on_windows(db):
        out = _output(["tasklist" if os.name == "nt" else "tasklist.exe",
                       "/FI", "IMAGENAME eq Cursor.exe", "/NH", "/FO", "CSV"])
        return bool(out and '"cursor.exe"' in out.stdout.lower())
    if sys.platform == "darwin":
        out = _output(["pgrep", "-x", "Cursor"])
        return bool(out and out.returncode == 0)
    return _linux_cursor_running()


# ---------------------------------------------------------------
#  Cursor's settings
# ---------------------------------------------------------------

def _open(db):
    if not os.path.isfile(db):
        raise Refused("Cursor's settings were not found at %s." % db)
    con = sqlite3.connect(db, timeout=15)
    con.isolation_level = None
    return con


def _text(value):
    return value.decode("utf-8") if isinstance(value, bytes) else value


def _settings_row(con):
    row = con.execute("SELECT value FROM ItemTable WHERE key=?",
                      (KEY,)).fetchone()
    if row is None:
        raise Refused("Cursor has no settings yet. Open it once, sign in, "
                      "and quit it.")
    return row


def read_settings(db):
    con = _open(db)
    try:
        row = _settings_row(con)
    finally:
        con.close()
    return json.loads(_text(row[0]))


def edit(db, fn):
    """Run fn(settings) inside one transaction and write the result back,
    unless fn changed nothing. Returns what fn returns."""
    con = _open(db)
    try:
        con.execute("BEGIN IMMEDIATE")
        row = _settings_row(con)
        raw = _text(row[0])
        data = json.loads(raw)
        keep_backup(data)
        result = fn(data)
        if data != json.loads(raw):
            con.execute("UPDATE ItemTable SET value=? WHERE key=?",
                        (json.dumps(data, ensure_ascii=False,
                                    separators=(",", ":")), KEY))
        con.execute("COMMIT")
        return result
    except Exception:
        try:
            con.execute("ROLLBACK")
        except sqlite3.Error:
            pass
        raise
    finally:
        con.close()


def keep_backup(data):
    """The settings as they were before kiln first touched them, once.
    Like the record, for this user's eyes only, as config.write makes it."""
    if not os.path.exists(BACKUP):
        config.write(data, BACKUP)


def host_of(url):
    return urlparse(url or "").hostname or ""


def normalize(url):
    """https://HOST[/v1] as https://HOST/v1, or Refused. Cursor reaches
    the model from the internet, so only a public https address works."""
    text = (url or "").strip().rstrip("/")
    if text.endswith("/v1"):
        text = text[:-3]
    p = urlparse(text)
    if (p.scheme != "https" or not p.hostname or p.username or p.password
            or p.query or p.fragment or p.path not in ("", "/")):
        raise Refused("%r is not an https://HOST address. Cursor calls the "
                      "model from its own servers, so it needs the public "
                      "tunnel address, not localhost." % url)
    return "https://%s/v1" % p.netloc


# ---------------------------------------------------------------
#  What kiln did, so it can be undone
# ---------------------------------------------------------------

def load_record():
    """.kiln/cursor.json: which Cursor, the settings it had before kiln,
    the models kiln added, the address kiln set. {} until `kiln
    cursor` has been run here, which is also what turns following on."""
    return util.read_json(RECORD)


def save_record(rec):
    config.write(rec, RECORD)


def forget(path):
    try:
        os.remove(path)
    except OSError:
        pass


def kilns(data, rec):
    """True when Cursor's base URL is one kiln put there."""
    base = data.get("openAIBaseUrl") or ""
    return bool(base) and (base == rec.get("url")
                           or host_of(base).endswith(".trycloudflare.com"))


def stays(url):
    """True for an address a later start must not replace: one of your
    own. A quick tunnel's is gone with the tunnel."""
    return not host_of(url).endswith(".trycloudflare.com")


def chat_model(ai):
    """The model Cursor's chat starts on, or ""."""
    cfg = ai.get("modelConfig") if isinstance(ai, dict) else None
    entry = cfg.get(CHAT) if isinstance(cfg, dict) else None
    return (entry.get("modelName") or "") if isinstance(entry, dict) else ""


def pick(ai, rec, alias):
    """Start Cursor's chat on alias. What it was on is recorded first,
    unless that is the model kiln picked last time. Nothing happens to a
    Cursor that has not set up its chat models yet."""
    cfg = ai.get("modelConfig")
    if not isinstance(cfg, dict):
        return
    entry = cfg.get(CHAT)
    if not rec.get("picked") or chat_model(ai) != rec["picked"]:
        rec["prior_chat"] = entry if isinstance(entry, dict) else None
    new = dict(entry) if isinstance(entry, dict) else {}
    # A custom model has no Max mode and none of the parameters, such as
    # a reasoning effort, that the model before it may have had set.
    new.update(modelName=alias, maxMode=False,
               selectedModels=[{"modelId": alias, "parameters": []}])
    cfg[CHAT] = new
    rec["picked"] = alias


def unpick(ai, rec):
    """Give the chat back the model it had, if it is still on the one
    kiln picked; one you have picked since is left alone."""
    picked = rec.pop("picked", None)
    prior = rec.pop("prior_chat", None)
    if not picked or chat_model(ai) != picked:
        return
    if prior is None:
        del ai["modelConfig"][CHAT]
    else:
        ai["modelConfig"][CHAT] = prior


def connect(data, rec, url, models, serving="", follow=False):
    """Point the settings at url, list models, and start the chat on the
    model being served. Records what they were first, unless they
    already point at kiln: a second tunnel must not replace the record
    of your own settings with kiln's. follow is kiln start's: it leaves
    "Use OpenAI API Key" off if you switched it off. Returns what came
    of it: whether the chat is on the served model, whether that model is
    switched off in Cursor, and whether the key is."""
    ai = data.setdefault("aiSettings", {})
    if not isinstance(ai, dict):
        raise Refused("Cursor's aiSettings is not an object.")
    note_key_switch(data, rec)
    if not kilns(data, rec):
        rec["prior"] = {"useOpenAIKey": bool(data.get("useOpenAIKey")),
                        "openAIBaseUrl": data.get("openAIBaseUrl") or ""}
    elif not rec.get("prior"):
        # Another checkout had it first, and knows what was there.
        rec["unknown"] = True
    key_off = bool(follow and rec.get("key_off")
                   and not data.get("useOpenAIKey"))
    if not key_off:
        rec.pop("key_off", None)
        rec.pop("key_was", None)
    data["openAIBaseUrl"] = url
    data["useOpenAIKey"] = not key_off

    added = set(rec.get("added") or [])
    listed = [m for m in (ai.get("userAddedModels") or [])
              if m != STALE_MODEL]
    enabled = [m for m in (ai.get("modelOverrideEnabled") or [])
               if m != STALE_MODEL]
    disabled = [m for m in (ai.get("modelOverrideDisabled") or [])
                if m != STALE_MODEL]
    toggles = rec.setdefault("toggles", {})
    for m in models:
        # Enable a model once. Later tunnels must respect a switch the
        # user has since turned off, even for a model that began enabled.
        # One that is gone from the list, as after Cursor's settings were
        # reset, has no switch to respect and is added again.
        if m in toggles and (m in listed or m in disabled):
            continue
        toggles[m] = {"enabled": m in enabled and m not in added,
                      "disabled": m in disabled}
        disabled = [n for n in disabled if n != m]
        if m not in listed:
            listed.append(m)
            added.add(m)
        if m not in enabled:
            enabled.append(m)
    ai["userAddedModels"] = listed
    ai["modelOverrideEnabled"] = enabled
    ai["modelOverrideDisabled"] = disabled
    rec["added"] = sorted(added)
    rec["url"] = url
    on = serving in enabled and serving not in disabled
    # With the key off Cursor would refuse a model of kiln's.
    if serving in models and on and not key_off:
        pick(ai, rec, serving)
    return {"chat": bool(serving) and chat_model(ai) == serving,
            "off": serving in models and not on, "key_off": key_off}


def note_key_switch(data, rec):
    """Remember that you switched "Use OpenAI API Key" off while Cursor
    was on kiln's address: kiln had switched it on."""
    if not (rec.get("url") and kilns(data, rec)):
        return
    if data.get("useOpenAIKey"):
        key_on(rec)
    elif not rec.get("key_off"):
        rec["key_off"] = True
        if rec.get("prior"):
            rec["key_was"] = rec["prior"].get("useOpenAIKey")
            rec["prior"]["useOpenAIKey"] = False


def key_on(rec):
    """You switched it back on: --off gives back what it was at first."""
    rec.pop("key_off", None)
    was = rec.pop("key_was", None)
    if was is not None and rec.get("prior"):
        rec["prior"]["useOpenAIKey"] = was


def disconnect(data, rec, drop_models=False):
    """Give back the base URL, toggle and chat model Cursor had before
    kiln, if they are still kiln's; one you have set since is left
    alone. Returns {"url": what became of the base URL}: "back",
    "unknown" when this checkout never saw your own, or "left" when it is
    neither kiln's nor the one you had."""
    note_key_switch(data, rec)
    prior = rec.get("prior") or {}
    was = prior.get("openAIBaseUrl") or ""
    url = "back"
    if kilns(data, rec):
        data["useOpenAIKey"] = bool(prior.get("useOpenAIKey"))
        data["openAIBaseUrl"] = was
        if not prior or rec.get("unknown") and not was:
            url = "unknown"
    elif rec.get("unknown") and not data.get("openAIBaseUrl"):
        url = "unknown"
    elif prior and (data.get("openAIBaseUrl") or "") != was:
        url = "left"
    ai = data.get("aiSettings")
    unpick(ai, rec)
    if drop_models and isinstance(ai, dict):
        give_back_models(ai, rec)
    rec["url"] = ""
    return {"url": url}


def give_back_models(ai, rec):
    """Take out the models kiln added, and put each switch kiln flipped
    back the way it was, if it is still the way kiln left it: on. One
    you have flipped since is yours."""
    ours = set(rec.get("added") or [])
    toggles = dict(rec.get("toggles") or {})
    enabled = list(ai.get("modelOverrideEnabled") or [])
    disabled = list(ai.get("modelOverrideDisabled") or [])
    # A model added by a kiln from before the switches were recorded
    # was off the list, so it was not switched on either.
    for m in ours:
        toggles.setdefault(m, {"enabled": False, "disabled": False})
    for m, was in toggles.items():
        if not isinstance(was, dict) or m not in enabled or m in disabled:
            continue
        if not was.get("enabled"):
            enabled = [n for n in enabled if n != m]
        if was.get("disabled"):
            disabled.append(m)
    if isinstance(ai.get("userAddedModels"), list):
        ai["userAddedModels"] = [m for m in ai["userAddedModels"]
                                 if m not in ours]
    if "modelOverrideEnabled" in ai or enabled:
        ai["modelOverrideEnabled"] = enabled
    if "modelOverrideDisabled" in ai or disabled:
        ai["modelOverrideDisabled"] = disabled


def make(change, data, rec):
    """change made to data and rec, two dicts."""
    if change["op"] == "connect":
        return connect(data, rec, change["url"], change["models"],
                       change.get("serving", ""), change.get("follow", False))
    return disconnect(data, rec, change.get("off", False))


def perform(change, queued=False):
    """Make a change now, and return what connect or disconnect says of
    it. The record is saved inside the transaction, before the commit, so
    a failed save leaves Cursor untouched. A failed commit puts the record
    back: it is all there is of the settings Cursor had.

    queued is the waiter's (apply_pending). It and a change made here
    can meet: the transaction lets one in at a time, and the queued one
    is made only while it is still the one waiting. A change made here
    replaces it, as a stop does a start's."""
    db = local_path(change["db"])

    def fn(data):
        if queued and util.read_json(PENDING) != change:
            return None
        rec = dict(load_record(), db=db)
        result = make(change, data, rec)
        if not change.get("off"):
            save_record(rec)
        if not queued:
            forget(PENDING)
        return result

    before = load_record()
    try:
        result = edit(db, fn)
    except Exception:
        if before and load_record() != before:
            save_record(before)
        raise
    if result and change.get("off"):
        forget(RECORD)
    return result


def foresee(change):
    """What connect will say once Cursor closes and lets it be made."""
    try:
        return make(change, read_settings(change["db"]), load_record())
    except (Refused, sqlite3.Error, OSError, ValueError):
        return {"chat": bool(change["serving"]), "off": False}


# ---------------------------------------------------------------
#  When Cursor is open
# ---------------------------------------------------------------

def _touch(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a"):
        pass
    os.utime(path, None)


def waiter_alive():
    try:
        return time.time() - os.path.getmtime(HEARTBEAT) < 5 * POLL_BEHIND + 5
    except OSError:
        return False


def later(change):
    """Make change once Cursor closes, from a process of its own, so the
    caller -- a start script, kiln tui -- does not wait. The newest
    change wins: a start then a stop while Cursor stays open ends with
    the stop."""
    config.write(change, PENDING)
    if waiter_alive():
        return
    _touch(HEARTBEAT)
    kw = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL,
          "stderr": subprocess.DEVNULL, "close_fds": True, "cwd": ROOT}
    kw.update(util.background())
    subprocess.Popen([sys.executable, ENTRY, "cursor", "--apply-pending"],
                     **kw)


def apply_pending():
    """The background half of later(): wait for Cursor to close, then make
    the newest pending change."""
    end = time.time() + WAIT_BEHIND
    try:
        while time.time() < end:
            _touch(HEARTBEAT)
            change = util.read_json(PENDING)
            if not change:
                return 0
            if not cursor_running(local_path(change["db"])):
                try:
                    perform(change, queued=True)
                except (Refused, sqlite3.Error, OSError, ValueError):
                    pass
                # A newer change may have arrived meanwhile; it goes on
                # the next pass.
                if util.read_json(PENDING) == change:
                    forget(PENDING)
                continue
            time.sleep(POLL_BEHIND)
    finally:
        forget(HEARTBEAT)
    return 0


def wait_here(db):
    """Wait for Cursor to close. False if it did not, or on Ctrl+C."""
    if not cursor_running(db):
        return True
    print(" Cursor is open, and it writes these settings back when it")
    print(" quits, which would undo this. Quit Cursor and this finishes")
    print(" on its own. (Ctrl+C leaves it to happen when Cursor closes.)")
    end = time.time() + WAIT_HERE
    try:
        while time.time() < end:
            time.sleep(POLL)
            if not cursor_running(db):
                return True
    except KeyboardInterrupt:
        print()
    return False


# ---------------------------------------------------------------
#  The key, and the clipboard
# ---------------------------------------------------------------

def key_tag(key):
    """Enough of a hash to tell that the key changed. Not the key."""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def to_clipboard(text):
    if os.name == "nt":
        tools = [["clip"]]
    elif sys.platform == "darwin":
        tools = [["pbcopy"]]
    elif platform.environment() == "wsl":
        tools = [["clip.exe"]]
    else:
        tools = [["wl-copy"], ["xclip", "-selection", "clipboard"],
                 ["xsel", "--clipboard", "--input"]]
    for argv in tools:
        if not shutil.which(argv[0]):
            continue
        try:
            out = subprocess.run(argv, input=text.encode("utf-8"),
                                 stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL, timeout=10)
        except (OSError, subprocess.SubprocessError):
            continue
        if out.returncode == 0:
            return True
    return False


def key_step(rec, always):
    """Ask for the key to be pasted when Cursor has not been given this one
    yet. Returns the lines to print; records the key as given."""
    key = server.read_key()
    if not key:
        return []
    tag = key_tag(key)
    if rec.get("key") == tag:
        if not always:
            return []
        # kiln cannot read the key Cursor holds (Cursor encrypts it), so
        # this is only what kiln asked for last time, not a check.
        return ["kiln asked you to paste this API key into Cursor before.",
                "If Cursor says the key is wrong, paste it again: Cursor >",
                "Settings > Models > OpenAI API Key (`kiln key show`",
                "prints it)."]
    rec["key"] = tag
    where = ("It is on the clipboard." if to_clipboard(key)
             else "`kiln key show` prints it.")
    return ["Paste the API key into Cursor > Settings > Models >",
            "OpenAI API Key. %s" % where,
            "kiln cannot do this step for you. You only do it again",
            "after `kiln key rotate`."]


# ---------------------------------------------------------------
#  What to point Cursor at
# ---------------------------------------------------------------

def live_server():
    """(the tunnel's URL ending /v1, or "" with no tunnel up; and what
    control.server_facts says about the server)."""
    # Imported late: it probes the machine.
    from kiln.core import control  # noqa: E402
    plat = control.platform_id()
    facts = control.server_facts(plat, control.server_port(plat),
                                 server.read_key())
    return facts.get("tunnel", ""), facts


def served():
    """What answers where this side reaches kiln's server: the probe's
    alias, ctx and vision, or None. Quicker than live_server, for kiln
    start, which knows the tunnel already."""
    env = platform.environment()
    return server.choose_url(env, server.read_key(), [])[1]


def model_names(facts=None):
    live = None
    if facts and facts.get("alias"):
        live = {"alias": facts["alias"], "ctx": facts.get("ctx", 0),
                "vision": facts.get("vision", False)}
    return [m["alias"] for m in plan.local_models(live, [])]


# ---------------------------------------------------------------
#  Commands
# ---------------------------------------------------------------

def say(lines):
    for line in lines:
        print(" " + line if line else "")


def wrap(text, indent=""):
    """text as lines for say(), continuation lines indented."""
    import textwrap  # noqa: PLC0415
    return textwrap.wrap(text, width=62, subsequent_indent=indent)


def apply(change, wait):
    """Make change and return what perform does, or, while Cursor is
    open, leave it to later() and return False."""
    db = change["db"]
    if cursor_running(db) and not (wait and wait_here(db)):
        later(change)
        return False
    return perform(change)


def switched_off(model):
    return ("%s is switched off in Cursor's Models settings, so its chat "
            "was left alone. Switch it on there to use it." % model)


def cmd_connect(db, url, dry, wait):
    asked = bool(url)
    tunnel, facts = live_server() if not url else ("", served())
    url = normalize(url) if url else tunnel
    models = model_names(facts)
    serving = plan.served_alias(facts)
    rec = load_record()
    if rec.get("db") and local_path(rec["db"]) != db:
        rec = {}

    print()
    print(" Cursor")
    print(" ------------------------------------------------------------")
    print("  %-10s %s" % ("settings", db))
    print("  %-10s %s" % ("base URL", url or "(none yet: no tunnel is up)"))
    for m in models:
        print("  %-10s %s%s" % ("model", m, "  being served"
                                if m == serving else ""))
    print(" ------------------------------------------------------------")
    if dry:
        print(" Nothing was changed (--print).")
        print()
        return 0

    rec["db"] = db
    rec.pop("pinned", None)
    if asked and stays(url):
        rec["pinned"] = url
    if not url:
        # Following needs no tunnel today: the next kiln start fills it in.
        lines = key_step(rec, True)
        save_record(rec)
        # You changed your mind about a --off that waits for Cursor.
        if util.read_json(PENDING).get("off"):
            forget(PENDING)
        say(["No tunnel is up, and Cursor can reach the model only through",
             "one. kiln will point Cursor at it when you next run",
             "`kiln start`."] + ([""] + lines if lines else []))
        print()
        return 0

    change = {"op": "connect", "db": db, "url": url, "models": models,
              "serving": serving}
    given = rec.get("key")
    lines = key_step(rec, True)
    new_key = rec.get("key") != given
    save_record(rec)
    made = apply(change, wait)
    result = made or foresee(change)
    pick = ("its chat starts on %s." % serving if result["chat"] else
            switched_off(serving) if result["off"] else
            "pick %s in its model menu." % (serving or " or ".join(models)))
    if not made:
        # Numbered, because it is the one place a step is easy to miss:
        # Cursor writes its settings back when it quits, so kiln can
        # only make the change after that. The key goes in first, while
        # Cursor is still open.
        steps = [" ".join(lines)] if new_key else []
        steps += ["Quit Cursor (File > Exit). kiln makes the change the "
                  "moment it closes; Cursor would undo it otherwise.",
                  "Open Cursor again: " + pick]
        say(["Cursor is open. To finish:"])
        for i, step in enumerate(steps, 1):
            say(wrap("%d. %s" % (i, step), indent="   "))
        if new_key:
            lines = []
    else:
        say(wrap("Done. Open Cursor: " + pick))
    if lines:
        print()
        say(lines)
    print()
    if rec.get("pinned"):
        say(["Cursor stays on this address through every start and stop.",
             "`kiln cursor` without --url has it follow kiln's own tunnel",
             "again, and `kiln cursor --off` undoes all of it."])
    else:
        say(["From now on kiln start points Cursor at each new tunnel and the",
             "model it serves, and kiln stop turns the override off. `kiln",
             "cursor --off` undoes all of it."])
    print()
    return 0


def cmd_follow(url):
    rec = load_record()
    if not rec or not rec.get("db"):
        return 0
    queued = util.read_json(PENDING)
    if queued.get("off"):
        # You asked for your own settings back; that Cursor was open then
        # does not make a start or a stop the newer wish.
        apply(dict(queued, db=local_path(queued["db"])), wait=False)
        return 0
    pinned = rec.get("pinned")
    if url is None and pinned:
        return 0
    if url is None:
        apply({"op": "disconnect", "db": local_path(rec["db"])}, wait=False)
        return 0
    url = pinned or normalize(url)
    db = local_path(rec["db"])
    info = served()
    serving = plan.served_alias(info)
    change = {"op": "connect", "db": db, "url": url,
              "models": model_names(info), "serving": serving,
              # One you asked for, still waiting, turns the key on.
              "follow": (queued.get("op") != "connect"
                         or queued.get("follow", False))}
    lines = key_step(rec, False)
    if lines:
        save_record(rec)
    made = apply(change, wait=False)
    result = made or foresee(change)
    what = (host_of(pinned) if pinned else "this tunnel") + (" and %s" % serving if result["chat"] else "")
    if not made:
        say(["Cursor is open: it will use %s once you quit" % what,
             "and reopen it."])
    else:
        say(["Cursor now points at %s." % what])
    if result.get("key_off"):
        say(wrap("You switched \"Use OpenAI API Key\" off in Cursor, so "
                 "kiln left it off. `kiln cursor` turns it on again."))
    elif result["off"]:
        say(wrap(switched_off(serving)))
    say(lines)
    return 0


def cmd_off(db, wait):
    rec = load_record()
    if not rec:
        print(" kiln has not changed Cursor's settings here.")
        return 0
    db = local_path(rec.get("db") or db)
    change = {"op": "disconnect", "db": db, "off": True}
    made = apply(change, wait)
    if not made:
        print(" Cursor is open, so its settings go back the moment it "
              "closes.")
    elif made["url"] == "unknown":
        say(wrap("kiln no longer follows the tunnel, and its address is out "
                 "of Cursor. Cursor was already on a tunnel when this "
                 "checkout first connected it, so the base URL you had "
                 "before is not known here. Look for openAIBaseUrl in the "
                 "other checkout's .kiln/cursor-settings.bak.json, or in "
                 "this one's:"))
        print(" " + BACKUP)
    elif made["url"] == "left":
        say(wrap("kiln no longer follows the tunnel. Cursor's base URL was "
                 "changed since kiln set it, so it was left as it is. The "
                 "settings from before kiln are in:"))
        print(" " + BACKUP)
    else:
        print(" Cursor has its own settings back, and kiln no longer "
              "follows the tunnel.")
    return 0


def cmd_status(db):
    data = read_settings(db)
    rec = load_record()
    ours = set(rec.get("added") or [])
    listed = [m for m in ((data.get("aiSettings") or {})
                          .get("userAddedModels") or []) if m in ours]
    pending = util.read_json(PENDING)
    print()
    print(" Cursor")
    print(" ------------------------------------------------------------")
    print("  %-10s %s" % ("settings", db))
    print("  %-10s %s" % ("open", "yes" if cursor_running(db) else "no"))
    print("  %-10s %s" % ("override", "on" if data.get("useOpenAIKey")
                          else "off"))
    print("  %-10s %s" % ("base URL", host_of(data.get("openAIBaseUrl"))
                          or "-"))
    print("  %-10s %s" % ("kiln's", "yes" if kilns(data, rec) else "no"))
    print("  %-10s %s" % ("models", ", ".join(listed) or "-"))
    chat = chat_model(data.get("aiSettings"))
    print("  %-10s %s%s" % ("chat", chat or "-", "  (kiln's pick)"
                            if chat and chat == rec.get("picked") else ""))
    print("  %-10s %s" % ("following", "no, it stays on %s"
                          % host_of(rec["pinned"]) if rec.get("pinned")
                          else "yes" if rec.get("db") else "no"))
    if pending:
        print("  %-10s %s" % ("waiting", "to %s once Cursor closes"
                              % pending["op"]))
    print(" ------------------------------------------------------------")
    print()
    return 0


def main(argv=None):
    util.utf8_stdout()

    p = argparse.ArgumentParser(
        prog="kiln cursor", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", help="https address to use, ending /v1 or not")
    p.add_argument("--db", help="Cursor state.vscdb to edit")
    p.add_argument("--no-wait", action="store_true",
                   help="if Cursor is open, change it once it closes")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--print", dest="dry", action="store_true",
                      help="show what would change, change nothing")
    mode.add_argument("--status", action="store_true",
                      help="what Cursor points at now")
    mode.add_argument("--off", action="store_true",
                      help="put Cursor's own settings back")
    mode.add_argument("--follow", metavar="URL", help=argparse.SUPPRESS)
    mode.add_argument("--unfollow", action="store_true",
                      help=argparse.SUPPRESS)
    mode.add_argument("--apply-pending", action="store_true",
                      help=argparse.SUPPRESS)
    args = p.parse_args(argv)

    try:
        # Called by kiln start and kiln stop: never fatal to them.
        if args.follow:
            return cmd_follow(args.follow)
        if args.unfollow:
            return cmd_follow(None)
        if args.apply_pending:
            return apply_pending()

        db = util.from_caller(args.db) if args.db else find_db()
        if not db:
            print("kiln: Cursor was not found. Install it, open it once,"
                  " and run this again.", file=sys.stderr)
            return 1
        if args.status:
            return cmd_status(db)
        if args.off:
            return cmd_off(db, not args.no_wait)
        return cmd_connect(db, args.url, args.dry, not args.no_wait)
    except (Refused, sqlite3.Error, ValueError, OSError) as e:
        print("kiln: %s" % e, file=sys.stderr)
        print("kiln: Cursor's settings were not changed.", file=sys.stderr)
        return 1


# ---------------------------------------------------------------
#  The feature
# ---------------------------------------------------------------
# The start scripts and kiln stop reach --follow and --unfollow through
# these hooks: `hooks ready URL` once the tunnel is up, and `hooks stop`.
# (Not in the docstring above: kiln cursor --help prints it.)

def on_tunnel(ctx):
    """Once kiln's tunnel is up: Cursor follows it (cmd_follow)."""
    main(["--follow", ctx["url"]])


def on_stop(ctx):
    """The tunnel or the server has gone: Cursor's own settings back."""
    main(["--unfollow"])


def on_disable():
    """kiln disable cursor: Cursor gets its own settings back as the
    feature goes, since kiln cursor --off cannot be run once it is off.
    With Cursor open, they go back the moment it closes."""
    rec = load_record()
    if rec and main(["--off", "--no-wait"]
                    + (["--db", rec["db"]] if rec.get("db") else [])):
        print("kiln: to try again, turn it back on (kiln enable cursor) "
              "and run kiln cursor --off.", file=sys.stderr)


def waiting():
    """True while a connect is queued for Cursor to close: kiln cursor or
    kiln start found it open, and Cursor writes its settings back when it
    quits, so the change waits for that."""
    return util.read_json(PENDING).get("op") == "connect"


def slow_facts():
    """Whether Cursor has run on this machine (from WSL: on Windows).
    Slow: from WSL, finding it runs cmd.exe."""
    try:
        return {"here": bool(find_db())}
    except Exception:  # noqa: BLE001 -- unknown is "not here"
        return {"here": False}


def board_row(ctx):
    """Cursor on the TUI's Clients line. It reaches the model only through
    a public URL, so a start with no tunnel leaves it nowhere."""
    return {"label": "Cursor", "key": "C",
            "here": bool(ctx["slow"].get("here")),
            "wired": os.path.exists(RECORD), "starts_on": "",
            "waiting": waiting(), "needs_tunnel": True}


def diagnose(ctx):
    if waiting():
        return "warn", "Connection pending", "Quit Cursor and reopen it"
    rec = load_record()
    if not rec:
        if os.path.exists(RECORD):
            return "warn", "Unreadable Cursor record", "Check .kiln/cursor.json"
        return None
    if not ctx["alias"]:
        return "skip", "No local model to check against", ""
    url = rec.get("url")
    if not url:
        return "warn", "No active connection", "Check kiln cursor --status"
    if host_of(url).endswith(".trycloudflare.com"):
        if url != (ctx["tunnel"] or {}).get("url"):
            return "warn", "Quick tunnel missing or changed", "Check kiln cursor --status"
    # Inspect the saved settings, never the encrypted key or a public URL.
    db = Path(local_path(rec["db"])).absolute().as_uri()
    con = sqlite3.connect(db + "?mode=ro", uri=True, timeout=2)
    try:
        data = json.loads(_text(_settings_row(con)[0]))
    finally:
        con.close()
    if not data.get("useOpenAIKey") or data.get("openAIBaseUrl") != url:
        return "warn", "Override differs from kiln's settings", "kiln cursor"
    if rec.get("key") and rec["key"] != key_tag(server.read_key()):
        return "warn", "Local key changed", "Paste the current key in Cursor's Models settings"
    return "ok", "Saved override matches, public route and Cursor key untested", ""


def open_tunnel():
    """The address of kiln's quick tunnel, ending /v1, or "" when its
    cloudflared is not running. Not on Windows, where start.bat keeps no
    cloudflared.url."""
    from kiln.core import control
    plat = control.platform_id()
    if not control.processes(plat, control.server_port(plat))[1]:
        return ""
    try:
        with open(os.path.join(ROOT, "cloudflared.url"),
                  encoding="utf-8") as fh:
            return fh.read().strip()
    except (OSError, ValueError):
        return ""


def next_hint(ctx):
    """The status board's last hint, once OpenCode and pi have had theirs.
    kiln.sh also says when Cursor is set up, and when it has no tunnel."""
    if not features.is_on("tunnel"):
        # No tunnel of kiln's for Cursor to be on, or to follow: it is on
        # an address of your own (kiln cursor --url), or not in use.
        return None
    if not os.path.isfile(RECORD):
        return {"verb": "cursor", "text": "connect Cursor to the server"}
    if ctx["front"] != "sh":
        return None
    rec = load_record()
    if rec.get("pinned"):
        return {"note": "Server is up. Cursor stays on %s."
                        % host_of(rec["pinned"])}
    error = os.path.join(STATE, "tunnel-error")
    if os.path.isfile(error):
        # The start's tunnel failed (Cloudflare 429, say): Cursor points
        # nowhere until a start gets one.
        try:
            with open(error, "rb") as fh:
                why = fh.read().split(b"\n")[0][:120]
        except OSError:
            why = b""
        return {"note": "Server is up, but there is no tunnel for Cursor: "
                        + why.decode("utf-8", "replace"),
                "verb": "start", "text": "restart to try for a tunnel"}
    url = open_tunnel()
    if not url:
        return {"note": "Server is up, but there is no tunnel for Cursor.",
                "verb": "start", "text": "restart to open one"}
    if url != (util.read_json(PENDING) if waiting() else rec).get("url"):
        return {"verb": "cursor", "text": "point Cursor at the tunnel"}
    return {"note": "Server is up. Cursor follows its tunnel."}


FEATURE = features.Feature(
    "cursor",
    "kiln cursor: point Cursor at the model, and keep it on each new tunnel",
    verbs=("cursor",),
    hooks=(("ready", 30, on_tunnel), ("stop", 30, on_stop)),
    board_rows=board_row, slow_facts=slow_facts, client=True, diagnose=diagnose,
    next_hint=next_hint,
    tui_actions={
        # Never waits: with Cursor open, the change is made once it closes.
        "cursor": (["cursor", "--no-wait"], "Set up Cursor")},
    tui_keys=("simple:cursor",), off=on_disable)


if __name__ == "__main__":
    sys.exit(main())
