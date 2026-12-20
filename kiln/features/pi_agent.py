#!/usr/bin/env python3
"""
Point pi (the coding agent at pi.dev) at the local llama-server, so the
Qwen builds kiln serves show up in its /model list as "kiln/<alias>".

Writes one provider, "kiln", into pi's models.json and leaves every
other key in that file alone. Re-running replaces the kiln entry and
nothing else, so it is safe to run after every download.

WHERE PI LOOKS
--------------
$PI_CODING_AGENT_DIR/models.json, else ~/.pi/agent/models.json
(C:\\Users\\<you>\\.pi\\agent on Windows). pi reads it again every time
/model opens, so a running pi picks the change up without a restart.

pi rejects the whole file when any of it breaks its schema, which would
take every other custom provider down with it. Everything written here
is checked against that schema by the tests.

WHY NOT PI'S OWN llama.cpp PROVIDER
-----------------------------------
pi ships one, but it drives llama-server's router mode, which runs
without -m, and lists only models the router reports a load status
for. kiln serves one model with its MTP draft head and vision projector,
which is single-model mode, so that provider would list nothing. The
compat settings below are the ones it sends to llama-server.

THE MODEL BEING SERVED IS THE DEFAULT
------------------------------------
When a server answers, defaultProvider and defaultModel in pi's
settings.json, beside models.json, are set to it, so a plain `pi`
starts on it. After that, `kiln start` keeps both files in step: each
start rewrites the kiln provider and the default for the model it
serves. See clients.py.

WSL IS TWO MACHINES
-------------------
pi inside WSL and pi on Windows have separate agent directories. Run
from WSL, this writes both: the Windows one too, when pi has run on
Windows. The URL is worked out exactly as for OpenCode; see
opencode.py. pi on Windows reads a key in WSL through
//wsl.localhost/<distro>/..., which Git Bash opens.

THE API KEY IS REFERENCED, NOT COPIED
-------------------------------------
apiKey is "!cat '<repo>/api_key.txt'". pi runs that command for every
request it sends to a kiln model, so `kiln key rotate` takes effect at
once, with no re-run and no restart. On Windows pi runs it through Git
Bash, which it needs for its own bash tool anyway, and the path is
written with forward slashes, which Git Bash accepts. pi looks for Git
Bash only in Program Files, then takes the first bash.exe on PATH, then
cmd; WSL's bash.exe and cmd cannot run the command, so this says when
pi would use one of them. If the file goes missing, only the kiln
models fail; the rest of pi keeps working.

Usage:
    pi_agent.py                   write the kiln provider
    pi_agent.py --url URL         use this base URL (ending /v1) as-is
    pi_agent.py --print           show the provider block, write nothing
    pi_agent.py --remove          take the kiln provider back out
    pi_agent.py --config PATH     edit this file instead

--url and --config write this side only.

Exit status is 0 on success and 1 when nothing was written because it
would not have been safe to.
"""

import json
import os
import re
import shutil
import sys

# Importing the kiln modules would otherwise leave __pycache__ in the
# checkout.
sys.dont_write_bytecode = True
# client_config: reading and writing the config, and the command line.
# plan: the output budget. platform: this side. util: Refused.
from kiln.core import features, plan, platform, util  # noqa: E402
from kiln.features import client_config  # noqa: E402

PROVIDER_ID = "kiln"
SCHEMA = "https://pi.dev/schemas/models.schema.json"
PACKAGE = "@earendil-works/pi-coding-agent"
NAME = "pi"
COMMAND = "pi"
KEY = "providers"
WHAT = "pi's models.json"
CONFIG_HELP = "pi models.json to edit"
NO_KEY = ("%s is missing or empty, so llama-server would turn"
          " away every request pi sends. Run `kiln key show` to create it.")
NOT_INSTALLED = ("pi is not on PATH here. Install it with `npm install"
                 " -g --ignore-scripts %s` (Node 22.19 or newer), or see"
                 " https://pi.dev." % PACKAGE)
CLOSING = (" pi reads this whenever /model opens, so a running pi needs no",
           " restart. A new pi starts on %s/%s.",
           " restart. Pick a model there, or start pi on one:",
           "   pi --model %s/%s")
AFTER_REMOVE = ""

Refused = util.Refused

# What pi's own llama.cpp provider sends to llama-server, which is
# OpenAI-compatible but not OpenAI: no developer role, no store field,
# no reasoning_effort, no strict tool schemas.
COMPAT = {
    "supportsStore": False,
    "supportsDeveloperRole": False,
    "supportsReasoningEffort": False,
    "supportsUsageInStreaming": True,
    "supportsStrictMode": False,
    "maxTokensField": "max_tokens",
    # chat_template_kwargs.enable_thinking, which Qwen's template reads.
    "thinkingFormat": "qwen-chat-template",
}

# Qwen's template has thinking on or off and nothing between, so pi
# offers just those two levels. null marks a level as unsupported.
THINKING_LEVELS = {"off": "off", "minimal": None, "low": None,
                   "medium": "medium", "high": None, "xhigh": None,
                   "max": None}

# A build whose template reads reasoning_effort (Inkling: none ... max)
# ignores enable_thinking, so with the provider's settings every pi level
# came out as the server's own --reasoning-effort, "off" included. Its
# models get pi's OpenAI-style field instead, and the levels it has.
EFFORT_COMPAT = {"thinkingFormat": "openai", "supportsReasoningEffort": True}
EFFORT_LEVELS = {"off": "none", "minimal": None, "low": "low",
                 "medium": "medium", "high": "high", "xhigh": None,
                 "max": "max"}


# ---------------------------------------------------------------
#  What to write
# ---------------------------------------------------------------

def key_command(side=None):
    """The !command pi runs to read api_key.txt.

    The path uses forward slashes, which Git Bash reads.
    Single quotes keep spaces and $ literal in sh and Git Bash alike,
    so the only path that cannot be quoted is one containing a quote.
    """
    path = client_config.key_path(side)
    if "'" in path or not path.isprintable():
        raise Refused("pi cannot be pointed at %s: the path contains a"
                      " character the key command cannot quote. Move the"
                      " repo to a plainer path." % path)
    return "!cat '%s'" % path


def which_bash(side):
    """The first bash.exe on side's PATH, as Windows names it, or None."""
    if side.is_here:
        return shutil.which("bash.exe")
    for d in (side.getenv("PATH") or "").split(";"):
        exe = side.path.join(d, "bash.exe") if d.strip() else ""
        if exe and os.path.isfile(side.to_local(exe) or ""):
            return exe
    return None


def windows_shell_note(side=None):
    """Why pi on Windows could not run the key command, or "".

    pi's own order for !commands: Git Bash in Program Files, then the
    first bash.exe on PATH, then cmd. It ignores shellPath here. Other
    bashes (MSYS2, Cygwin) read a C:/ path; WSL's bash.exe and cmd
    cannot.
    """
    side = side or platform.here()
    for var in ("ProgramFiles", "ProgramFiles(x86)"):
        base = side.getenv(var)
        exe = side.path.join(base, "Git", "bin", "bash.exe") if base else ""
        if exe and os.path.isfile(side.to_local(exe) or ""):
            return ""
    fix = (" Install Git for Windows, which pi's bash tool needs too, or"
           " the kiln models will fail to authenticate.")
    bash = which_bash(side)
    if not bash:
        return ("pi has no bash here, so it runs the key command through"
                " cmd, which has no cat." + fix)
    if re.match(r"^[a-z]:\\windows\\(system32|sysnative)\\bash\.exe$",
                bash.replace("/", "\\").lower()):
        return ("pi would run the key command in WSL's bash (%s), which"
                " cannot read %s." % (bash, client_config.key_path(side))
                + fix)
    return ""


def model_entry(m):
    entry = {
        "id": m["alias"],
        "name": m["name"],
        "reasoning": True,
        "thinkingLevelMap": dict(THINKING_LEVELS),
        "input": ["text", "image"] if m["vision"] else ["text"],
        "contextWindow": m["ctx"],
        "maxTokens": plan.output_budget(m["ctx"]),
        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
    }
    if m.get("effort"):
        entry["thinkingLevelMap"] = dict(EFFORT_LEVELS)
        entry["compat"] = dict(EFFORT_COMPAT)
    if m.get("effort_levels"):
        # The template's own levels and no others (Muse Glimmer: low to
        # xhigh; llama-server answers 400 to the rest, and it has no off).
        entry["thinkingLevelMap"] = {
            level: level if level in m["effort_levels"] else None
            for level in THINKING_LEVELS}
    return entry


side_note = windows_shell_note


def provider_block(base_url, local, side=None):
    return {
        "name": "kiln (local llama.cpp)",
        "baseUrl": base_url,
        "api": "openai-completions",
        "apiKey": key_command(side),
        "compat": dict(COMPAT),
        "models": [model_entry(m) for m in local],
    }


# ---------------------------------------------------------------
#  The config file
# ---------------------------------------------------------------

windows_shell_path = platform.windows_shell_path


def agent_dir(side=None):
    """Where pi reads models.json from, worked out the way pi does it,
    so a PI_CODING_AGENT_DIR exported from Git Bash or WSL names the
    same directory here."""
    side = side or platform.here()
    windows = side.env == "windows"
    d = side.getenv("PI_CODING_AGENT_DIR")
    if d:
        if windows:
            d = windows_shell_path(d)
        # pi expands ~ and ~/ only; ~user stays as written.
        if d == "~" or d.startswith("~/") or (windows and d.startswith("~\\")):
            d = side.path.join(side.client(side.home), d[2:])
        return side.local(d)
    return os.path.join(side.home, ".pi", "agent")


def config_path(override, side=None):
    if override:
        return os.path.abspath(os.path.expanduser(override))
    return os.path.join(agent_dir(side), "models.json")


def load_config(path):
    """(config dict, raw text or None when the file does not exist).

    pi strips comments before parsing, so a file may hold them; they do
    not survive the rewrite, which is what the .kiln.bak is for.
    """
    return client_config.load_config(path, {"$schema": SCHEMA, KEY: {}}, KEY)


def settings_path(path):
    """pi keeps its startup model in settings.json, beside models.json."""
    return os.path.join(os.path.dirname(path), "settings.json")


def load_settings(path):
    """(settings dict, raw text or None when the file does not exist)."""
    if not os.path.isfile(path):
        return {}, None
    try:
        with open(path, encoding="utf-8-sig") as fh:
            raw = fh.read()
        doc = json.loads(client_config.strip_jsonc(raw)) if raw.strip() else {}
    except (OSError, ValueError) as e:
        raise Refused("cannot read %s (%s)" % (path, e)) from None
    if not isinstance(doc, dict):
        raise Refused("%s does not hold a JSON object" % path)
    return doc, raw


# ---------------------------------------------------------------
#  One config
# ---------------------------------------------------------------

def put(path, block, alias, notes):
    """Make block the kiln provider in the models.json at path and, if
    alias is being served, the model pi starts on. Returns the backup
    made, if any."""
    doc, raw = load_config(path)
    # "providers": null is as good as absent.
    if doc.get("providers") is None:
        doc["providers"] = {}
    doc["providers"][PROVIDER_ID] = block
    backup = client_config.save_config(path, doc, raw, private=True)
    if alias in [m["id"] for m in block["models"]]:
        settings = settings_path(path)
        try:
            doc, raw = load_settings(settings)
            doc["defaultProvider"] = PROVIDER_ID
            doc["defaultModel"] = alias
            client_config.save_config(settings, doc, raw, private=True)
        except Refused as e:
            notes.append("pi's default model was not changed: %s" % e)
    return backup


def take_out(path, notes):
    """Remove the kiln provider from the models.json at path, and a
    default on it from settings.json. False when there was none."""
    doc, raw = load_config(path)
    providers = doc.get("providers")
    if not isinstance(providers, dict) or PROVIDER_ID not in providers:
        return False
    # "providers" stays, even empty: pi requires it.
    del providers[PROVIDER_ID]
    client_config.save_config(path, doc, raw, private=True)
    settings = settings_path(path)
    try:
        doc, raw = load_settings(settings)
        if doc.get("defaultProvider") == PROVIDER_ID:
            del doc["defaultProvider"]
            doc.pop("defaultModel", None)
            client_config.save_config(settings, doc, raw, private=True)
    except Refused as e:
        notes.append("pi may still start on a kiln model: %s" % e)
    return True


# ---------------------------------------------------------------
#  Commands
# ---------------------------------------------------------------

def follow(side, url, local, alias, notes):
    return client_config.follow_config(sys.modules[__name__], side, url,
                                       local, alias, notes)


# pi reads its models.json afresh, so kiln start has nothing to add.
RESTART = ""


def main(argv=None):
    return client_config.client_main(sys.modules[__name__], argv)


# ---------------------------------------------------------------
#  The feature
# ---------------------------------------------------------------

def board_row(ctx):
    """pi on the TUI's Clients line: whether it is here, wired to kiln,
    and the model it starts on (settings.json)."""
    path = config_path(None)
    doc = client_config.read_or_empty(load_config, path)
    settings = client_config.read_or_empty(load_settings, settings_path(path))
    starts_on = ("%s/%s" % (settings.get("defaultProvider"),
                            settings.get("defaultModel"))
                 if settings.get("defaultProvider")
                 and settings.get("defaultModel") else "")
    return {"label": NAME, "key": "p",
            "here": bool(shutil.which(COMMAND)) or os.path.isdir(agent_dir()),
            "wired": PROVIDER_ID in (doc.get("providers") or {}),
            "starts_on": starts_on}


def diagnose(ctx):
    path = config_path(None)
    doc, _ = load_config(path)
    providers = doc.get(KEY) or {}
    if PROVIDER_ID not in providers:
        return ("skip", "No kiln provider", "") if shutil.which(COMMAND) else None
    block = providers[PROVIDER_ID]
    settings, _ = load_settings(settings_path(path))
    default = "%s/%s" % (settings.get("defaultProvider"), settings.get("defaultModel"))
    models = block.get("models") or []
    ids = [m.get("id") for m in models if isinstance(m, dict) and m.get("id")]
    return client_config.check_provider(
        ctx, COMMAND, block.get("baseUrl"), block.get("apiKey"), key_command(),
        ids, default)


def board_config(front):
    """models.json where the status board looks: PI_CODING_AGENT_DIR as
    written, else ~/.pi/agent, as kiln.sh and kiln.bat found it."""
    d = (os.environ.get("PI_CODING_AGENT_DIR")
         or os.path.join(os.path.expanduser("~"), ".pi", "agent"))
    return os.path.join(d, "models.json")


def next_hint(ctx):
    if client_config.board_unwired(COMMAND, board_config(ctx["front"]),
                                   ctx["front"]):
        return {"verb": COMMAND, "text": "connect pi (installed here)"}
    return None


FEATURE = features.Feature(
    "pi",
    "kiln pi: the same for pi",
    verbs=("pi",), requires=("client_config",),
    board_rows=board_row, next_hint=next_hint, client=True, diagnose=diagnose,
    tui_actions={"pi": (["pi"], "Set up pi")},
    tui_keys=("simple:pi",))


if __name__ == "__main__":
    sys.exit(main())
