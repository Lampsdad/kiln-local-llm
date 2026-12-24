#!/usr/bin/env python3
"""
Point OpenCode at the local llama-server, so the Qwen builds kiln serves
show up in its model list as "kiln/<alias>".

Writes one provider, "kiln", into OpenCode's GLOBAL config and leaves
every other key in that file alone. Re-running replaces the kiln entry
and nothing else, so it is safe to run after every download.

WHERE OPENCODE LOOKS
--------------------
Every platform, native Windows included: $XDG_CONFIG_HOME/opencode, else
~/.config/opencode (C:\\Users\\<you>\\.config\\opencode on Windows). In that
directory OpenCode writes to the first of opencode.jsonc, opencode.json,
config.json that exists; this picks the same file. OpenCode reads it only
at startup, so a running OpenCode -- the desktop app included -- has to
be restarted to see the change.

THE MODEL BEING SERVED IS THE DEFAULT
------------------------------------
When a server answers, "model" is set to it, so a plain `opencode`
starts on it. After that, `kiln start` keeps this config in step: each
start rewrites the kiln provider and "model" for the model it serves.
See clients.py.

The "model" a connection displaces is kept beside the config, in
<config>.kiln.model, so the config itself holds only keys OpenCode
defines. --remove puts it back while "model" is still a kiln
model; a model picked by hand since then is left as it is. A provider
that enabled_providers or disabled_providers hides is never made the
default.

WSL IS TWO MACHINES
-------------------
OpenCode inside WSL and OpenCode on Windows have separate configs. Run
from WSL, this writes both: the Windows one too, when OpenCode has run
on Windows. Run on Windows, it writes the Windows one only. The URL
differs per side:

    server in WSL,     OpenCode in WSL      127.0.0.1
    server on Windows, OpenCode on Windows  127.0.0.1
    server in WSL,     OpenCode on Windows  127.0.0.1 (WSL forwards it)
    server on Windows, OpenCode in WSL      127.0.0.1 under mirrored
                                            networking; under NAT, the
                                            Windows host's IP, which
                                            changes on every WSL restart

On Windows, anything WSL publishes on 8080 takes 127.0.0.1:8080 from
llama-server, so the machine name is used when 127.0.0.1 is not it.

THE API KEY IS REFERENCED, NOT COPIED
-------------------------------------
apiKey is "{file:<repo>/api_key.txt}", which OpenCode reads at startup.
The credential stays in the one file kiln locks down, and `kiln key
rotate` takes effect in OpenCode on its next launch with no re-run. The
cost: OpenCode refuses to load its config if that file disappears, so
this will not write the reference until the file exists, and it has to
be re-run after moving the repo (or run with --remove first). OpenCode
on Windows reads a key in WSL through \\\\wsl.localhost, written with
forward slashes as //wsl.localhost/<distro>/...

Usage:
    opencode.py                   write the kiln provider
    opencode.py --url URL         use this base URL (ending /v1) as-is
    opencode.py --print           show the provider block, write nothing
    opencode.py --remove          take the kiln provider back out
    opencode.py --config PATH     edit this file instead

--url and --config write this side only.

Exit status is 0 on success and 1 when nothing was written because it
would not have been safe to.
"""

import os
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
NAME = "OpenCode"
COMMAND = "opencode"
KEY = "provider"
WHAT = "OpenCode's config"
CONFIG_HELP = "OpenCode config file to edit"
NO_KEY = ("%s is missing or empty, and OpenCode will not load a"
          " config that references a missing file. Run `kiln key"
          " show` to create it.")
NOT_INSTALLED = ""
CLOSING = (" Restart OpenCode, the desktop app included, to load this.",
           " It starts on %s/%s; /models switches.",
           " Then pick a model with /models, or:",
           "   opencode -m %s/%s")
AFTER_REMOVE = " Restart OpenCode to drop it from the model list."
side_note = None

SCHEMA = "https://opencode.ai/config.json"


def model_entry(name, ctx, vision):
    return {
        "name": name,
        "tool_call": True,
        "reasoning": True,
        "temperature": True,
        "attachment": vision,
        "modalities": {
            "input": ["text", "image"] if vision else ["text"],
            "output": ["text"],
        },
        "limit": {"context": ctx, "output": plan.output_budget(ctx)},
    }


def models_for(local):
    """OpenCode's "models" for what local_models returned."""
    return {m["alias"]: model_entry(m["name"], m["ctx"], m["vision"])
            for m in local}


def key_reference(side=None):
    """The {file:} placeholder for api_key.txt.

    OpenCode substitutes it into the raw file text before parsing, with
    the path cut at the first "}" and taken verbatim -- so the path must
    survive JSON encoding unchanged. Forward slashes keep Windows paths
    unescaped, and a path JSON would still escape cannot be referenced.
    """
    path = client_config.key_path(side)
    if any(c in path for c in '}"\\') or not path.isprintable():
        raise util.Refused("OpenCode cannot reference %s: the path contains a"
                           " character its {file:} syntax does not survive."
                           " Move the repo to a plainer path." % path)
    return "{file:%s}" % path


def provider_block(base_url, local, side=None):
    return {
        "npm": "@ai-sdk/openai-compatible",
        "name": "kiln (local llama.cpp)",
        "options": {
            "baseURL": base_url,
            "apiKey": key_reference(side),
        },
        "models": models_for(local),
    }


# ---------------------------------------------------------------
#  The config file
# ---------------------------------------------------------------

# Highest rank first: OpenCode reads all three and lays them over each
# other, so a setting in one holds whichever file kiln writes to.
CONFIG_NAMES = ("opencode.jsonc", "opencode.json", "config.json")


def config_paths(override, side=None):
    """The global configs OpenCode reads that are there, the one that
    outranks the others first, or the one to make when none is."""
    if override:
        return [util.from_caller(override)]
    side = side or platform.here()
    xdg = side.getenv("XDG_CONFIG_HOME")
    base = side.local(xdg) if xdg else os.path.join(side.home, ".config")
    d = os.path.join(base, "opencode")
    names = [os.path.join(d, name) for name in CONFIG_NAMES]
    return [p for p in names if os.path.isfile(p)] or [names[1]]


def config_path(override, side=None):
    return config_paths(override, side)[0]


def load_config(path):
    """(config dict, raw text or None when the file does not exist)."""
    return client_config.load_config(path, {"$schema": SCHEMA}, KEY)


def provider_lists(path, doc):
    """enabled_providers and disabled_providers as OpenCode ends up with
    them: from doc, the config at path, and the global configs beside it.
    One that cannot be read is left out."""
    here, own = os.path.split(path)
    out = {}
    for name in CONFIG_NAMES if own in CONFIG_NAMES else (own,):
        other = doc if name == own else client_config.read_or_empty(
            load_config, os.path.join(here, name))
        for key in ("enabled_providers", "disabled_providers"):
            if key in other:
                out.setdefault(key, other[key])
    return out


def check_enabled(doc, notes):
    """OpenCode hides providers an allow- or deny-list excludes. True
    when doc, what provider_lists returned, shows the kiln provider."""
    shown = True
    enabled = doc.get("enabled_providers")
    if isinstance(enabled, list) and PROVIDER_ID not in enabled:
        notes.append("Your config sets enabled_providers without \"%s\", so"
                     " OpenCode will hide it. Add \"%s\" to that list."
                     % (PROVIDER_ID, PROVIDER_ID))
        shown = False
    disabled = doc.get("disabled_providers")
    if isinstance(disabled, list) and PROVIDER_ID in disabled:
        notes.append("Your config lists \"%s\" in disabled_providers, so"
                     " OpenCode will hide it. Remove it from that list."
                     % PROVIDER_ID)
        shown = False
    return shown


# Where the config names its default model, and whether that is kiln's.
MODEL_KEYS = ("model",)


def on_kiln(doc):
    return str(doc.get("model")).startswith(PROVIDER_ID + "/")


# ---------------------------------------------------------------
#  One config
# ---------------------------------------------------------------

def put(path, block, alias, notes):
    """Make block the kiln provider in the config at path and, if alias
    is being served, the model OpenCode starts on. Returns the backup
    path and whether the provider is visible."""
    doc, raw = load_config(path)
    if doc.get("provider") is None:
        doc["provider"] = {}
    doc["provider"][PROVIDER_ID] = block
    visible = check_enabled(provider_lists(path, doc), notes)
    if not visible:
        # OpenCode would start on a model it does not list.
        if client_config.give_back(path, doc, MODEL_KEYS, on_kiln, notes):
            notes.append("OpenCode's default model was moved back off kiln"
                         " while kiln is hidden.")
        elif alias in block["models"]:
            notes.append("%s/%s was not made OpenCode's default model, as"
                         " OpenCode would not list it." % (PROVIDER_ID, alias))
    elif alias in block["models"]:
        if not on_kiln(doc):
            # Kept before the config is written, so a kiln model is
            # never the default without what it replaced on record.
            client_config.keep_displaced(path, doc, MODEL_KEYS)
        doc["model"] = "%s/%s" % (PROVIDER_ID, alias)
    return client_config.save_config(path, doc, raw), visible


def take_out(path, notes):
    """Remove the kiln provider from the config at path and, while a kiln
    model is the default, put back the "model" it displaced. False when
    there was no kiln provider."""
    doc, raw = load_config(path)
    providers = doc.get("provider")
    if not isinstance(providers, dict) or PROVIDER_ID not in providers:
        return False
    del providers[PROVIDER_ID]
    if not providers:
        del doc["provider"]
    if client_config.give_back(path, doc, MODEL_KEYS, on_kiln, notes):
        notes.append("OpenCode starts on %s again." % doc["model"]
                     if "model" in doc else
                     "OpenCode's default model is unset again.")
    client_config.save_config(path, doc, raw)
    client_config.forget_displaced(path, MODEL_KEYS, notes)
    return True


# ---------------------------------------------------------------
#  Commands
# ---------------------------------------------------------------

def follow(side, url, local, alias, notes):
    return client_config.follow_config(sys.modules[__name__], side, url,
                                       local, alias, notes)


# What kiln start says once it has moved OpenCode (clients.py).
RESTART = "Restart OpenCode to load it."


def main(argv=None):
    return client_config.client_main(sys.modules[__name__], argv)


# ---------------------------------------------------------------
#  The feature
# ---------------------------------------------------------------

def board_row(ctx):
    """OpenCode on the TUI's Clients line: whether it is here, wired to
    kiln, and the model it starts on."""
    paths = config_paths(None)
    docs = [client_config.read_or_empty(load_config, p) for p in paths]
    return {"label": NAME, "key": "o",
            "here": bool(shutil.which(COMMAND)) or os.path.isfile(paths[0]),
            "wired": any(PROVIDER_ID in (d.get("provider") or {})
                         for d in docs),
            "starts_on": next((d["model"] for d in docs if d.get("model")),
                              "")}


def diagnose(ctx):
    path = client_config.wired_path(sys.modules[__name__]) or config_path(None)
    doc, _ = load_config(path)
    providers = doc.get(KEY) or {}
    if PROVIDER_ID not in providers:
        return ("skip", "No kiln provider", "") if shutil.which(COMMAND) else None
    notes = []
    check_enabled(provider_lists(path, doc), notes)
    if notes:
        return "warn", "Provider hidden", "Check enabled_providers and disabled_providers"
    block = providers[PROVIDER_ID]
    options = block.get("options") or {}
    models = block.get("models")
    return client_config.check_provider(
        ctx, COMMAND, options.get("baseURL"), options.get("apiKey"),
        key_reference(), models if isinstance(models, dict) else {}, doc.get("model"))


def next_hint(ctx):
    return client_config.next_hint(sys.modules[__name__], ctx["front"])


FEATURE = features.Feature(
    "opencode",
    "kiln opencode: list the local models in OpenCode; each start moves it "
    "to the model served",
    verbs=("opencode",), requires=("client_config",),
    board_rows=board_row, next_hint=next_hint, client=True, diagnose=diagnose,
    tui_actions={"opencode": (["opencode"], "Set up OpenCode")},
    tui_keys=("simple:opencode",))


if __name__ == "__main__":
    sys.exit(main())
