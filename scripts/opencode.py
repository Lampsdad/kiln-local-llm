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

import argparse
import http.client
import json
import ntpath
import os
import re
import shutil
import socket
import stat
import subprocess
import sys
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
# Importing hardware.py would otherwise leave __pycache__ in the checkout.
sys.dont_write_bytecode = True
import hardware  # noqa: E402  (the registry and the sizing arithmetic)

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

# Must match PORT in start.bat and start.sh.
PORT = 8080
KEY_FILE = os.path.join(ROOT, "api_key.txt")
MODELS_DIR = os.path.join(ROOT, "models")
SCHEMA = "https://opencode.ai/config.json"

# Used only when neither the GPU nor a running server can say what the
# window is. Too large is the failure that matters: OpenCode compacts
# against this number, and a prompt past the real window is a hard error
# from llama-server rather than a slow answer.
FALLBACK_CTX = 32768

# Qwen's published output budget for most tasks.
MAX_OUTPUT = 32768

PROBE_TIMEOUT = 2
# Anything listening on 127.0.0.1 completes the handshake at once, busy or
# not. Windows takes about 2 s to report that nothing is, and asking by
# the machine's name adds about 2 s for each address the name resolves to.
LISTEN_TIMEOUT = 0.3


class Refused(Exception):
    """Writing would leave OpenCode worse off than not writing."""


# ---------------------------------------------------------------
#  Where we are
# ---------------------------------------------------------------

def environment():
    if os.name == "nt":
        return "windows"
    if sys.platform == "darwin":
        return "mac"
    try:
        with open("/proc/sys/kernel/osrelease") as fh:
            if "microsoft" in fh.read().lower():
                return "wsl"
    except OSError:
        pass
    return "linux"


def wsl_networking_mode():
    """"nat", "mirrored", or "" when WSL is too old to say."""
    try:
        out = subprocess.run(["wslinfo", "--networking-mode"],
                             capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return ""
    return out.stdout.strip().lower() if out.returncode == 0 else ""


def wsl_windows_host():
    """The Windows host as seen from WSL under NAT: the default gateway."""
    try:
        with open("/proc/net/route") as fh:
            next(fh)
            for line in fh:
                f = line.split()
                if len(f) > 2 and f[1] == "00000000":
                    gw = bytes.fromhex(f[2])[::-1]
                    return ".".join(str(b) for b in gw)
    except (OSError, ValueError, StopIteration):
        pass
    return ""


def windows_build_only():
    """True when llama-bin holds the Windows binary and not a Unix one,
    i.e. `kiln start` runs on the Windows side of this checkout."""
    bindir = os.path.join(ROOT, "llama-bin")
    return (os.path.isfile(os.path.join(bindir, "llama-server.exe"))
            and not os.path.isfile(os.path.join(bindir, "llama-server")))


# ---------------------------------------------------------------
#  Each side of a WSL machine
# ---------------------------------------------------------------

LABELS = {"windows": "Windows", "wsl": "WSL", "linux": "Linux",
          "mac": "macOS"}


class Side:
    """Where a client program runs: this machine or, from WSL, the
    Windows it runs inside. Its configs are found through its own home
    folder and environment, and it has its own name for api_key.txt."""

    def __init__(self, env, home, getenv, to_local, to_client, pathmod,
                 is_here=False):
        self.env = env              # "windows", "wsl", "linux" or "mac"
        self.is_here = is_here      # the machine this process runs on
        self.label = LABELS[env]
        self.home = home            # its home folder, as this process opens it
        self.getenv = getenv        # one of its environment variables, or None
        self.to_local = to_local    # its name for a path -> one opened here
        self.to_client = to_client  # a path opened here -> its name for it
        self.path = pathmod         # os.path, or ntpath for Windows from WSL

    def local(self, path):
        out = self.to_local(path)
        if not out:
            raise Refused("cannot reach %s from here" % path)
        return out

    def client(self, path):
        out = self.to_client(path)
        if not out:
            raise Refused("%s has no name for %s" % (self.label, path))
        return out


def here():
    return Side(environment(), os.path.expanduser("~"), os.environ.get,
                os.path.abspath, os.path.abspath, os.path, is_here=True)


def wslpath(flag, path):
    """`wslpath -u` (to WSL) or `-w` (to Windows) of path, or ""."""
    try:
        out = subprocess.run(["wslpath", flag, path], capture_output=True,
                             text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return ""
    return out.stdout.strip() if out.returncode == 0 else ""


def windows_shell_path(p, wsl_only=False):
    """pi's reading of a Git Bash, Cygwin or WSL path on Windows: /c/x,
    /cygdrive/c/x and /mnt/c/x all mean C:\\x."""
    pattern = (r"^/mnt/([a-zA-Z])/(.*)$" if wsl_only
               else r"^/(?:mnt/|cygdrive/)?([a-zA-Z])(?:/(.*))?$")
    m = re.match(pattern, p)
    if not m or (not wsl_only and "\\" in p):
        return p
    return "%s:\\%s" % (m.group(1).upper(), (m.group(2) or "").replace("/", "\\"))


def windows_environ():
    """Windows' environment variables, read from WSL, by upper-case
    name; {} when Windows cannot be asked."""
    try:
        # /u: UTF-16 out, so a user name outside the console's code page
        # survives. From /mnt/c: cmd.exe warns about, and then ignores, a
        # Linux working directory.
        out = subprocess.run(["cmd.exe", "/d", "/u", "/c", "set"],
                             cwd="/mnt/c", stdin=subprocess.DEVNULL,
                             capture_output=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return {}
    if out.returncode != 0:
        return {}
    env = {}
    for line in out.stdout.decode("utf-16-le", "replace").splitlines():
        name, sep, value = line.partition("=")
        if sep and name:
            env[name.upper()] = value
    return env


def windows_side():
    """From WSL, the Windows it runs inside, or None if out of reach."""
    env = windows_environ()
    home = wslpath("-u", env["USERPROFILE"]) if env.get("USERPROFILE") else ""
    if not home or not os.path.isdir(home):
        return None
    return Side("windows", home, lambda name: env.get(name.upper()),
                lambda p: wslpath("-u", p), lambda p: wslpath("-w", p),
                ntpath)


def sides():
    """Every side a client may run on: this one and, from WSL, Windows."""
    out = [here()]
    if environment() == "wsl":
        win = windows_side()
        if win:
            out.append(win)
    return out


def windows_url():
    """The server as Windows reaches it from beside WSL: 127.0.0.1, which
    WSL forwards to a server inside it, under NAT and mirrored alike."""
    return "http://127.0.0.1:%d/v1" % PORT


# ---------------------------------------------------------------
#  Talking to the server
# ---------------------------------------------------------------

def read_key():
    try:
        with open(KEY_FILE, encoding="utf-8-sig") as fh:
            return fh.read().strip()
    except (OSError, ValueError):
        return ""


def _get(url, key):
    """(status, body). Status 0 means nothing usable answered."""
    req = urllib.request.Request(url)
    if key:
        req.add_header("Authorization", "Bearer " + key)
    try:
        with urllib.request.urlopen(req, timeout=PROBE_TIMEOUT) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        try:
            return e.code, e.read()
        except (OSError, http.client.HTTPException):
            return e.code, b""
    # HTTPException covers a non-HTTP service on the port, which answers
    # with bytes that are not a status line.
    except (OSError, ValueError, http.client.HTTPException):
        return 0, b""


def _json(body):
    try:
        return json.loads(body.decode("utf-8", "replace"))
    except ValueError:
        return None


def _auth_error(doc):
    """True when a reply is the authentication error an API-key guard sends."""
    err = doc.get("error") if isinstance(doc, dict) else None
    return isinstance(err, dict) and err.get("type") == "authentication_error"


def _served_alias(status, doc):
    """The alias in a /v1/models reply, or None when it is not llama-server's."""
    data = doc.get("data") if isinstance(doc, dict) else None
    if status != 200 or not isinstance(data, list):
        return None
    ours = [m for m in data
            if isinstance(m, dict) and m.get("owned_by") == "llamacpp"]
    return str(ours[0].get("id", "")) if ours else None


# Bases where llama-server has refused a bare /v1/models with its own
# authentication error, so it is known to be there and to want the key.
# Later probes send the key first: asking bare every time drew a 401 that
# llama-server logs as "unauthorized: Invalid API Key", once per kiln tui
# poll. A probe that finds anything else there, or nothing, forgets the
# base, and so does forget(), so whatever takes the port next is asked
# bare again. control._KEYED does the same for /health.
_AUTHED = set()


def forget(base):
    """Ask base bare again: nothing answers there now."""
    _AUTHED.discard(base)


def probe(base, key):
    """What answers at base (ending /v1): None if it is not llama-server,
    else a dict with "auth" and, when authorised, "alias", "ctx", "vision".

    Checking the response rather than the port is the point: anything can
    be listening on 8080 -- a docker container, another dev server -- and
    writing its address into OpenCode would fail on the first prompt.

    The key is held back until a reply has shown what is listening. Whatever
    else holds the port gets a bare request. A build that guards /v1/models
    answers it with an authentication error, the one reply worth repeating
    with the key -- and from then on the key goes first (see _AUTHED).
    """
    sent = key if key and base in _AUTHED else ""
    status, body = _get(base + "/models", sent)
    doc = _json(body)
    if status == 401 and _auth_error(doc):
        _AUTHED.add(base)
        if not sent:
            status, body = _get(base + "/models", key)
            doc = _json(body)
        if status == 401 and _auth_error(doc):
            return {"auth": False}
    alias = _served_alias(status, doc)
    if alias is None:
        _AUTHED.discard(base)
        return None

    # /props sits at the root, not under /v1, and needs the key.
    root = base[:-3] if base.endswith("/v1") else base
    status, body = _get(root + "/props", key)
    if status == 401:
        return {"auth": False}
    info = {"auth": True, "alias": alias, "ctx": 0, "vision": False}
    props = _json(body) if status == 200 else None
    if isinstance(props, dict):
        gen = props.get("default_generation_settings")
        gen = gen if isinstance(gen, dict) else {}
        try:
            info["ctx"] = int(gen.get("n_ctx") or props.get("n_ctx") or 0)
        except (TypeError, ValueError):
            pass
        modalities = props.get("modalities")
        if isinstance(modalities, dict):
            info["vision"] = bool(modalities.get("vision"))
    return info


def occupied(base):
    """Something other than nothing answers at base."""
    return _get(base + "/models", "")[0] != 0


def listening(port):
    """Something takes connections on 127.0.0.1:port. A connection only,
    since _get cannot tell a refusal from a timeout or a stranger."""
    try:
        socket.create_connection(("127.0.0.1", port), LISTEN_TIMEOUT).close()
    except OSError:
        return False
    return True


def choose_url(env, key, notes, client="OpenCode"):
    """(base URL, live server info or None). client names the program
    being configured, for the notes."""
    local = "http://127.0.0.1:%d/v1" % PORT
    by_name = "http://%s:%d/v1" % (socket.gethostname(), PORT)
    if env == "windows" and not listening(PORT):
        # kiln's server binds 0.0.0.0, which includes 127.0.0.1, so it
        # is not running. Asking below anyway took Windows 16 s.
        return local, None
    candidates = [local]
    mode = host = ""
    if env == "windows":
        # WSL forwards anything listening in WSL on 8080 -- a docker
        # container, say -- to Windows' 127.0.0.1:8080, which outranks
        # llama-server's 0.0.0.0:8080. The machine name resolves to the
        # real interfaces and still reaches llama-server.
        candidates.append(by_name)
    if env == "wsl":
        mode = wsl_networking_mode()
        host = wsl_windows_host()
        if mode != "mirrored" and host:
            candidates.append("http://%s:%d/v1" % (host, PORT))

    for url in candidates:
        info = probe(url, key)
        if info is None:
            continue
        if env == "wsl" and url != local:
            notes.append(_nat_warning(host, client))
        if env == "windows" and url != local:
            notes.append(_shadowed_warning(client))
        return url, info

    # Nothing running. Configure for where it WILL run.
    if env == "wsl" and mode != "mirrored" and host and windows_build_only():
        notes.append("No server is running. This checkout holds the Windows"
                     " build of llama.cpp, so the URL assumes `kiln start`"
                     " on Windows.")
        notes.append(_nat_warning(host, client))
        return "http://%s:%d/v1" % (host, PORT), None
    if env == "windows" and occupied(local):
        notes.append(_shadowed_warning(client))
        return by_name, None
    return local, None


def _nat_warning(host, client):
    return ("WSL is in NAT mode, so %s reaches Windows at %s. That"
            " address changes whenever WSL restarts, and Windows Firewall"
            " may block it. Either re-run this after a restart, or set"
            " networkingMode=mirrored under [wsl2] in %%USERPROFILE%%"
            "\\.wslconfig, run `wsl --shutdown`, and re-run this to switch"
            " to 127.0.0.1." % (client, host))


def _shadowed_warning(client):
    return ("127.0.0.1:%d is answered by another program, not llama-server"
            " -- usually a WSL or Docker port forward -- so %s uses"
            " this machine's name instead. The Cloudflare tunnel forwards to"
            " localhost:%d and reaches that other program too; move it off"
            " port %d for the tunnel to work." % (PORT, client, PORT, PORT))


# ---------------------------------------------------------------
#  What to list
# ---------------------------------------------------------------

def _first(names):
    for n in names:
        p = os.path.join(MODELS_DIR, n)
        if os.path.isfile(p):
            return p
    return ""


def on_disk(fam_id):
    """(weights, MTP head, vision projector) exactly as lib_select.sh and
    start.bat pick them, or None when the family is not downloaded."""
    fam = hardware.MODELS[fam_id]
    quant = hardware.on_disk(fam_id, MODELS_DIR)
    if not quant:
        return None
    weights = os.path.join(MODELS_DIR, hardware.weights_file(fam, quant))
    mtp = _first(h.local for h in fam["mtp_heads"].values())
    mm = _first(p.local for p in fam["mmproj"].values())
    return weights, mtp, mm


def planned_ctx(fam_id, files, vram):
    """The window `kiln start` would open for these files on this card."""
    if not vram:
        return 0
    fam = hardware.MODELS[fam_id]

    def size(path):
        try:
            return hardware.mib(os.path.getsize(path)) if path else 0
        except OSError:
            return 0

    weights, mtp, mm = files
    try:
        on_gpu = hardware.gpu_mib(fam, hardware.quant_of(fam, weights),
                                  hardware.weights_bytes(weights))
    except OSError:
        on_gpu = 0
    return hardware.fam_context(fam, vram, on_gpu, size(mtp), size(mm))


def output_budget(ctx):
    """Tokens a reply may use: Qwen's budget, but never so much of the
    window that a long prompt has no room left."""
    return min(MAX_OUTPUT, ctx // 4)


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
        "limit": {"context": ctx, "output": output_budget(ctx)},
    }


def local_models(live, notes, exact=False):
    """What to list, for any client: dicts of alias, name, ctx and
    vision, one per downloaded build, plus whatever is serving. exact
    lists the served build at the window it opened, for a caller that
    writes it again on every start."""
    vram = hardware.detect_gpu()[0]
    models = []
    guessed = False

    fams = [f for f in hardware.MODELS if on_disk(f)]
    live_alias = live.get("alias", "") if live else ""
    by_alias = {m["alias"]: f for f, m in hardware.MODELS.items()}
    if live_alias in by_alias and by_alias[live_alias] not in fams:
        fams.append(by_alias[live_alias])
    if not fams:
        rec = hardware.recommend(vram) if vram else None
        fams = [rec["family"] if rec else "base"]
        notes.append("No weights downloaded yet. Listed %s, which is what"
                     " `kiln get` would fetch for this GPU."
                     % hardware.MODELS[fams[0]]["label"])

    for fam_id in fams:
        fam = hardware.MODELS[fam_id]
        files = on_disk(fam_id)
        ctx = planned_ctx(fam_id, files, vram) if files else 0
        vision = bool(files and files[2])
        if live_alias == fam["alias"] and live.get("ctx"):
            # The running window can be larger than the planned one
            # (start --no-mtp), and the client keeps whichever is
            # written here across restarts -- so take the smaller,
            # unless the next start will write it again.
            ctx = (live["ctx"] if exact or not ctx
                   else min(ctx, live["ctx"]))
            vision = vision or live.get("vision", False)
        if not ctx:
            ctx = FALLBACK_CTX
            guessed = True
        name = fam["label"] + " (local)"
        if fam.get("third_party"):
            name = fam["label"] + " (local, third-party)"
        # effort: the build takes reasoning_effort (Inkling), not Qwen's
        # enable_thinking switch, so a client's levels must be sent as that.
        models.append({"alias": fam["alias"], "name": name, "ctx": ctx,
                       "vision": vision, "effort": bool(fam.get("effort"))})

    # Someone serving an alias the registry does not know.
    if (live_alias and live.get("ctx")
            and live_alias not in [m["alias"] for m in models]):
        models.append({"alias": live_alias, "name": live_alias + " (local)",
                       "ctx": live["ctx"],
                       "vision": live.get("vision", False), "effort": False})

    if guessed:
        notes.append("Could not read the GPU, so context is set to %dK. Start"
                     " the server and re-run this to use the real window."
                     % (FALLBACK_CTX // 1024))
    return models


def models_for(local):
    """OpenCode's "models" for what local_models returned."""
    return {m["alias"]: model_entry(m["name"], m["ctx"], m["vision"])
            for m in local}


def served_alias(live):
    """The model a server that took the key is serving, or ""."""
    return live.get("alias", "") if live and live.get("auth") else ""


def key_path(side=None):
    """api_key.txt as side's programs name it, with forward slashes:
    Windows programs take them, and JSON leaves them alone. From WSL,
    Windows names a file in WSL //wsl.localhost/<distro>/..."""
    side = side or here()
    return side.client(os.path.abspath(KEY_FILE)).replace("\\", "/")


def key_reference(side=None):
    """The {file:} placeholder for api_key.txt.

    OpenCode substitutes it into the raw file text before parsing, with
    the path cut at the first "}" and taken verbatim -- so the path must
    survive JSON encoding unchanged. Forward slashes keep Windows paths
    unescaped, and a path JSON would still escape cannot be referenced.
    """
    path = key_path(side)
    if any(c in path for c in '}"\\') or not path.isprintable():
        raise Refused("OpenCode cannot reference %s: the path contains a"
                      " character its {file:} syntax does not survive. Move"
                      " the repo to a plainer path." % path)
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


def check_url(url):
    url = url.strip().rstrip("/")
    if not url.lower().startswith(("http://", "https://")):
        raise Refused("--url must start with http:// or https:// (got %r)"
                      % url)
    return url


# ---------------------------------------------------------------
#  The config file
# ---------------------------------------------------------------

def config_path(override, side=None):
    if override:
        return os.path.abspath(os.path.expanduser(override))
    side = side or here()
    xdg = side.getenv("XDG_CONFIG_HOME")
    base = side.local(xdg) if xdg else os.path.join(side.home, ".config")
    d = os.path.join(base, "opencode")
    for name in ("opencode.jsonc", "opencode.json", "config.json"):
        if os.path.isfile(os.path.join(d, name)):
            return os.path.join(d, name)
    return os.path.join(d, "opencode.json")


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


def load_config(path, fresh=None, key=KEY):
    """(config dict, raw text or None when the file does not exist)."""
    if fresh is None:
        fresh = {"$schema": SCHEMA}
    if not os.path.isfile(path):
        if os.path.exists(path):
            raise Refused("%s exists but is not a file" % path)
        return fresh, None
    try:
        with open(path, encoding="utf-8-sig") as fh:
            raw = fh.read()
    except (OSError, ValueError) as e:
        raise Refused("cannot read %s (%s)" % (path, e)) from None
    if not raw.strip():
        return fresh, raw
    try:
        doc = json.loads(strip_jsonc(raw))
    except ValueError as e:
        raise Refused("cannot parse %s (%s). Fix it, or point --config at"
                      " another file." % (path, e)) from None
    if not isinstance(doc, dict):
        raise Refused("%s does not hold a JSON object" % path)
    providers = doc.get(key)
    if providers is not None and not isinstance(providers, dict):
        raise Refused("\"%s\" in %s is not an object; kiln will not"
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


def save_config(path, doc, raw, private=False):
    """Write doc to path, atomically. Returns the backup made, if any.

    private creates missing directories 0700 and a new file 0600, as pi
    does for its agent directory. OpenCode's are left to the umask.
    """
    text = json.dumps(doc, indent=2, ensure_ascii=False) + "\n"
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
        # Comments do not survive a JSON round-trip. The backup keeps the
        # file as it was before kiln first touched it, so later runs must
        # not overwrite it with kiln's own output.
        if raw is not None and not os.path.exists(real + ".kiln.bak"):
            backup = real + ".kiln.bak"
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
        raise Refused("cannot write %s (%s)" % (path, e)) from None
    return backup


def check_enabled(doc, notes):
    """OpenCode hides providers an allow- or deny-list excludes."""
    enabled = doc.get("enabled_providers")
    if isinstance(enabled, list) and PROVIDER_ID not in enabled:
        notes.append("This config sets enabled_providers without \"%s\", so"
                     " OpenCode will hide it. Add \"%s\" to that list."
                     % (PROVIDER_ID, PROVIDER_ID))
    disabled = doc.get("disabled_providers")
    if isinstance(disabled, list) and PROVIDER_ID in disabled:
        notes.append("This config lists \"%s\" in disabled_providers, so"
                     " OpenCode will hide it. Remove it from that list."
                     % PROVIDER_ID)


# ---------------------------------------------------------------
#  One config
# ---------------------------------------------------------------

def put(path, block, alias, notes):
    """Make block the kiln provider in the config at path and, if alias
    is being served, the model OpenCode starts on. Returns the backup
    made, if any."""
    doc, raw = load_config(path)
    if doc.get("provider") is None:
        doc["provider"] = {}
    doc["provider"][PROVIDER_ID] = block
    if alias in block["models"]:
        doc["model"] = "%s/%s" % (PROVIDER_ID, alias)
    check_enabled(doc, notes)
    return save_config(path, doc, raw)


def take_out(path, notes=None):
    """Remove the kiln provider, and a "model" on it, from the config at
    path. False when there was no kiln provider."""
    doc, raw = load_config(path)
    providers = doc.get("provider")
    if not isinstance(providers, dict) or PROVIDER_ID not in providers:
        return False
    del providers[PROVIDER_ID]
    if not providers:
        del doc["provider"]
    model = doc.get("model")
    if isinstance(model, str) and model.startswith(PROVIDER_ID + "/"):
        del doc["model"]
    save_config(path, doc, raw)
    return True


def follow_config(cli, side, url, local, alias, notes):
    """What kiln start does on side: rewrite the kiln provider for the
    server now running, and start the client on alias. A config with no
    kiln provider is left alone. Returns the path written, or ""."""
    path = cli.config_path(None, side)
    if cli.PROVIDER_ID not in (cli.load_config(path)[0].get(cli.KEY) or {}):
        return ""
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
    for side in sides()[1:]:
        try:
            path = cli.config_path(None, side)
            if not os.path.isdir(os.path.dirname(path)):
                continue
            fn(side, path)
        except Refused as e:
            print("kiln: %s" % e, file=sys.stderr)
            print("kiln: %s on %s was not changed." % (cli.WHAT, side.label),
                  file=sys.stderr)
            status = 1
    return status


# ---------------------------------------------------------------
#  Commands
# ---------------------------------------------------------------

def remove_from(cli, side, path):
    notes = []
    if cli.take_out(path, notes):
        print("\n Removed the kiln provider from %s" % shown(side, path))
        for n in notes:
            print(" note: " + n)
        if cli.AFTER_REMOVE:
            print(cli.AFTER_REMOVE)
        print()
    else:
        print("\n %s has no kiln provider in %s\n"
              % (cli.NAME, shown(side, path)))


def cmd_remove(cli, override):
    side = here()
    remove_from(cli, side, cli.config_path(override, side))
    return 0 if override else also(cli, lambda s, p: remove_from(cli, s, p))


def write_to(cli, side, path, url, live, local, notes):
    block = cli.provider_block(url, local, side)
    alias = served_alias(live)
    backup = cli.put(path, block, alias, notes)
    if cli.side_note and side.env == "windows":
        note = cli.side_note(side)
        if note:
            notes.append(note)
    report(cli, side, path, url, live, local, backup, alias, notes)


def cmd_write(cli, override, url, dry):
    side = here()
    notes = []

    key = read_key()
    if not key and not dry:
        raise Refused(cli.NO_KEY % KEY_FILE)

    pinned = bool(url)
    if url:
        url = check_url(url)
        live = probe(url, key)
        if not url.endswith("/v1"):
            notes.append("%s does not end in /v1; llama-server serves the"
                         " OpenAI API under /v1." % url)
    else:
        url, live = choose_url(side.env, key, notes, client=cli.NAME)
    if live and not live["auth"]:
        notes.append("llama-server at %s rejected api_key.txt. Restart it"
                     " so it loads the current key." % url)

    local = local_models(live, notes)
    if dry:
        block = cli.provider_block(url, local, side)
        print(json.dumps({cli.KEY: {cli.PROVIDER_ID: block}}, indent=2))
        return 0

    if cli.NOT_INSTALLED and not shutil.which(cli.COMMAND):
        notes.append(cli.NOT_INSTALLED)
    write_to(cli, side, cli.config_path(override, side), url, live, local, notes)
    status = 0
    if not (override or pinned):
        status = also(cli, lambda s, p: write_to(cli, s, p, windows_url(),
                                                live, local, []))
    closing(cli, local, served_alias(live))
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


def utf8_stdout():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass


def client_main(cli, argv):
    utf8_stdout()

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
    except Refused as e:
        print("kiln: %s" % e, file=sys.stderr)
        print("kiln: %s was not changed." % cli.WHAT, file=sys.stderr)
        return 1


def follow(side, url, local, alias, notes):
    return follow_config(sys.modules[__name__], side, url, local, alias, notes)


def main(argv=None):
    return client_main(sys.modules[__name__], argv)


if __name__ == "__main__":
    sys.exit(main())
