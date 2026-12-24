"""Talking to kiln's llama-server: the key it wants, what answers on its
port, and the URL a client on this machine should use to reach it.

KEY_FILE and PORT are read here at call time, by this module and by the
client configs, so a test patches server.KEY_FILE and server.PORT.
"""
import http.client
import json
import ntpath
import socket
import urllib.error
import urllib.request

from kiln.core import platform
from kiln.core.paths import KEY_FILE

# Must match PORT in start.bat and start.sh.
PORT = 8080

PROBE_TIMEOUT = 2
# A key shorter than this is never shown in part: its first six characters
# and last four would be most of it.
SHORT_KEY = 16
# Anything listening on 127.0.0.1 completes the handshake at once, busy or
# not. Windows takes about 2 s to report that nothing is, and asking by
# the machine's name adds about 2 s for each address the name resolves to.
LISTEN_TIMEOUT = 0.3


_DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({})).open


def urlopen(req, timeout):
    """urllib's own sends even 127.0.0.1 to the proxy http_proxy names,
    key and all. kiln's server speaks plain http and is asked directly.
    An https address, given with --url, keeps the proxy it may need."""
    if req.full_url.startswith("https:"):
        return urllib.request.urlopen(req, timeout=timeout)
    return _DIRECT(req, timeout=timeout)


def windows_url():
    """The server as Windows reaches it from beside WSL: 127.0.0.1, which
    WSL forwards to a server inside it, under NAT and mirrored alike."""
    return "http://127.0.0.1:%d/v1" % PORT


def read_key():
    try:
        with open(KEY_FILE, encoding="utf-8-sig") as fh:
            return fh.read().strip()
    except (OSError, ValueError):
        return ""


def get(url, key):
    """(status, body). Status 0 means nothing usable answered."""
    return fetch(url, key)[:2]


def _named(headers):
    # llama-server sets this on every reply, a 401 included, and answers
    # /health without a key: it can say what it is before it is sent one.
    return headers is not None and headers.get("Server") == "llama.cpp"


def fetch(url, key):
    """get's (status, body), and whether the reply names llama-server."""
    req = urllib.request.Request(url)
    if key:
        req.add_header("Authorization", "Bearer " + key)
    try:
        with urlopen(req, timeout=PROBE_TIMEOUT) as r:
            return r.status, r.read(), _named(r.headers)
    except urllib.error.HTTPError as e:
        try:
            return e.code, e.read(), _named(e.headers)
        except (OSError, http.client.HTTPException):
            return e.code, b"", _named(e.headers)
    # HTTPException covers a non-HTTP service on the port, which answers
    # with bytes that are not a status line.
    except (OSError, ValueError, http.client.HTTPException):
        return 0, b"", False


def parse_json(body):
    try:
        return json.loads(body.decode("utf-8", "replace"))
    # RecursionError: brackets nested thousands deep.
    except (ValueError, RecursionError):
        return None


def auth_error(doc):
    """True when a reply is the authentication error an API-key guard sends."""
    err = doc.get("error") if isinstance(doc, dict) else None
    return isinstance(err, dict) and err.get("type") == "authentication_error"


def served_alias(status, doc):
    """The alias in a /v1/models reply, or None when it is not llama-server's."""
    data = doc.get("data") if isinstance(doc, dict) else None
    if status != 200 or not isinstance(data, list):
        return None
    ours = [m for m in data
            if isinstance(m, dict) and m.get("owned_by") == "llamacpp"]
    return str(ours[0].get("id", "")) if ours else None


# Bases where llama-server has identified itself to a bare request: by its
# Server header, or by refusing with its own authentication error. Probes
# there send the key first: a bare /v1/models draws a 401 that llama-server
# logs as "unauthorized: Invalid API Key", which kiln tui showed after
# every start as if a client had the wrong key. A probe that finds
# anything else there, or nothing, forgets the base, and so does forget(),
# so whatever takes the port next is asked bare again. control._KEYED
# does the same for /health.
_AUTHED = set()


def trust(base):
    """Send the key first at base: llama-server has said it is there."""
    _AUTHED.add(base)


def forget(base):
    """Ask base bare again: nothing answers there now."""
    _AUTHED.discard(base)


def probe(base, key, asked=False):
    """What answers at base (ending /v1): None if it is not llama-server,
    else a dict with "auth" and, when authorised, "alias", "ctx", "vision",
    "slots" (how many conversations it runs at once, sharing ctx) and
    "model_file", the name of the weights file it was started with
    ("" when it does not say).

    Checking the response rather than the port is the point: anything can
    be listening on 8080 -- a docker container, another dev server -- and
    writing its address into OpenCode would fail on the first prompt.

    The key is held back until a reply has shown what is listening. Whatever
    else holds the port gets a bare request. A build that guards /v1/models
    answers it with an authentication error, the one reply worth repeating
    with the key -- and from then on the key goes first (see _AUTHED).

    asked says the caller has just asked /health bare itself and trusted
    what answered (control.llama_health), so it is not asked again.
    """
    # /health and /props sit at the root, not under /v1.
    root = base[:-3] if base.endswith("/v1") else base
    if key and not asked and base not in _AUTHED:
        # Builds that answer /health without a key name themselves there,
        # where a bare /v1/models would be refused and logged.
        status, body, named = fetch(root + "/health", "")
        if not status:
            return None
        if named or (status == 401 and auth_error(parse_json(body))):
            trust(base)
    sent = key if key and base in _AUTHED else ""
    status, body = get(base + "/models", sent)
    doc = parse_json(body)
    if status == 401 and auth_error(doc):
        _AUTHED.add(base)
        if not sent:
            status, body = get(base + "/models", key)
            doc = parse_json(body)
        if status == 401 and auth_error(doc):
            return {"auth": False}
    alias = served_alias(status, doc)
    if alias is None:
        _AUTHED.discard(base)
        return None

    # /props needs the key.
    status, body = get(root + "/props", key)
    if status == 401:
        return {"auth": False}
    return model_info(alias, parse_json(body) if status == 200 else None)


def model_info(alias, props):
    """What /props tells us about an authenticated model."""
    info = {"auth": True, "alias": alias, "ctx": 0, "vision": False,
            "slots": 1, "model_file": ""}
    if isinstance(props, dict):
        gen = props.get("default_generation_settings")
        gen = gen if isinstance(gen, dict) else {}
        try:
            info["ctx"] = int(gen.get("n_ctx") or props.get("n_ctx") or 0)
        except (TypeError, ValueError, OverflowError):
            pass
        try:
            info["slots"] = max(1, int(props.get("total_slots") or 1))
        except (TypeError, ValueError, OverflowError):
            pass
        modalities = props.get("modalities")
        if isinstance(modalities, dict):
            info["vision"] = bool(modalities.get("vision"))
        # The path it was given, which says the quant (control.py). Only
        # the name: a Windows server's path has backslashes, and ntpath
        # splits on both.
        path = props.get("model_path")
        if isinstance(path, str):
            info["model_file"] = ntpath.basename(path)
    return info


def occupied(base):
    """Something other than nothing answers at base."""
    return get(base + "/models", "")[0] != 0


def listening(port):
    """Something takes connections on 127.0.0.1:port. A connection only,
    since get cannot tell a refusal from a timeout or a stranger."""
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
        mode = platform.wsl_networking_mode()
        host = platform.wsl_windows_host()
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
    if (env == "wsl" and mode != "mirrored" and host
            and platform.windows_build_only()):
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
