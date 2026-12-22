"""kiln's Cloudflare quick tunnel: the public URL Cursor reaches the
model through.

Until the server launch moves into Python, the shell opens and closes
the tunnel: scripts/unix/lib_tunnel.sh and the tunnel block in start.sh,
the one in scripts/windows/start.bat, and kiln_tunnel.ps1. The start
scripts run it between `hooks ready` and `hooks ready URL`, at
features.TUNNEL_ORDER. This module holds what kiln tui reads about it:
whether cloudflared is installed, the address the running tunnel was
given, and why the last start got none.

Turned off (`kiln disable tunnel`), kiln start opens no tunnel, as
KILN_NO_TUNNEL=1 does, and says so. The status board drops its
cloudflared and tunnel rows, and kiln tui its Tunnel rows and the l and
t keys. A tunnel that is up is closed as it is turned off: kiln.sh and
kiln.bat do that, the way they do for kiln stop, which still stops one
left running from before.
"""
import os
import re
import shutil

from kiln.core import control, features
from kiln.core.paths import ROOT

# What the board checks on Windows, and the only place start.bat looks.
CF_EXE_WINDOWS = r"C:\Program Files (x86)\cloudflared\cloudflared.exe"
CF_LOGS = ("cloudflared-err.log", "cloudflared.log")
# Why the last start got no tunnel, in words; each start clears it.
TUNNEL_ERROR = os.path.join(ROOT, ".kiln", "tunnel-error")
# Not api.trycloudflare.com: cloudflared names that when it could not
# reach it to ask for a tunnel.
TUNNEL = re.compile(r"https://(?!api\.)[-a-z0-9]+(?:\.[-a-z0-9]+)*"
                    r"\.trycloudflare\.com", re.I)


def installed(plat):
    if plat == "windows":
        return os.path.isfile(CF_EXE_WINDOWS)
    return shutil.which("cloudflared") is not None


def log_url(name):
    """(the last quick-tunnel address in cloudflared's log NAME, or "",
    and when the log was written)."""
    path = os.path.join(ROOT, name)
    try:
        mtime = os.path.getmtime(path)
        with open(path, encoding="utf-8", errors="replace") as fh:
            hits = TUNNEL.findall(fh.read())
    except OSError:
        return "", -1.0
    return (hits or [""])[-1], mtime


def tunnel_url():
    """The newest quick-tunnel address any cloudflared log mentions."""
    return max((log_url(name) for name in CF_LOGS),
               key=lambda found: (bool(found[0]), found[1]))[0]


def slow_facts():
    return {"installed": installed(control.platform_id())}


def board_row(ctx):
    """The tunnel for the TUI's Server panel. ctx: state, the server's;
    running, whether kiln's cloudflared is up."""
    out = {"url": "", "error": ""}
    # Only meaningful while both halves are up: a log outlives the
    # tunnel it describes.
    if ctx.get("state") in ("ready", "loading") and ctx.get("running"):
        url = tunnel_url()
        out["url"] = url + "/v1" if url else ""
    if ctx.get("state") == "stopped" and ctx.get("running"):
        out["error"] = "still open with no server behind it (kiln stop)"
    if ctx.get("state") == "ready" and not out["url"]:
        try:
            with open(TUNNEL_ERROR, encoding="utf-8", errors="replace") as fh:
                out["error"] = fh.read().strip()
        except OSError:
            pass
    return out


def diagnose(ctx):
    tunnel = ctx["tunnel"]
    if tunnel.get("error"):
        return ("warn", "Quick tunnel failed",
                "If you need Cursor, retry kiln start when idle")
    if tunnel.get("url"):
        return "ok", "Local process has a URL, public route untested", ""
    return "skip", "No active quick tunnel", ""


FEATURE = features.Feature(
    "tunnel",
    "a public Cloudflare quick tunnel to the server, for Cursor",
    board_rows=board_row, slow_facts=slow_facts, diagnose=diagnose,
    tui_keys=("toggle_local", "copy:tunnel"))
