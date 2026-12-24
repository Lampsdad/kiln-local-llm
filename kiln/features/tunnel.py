"""kiln's Cloudflare quick tunnel: the public URL Cursor reaches the
model through.

Until the server launch moves into Python, the shell opens and closes
the tunnel: scripts/unix/lib_tunnel.sh and the tunnel block in start.sh,
the one in scripts/windows/start.bat, and kiln_tunnel.ps1. The start
scripts run it between `hooks ready` and `hooks ready URL`, at
features.TUNNEL_ORDER. This module holds what kiln tui reads about it:
whether cloudflared is installed, the address the running tunnel was
given, and why the last start got none.

It also closes the tunnel once the server behind it has gone by itself: a
crash, or Ctrl+C in a window whose tunnel is in another. Nothing else
watches a server that kiln switch loaded, or any server on Windows, where
start.bat ends once the model is up. on_ready, the hook that runs when a
tunnel is up, leaves a small process behind that waits for the server to
end (watch). Where start.sh is still there it is quicker, and says so.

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
import subprocess
import sys
import time

from kiln.core import control, features, util
from kiln.core.paths import ENTRY, ROOT

# Where kiln setup puts it on Windows. start.bat looks on PATH too.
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
        return os.path.isfile(CF_EXE_WINDOWS) or shutil.which("cloudflared") is not None
    # Setup on Linux puts it in ~/.local/bin, which start.sh adds to PATH.
    # The user's own PATH may not have it before the next login.
    return (shutil.which("cloudflared") is not None or plat == "linux" and
            os.access(os.path.expanduser("~/.local/bin/cloudflared"), os.X_OK))


def log_url(name):
    """(the first quick-tunnel address in cloudflared's log NAME, or "",
    and when the log was written).

    The first: every tunnel starts a new log, and cloudflared names its
    address there before it takes a request. Later it logs the URL of each
    request that fails, and whoever sent that chose what the URL says."""
    path = os.path.join(ROOT, name)
    try:
        mtime = os.path.getmtime(path)
        with open(path, encoding="utf-8", errors="replace") as fh:
            hits = TUNNEL.findall(fh.read())
    except OSError:
        return "", -1.0
    return (hits or [""])[0], mtime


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


# ---- a server that ends by itself ----------------------------

# The servers that kiln stop, a start or a switch stopped on purpose:
# lib_server.sh and kiln_server.ps1 write it before they stop them. The
# process that stops a server looks after its tunnel.
STOPPED = os.path.join(ROOT, ".kiln", "stopped-servers")
# The tunnel a kiln start opened, on macOS and Linux (lib_tunnel.sh).
# cursor_tunnel.sh's own is not in it, and is left alone.
TUNNEL_PID = os.path.join(ROOT, ".kiln", "tunnel.pid")
# How long a new server has to appear, and start.sh to close the tunnel.
GRACE = 6
WINDOWS = control.WINDOWS


def _script(name, port, *args):
    """scripts/windows/NAME for port: its output, or None when it says no."""
    proc = control.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
                        "-File", os.path.join(ROOT, "scripts", "windows", name),
                        "-Port", str(port)] + list(args), timeout=60)
    return proc.stdout if proc is not None and proc.returncode == 0 else None


def _lib(line, port):
    """LINE with the shell's own rules for what is kiln's, and $1 = port."""
    return control.run(["bash", "-c", 'cd "$2" && . scripts/unix/lib_server.sh && '
                        ". scripts/unix/lib_tunnel.sh && " + line,
                        "-", str(port), ROOT])


def server_pids(port):
    if WINDOWS:
        out = _script("kiln_server.ps1", port, "-List") or ""
    else:
        out = control.output(_lib('kiln_server_pids "$1"', port))
    return [int(p) for p in out.split() if p.isdigit()]


def close(port):
    """Close the tunnel kiln opened to port. False when it is not up."""
    if WINDOWS:
        return _script("kiln_tunnel.ps1", port, "-Stop") is not None
    proc = _lib('kiln_close_tunnel "$1"', port)
    return proc is not None and proc.returncode == 0


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    try:
        # One nobody has collected yet, as in a container with no init.
        with open("/proc/%d/stat" % pid) as fh:
            return fh.read().rpartition(")")[2].split()[0] != "Z"
    except (OSError, IndexError):
        return True


def wait_for_end(pid):
    if not WINDOWS:
        while _alive(pid):
            time.sleep(1)
        return
    import ctypes
    from ctypes import wintypes
    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel32.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
    if handle:
        kernel32.WaitForSingleObject(handle, 0xFFFFFFFF)  # INFINITE
        kernel32.CloseHandle(handle)


def was_stopped(pids, since):
    """Whether one of pids was stopped on purpose. A list older than since
    is about earlier servers: Windows soon gives a number out again."""
    try:
        if os.path.getmtime(STOPPED) < since - 2:
            return False
        with open(STOPPED, encoding="utf-8-sig") as fh:
            return bool(set(map(str, pids)) & set(fh.read().split()))
    except (OSError, ValueError):
        return False


def watch(port):
    """Wait for the server on port to end. Close its tunnel then, unless
    it was stopped on purpose or another server has taken over."""
    since = time.time()
    pids = server_pids(port)
    for pid in pids:
        wait_for_end(pid)
    if was_stopped(pids, since):
        return 0
    time.sleep(GRACE)
    if not server_pids(port) and close(port):
        # Cursor would otherwise keep pointing at it.
        features.run_hook("stop")
    return 0


def on_ready(ctx):
    if WINDOWS or os.path.isfile(TUNNEL_PID):
        subprocess.Popen([sys.executable, ENTRY, "tunnel", "watch",
                          str(control.server_port(control.platform_id()))],
                         cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, **util.background())


FEATURE = features.Feature(
    "tunnel",
    "a public Cloudflare quick tunnel to the server, for Cursor",
    hooks=(("ready", 25, on_ready),),
    board_rows=board_row, slow_facts=slow_facts, diagnose=diagnose,
    tui_keys=("toggle_local", "copy:tunnel"))


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "watch" or not sys.argv[2].isdigit():
        print("usage: tunnel watch PORT")
        sys.exit(2)
    sys.exit(watch(int(sys.argv[2])))
