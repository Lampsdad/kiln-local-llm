"""Where kiln runs: Windows, WSL, Linux or macOS, and from WSL, the
Windows it runs inside. A client program runs on a side, and each side
has its own home folder, environment and name for a path.

ROOT is read here at call time (windows_build_only), so a test patches
platform.ROOT.
"""
import ntpath
import os
import re
import subprocess
import sys

from kiln.core import util
from kiln.core.paths import ROOT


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
            raise util.Refused("cannot reach %s from here" % path)
        return out

    def client(self, path):
        out = self.to_client(path)
        if not out:
            raise util.Refused("%s has no name for %s" % (self.label, path))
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
