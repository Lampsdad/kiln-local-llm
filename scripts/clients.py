#!/usr/bin/env python3
"""
kiln start keeps OpenCode and pi on the model it has just started.

The start scripts run this once the server answers. Every OpenCode
config and pi models.json that already has a kiln provider -- `kiln
opencode` or `kiln pi` put it there -- gets that provider rewritten for
the server now running, and is set to start on the model it serves:

    OpenCode   "model": "kiln/<alias>" in its config
    pi         defaultProvider and defaultModel in its settings.json

The served model is listed at the window it actually opened rather
than the planned one, so a start with --no-mtp gives OpenCode and pi
the larger window. Each start writes it again, so it never goes stale.
A config with no kiln provider is never touched: running `kiln
opencode` or `kiln pi` once is what asks for this.

WSL
---
From WSL both sides are kept: OpenCode and pi in WSL, and on Windows.
Windows programs reach a server in WSL at 127.0.0.1, which WSL forwards,
and read its api_key.txt through //wsl.localhost/<distro>/...

Cursor follows the tunnel rather than the server, so cursor.py does
that, once the tunnel is up.

KILN_NO_CLIENTS=1 skips all of it. The benchmark sets it, so measuring
a setup moves nobody's default.

Never fails the start: a config it cannot update is named, and the
server keeps serving.

Usage:
    clients.py           what kiln start runs once the server answers
"""

import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import opencode  # noqa: E402
import pi_agent  # noqa: E402

TOOLS = (("OpenCode", opencode), ("pi", pi_agent))


def follow():
    """Rewrite every kept config for the server now running. Returns
    the lines to print."""
    key = opencode.read_key()
    env = opencode.environment()
    url, live = opencode.choose_url(env, key, [])
    alias = opencode.served_alias(live)
    if not alias:
        return []
    local = opencode.local_models(live, [], exact=True)
    served = next((m for m in local if m["alias"] == alias), None)
    if not served:
        return []

    lines, written = [], []
    for side in opencode.sides():
        side_url = url if side.is_here else opencode.windows_url()
        for name, tool in TOOLS:
            what = "%s (%s)" % (name, side.label)
            notes = []
            try:
                path = tool.follow(side, side_url, local, alias, notes)
            except opencode.Refused as e:
                lines.append(" %-19s not updated: %s" % (what, e))
                continue
            if path:
                lines.append(" %-19s %s" % (what, opencode.shown(side, path)))
                written.append(name)
            lines += ["   note: " + n for n in notes]
    if written:
        lines.insert(0, "kiln/%s, %dK context, is now the default in:"
                     % (alias, served["ctx"] // 1024))
        if "OpenCode" in written:
            lines.append("Restart OpenCode to load it.")
    # A tool installed here but never connected would otherwise meet the
    # model with "No API key found" (pi) or quietly use its own cloud
    # default (OpenCode), and nothing kiln prints names the fix.
    for name, tool in TOOLS:
        if name not in written and shutil.which(COMMANDS[name]):
            lines.append("%s is installed but not connected: `kiln %s` "
                         "connects it once, and each start then moves it "
                         "to the model served." % (name, COMMANDS[name]))
    return lines


COMMANDS = {"OpenCode": "opencode", "pi": "pi"}


def main(argv=None):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass
    if os.environ.get("KILN_NO_CLIENTS"):
        return 0
    try:
        lines = follow()
    except Exception as e:  # never the reason a start fails
        print("kiln: OpenCode and pi were not updated: %s" % e)
        return 0
    for line in lines:
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
