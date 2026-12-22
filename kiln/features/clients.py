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
a setup moves nobody's default. So does `kiln disable clients`, and
`kiln disable opencode` or `kiln disable pi` leaves that one alone.

Never fails the start: a config it cannot update is named, and the
server keeps serving.

Usage:
    clients.py           what kiln start runs once the server answers
                         (it runs as the `ready` hook, features.py)
"""

import os
import shutil
import sys

sys.dont_write_bytecode = True
from kiln.core import features, plan, platform, server, util  # noqa: E402
from kiln.features import client_config  # noqa: E402

# The features whose configs a start rewrites. Used by name, through the
# registry, so turning one off leaves the other followed.
TOOLS = ("opencode", "pi")


def tools():
    """The modules of the TOOLS that are on."""
    return [features.module(n) for n in TOOLS if features.is_on(n)]


def follow():
    """Rewrite every kept config for the server now running. Returns
    the lines to print."""
    on = tools()
    if not on:
        return []
    key = server.read_key()
    env = platform.environment()
    url, live = server.choose_url(env, key, [])
    alias = plan.served_alias(live)
    if not alias:
        return []
    local = plan.local_models(live, [], exact=True)
    served = next((m for m in local if m["alias"] == alias), None)
    if not served:
        return []

    lines, written = [], []
    for side in platform.sides():
        side_url = url if side.is_here else server.windows_url()
        for tool in on:
            what = "%s (%s)" % (tool.NAME, side.label)
            notes = []
            try:
                path = tool.follow(side, side_url, local, alias, notes)
            except util.Refused as e:
                lines.append(" %-19s not updated: %s" % (what, e))
                continue
            if path:
                lines.append(" %-19s %s"
                             % (what, client_config.shown(side, path)))
                written.append(tool)
            lines += ["   note: " + n for n in notes]
    if written:
        lines.insert(0, "Updated the provider for kiln/%s, %dK context, in:"
                     % (alias, served["ctx"] // 1024))
        lines += [tool.RESTART for tool in on
                  if tool in written and tool.RESTART]
    # A tool installed here but never connected would otherwise meet the
    # model with "No API key found" (pi) or quietly use its own cloud
    # default (OpenCode), and nothing kiln prints names the fix.
    for tool in on:
        if tool not in written and shutil.which(tool.COMMAND):
            lines.append("%s is installed but not connected: `kiln %s` "
                         "connects it once, and each start then moves it "
                         "to the model served." % (tool.NAME, tool.COMMAND))
    return lines


def main(argv=None):
    util.utf8_stdout()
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


def on_ready(ctx):
    main([])


FEATURE = features.Feature(
    "clients",
    "kiln start moves OpenCode and pi onto the model it serves",
    requires=("client_config",),
    hooks=(("ready", 10, on_ready),))


if __name__ == "__main__":
    sys.exit(main())
