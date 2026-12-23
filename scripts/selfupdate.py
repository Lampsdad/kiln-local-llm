#!/usr/bin/env python3
"""Moved to kiln/features/selfupdate.py. This file is kept for one release so
that the old path still works for what names it: a kiln that was
running when it updated itself, systemd units, and the docs.

Running it runs `kiln/__main__.py selfupdate` with the same arguments,
streams and exit code. Importing it does nothing.
"""
import os
import subprocess
import sys

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    child = subprocess.Popen([sys.executable,
                              os.path.join(root, "kiln", "__main__.py"),
                              "selfupdate"] + sys.argv[1:])
    while True:
        try:
            code = child.wait()
            break
        except KeyboardInterrupt:
            # The child had the same Ctrl+C and decides what it means.
            pass
    # Killed by a signal: report it as a shell would, 128 + its number.
    sys.exit(128 - code if code < 0 else code)
