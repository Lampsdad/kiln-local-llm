"""kiln's one Python entry point. Run it as a file:

    python <root>/kiln/__main__.py NAME [ARGS]

NAME is one of MODULES below. It runs as __main__ with ARGS, just as
the script did before the move: argv[0] is the module's own file and
its exit code is this process's. kiln.sh, kiln.bat, the start scripts
and kiln's own child processes all come in here.

Run the file, not the folder. `python <root>/kiln` would write
kiln/__pycache__ before any line of this ran, and kiln leaves no
bytecode in the checkout.
"""
import os
import runpy
import sys

sys.dont_write_bytecode = True
if not __package__:
    # Run as a file, so Python put kiln/ itself first on the path. Its
    # parent goes there instead, so that `import kiln` works.
    sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODULES = {
    "hardware": "kiln.core.hardware",
    "download": "kiln.core.download",
    "tools": "kiln.core.tools",
    "opencode": "kiln.features.opencode",
    "pi_agent": "kiln.features.pi_agent",
    "clients": "kiln.features.clients",
    "cursor": "kiln.features.cursor",
    "selfupdate": "kiln.features.selfupdate",
    "bench": "kiln.features.bench",
    "tui": "kiln.features.tui",
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in MODULES:
        sys.stderr.write("usage: kiln/__main__.py {%s} [args]\n"
                         % ",".join(sorted(MODULES)))
        return 2
    runpy.run_module(MODULES[sys.argv.pop(1)], run_name="__main__",
                     alter_sys=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
