"""kiln's one Python entry point. Run it as a file:

    python <root>/kiln/__main__.py NAME [ARGS]

NAME is one of MODULES below. It runs as __main__ with ARGS, just as
the script did before the move: argv[0] is the module's own file and
its exit code is this process's. NAME can also be one of VERBS, the
feature switches, which keep NAME as their first argument. kiln.sh,
kiln.bat, the start scripts and kiln's own child processes all come in
here.

    python <root>/kiln/__main__.py run sh|bat FEATURE [ARGS]

is how the front doors run a feature's verb: only while the feature is
on, checked in this same process (features.run_checked). The names in
MODULES run unchecked, for kiln's own use.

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
    "board": "kiln.core.board",
    "hardware": "kiln.core.hardware",
    "download": "kiln.core.download",
    "tools": "kiln.core.tools",
    "opencode": "kiln.features.opencode",
    "pi_agent": "kiln.features.pi_agent",
    "clients": "kiln.features.clients",
    "cursor": "kiln.features.cursor",
    "judge": "kiln.features.judge",
    "doctor": "kiln.features.doctor",
    "optimize": "kiln.features.optimize",
    "switch": "kiln.features.switch",
    "tunnel": "kiln.features.tunnel",
    "community": "kiln.features.community",
    "selfupdate": "kiln.features.selfupdate",
    "bench": "kiln.features.bench",
    "fidelity": "kiln.features.fidelity",
    "sweep": "kiln.features.sweep",
    "tui": "kiln.features.tui",
    "gguf": "kiln.backends.gguf",
}
# The feature switches (kiln/core/features.py), one module for all five
# verbs: it reads the verb as its first argument.
VERBS = {name: "kiln.core.features"
         for name in ("features", "enable", "disable", "hooks", "next")}


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else ""
    if name == "run":
        # Imported, not run as __main__: the check has the module already.
        from kiln.core import features
        return features.run_checked(sys.argv[2:])
    if name not in MODULES and name not in VERBS:
        sys.stderr.write("usage: kiln/__main__.py {%s} [args]\n"
                         % ",".join(sorted(list(MODULES) + list(VERBS) + ["run"])))
        return 2
    # kiln bench and quality moved from tools to sweep. A benchmark.sh or
    # .bat that was running when kiln updated itself still asks tools.
    if name == "tools" and sys.argv[2:3] in (["bench"], ["quality"]):
        name = "sweep"
    if name in MODULES:
        del sys.argv[1]
    runpy.run_module(MODULES.get(name) or VERBS[name], run_name="__main__",
                     alter_sys=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
