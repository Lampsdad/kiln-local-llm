#!/usr/bin/env python3
"""Where kiln's Python finds the rest of the checkout, and how it is run,
now that the modules live in the kiln/ package.

Every file kiln reads is a join on ROOT, and a wrong ROOT fails quietly:
no models, no key yet, empty state, and port 8080 anyway, because that
is the fallback when start.sh cannot be read. So this pins each module's
ROOT to this checkout and each path it reads to its place there. It also
runs every name through the one entry, kiln/__main__.py, and checks that
each old scripts/<name>.py path still reaches that entry."""
import hermetic  # noqa: F401  (first: moves this to a private copy)
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True
# hardware.py picks the backend at import from nvidia-smi on PATH. Pin
# it, as test_hardware.py does.
os.environ["KILN_BACKEND"] = "cuda"
import kiln.__main__ as entry  # noqa: E402
from kiln.backends.llamacpp import serverlog  # noqa: E402
from kiln.core import (config, control, download, hardware,  # noqa: E402
                       paths, plan, platform, server, usage)
from kiln.features import bench, cursor, selfupdate, tui, tunnel  # noqa: E402


def norm(path):
    return os.path.normcase(os.path.abspath(path))


def at_root(*parts):
    return norm(os.path.join(ROOT, *parts))


class Root(unittest.TestCase):
    def test_every_module_finds_this_checkout(self):
        self.assertTrue(os.path.isfile(os.path.join(ROOT, "kiln.sh")))
        self.assertTrue(os.path.isfile(os.path.join(ROOT, "kiln.bat")))
        for mod in (paths, control, download, hardware, platform, bench,
                    cursor, selfupdate, tui, tunnel, config, serverlog):
            with self.subTest(mod.__name__):
                self.assertEqual(norm(mod.ROOT), norm(ROOT))

    def test_what_kiln_reads_and_writes_sits_at_the_root(self):
        # Each of these is in .gitignore at the root. A ROOT one folder
        # off would read as "nothing here" and write a second copy.
        for name, got, want in (
                ("hardware.MODELS_DIR", hardware.MODELS_DIR, ("models",)),
                ("plan.MODELS_DIR", plan.MODELS_DIR, ("models",)),
                ("hardware.LLAMA_BIN", hardware.LLAMA_BIN, ("llama-bin",)),
                ("control.llama_binary()", os.path.dirname(control.llama_binary()),
                 ("llama-bin",)),
                ("server.KEY_FILE", server.KEY_FILE, ("api_key.txt",)),
                ("cursor.STATE", cursor.STATE, (".kiln",)),
                ("cursor.RECORD", cursor.RECORD, (".kiln", "cursor.json")),
                ("tunnel.TUNNEL_ERROR", tunnel.TUNNEL_ERROR,
                 (".kiln", "tunnel-error")),
                ("config.PATH", config.PATH, (".kiln", "config.json")),
                ("usage.PATH", usage.PATH, (".kiln", "usage.json")),
                ("serverlog.LOG", serverlog.LOG, ("server.log",)),
                ("tui.VENV's folder", os.path.dirname(tui.VENV), (".kiln",)),
                ("bench.RESULTS_FILE", bench.RESULTS_FILE,
                 ("kiln-benchmark.json",))):
            with self.subTest(name):
                self.assertEqual(norm(got), at_root(*want))

    def test_the_start_scripts_are_where_control_reads_the_port(self):
        for plat in ("windows", "linux", "fedora", "mac"):
            with self.subTest(plat):
                self.assertTrue(os.path.isfile(control.start_script(plat)),
                                control.start_script(plat))

    def test_the_powershell_checks_are_where_control_runs_them(self):
        ran = []

        def run(argv, timeout=20):
            ran.append(argv)
            return types.SimpleNamespace(
                stdout='"llama-server.exe","1"\n"cloudflared.exe","2"\n',
                stderr="", returncode=0)

        with mock.patch.object(control, "run", run):
            self.assertEqual(control.processes("windows", 8080), (True, True))
        scripts = [a[a.index("-File") + 1] for a in ran if "-File" in a]
        self.assertEqual([os.path.basename(s) for s in scripts],
                         ["kiln_server.ps1", "kiln_tunnel.ps1"])
        for script in scripts:
            self.assertTrue(os.path.isfile(script), script)

    def test_the_entry_is_the_file_kiln_runs(self):
        self.assertEqual(norm(paths.ENTRY), at_root("kiln", "__main__.py"))
        self.assertTrue(os.path.isfile(paths.ENTRY))

    def test_download_asks_hardware_through_the_entry(self):
        # download.py's own child process, the real one.
        self.assertIn("V_ID=base", download.lines("--variant", "base"))


def sandbox(case):
    """A folder with a copy of kiln/ and nothing else: no venv, no
    models, no state, so a name run there cannot touch this checkout."""
    tmp = tempfile.TemporaryDirectory()
    case.addCleanup(tmp.cleanup)
    shutil.copytree(os.path.join(ROOT, "kiln"), os.path.join(tmp.name, "kiln"),
                    ignore=shutil.ignore_patterns("__pycache__"))
    return tmp.name


def run(argv, cwd, stdin="", **env):
    full = dict(os.environ, KILN_BACKEND="cuda", KILN_NO_UPDATE_CHECK="1")
    full.pop("PYTHONDONTWRITEBYTECODE", None)
    full.update(env)
    return subprocess.run(argv, cwd=cwd, input=stdin, capture_output=True,
                          text=True, errors="replace", env=full, timeout=120)


class Entry(unittest.TestCase):
    """Each name the scripts run, run through kiln/__main__.py with
    arguments that only print."""

    # name: (args, extra env, exit code, a line of what it prints)
    CASES = {
        "hardware": (["--variant", "base"], {}, 0, "V_ID=base"),
        "board": (["quants"], {}, 0, ""),
        "download": (["unix"], {"V_ID": "base", "V_QUANTS": "Q8_0",
                                "QUANT": "NOPE"}, 1, "has no NOPE quant"),
        "tools": (["rm", "unix"], {}, 1, "usage: ./kiln.sh rm VARIANT"),
        # No llama-bench in the sandbox.
        "sweep": (["bench", "unix", "check"], {}, 1, "install script"),
        "opencode": (["--help"], {}, 0, "usage: kiln opencode"),
        "pi_agent": (["--help"], {}, 0, "usage: kiln pi"),
        "cursor": (["--help"], {}, 0, "usage: kiln cursor"),
        "judge": (["--help"], {}, 0, "usage: kiln judge"),
        "doctor": (["--help"], {}, 0, "usage: kiln doctor"),
        "optimize": (["--help"], {}, 0, "usage: kiln optimize"),
        "switch": (["--help"], {}, 0, "usage: kiln switch"),
        "tunnel": ([], {}, 2, "usage: tunnel watch"),
        "community": (["--help"], {}, 0, "usage: kiln share"),
        "tui": (["--help"], {}, 0, "usage: kiln tui"),
        "selfupdate": (["--help"], {}, 0, "usage: kiln self-update"),
        # argv[0] is the module's own file, as when it was run directly.
        "bench": (["--help"], {}, 0, "usage: bench.py"),
        "fidelity": (["--help"], {}, 0, "usage: fidelity.py"),
        # With no file it says how to run it.
        "gguf": ([], {}, 2, "What a GGUF file holds"),
        # It ignores its arguments, and this turns it off.
        "clients": ([], {"KILN_NO_CLIENTS": "1"}, 0, ""),
    }

    def test_every_name_runs_its_module(self):
        root = sandbox(self)
        main = os.path.join(root, "kiln", "__main__.py")
        self.assertEqual(set(self.CASES), set(entry.MODULES))
        for name, (args, env, code, says) in sorted(self.CASES.items()):
            with self.subTest(name):
                r = run([sys.executable, main, name] + args, root, **env)
                self.assertEqual(r.returncode, code, r.stdout + r.stderr)
                self.assertIn(says, r.stdout)
                self.assertNotIn("Traceback", r.stderr)
        # Without a terminal tui says so and ends, Textual or not.
        r = run([sys.executable, main, "tui"], root)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        if sys.version_info < (3, 9):
            self.assertIn("kiln tui needs Python 3.9", r.stdout)
            self.assertEqual(len(r.stdout.splitlines()), 2, r.stdout)
        else:
            self.assertIn("kiln tui needs a terminal", r.stdout)
            self.assertEqual(len(r.stdout.splitlines()), 1, r.stdout)
        # None of it left bytecode in the package.
        left = [d for d, _, _ in os.walk(os.path.join(root, "kiln"))
                if os.path.basename(d) == "__pycache__"]
        self.assertEqual(left, [])

    def test_tools_bench_from_before_the_move_still_runs(self):
        # A benchmark.sh running while kiln updated itself names tools.
        root = sandbox(self)
        main = os.path.join(root, "kiln", "__main__.py")
        for tool in ("bench", "quality"):
            with self.subTest(tool):
                r = run([sys.executable, main, "tools", tool, "unix",
                         "check"], root)
                self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
                self.assertIn("install script", r.stdout)

    def test_a_name_it_does_not_know(self):
        r = run([sys.executable, paths.ENTRY, "nonesuch"], ROOT)
        self.assertEqual(r.returncode, 2)
        self.assertIn("usage: kiln/__main__.py {", r.stderr)


class Forwarders(unittest.TestCase):
    """scripts/<name>.py, kept for one release for whatever still names
    the old path: a start.sh that was running when kiln updated itself,
    a systemd unit, the docs."""

    # sweep came after the move, and fidelity and gguf (v1.4.2) were
    # merged in after it, so nothing on this branch names scripts/ for
    # them: bench and kiln tui import them from kiln/. Later features
    # likewise never had a scripts/ entry point.
    NAMES = sorted(n for n in entry.MODULES
                   if n not in ("board", "sweep", "fidelity", "gguf", "judge",
                                "doctor", "optimize", "switch", "tunnel",
                                "community"))

    def test_each_old_path_is_still_there(self):
        for name in self.NAMES:
            with self.subTest(name):
                self.assertTrue(os.path.isfile(
                    os.path.join(ROOT, "scripts", name + ".py")))

    def test_each_runs_the_entry_with_its_arguments_streams_and_code(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        os.makedirs(os.path.join(root.name, "kiln"))
        shutil.copytree(os.path.join(ROOT, "scripts"),
                        os.path.join(root.name, "scripts"),
                        ignore=shutil.ignore_patterns("__pycache__"))
        # The entry, replaced by one that says what reached it.
        with open(os.path.join(root.name, "kiln", "__main__.py"), "w") as fh:
            fh.write("import json, sys\n"
                     "print(json.dumps([sys.argv[1:], sys.stdin.read()]))\n"
                     "sys.exit(7)\n")
        for name in self.NAMES:
            with self.subTest(name):
                fwd = os.path.join(root.name, "scripts", name + ".py")
                r = run([sys.executable, fwd, "--flag", "two words"],
                        os.path.join(root.name, "scripts"), stdin="fed in")
                self.assertEqual(r.returncode, 7, r.stdout + r.stderr)
                self.assertEqual(json.loads(r.stdout),
                                 [[name, "--flag", "two words"], "fed in"])
                # Imported, as an old kiln tui would `import cursor`, it
                # does nothing at all.
                r = run([sys.executable, "-c", "import " + name],
                        os.path.join(root.name, "scripts"))
                self.assertEqual((r.returncode, r.stdout, r.stderr),
                                 (0, "", ""))

    def test_the_real_chain(self):
        r = run([sys.executable, os.path.join(ROOT, "scripts", "hardware.py"),
                 "--variant", "base"], ROOT)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("V_ID=base", r.stdout.splitlines())


if __name__ == "__main__":
    unittest.main()
