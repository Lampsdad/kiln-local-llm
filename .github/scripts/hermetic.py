"""Run the tests in a copy of the checkout, with a home of their own.

Every test_*.py, and run_tests.py, imports this first. In a checkout, it
runs the same command again in a temporary copy and exits with its
result, so no test can reach your .kiln/, api_key.txt, models or
llama-bin, or the Cursor, OpenCode and pi settings in your home. A test
of `kiln disable cursor` once undid the real one.

It also puts a stand-in ahead of a real nvidia-smi, one that finds no
driver. Some thirty of a run's tests end up asking for the GPU, and while
its driver hung each left a process behind that nothing could end. Other
programs on PATH are still found: a test that needs one missing hides it
itself.
"""
import os
import shutil
import signal
import site
import stat
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
MARK = "KILN_TEST_ROOT"
# What a used checkout holds that a fresh clone does not.
LOCAL = {".kiln", ".claude", "models", "api_key.txt", "kiln-benchmark.json",
         "kiln-community-report.json", "benchmark_results.txt",
         "quant_quality.txt"}
LOCAL_PREFIXES = ("llama-bin", "cloudflared", "server.log", "judge.log")
# Settings of yours that would change what kiln does. git gives a hook
# GIT_DIR, which would point the tests' own git commands at your checkout.
SETTINGS = ("KILN_", "OPENCODE_", "PI_CODING_", "XDG_", "HF_", "GIT_")
SETTING_NAMES = {"VARIANT", "QUANT", "NO_COLOR"}
KEEP = {"KILN_REQUIRE_TEXTUAL"}


def skipped(folder, names):
    top = os.path.realpath(folder) == os.path.realpath(ROOT)
    # git's fsmonitor keeps a socket in .git on macOS, which has no copy.
    return [n for n in names if n == "__pycache__" or
            n.startswith("fsmonitor--") or top and (n in LOCAL or n.startswith(LOCAL_PREFIXES))]


def private_env(home):
    env = {k: v for k, v in os.environ.items() if k in KEEP or not
           (k.startswith(SETTINGS) or k in SETTING_NAMES)}
    env.update(HOME=home, USERPROFILE=home,
               APPDATA=os.path.join(home, "AppData", "Roaming"),
               LOCALAPPDATA=os.path.join(home, "AppData", "Local"))
    # Without it Windows PowerShell searches every module at each start.
    cache = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Microsoft",
                         "Windows", "PowerShell", "ModuleAnalysisCache")
    if os.path.isfile(cache):
        env["PSMODULEANALYSISCACHEPATH"] = cache
    # The Microsoft Store's Python looks for itself under USERPROFILE, and
    # this home does not have it. So the python.exe that kiln.bat finds is
    # the one running the tests, as it is on the CI runners.
    if os.name == "nt":
        env["PATH"] = os.path.dirname(sys.executable) + os.pathsep + env.get("PATH", "")
    # A Textual from `pip install --user` is found through the real home.
    if site.ENABLE_USER_SITE:
        env.setdefault("PYTHONUSERBASE", site.getuserbase())
    return env


def hide_nvidia_smi(bin_dir, env):
    """Put a stand-in ahead of a real nvidia-smi on env's PATH. Without a
    real one there is nothing to hide, and kiln is to find none."""
    if not shutil.which("nvidia-smi"):
        return
    os.makedirs(bin_dir)
    name, text = (("nvidia-smi.bat", "@exit /b 9\r\n") if os.name == "nt" else
                  ("nvidia-smi", "#!/bin/sh\nexit 9\n"))
    with open(os.path.join(bin_dir, name), "w", newline="") as fh:
        fh.write(text)
    os.chmod(fh.name, 0o755)
    env["PATH"] = bin_dir + os.pathsep + env.get("PATH", "")


def command(copy):
    """This process's command line, with a test file's path in copy."""
    first, rest = sys.argv[0], sys.argv[1:]
    if first.endswith("unittest"):
        return [sys.executable, "-m", "unittest"] + rest
    path = os.path.realpath(first)
    if os.path.dirname(path) != os.path.realpath(HERE):
        raise SystemExit("kiln's tests run in a private copy of the checkout, "
                         "which only unittest can start:\n"
                         "  python3 .github/scripts/run_tests.py\n"
                         "  cd .github/scripts && python3 -m unittest test_NAME")
    return [sys.executable, os.path.join(copy, ".github", "scripts",
                                         os.path.basename(path))] + rest


def remove(tmp):
    """Delete the copy. Windows refuses a read-only file, as git's own
    are, and one that a process only now ending still holds open."""
    end = time.monotonic() + 10
    while True:
        shutil.rmtree(tmp, ignore_errors=True)
        if not os.path.exists(tmp):
            return
        if time.monotonic() > end:
            sys.stderr.write("hermetic: %s could not be deleted: a test left a "
                             "process running, or a file it protected\n" % tmp)
            return
        for folder, folders, names in os.walk(tmp):
            for path in (os.path.join(folder, name) for name in folders + names):
                try:
                    if not os.path.islink(path):
                        os.chmod(path, stat.S_IRWXU)
                except OSError:
                    pass
        time.sleep(0.2)


def enter():
    copied = os.environ.get(MARK)
    if copied:
        if os.path.isdir(copied) and os.path.samefile(copied, ROOT):
            return
        # A full path to the tests, or a PYTHONPATH, led out of the copy.
        # Copying again would lead here again, without end.
        raise SystemExit("hermetic: %s is not the private copy %s. Name the tests "
                         "by module, not by a full path." % (ROOT, copied))
    # A shell starts a background job with Ctrl+C ignored, and so would be
    # every process under it: the tests that press it would wait for ever.
    if signal.getsignal(signal.SIGINT) == signal.SIG_IGN:
        signal.signal(signal.SIGINT, signal.default_int_handler)
    tmp = os.path.realpath(tempfile.mkdtemp(prefix="kiln-tests-"))
    try:
        copy, home = os.path.join(tmp, "kiln"), os.path.join(tmp, "home")
        argv = command(copy)
        env = dict(private_env(home), **{MARK: copy})
        hide_nvidia_smi(os.path.join(tmp, "bin"), env)
        # As Windows has them: PowerShell looks for these two folders.
        os.makedirs(env["APPDATA"])
        os.makedirs(env["LOCALAPPDATA"])
        shutil.copytree(ROOT, copy, symlinks=True, ignore=skipped)
        # The same folder in the copy. Not relpath, which Windows refuses
        # between two drives.
        root, here = os.path.realpath(ROOT), os.path.realpath(os.getcwd())
        cwd = copy + here[len(root):] if (here + os.sep).startswith(root + os.sep) else copy
        code = subprocess.call(argv, cwd=cwd if os.path.isdir(cwd) else copy, env=env)
    except KeyboardInterrupt:
        code = 130
    finally:
        remove(tmp)
    # Not sys.exit: unittest would report it as a failed import. A signal
    # is below 0, and a Windows crash far above 255: neither may end as 0.
    sys.stderr.flush()
    os._exit(code if 0 <= code <= 255 else 1)


enter()
