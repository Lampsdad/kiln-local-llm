#!/usr/bin/env python3
"""Run all sibling test_*.py files in isolated interpreters.

Use -j to overlap independent suites. A failure never cancels the rest.
"""
import hermetic  # noqa: F401  (first: moves this to a private copy)
import argparse
import concurrent.futures
import glob
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))


# Linux runs all groups together. New modules always run in main.
if sys.platform == "win32":
    # Git for Windows starts hundreds of processes in the self-update
    # suite. Run the other subprocess-heavy tests on separate machines.
    GROUPS = {
        "git": {"test_selfupdate"},
        "cli": {"test_windows_cli", "test_control", "test_opencode"},
        "native": {"test_windows_server", "test_windows_paths", "test_tunnel",
                   "test_update_bat", "test_bench", "test_pi"},
    }
else:
    GROUPS = {
        "git": {"test_selfupdate", "test_control", "test_bench", "test_opencode",
                "test_pi", "test_llama_bin"},
    }


def group_for(module):
    for group, modules in GROUPS.items():
        if module in modules:
            return group
    return "main"


def cases(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from cases(item)
        else:
            yield item


def partition(suite, module, index, count):
    # Keep server tests that inspect the same processes together. Reserve
    # a worker for each long resize or batch-script loop, then distribute
    # the remaining cases round-robin. No test depends on its position.
    solo = {
        "test_server": ("OnlyOurs",),
        "test_tui": ("test_estimated_speed_keeps_its_place_as_the_terminal_shrinks",
                     "test_estimated_speed_keeps_its_place_before_download",
                     "test_estimated_speed_keeps_its_place_with_others_speeds"),
        "test_windows_cli": ("test_key_set_stores_the_key_exactly_as_typed",),
    }.get(module, ())[:count - 1]
    part = unittest.TestSuite()
    position = 0
    for test in cases(suite):
        if module == "test_server":
            name = type(test).__name__
        else:
            name = test.id().rsplit(".", 1)[-1]
        # PowerShell hook invocations dominate the Windows judge suite.
        # Keep the shared service fixtures together in the first process.
        if module == "test_judge" and count > 1:
            slot = 0
            if type(test).__name__ == "CursorHookScript":
                slot = 1 + position % (count - 1)
                position += 1
        elif name in solo:
            slot = solo.index(name)
        else:
            slot = len(solo) + position % (count - len(solo))
            position += 1
        if slot == index:
            part.addTest(test)
    return part


def run_part(module, index, count):
    # Discover in the child: several modules change os.environ and sys.path
    # on import. Only split suites with independent per-test fixtures.
    suite = unittest.defaultTestLoader.loadTestsFromName(module)
    if module == "test_judge" and count > 1 and module in sys.modules:
        # Separate port pools. Most ports are needed by the service tests.
        judge = sys.modules[module]
        ports = judge.PORTS
        hooks = ports[-60:]
        judge.PORTS = ports[:-60] if index == 0 else hooks[index - 1::count - 1]
    part = partition(suite, module, index, count)
    result = unittest.TextTestRunner(verbosity=2).run(part)
    return int(not result.wasSuccessful())


def batches(modules, jobs):
    # Start slow suites first. Everything else (including new files) runs
    # whole, in its own process, just as in a serial run.
    if sys.platform == "win32":
        parts = {"test_judge": 4, "test_tui": 7, "test_selfupdate": 3,
                 "test_windows_cli": 5}
    else:
        parts = {"test_tui": 7, "test_server": 5, "test_story_b": 4,
                 "test_story_a": 2, "test_tunnel": 2, "test_selfupdate": 2}
    if jobs > 1:
        priority = {name: i for i, name in enumerate(parts)}
        modules.sort(key=lambda m: priority.get(m, len(parts)))
    for module in modules:
        count = min(jobs, parts.get(module, 1))
        if count == 1:
            yield module, ["-m", "unittest", "-v", module]
        else:
            for i in range(count):
                label = "%s [%d/%d]" % (module, i + 1, count)
                yield label, ["run_tests.py", "--part", module, str(i), str(count)]


def remove_tree(path, patience=10.0):
    """Delete path and return [], or the files still there after waiting
    patience seconds. On Windows a file that a process holds open cannot
    be deleted; a child just finishing lets go in time."""
    end = time.monotonic() + patience
    while True:
        try:
            shutil.rmtree(path)
            return []
        except OSError:
            if time.monotonic() > end:
                return [os.path.join(root, name)
                        for root, _, names in os.walk(path) for name in names]
            time.sleep(0.5)


def held_report(paths):
    lines = []
    for path in paths:
        try:
            with open(path, "rb") as fh:
                head = fh.read(200)
        except OSError as e:
            head = str(e).encode()
        lines.append(b"run_tests: still held after the tests ended (a test "
                     b"left a process running): %s\n  it begins: %r\n"
                     % (path.encode(errors="replace"), head))
    return b"".join(lines)


def run(args):
    start = time.monotonic()
    # Control sweeps old kiln-job logs on Windows. Give each process its
    # own temp directory so it cannot sweep another test's live log.
    tmp = tempfile.mkdtemp()
    env = dict(os.environ, TMPDIR=tmp, TEMP=tmp, TMP=tmp)
    result = subprocess.run([sys.executable] + args, cwd=HERE, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    # A file left open fails this file only: the others still report.
    held = remove_tree(tmp)
    if held:
        result.stdout += held_report(held)
        result.returncode = result.returncode or 1
    return result, time.monotonic() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-j", "--jobs", type=int, default=1)
    parser.add_argument("--group", choices=["all", "main", *GROUPS], default="all")
    parser.add_argument("--part", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.part:
        module, index, count = args.part
        return run_part(module, int(index), int(count))
    if args.jobs < 1:
        parser.error("jobs must be positive")
    files = sorted(glob.glob(os.path.join(HERE, "test_*.py")))
    modules = [os.path.basename(path)[:-3] for path in files]
    if args.group != "all":
        modules = [m for m in modules if group_for(m) == args.group]
    if not modules:
        print("FAIL no tests found for %s in %s" % (args.group, HERE))
        return 1

    failed, timings = [], []
    work = batches(modules, args.jobs)
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        pending = {pool.submit(run, cmd): label for label, cmd in work}
        for future in concurrent.futures.as_completed(pending):
            label = pending[future]
            result, seconds = future.result()
            timings.append((seconds, label))
            print("== %s" % label, flush=True)
            sys.stdout.buffer.write(result.stdout)
            if result.returncode:
                # Preserve the assertion details even if a long successful
                # suite finishes last and pushes them out of the log tail.
                reports = result.stdout.split(b"=" * 70)
                failed.append((label, [r[-3000:] for r in reports[1:] or reports]))
            status = "FAILED (exit %d)" % result.returncode if result.returncode else "ok"
            print("== %s: %s (%.2fs)" % (label, status, seconds), flush=True)

    print("\nLongest test runs:")
    for seconds, label in sorted(timings, reverse=True)[:5]:
        print("  %6.2fs  %s" % (seconds, label))
    for name, reports in failed:
        print("  FAIL %s" % name, flush=True)
        for report in reports:
            sys.stdout.buffer.write(report)
    print("\n%d test files, %d failures" % (len(modules), len(failed)))
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
