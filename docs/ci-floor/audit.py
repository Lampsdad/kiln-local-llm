"""Check successful benchmark runs against the original CI using GitHub logs.

Run with no arguments for live read-only gh api calls, or give a directory
containing <run>.run, <run>.json and <run>.zip for each run (metadata, jobs
and logs respectively). No code from the archive is executed or extracted.
"""
import csv
import io
import json
import re
import subprocess
import sys
import zipfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

BASE = "48680728876"
SUCCESSFUL = {
    "468ec7b": ("48907620531", "48907727950", "48907826671"),
    "0eb8022": ("48908812382", "48908917844"),
    "1acdb90": ("48909151471", "48909248098", "48909337509"),
    "90ebf47": ("48909468051",),
    "1addd01": ("48909782015", "48909899102", "48910013129"),
}
API = "repos/Lampsdad/kiln-local-llm/actions/runs/"
CASE = re.compile(r"(test_\w+) \((test_\w+\.\w+)(?:\.\w+)?\) \.\.\. (ok|skipped [^\r\n]+)")
BATCH = re.compile(r"Z == test_([^:\n]+): ok \(([0-9.]+)s\)")


def fetch(run, suffix, extension):
    if len(sys.argv) > 1:
        return (Path(sys.argv[1]) / (run + extension)).read_bytes()
    return subprocess.check_output(["gh", "api", API + run + suffix])


def seconds(start, end):
    def parse(value):
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    return int((parse(end) - parse(start)).total_seconds())


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def inspect(run, rows):
    meta = json.loads(fetch(run, "", ".run"))
    jobs = json.loads(fetch(run, "/jobs?per_page=100", ".json"))["jobs"]
    logs = zipfile.ZipFile(io.BytesIO(fetch(run, "/logs", ".zip")))
    require(str(meta["id"]) == run and meta["conclusion"] == "success", run)
    if rows:
        require(set(rows) == {j["name"] for j in jobs} and len(rows) == len(jobs), run)
    else:
        require(meta["head_sha"].startswith("0a77811") and
                seconds(meta["created_at"], meta["updated_at"]) == 525, run)
    start = meta["created_at"]
    tests, checks = defaultdict(dict), Counter()
    for job in jobs:
        name = job["name"]
        platform = name.split(" (")[0]
        require(job["conclusion"] == "success", name)
        steps = {s["name"]: s for s in job["steps"] if s["conclusion"] == "success"}
        if rows:
            row = rows[name]
            require(len(jobs) == int(row["jobs"]) and
                    meta["head_sha"].startswith(row["revision"]) and
                    seconds(start, meta["updated_at"]) == int(row["wall"]) and
                    seconds(start, job["started_at"]) == int(row["delay"]) and
                    seconds(start, job["completed_at"]) == int(row["end"]), name)
        if not name.startswith("Python "):
            if rows:
                require(not any(row[k] for k in ("workers", "before", "after", "batches")), name)
            checks.update((name, step) for step in steps)
            continue
        for step in ("Byte-compile every Python script", "kiln.bat help exits 0",
                     "kiln.bat status runs with no GPU", "Install Textual, at the version tui.py asks for"):
            if step in steps:
                checks[platform, step] += 1
        if "macos-" in name:
            require("Which bash the shell tests run under" in steps, name)
        step = steps["Run every test file"]
        path = next(p for p in logs.namelist() if p.endswith("_" + name + ".txt"))
        log = logs.read(path).decode("utf-8", "replace")
        require("Exception in thread" not in log and "Traceback (most recent call last)" not in log, name)
        results = CASE.findall(log)
        counts = re.findall(r"Ran (\d+) tests? in", log)
        require(len(results) == sum(map(int, counts)) > 0, name)
        for method, cls, status in results:
            key = cls + "." + method
            require(key not in tests[platform], "Duplicate " + key)
            tests[platform][key] = status
        if rows:
            batches = BATCH.findall(log)
            times = ";".join(f"{label}={round(float(t)*100)}" for label, t in sorted(batches))
            require(len(batches) == len(set(label for label, _ in batches)) == len(counts) and
                    times == row["batches"] and
                    re.search(r"run_tests.py -j (\d+)", log)[1] == row["workers"] and
                    seconds(start, step["started_at"]) == int(row["before"]) and
                    seconds(step["completed_at"], job["completed_at"]) == int(row["after"]), name)
    return tests, checks


def main():
    reference, gates = inspect(BASE, {})
    require(len(reference) == 5, BASE)
    for cases in reference.values():
        require(len(cases) == 669, BASE)
        # The two original resize scenarios now have independent test IDs.
        cases["test_tui.App.test_estimated_speed_keeps_its_place_before_download"] = cases[
            "test_tui.App.test_estimated_speed_keeps_its_place_as_the_terminal_shrinks"]
    runs = defaultdict(dict)
    expected = {run: rev for rev, ids in SUCCESSFUL.items() for run in ids}
    with Path(__file__).with_name("timings.csv").open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            require(expected.get(row["run"]) == row["revision"], row["run"])
            require(row["job"] not in runs[row["run"]], row["job"])
            runs[row["run"]][row["job"]] = row
    require(set(runs) == set(expected), "Incomplete run list")
    for run, rows in runs.items():
        require(inspect(run, rows) == (reference, gates), run + " changed results or checks")
        print(run, "OK")


if __name__ == "__main__":
    main()
