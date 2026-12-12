"""Replay the recorded GitHub Actions timings. Python 3.8+, no dependencies."""
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median


def bounds(row):
    """Return the lower bound, a feasible finish and the unlimited-worker optimum."""
    if not row["batches"]:
        # Non-test jobs are unchanged in this model.
        return (100 * int(row["end"]),) * 3
    workers = int(row["workers"])
    durations = sorted((int(pair.split("=")[1]) for pair in row["batches"].split(";")),
                       reverse=True)
    fixed = 100 * (int(row["before"]) + int(row["after"]))
    # A worker must run the longest batch. All workers must cover the work.
    lower = max(durations[0], (sum(durations) + workers - 1) // workers)
    # At least two of the largest k+1 batches must share one of k workers.
    if len(durations) > workers:
        lower = max(lower, durations[workers - 1] + durations[workers])
    loads = [0] * workers
    for duration in durations:
        loads[loads.index(min(loads))] += duration
    return fixed + lower, fixed + max(loads), fixed + durations[0]


def verify(path):
    runs = defaultdict(list)
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            runs[row["run"]].append(row)
    if not runs:
        raise ValueError("No timing data")
    groups = defaultdict(list)
    print("run          actual   lower  feasible  unlimited  job-sec  limiting job")
    for run, jobs in runs.items():
        times = [bounds(j) for j in jobs]
        lower, upper, unlimited = map(max, zip(*times))
        critical = jobs[max(range(len(jobs)), key=lambda i: times[i][0])]
        wall = int(critical["wall"])
        cost = sum(int(j["end"]) - int(j["delay"]) for j in jobs)
        if len(jobs) != int(critical["jobs"]) or len(set(j["job"] for j in jobs)) != len(jobs):
            raise ValueError("Missing or duplicate jobs in " + run)
        if lower != upper:
            raise ValueError("Bounds do not prove an optimum for " + run)
        print(f"{run}  {wall:5d}  {lower/100:6.2f}  {upper/100:8.2f}  "
              f"{unlimited/100:9.2f}  {cost:7d}  {critical['job']}")
        groups[critical["revision"]].append((wall, lower / 100, upper / 100, unlimited / 100, cost))
    print("revision     median seconds (actual, lower, feasible, unlimited, job-seconds)")
    # These two revisions have the same Git tree.
    if "468ec7b" in groups and "1addd01" in groups:
        groups["combined 8-worker"] = groups["468ec7b"] + groups["1addd01"]
    for rev, values in groups.items():
        print(rev, *(median(col) for col in zip(*values)))


if __name__ == "__main__":
    verify(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("timings.csv"))
