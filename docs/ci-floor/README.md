# What limits kiln CI?

**Keep 12 jobs and up to eight test processes per job.** All six hosted runs passed in 41–50 seconds. The median of 44.5 seconds is **11.8× faster** than the [525-second main run](https://github.com/Lampsdad/kiln-local-llm/actions/runs/48680728876). The first three runs alone gave 12.5×. The additional three used the identical Git tree, `5a79e7206422cd45ae06301faa80eb6d817ddfbe`.

The **proven median scheduling optimum is 42.93 seconds** for those six recorded workloads. Allowing unlimited workers in each job would lower it to 42.10 seconds. These are optima for replaying the measurements. Runner availability, machine speed, finer test splits, different fixtures and a different application revision can all change the result.

## Experiments

These are consecutive dispatches within each configuration, using the same published application at `0a77811`. Only CI files and tests changed from published main. All variants used the same tests as `468ec7b`. Time runs from workflow creation to the completed run's last update, including queueing and cleanup. The last column adds all job durations within each run and takes the median over successful runs. It measures occupied runner time before billing rules.

| Configuration | Jobs | Elapsed seconds with links to logs | Median elapsed | Median runner seconds |
|---|---:|---|---:|---:|
| Eight workers, `468ec7b` | 12 | [42](https://github.com/Lampsdad/kiln-local-llm/actions/runs/48907620531), [41](https://github.com/Lampsdad/kiln-local-llm/actions/runs/48907727950), [44](https://github.com/Lampsdad/kiln-local-llm/actions/runs/48907826671) | 42 | 304 |
| Twelve workers, `0eb8022` | 12 | [51](https://github.com/Lampsdad/kiln-local-llm/actions/runs/48908812382), [46](https://github.com/Lampsdad/kiln-local-llm/actions/runs/48908917844), [41 failed](https://github.com/Lampsdad/kiln-local-llm/actions/runs/48909022218) | Disqualified | 305 |
| Sixteen workers, extra Linux and Windows groups, five Windows Git partitions, `1acdb90` | 16 | [41](https://github.com/Lampsdad/kiln-local-llm/actions/runs/48909151471), [43](https://github.com/Lampsdad/kiln-local-llm/actions/runs/48909248098), [51](https://github.com/Lampsdad/kiln-local-llm/actions/runs/48909337509) | 43 | 418 |
| Ten workers on Linux, eight elsewhere, four Windows Git partitions, checkout credential persistence off, `90ebf47` | 12 | [61](https://github.com/Lampsdad/kiln-local-llm/actions/runs/48909468051), [67 failed](https://github.com/Lampsdad/kiln-local-llm/actions/runs/48909597858) | Disqualified | 303 |
| Eight workers, repeated after the experiments, `1addd01` | 12 | [45](https://github.com/Lampsdad/kiln-local-llm/actions/runs/48909782015), [48](https://github.com/Lampsdad/kiln-local-llm/actions/runs/48909899102), [50](https://github.com/Lampsdad/kiln-local-llm/actions/runs/48910013129) | 48 | 303 |

The 16-job variant had a 43-second median and tied the best observed time of 41 seconds. It used 418 runner-seconds against 303.5 for the combined eight-worker trials, about 38% more. The 1.5-second difference in elapsed medians is smaller than the variation between runs of the same workflow. The sample cannot establish a reliable speed advantage for either layout. Every successful run of the chosen layout beat the 52.5-second target. The baseline is a single push and the benchmarks were manual dispatches.

## Why the scheduling bound is exact

Hold each job's test group, worker limit, elapsed time before the test step, elapsed time after it and individual batch durations fixed. Jobs run concurrently. A batch runs on one worker without interruption. Reordering is free and workers can start immediately. The model omits any extra dispatch overhead and time between the last job and GitHub marking the workflow complete.

For a job with `k` workers, sort the batch durations from longest to shortest. The test step must take at least the largest of these three values.

1. The duration of the longest batch.
2. The sum of the durations divided by `k`, rounded up to the next centisecond in the discrete replay.
3. The sum of the two shortest among the longest `k+1` batches, when that many exist. At least two of those batches must share a worker.

Add the job's fixed time before and after testing. Keep each non-Python job's observed finish time. The latest of these bounds is a lower bound for the workflow. To show it is attainable, [verify.py](verify.py) places batches longest first on the next available worker in each job. This heuristic can miss an optimum in general. **Its feasible finish equals the lower bound in all 12 successful replays.** The verifier fails if they differ. With unlimited workers, all batches start together and only the longest matters.

For example, [the 45-second run](https://github.com/Lampsdad/kiln-local-llm/actions/runs/48909782015) spent 20 seconds getting to Python 3.13 tests on Ubuntu and three seconds finishing afterward. The eighth and ninth longest batches took 10.37 and 9.07 seconds. That gives an unavoidable 20 + 10.37 + 9.07 + 3 = **42.44 seconds**. The constructed schedule finishes by then. In the other five eight-worker runs a single batch plus fixed time determined the optimum.

The six optima in dispatch order were 40.78, 38.17, 43.42, 42.44, 47.16 and 48.56 seconds. Their median is the average of 42.44 and 43.42. GitHub reports timestamps to whole seconds and the runner prints durations to hundredths. The decimals make the calculation reproducible. Each of the two fixed intervals can be off by about a second. The 1.57-second difference between medians includes measurement and dispatch overhead. It is not a promise of recoverable time.

## Integrity checks

[The audit](audit.py) checks job and step results, timings and test outcomes against the original GitHub logs. Each successful run retained every original test ID exactly once per OS and Python pair, including the same skip reasons. The two terminal-resize scenarios now have separate IDs and still exercise both widths, all 20 heights per width and all assertions. That yields 670 cases on each of five pairs, with 2,993 passes and 357 expected skips in total. The audit also checks the shell, line-ending, repository hygiene, compilation, Textual, macOS Bash and Windows smoke steps.

Matching results alone cannot prove equivalent assertions. The benchmark diff is confined to the workflow, runner, test fixtures and tests. It retains real loopback HTTP and subprocesses while changing test timing, DNS assumptions for a simulated host and readiness synchronization. The resize tests each still request 40 sequential pauses of 0.2 seconds. Splitting those sequences or changing their timing would require a separate review of what the tests exercise.

Both failed experiments returned a stale tunnel URL in `test_a_fresh_start_ignores_an_old_log` on Ubuntu 3.12. The failures stand. Neither was retried to obtain a pass or counted as a timing win. The published helper starts the child that truncates the log in the background, then reads the log. A scratch copy which truncated the log before launch passed all seven helper tests locally. This is a possible race, and a single passing run cannot establish causality. The helper and its test were already absent from the local `core` checkout.

Hosted tests used published main plus CI changes only. The separate local `core` snapshot ran 770 tests on Linux with Python 3.12 and Textual required. Eight, twelve and sixteen workers produced identical outcomes, 725 passes and 45 skips. Separate failure-injection checks verified empty discovery, failed assertions, import errors and a nonzero child exit make the runner fail. No unpushed application changes were published.

## Reproduce

From the repository root, run the following with Python 3.8 or later.

```sh
python3 docs/ci-floor/verify.py
python3 docs/ci-floor/audit.py
```

The first command uses only [timings.csv](timings.csv) and the standard library. Each row describes one job. `wall`, `delay`, `end` and `before` measure seconds from workflow creation to workflow completion, job start, job completion and test start respectively. `after` measures seconds from test completion to job completion. Batch durations are centiseconds.

The second command uses an authenticated GitHub CLI with Actions read access while the logs are retained. It checks the baseline and all 12 successful runs against GitHub. The two failed dispatches are linked in the table and excluded from the replay. The temporary branch was deleted after the experiments.
