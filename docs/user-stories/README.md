# User stories

- **[Acceptance stories](acceptance.md)**: what kiln promises today, each criterion with the test that checks it and its last result. This is the list kept up to date.
- **Ten simulated journeys**, below: dated reports of simulated runs of `core@4f2182b`, the code of 20 December 2026, before 1.4.2. They are kept as written, and their source links go to that commit. Read "Since then" first for what has changed.

## Since then

| Report | Finding | Now |
| --- | --- | --- |
| [01](01-first-run.md) | `get --help` failed; no size before the download; an empty weights file was offered to start | Fixed in 1.4.2: `get --help`, `get --dry-run` and a question before the download; an empty file is no model, and the board names it |
| [02](02-windows-upgrade.md) | An llama.cpp build that could not be read passed as current | Fixed in 1.4.2: it says that it cannot check the build, before and after an update |
| [03](03-opencode.md) | Removing kiln lost the earlier default; a hidden provider became the default | Fixed in 1.4.2. A provider hidden by another of OpenCode's global config files is fixed since, see [Unreleased](../CHANGELOG.md#unreleased) |
| [04](04-cursor.md) | Disconnecting left a disabled model enabled | Fixed in 1.4.2 |
| [05](05-agent-slots.md) | None. It suggested showing the adjusted window | `kiln slots` shows it since 1.4.2 |
| [06](06-switching.md) | The hint after a cancelled switch left out the quant and draft choice | Fixed in 1.4.2: it prints the whole `kiln switch` command |
| [07](07-gpu-recovery.md) | None | Unchanged |
| [08](08-doctor.md) | Memory advice came before the advice to wait for a loading model | Fixed in 1.4.2 |
| [09](09-community-share.md) | `share --help` did not say that a preview creates the local ID | Fixed in 1.4.2 |
| [10](10-model-removal.md) | No preview; an unattended removal lost the path needed for a retry | Fixed in 1.4.2: `rm --dry-run`, and `--yes` deletes nothing while a link outside `models/` remains |

So the summary, the outcomes and the recommendations below describe that commit, not kiln today.

## Ten simulated user journeys

20 December 2026 · [`core@4f2182b`](https://github.com/Lampsdad/kiln-local-llm/commit/4f2182b1449dec422819be90812bb3dcbf0001cd) · 10 Gemini Helium runs, one at a time

**Kiln handled model selection, memory pressure and switching well. The clearest gaps appeared when users tried to undo client setup.** OpenCode lost a previous default after connecting to a running model. Cursor left a previously disabled model enabled. Both commands reported success. I would fix these two cases first.

Three stories passed, five passed with friction and two were partial. A **pass** met the stated goals. **Pass with friction** means the user reached the goal but encountered misleading guidance, a missing preview or an awkward recovery step. **Partial** means a requested outcome was lost.

### Story index

| User and report | Outcome | Key observation | Tests replayed |
| --- | --- | --- | ---: |
| [01 · Student on a data cap](01-first-run.md) | Pass with friction | 12 GB led to the correct 9B file. Following only the setup prompts skipped the 6.6 GB estimate. | 2 |
| [02 · Windows workstation owner](02-windows-upgrade.md) | Pass with friction | Declining stopped the update. An unreadable version after an update was presented as current. | 8 |
| [03 · Privacy-conscious OpenCode developer](03-opencode.md) | Partial | A hidden provider could become the default. Removing Kiln lost the prior selection. | 9 |
| [04 · Returning Cursor user](04-cursor.md) | Partial | The latest deferred change won. Disconnecting left a pre-existing disabled model enabled. | 33 |
| [05 · Engineering lead using pi](05-agent-slots.md) | Pass | Four slots left 124K for the main conversation. A saved preference respected a smaller window. | 12 |
| [06 · Pair-programming host](06-switching.md) | Pass with friction | Switching preserved the URL and key. The restart hint after cancellation omitted the old quant and draft choice. | 24 |
| [07 · 3D artist sharing a GPU](07-gpu-recovery.md) | Pass | After the render ended, restarting restored the planned 128K window and two slots. | 16 |
| [08 · Help desk engineer](08-doctor.md) | Pass with friction | Passive diagnostics sent zero generation requests. A memory warning could override the loading advice. | 18 |
| [09 · Community contributor](09-community-share.md) | Pass | The report stayed local. A persistent random ID links successive reports from the same checkout. | 14 |
| [10 · Lab storage administrator](10-model-removal.md) | Pass with friction | Reviewed deletion freed 64 MiB. An unattended run retained the outside link and lost the path needed for a retry. | 17 |

### Recommended changes, in order

1. **Restore client preferences.** Add a connect, reconnect and disconnect test for each client with existing settings and a serving model. Verify that OpenCode restores the previous default, skips hidden defaults and preserves later manual changes. In Cursor, compare both enabled and disabled lists after disconnect.
2. **Make recovery instructions match the remaining state.** Show an exact restart command after a cancelled switch. Explain the limits of a second removal attempt before deleting the last known model path. During loading, show the wait instruction before speculative memory advice.
3. **Make download decisions easier to verify.** Point to the size estimate before the Unix download. Distinguish an unknown build from a verified upgrade. Direct users with empty weight files to Doctor.

### Method and confidence

The fetched `core` tip matched `origin/core` and was 42 commits ahead of `origin/main`. Each story ran in its own archive of tracked files from that commit, with an isolated home directory. Each Gemini Helium subagent finished before the next one started. The reports combine their observations with my follow-up checks.

I reran **153 targeted repository tests** from a fresh archive on Linux with Python 3.14.11. All passed. The community fixture emitted three unclosed-file warnings. The counts above cover that single replay, excluding duplicate agent runs and follow-up probes. The passing tests and partial stories are consistent. Existing client tests check selected fields or a disconnected server, leaving the full restoration cases uncovered.

The runs exercised real Kiln code with temporary configuration files, SQLite databases, hard links, launcher stubs and loopback HTTP fixtures. They did not measure GPU performance, run native Windows or macOS, load model weights, operate real editors, establish public tunnels or publish reports. These are simulated workflows, so the outcomes describe the tested cases and cannot estimate how often users encounter each problem.
