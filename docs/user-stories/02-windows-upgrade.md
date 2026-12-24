# 02 · Upgrading before downloading Qwen4

**Pass with friction** · Windows behavior simulated on Linux · Gemini Helium · `core@4f2182b` · [All stories](README.md)

As a Windows workstation owner with llama.cpp b11355, I want to decline or approve an upgrade before downloading Qwen4, so I can keep using my working setup if the update fails.

## What would count as success

Qwen4 needs b13005. Declining must leave the installed build alone. A failed or insufficient update must stop the model transfer. A verified compatible update should let the user continue.

## What happened

All eight [upgrade tests](https://github.com/Lampsdad/kiln-local-llm/blob/4f2182b1449dec422819be90812bb3dcbf0001cd/.github/scripts/test_download.py#L51) passed. With the Windows branch selected in the fixture, the agent replayed the decision before the quant menu, package installation and model transfer.

- **Decline.** Entering `n` stopped the flow without calling the updater. Kiln confirmed that nothing had downloaded.
- **Accept, update fails.** One updater call returned 1. Kiln stopped and suggested running `kiln update` before trying the download again.
- **Accept, update succeeds.** The second build read returned b13050. Kiln allowed the download and named the intended backup, `llama-bin-b11355`. A separate replay with b12999 blocked the download.
- **No interactive terminal.** A known old build triggered the updater without another prompt. If the initial build read returned 0, indicating an unknown version, Kiln continued without an update or warning.

## The unverified upgrade

A follow-up replay gave the updater a successful exit code but made its new version unreadable. Kiln printed “llama.cpp is up to date. On to the download.” The code deliberately permits unknown versions, but that message claims more than the check established. Say that verification failed, and present the required build before proceeding.

**Replay.** Run `python3 -B .github/scripts/test_download.py Upgrade -v`. With `.github/scripts` on the Python path, call `test_download.Upgrade().check([11355, 0], nt=True)` for the ambiguous success. The [version check](https://github.com/Lampsdad/kiln-local-llm/blob/4f2182b1449dec422819be90812bb3dcbf0001cd/kiln/core/download.py#L156) returns false to allow [the Windows flow](https://github.com/Lampsdad/kiln-local-llm/blob/4f2182b1449dec422819be90812bb3dcbf0001cd/kiln/core/download.py#L454) to continue. The tests mocked the terminal, build reads and updater. They did not execute Windows batch files, create backups or fetch weights.
