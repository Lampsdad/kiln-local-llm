# Changelog

Notable changes to the scripts. Dates are the commit dates on `main`.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Security

- **A stranger could give Cursor another address, and with it your API
  key.** cloudflared logs the URL of each request that fails, and kiln
  took the last address in that log as the tunnel's own. Someone who knew
  your tunnel's hostname, but not the key, could request a URL that names
  an address of theirs while no server was behind the tunnel, as during a
  `kiln switch` or, on Linux, a restart. The switch, or the next
  `kiln cursor`, then pointed Cursor there. kiln now takes the first
  address, which cloudflared writes before it takes any request. This was
  shown in kiln with a log line written by hand after cloudflared
  2026.3.0's source, not through a live tunnel. It needs cloudflared's
  default transport, QUIC; the http2 fallback does not log the URL. If
  Cursor's base URL was ever a `trycloudflare.com` address you do not
  recognize, run `kiln key rotate`.

- **`kiln bench` and `kiln quality` left the public tunnel open** after
  they stopped the server behind it, so it led to whatever took the port
  next. They now close it and give Cursor its own settings back, as
  `kiln stop` does.

- **Windows: `kiln start` could put another program on the internet.**
  Where a WSL or Docker container answers on `127.0.0.1:8080` in place of
  the model, it now opens no tunnel and says why.

- **Windows: `api_key.txt` could stay readable by other accounts**, or be
  given to the wrong one, when the account's name did not resolve (Entra
  ID, some domains), or when the file had rights of its own rather than
  inherited ones. Its access list is now replaced with one that names only
  the account's own ID, then read back, and `kiln key` says so when that
  fails. `kiln key rotate` no longer shows
  the old key as a new one when the file cannot be deleted.

- **`kiln tui` showed API keys.** The benchmark screen printed the whole
  key, and a key under 16 characters was mostly visible in the Server
  panel. The first is now masked and the second hidden.

- **`kiln quality` downloaded its text to a fixed name in `/tmp`**, which
  another user of the machine could have prepared. It uses a private
  folder.

### Fixed

- **A GPU driver that hangs no longer hangs kiln.** When the driver stopped
  answering, seen under WSL, kiln waited for `nvidia-smi` without end, and
  each new kiln left one more process behind that nothing could end. It
  now gives up at its time limit, says that `nvidia-smi` did not answer,
  and starts no other while one is stuck.

- **A model with only some of its parts downloaded** was listed as
  installed on the status board and in the Windows menu, and could not
  load. It now counts once every part is there.

- **Asking for help could act.** `kiln disable tunnel --help` closed the
  tunnel, `kiln key rotate -h` replaced the key and `kiln key set -h` made
  the key `-h`. They now print help, as `kiln tui --help` does, and
  `--help` on a client command no longer creates a key.

- **macOS and Linux: `kiln update` replaced a CUDA build with a Vulkan one
  when the NVIDIA driver did not answer.** It now stops and changes
  nothing.

- **`kiln cursor --off` was forgotten** when you ran it with Cursor open
  and then stopped or started kiln. It now holds until Cursor closes.

- **`kiln cursor --url` lasted only until the next start or stop.** Cursor
  now stays on an address of your own until you run `kiln cursor` without
  `--url`, or `--off`. After `kiln stop` it therefore still points there.
  See [clients.md](clients.md#getting-a-url-that-does-not-change).

- **Cursor's *Use OpenAI API Key* came back on** at the next start after
  you had switched it off. It stays off until you run `kiln cursor`.

- **macOS and Linux: closing the terminal of `kiln start`** left Cursor on
  a dead address and the judge running. It now shuts down as Ctrl+C does,
  and so does the benchmark run without the app.

- **A window made smaller by another program was kept for good.** When one
  took memory during a load, every later start reused the small window.
  The next start now tries the full one, and a window that has worked is
  not replaced by a smaller one.

- **Linux and macOS: the tunnel no longer updates cloudflared by itself**,
  which could end the tunnel or move it to another address under a running
  model. `kiln setup` installs it and your package manager updates it.

- **`kiln switch` gave up while the model was reading a long prompt.** It
  now waits, as for any reply.

- **`kiln get` measured the wrong space.** It counted what a stopped
  download already holds as still needed, and looked at the checkout's
  disk where `models/` is a link to another.

- **`kiln get` on macOS and Linux:** Ctrl+D at a question started the
  download and now means no. A failed download says why, and how to go on,
  instead of a Python traceback. A model too large for the card is called
  that, not a GPU that could not be sized.

- **macOS and Linux: `kiln start` with nothing downloaded named the 27B on
  every card.** It names this card's model. A missing `QUANT` is named in
  the command that fetches it, in `kiln switch` too.

- **`kiln status` was wrong in several states.** It has a third server
  state, `loading`, and no longer says Cursor follows a tunnel that is not
  there, that a GPU it cannot read is too small, or, on Linux, that the
  cloudflared setup installed is missing. An error from `nvidia-smi` is no
  longer shown as the GPU's name.

- **`kiln start` said things that were not so.** With `--no-mtp` it blamed
  a missing head, after a `kiln stop` during the load it reported a crash,
  and on macOS and Fedora it called a refused tunnel public.

- **A key with a quote or a backslash** could make `kiln start` on macOS
  and Linux wait for ever, on a llama.cpp build that asks for the key on
  `/health`.

- **`kiln key rotate` on macOS and Linux** says that the server has to be
  restarted before the new key counts.

- **Comments you add to a client's config are kept.** kiln's rewrite drops
  them, and saved only the first version. A later one now goes beside it
  as `*.kiln.bak2`, then `*.kiln.bak3`.

- **OpenCode with more than one global config file.** kiln now finds an
  allowlist or a denylist in any of them, and keeps following when a
  second file appears.

- **`kiln pi --remove` did half the job when `settings.json` could not be
  read.** It now changes nothing and says so.

- **`kiln cursor --off` with two kiln checkouts** says when it cannot know
  your earlier base URL, and names the backup that has it. A write to
  Cursor's database that fails no longer loses your own settings.

- **The judge:** a file write over 256 KB became a prompt that blamed the
  judge; up to 4 MB is now judged. `kiln disable judge` keeps a
  `hooks.json` of your own that held no hooks, and no longer says it
  removed one it kept.

- **`kiln quality` reused a reference pass that had been cut short.** It
  now deletes an unfinished one. If you ever interrupted one with an older
  kiln, delete `models/kld-base-qwen3.8.dat` once.

- **The benchmark** no longer measures another program's server as the
  model, forgets the setup you chose when you measure another model, or
  fails every setup with an 8K window. `kiln share` no longer reports a
  setup that loaded and failed later as one that did not load.

- **`kiln tui` did not open, or crashed,** on a damaged file in `.kiln/`
  or a `kiln-benchmark.json` it could not write. Its Tunnel row no longer
  promises a tunnel that is off, and at 30 rows a fidelity check no longer
  pushes Run statistics away.

- **`kiln doctor` blamed other GPU programs** for the memory of a model
  that was still loading.

- **A relative `--config` or `--db` is taken from the folder you are in**,
  not from kiln's.

- **`kiln self-update` told you to clone again when git refused the
  folder**, because another user owns it for example. It now shows git's
  own message. A damaged cache no longer ends the update notice for good.

- **Windows: `kiln` ended without a word where only pyenv-win's
  `python.bat` was on PATH.** It now says that Python was not found.

- **Windows: `kiln setup`** takes a cloudflared that is already on PATH,
  as from winget, and says when it needs an Administrator prompt. Setup
  and `kiln update` fail, rather than report success, when an NVIDIA PC
  did not get the CUDA runtime. `kiln path` handles folder names outside
  ASCII in more regional settings.

- **A setting that cannot be saved is one line, not a traceback**, for
  `kiln default`, `slots`, `enable` and `disable`.

- **macOS and Linux:** an exported `CDPATH` no longer breaks `kiln.sh`,
  and `cursor_tunnel.sh` starts where there is no `/run/user` folder.

### Changed

- **kiln reads the models folder and its settings once per refresh**, not
  once per question. With every model family on disk that is 34 file
  lookups instead of 647, which shows most when the folder is on a
  Windows drive and kiln runs in WSL.

- **Commands such as `kiln switch`, `kiln doctor` and `kiln tui` start
  faster**: one Python checks the feature and runs it. `kiln get` looks
  for `huggingface_hub`, and installs it, only when there is something to
  download.

- **`kiln key set` takes one key of plain ASCII, with no space at either
  end.** On Windows it also refuses an unquoted key that ends in `=`,
  which cmd drops. It kept only the first word of a passphrase without quotes, and
  stored keys that kiln's own requests could not use. A key you have now
  still works as before.

- **`kiln start` refuses a second model name**, which it used to ignore.

- **macOS and Linux: `kiln get both` asks once**, with the total of the
  two builds, and says when only one of them fits.

- **`kiln start` says more.** It says why the draft model is off, when a
  busy card leaves less than the 96K an agent needs, and when it cannot
  use `KILN_SLOTS` or `KILN_CACHE_RAM`.

- **`kiln judge test --limit N` takes its cases from the whole set.** The
  first 40 were all but one safe, so its score is not comparable with an
  earlier one.

- **`kiln tui` without a terminal** says so and exits with an error
  instead of hanging.

- **Windows: the menus of `kiln start` and `kiln get` come from one
  list**, `kiln/core/menus.py`, in the registry's order. They print what
  they did, and the first opens sooner: one Python answers what took
  three.

- **Windows: without Python, `kiln start` offers the two models it can
  start**, the Qwen3.8-27B builds. It listed all 13, and most of them
  ended in "unknown variant".

### Removed

- **The old Python paths in `scripts/`**, `scripts/hardware.py` and nine
  more, which 1.4.2 kept for one release. Use
  `python kiln/__main__.py hardware`. If you update from 1.4.1 or older,
  stop kiln first: a server started before the update still calls them
  when it stops.

## [1.4.2] — 2026-12-22

### TLDR

- **Switch models without changing the address.** `kiln switch 9b`
  keeps the port, the key and the public URL, and brings the old model
  back if the new one fails to load.
- **Starts recover by themselves.** On NVIDIA, `kiln start` counts the
  memory other apps hold and retries with a smaller window when a load
  runs out. `kiln doctor` checks the whole setup and says what to fix.
- **A local judge for coding agents, opt-in.** `kiln enable judge` has
  the model you serve allow, ask about or deny each tool call in
  OpenCode, pi and Cursor.
- **Subagents at once, opt-in.** `kiln slots N` runs up to N
  conversations in one window.
- **A live dashboard in `kiln tui`**: activity on one side, speeds,
  cache and context on the other. Models are ranked by intelligence.
- **Muse Glimmer 1.5 30B**, opt-in: up to 960K of context on 32 GB.
- **llama.cpp upgrades everywhere.** `kiln update` works on macOS and
  Linux, `kiln get` upgrades when a model needs it, and the build it
  replaces is kept by number.
- **Turn off what you do not use**: `kiln features`, `kiln disable`.
  **Pick your own default model**: `kiln default`.
- **Safer by default.** The tunnel closes when the server behind it
  ends, `--help` never acts, downloads and deletions can be previewed,
  and an empty file no longer counts as a model.

### Upgrading

- Run `kiln self-update` (`./kiln.sh self-update` on macOS and Linux),
  then `kiln stop` and `kiln start` if a model is running: a server
  started before the update is not watched by the new code.
- Muse Glimmer needs llama.cpp b13489 or newer. `kiln get` offers the
  upgrade; `kiln update` does it on its own.
- `kiln get` now asks before it downloads, but only at a terminal.
  `--yes` skips the question.
- If you call files under `scripts/` yourself: `benchmark` and
  `quality` are gone (use `kiln bench` and `kiln quality`), and the
  Python files there work for this release only.

### Added

- **See a download or a removal before it happens.** `kiln get
  --dry-run` lists the files and the size without installing, upgrading
  or fetching anything, and a normal `kiln get` at a terminal asks
  first; `--yes` skips the questions. `kiln rm VARIANT --dry-run` lists
  the files and hard links it would delete.

- **Automatic startup recovery.** `kiln start` accounts for VRAM in
  use on NVIDIA and retries with a smaller context after allocation
  failures. [`kiln optimize`](reference.md#kiln-optimize) shows the
  working settings, forgets them with `--reset`, or restores a working
  llama.cpp backup with `--restore`. The TUI warns about sustained
  slowdowns on a nearly full GPU, says on a Window line of Run
  statistics what the last start chose and why (`932K of 960K · 1.9 GB
  in use by other apps`), and turns the optimizer on or off with `w`.

- **`kiln doctor`**, also `h` in the app, checks the setup, model files,
  local server and client settings. It tests a short reply and a tool
  call without executing anything the model returns. `--no-inference`
  skips those requests and `--json` prints the results for sharing.
  See [the reference](reference.md#kiln-doctor).

- **`kiln switch`: change models without changing the address.**
  `kiln switch 9b` checks the new model's files, llama.cpp build and fit
  first, then waits for replies in progress (`--wait`, `--force`). It
  restarts through the same launcher as `kiln start` on the same port
  and key, and keeps a public tunnel at the same URL. Clients are moved
  only once the new model answers as asked. A failed load brings the
  previous model back, once. `kiln switch --back` returns to the
  previous setup, and `kiln switch --cancel`, `c` in the app or
  `kiln stop` cancels one in progress. In `kiln tui`, `s` on another
  model while one serves asks to switch. See
  [reference.md](reference.md#kiln-switch).

- **Community speeds: `kiln share`.** `kiln share` turns what the
  benchmark measured into a report: GPU, kiln and llama.cpp versions,
  and per model and quant the speeds and the window that loaded. It
  has no paths, names, keys or addresses. kiln prints a link that opens
  a GitHub issue with the report filled in, and sends nothing itself.
  Accepted reports ship in `kiln/core/community.json`. `kiln hardware`
  shows what other machines with your GPU measured, and so does the
  Estimated speed panel in `kiln tui` until the benchmark has measured
  that model here. A new issue form (`community_report.yml`) takes the
  reports. A maintainer adds them with
  `.github/scripts/community_table.py`. See
  [reference.md](reference.md#sharing-your-speeds).

- **Features can be turned off.** `kiln features` lists what kiln adds
  on top of serving a model (OpenCode, pi, Cursor, the tunnel, the
  update check, the benchmark, the TUI), `kiln disable NAME` turns one
  off and `kiln enable NAME` turns it back on. A feature that is off
  has no verb, no row on the status board, no hint and no TUI key, and
  `kiln start` skips its step. The switches are kept in
  `.kiln/config.json`; with no file, kiln behaves exactly as before.
  `kiln disable` refuses while another feature needs the one named,
  and says which. Turning a feature off undoes what it had set up:
  `kiln disable cursor` gives Cursor its own settings back, and
  `kiln disable tunnel` closes a tunnel that is up. See
  [reference.md](reference.md#turning-features-off).

- **A dashboard in `kiln tui` while a model serves.** The bottom of
  the screen becomes two panels, half each. Activity says what happened
  to the server (it started, loaded, refused a key, failed a request),
  each line with its time of day and the same thing again counted
  (`×3`) instead of repeated; `v` shows the log as written. Run
  statistics has numbers only, each line labelled: what the server is
  doing now, a bar for each recent reply with the slowest and fastest
  speeds, prompt speed and time to the first token, how much of the
  prompts came from the cache, the draft model's acceptance, requests,
  tokens, how full the context is, and the GPU's load (NVIDIA). One
  line gives the all-time totals, kept in `.kiln/usage.json`. `e`
  explains every line. Neither panel repeats the other: a request that
  went well is in the numbers and has no line in the log. Under 100
  columns, `a` switches between the two. Downloads and other jobs
  still show their own output while they run. See
  [reference.md](reference.md#the-full-screen-app).

- **Agents taking turns, counted.** Unless you set more slots (next),
  kiln runs one conversation at a time, so an agent and its subagents
  share the server by turns. Run statistics now has an Agents line
  once two conversations have shared it: how many requests came from
  another conversation than the one before, the time changing over
  took in all, and how many requests had to wait for another. It is
  read from llama.cpp's log, which does not say which app or subagent
  a request is from, so the line counts conversations and not agents
  by name.

- **Subagents at once, opt-in: `kiln slots N`.** The server can run
  up to N conversations at once, the main one and N-1 subagents, in
  the one window it opens (`--parallel N --kv-unified`), not in N
  parts of it. On a 5090 four subagents finished in about three
  quarters of the time they took on one slot, and a short request
  beside them, such as the judge's, was answered in 2 to 3 s instead
  of 6.
  `kiln slots` alone says what the window of the model you start has
  room for, and `e` in `kiln tui` lists it for every model on disk:
  kiln counts 96K tokens for the main conversation and 32K for each
  other slot, four at most, and a model whose window has no room
  starts with one slot whatever is set. It is kept in
  `.kiln/config.json` and the next start uses it; `kiln slots 1` goes
  back. OpenCode and pi are told the window less 32K for each other
  slot, so that the subagents have room beside a full main
  conversation: 124K of Qwen4's 228K with four slots on a 32 GB card,
  192K with two. The Agents line shows the slots and the most
  requests that have run at once, and with one slot, a window with
  room for more and requests that have waited, it names the setting
  to try. `KILN_SLOTS=N` sets it for one start. The benchmark always
  measures one slot. See
  [reference.md](reference.md#agents-and-subagents).

- **A local judge for tool calls in OpenCode, pi and Cursor, opt-in.**
  With a hosted model a coding tool can have a second model decide
  which tool calls need you. With a local model nothing did.
  `kiln enable judge`, or `j` in `kiln tui`, adds that: a small service
  on `127.0.0.1:8081`, started at once beside a model that is serving
  or by the next `kiln start`, and a plugin in OpenCode's plugins
  folder, an extension in pi's and a hook in Cursor's `hooks.json`, for
  each that kiln has connected. Each tool call that could change
  something is then allowed, asked about (the tool's usual prompt, with
  the reason) or denied. Cursor lets a hook ask only about terminal
  commands, so there an ask on a file write, a delete or an MCP tool
  blocks the call and tells the agent to ask you; reply
  `kiln approve` and that same call runs once. While it is on,
  `kiln start` opens two slots where the window has room for a second:
  beside a 2,048-token reply Muse Glimmer answered the judge in 24 s on
  one slot and in 1 s on two. The judge is the model
  kiln already serves, asked one short question, so there is nothing
  more to download. On 224 labelled tool calls kept out of tuning,
  Muse Glimmer 30B gave the right answer on 99.1% and Qwen4-35B-A3B on
  97.3%; both blocked all 38 dangerous ones, and Qwen4 let one deletion
  of build output run that should have asked. `kiln judge test` scores
  whatever model you serve. It fails closed: no judge, a slow judge or
  an unreadable answer becomes the prompt. Sessions on another
  provider or model are left alone. `kiln judge` shows its state and
  `kiln disable judge` stops it and takes all three out. Tried end to
  end with Muse Glimmer in OpenCode 2.6.3 and pi 1.2.0, and Cursor's
  hook with the input Cursor documents, on Linux and Windows; not yet
  inside Cursor itself. See
  [clients.md](clients.md#auto-approve-with-a-local-judge).

- **Your own default model.** `kiln default VARIANT` makes a model
  the one a bare `kiln start` goes to: the model that starts on macOS
  and Linux, and what Enter picks in the Windows picker. In `kiln tui`,
  `f` does it for the chosen model, which gets a ◆; the app opens on
  it and `n` starts it. `kiln default` alone shows the setting and
  `kiln default none` takes it out. It is kept in `.kiln/config.json`.
  With none set, everything starts what it always did. A setup taken
  from the benchmark with Use selected is now this same default, where
  it used to hold for `kiln tui` alone. One taken before this version
  is not carried over: press `f` on the model, or Use selected again.
  See [reference.md](reference.md#commands-in-detail).

- **Muse Glimmer 1.5 30B, opt-in.** `kiln get glimmer-30b`, then
  `kiln start glimmer-30b`, runs Meta's new dense 30B from Meta's own
  GGUF repo: the 4-bit weights it was trained for, its vision projector
  and its DFlash drafter, 19.2 GB in all. A 24 GB card gets 268K of
  context and a 32 GB card 960K. On the 5090 it wrote code at 165–186
  t/s with the drafter and found a password hidden in a 921K-token
  prompt. It needs llama.cpp b13489 or newer. kiln never picks it for
  you. Its drafter is not an MTP head, so the start scripts, the status
  board, `kiln tui` and the benchmark call it DFlash; `--no-mtp` turns
  it off like any other. It takes `reasoning_effort` as `low`,
  `medium`, `high` or `xhigh` only, and `kiln pi` offers those. Not
  tried in Cursor, and not measured off NVIDIA. See
  [models.md](models.md#muse-glimmer-15-opt-in).

- **`kiln update` on macOS and Linux, WSL included.** It replaces
  `llama-bin/` with the newest llama.cpp build, picked as `kiln setup`
  picks it (the CUDA build matched to the driver, then Vulkan, then
  CPU; Metal on Apple Silicon), and keeps the build it replaces by its
  number, in `llama-bin-b13019/` for b13019, as `kiln update` now does
  on Windows too. It downloads
  nothing when the newest build is already installed and whole. It
  reinstalls a build that has lost its CUDA, Vulkan or Metal backend,
  or whose CUDA runtime is older than the driver now takes (12 under a
  13 driver). A new build that will not run on the machine never
  replaces the old one. It acts on the kiln checkout whichever folder
  you type it in. Before, the only way was
  `mv llama-bin llama-bin-backup && ./kiln.sh setup`, and that worked
  only from inside the checkout. A model already serving keeps running
  on the old build until its next start.

- **`kiln get` upgrades llama.cpp itself when the model needs a newer
  build**, on every platform, and then downloads it. Before, it stopped
  and printed the commands to run. At a terminal it asks first, since
  the new build is the one every model then runs on; in `kiln tui`, the
  download dialog says so before you confirm. If the upgrade fails, or
  you say no, nothing is downloaded, and it says why.

- **A download in `kiln tui` shows its progress bar**: how far each file
  has got, its size, the speed and the time left, at the bottom of
  Activity, redrawn once a second. Before, the app showed nothing
  between "Downloading" and "saved", so a 35 GB download looked as if
  it had stalled. huggingface_hub drew its bar only into a terminal, and
  the app reads the output from a file. It now draws it there too, on
  every platform, for every huggingface_hub kiln accepts (0.22 on) and
  every way it downloads (plain HTTP, hf_transfer, Xet). The Unix and
  Windows downloads now run the same fetch script.

- **Optional on-device fidelity check.** Press `b`, then `v` in the TUI
  to compare next-token predictions with published stock BF16 samples for
  Qwen4-35B-A3B and Qwen3.8-27B. Each reference
  ships with kiln and works offline. Results show top-token agreement,
  approximate prediction drift, and the catalog baseline where available.
  Earlier checks on
  the same GPU stay available when you switch quants or context sizes.
  Multiple installed quants can also be selected and timed in one run.

- **Generation speed against a bandwidth estimate.** For recognized
  GPUs, the benchmark compares MTP-off generation speed with the peak
  memory bandwidth divided by estimated active weight bytes per token.
  It is a rough ceiling that no real setup reaches: llama.cpp gets
  about a third of the way on Qwen4 on an RTX 5090.

### Changed

- **`kiln status` is one Python program on both platforms**
  (`kiln/core/board.py`) and answers in less than half the time.
  Without Python, `kiln.sh` and `kiln.bat` print a shorter board. An
  API key under 16 characters is no longer partly shown.

- **`benchmark` and `quality` `.sh` / `.bat` are now `sweep.sh` and
  `sweep.bat`.** `kiln bench` and `kiln quality` work as before.

- **`--help` works after every `kiln` command**, and a command that
  takes no argument, or an option kiln does not know, is an error.
  `kiln stop --help` used to stop the server.

- **Deleting a model frees its space when it is hard-linked.** A model
  file with another name (a hard link from a second checkout, a scratch
  folder or another app's model folder) kept its bytes after `kiln rm`
  or `D` in `kiln tui` deleted its name in `models/`, and both only
  warned that this "frees less". Now they find its other names, list
  them in the question, and delete them too. Windows lists a file's
  names itself. On Linux and macOS kiln looks through your home folder
  and then the rest of that disk, for 30 s at most, and says how many
  it did not find. A name another model in `models/` uses is kept, and
  each name is deleted only while it is still the same file. If any
  name is left, it says how many and how much space stays in use, and
  exits with an error. `--yes` alone still leaves the other names.

- **`kiln tui` keeps the numbers in view while a model serves.** At
  120x30 Run statistics showed two lines; the Models list now gives up
  rows first, down to one model, until it has six. The Agents line is
  always there now (`1 slot · one conversation at a time` until
  conversations share the server; it used to appear only then) and
  outlasts the token counts and the speeds. A new Window line says why
  the window is the size it is. `j` and `w` turn the judge and the
  window optimizer on or off, asking first. The Server panel's first
  line and Start row no longer break a fact across lines ("4 slots"
  once wrapped alone, "tunnel" / "on"). Help and `e` say what `s`,
  `c` and `q` do around a switch, what the Judge and Switch rows are,
  and what "Reported for" in Estimated speed means, and every line of
  both fits their box. `e` also says that a start on a busy NVIDIA card
  can open a smaller window than Models shows (`kiln optimize`).

- **`kiln tui` lists the smartest model your machine runs first.**
  Models used to list what was on disk, then the rest in a fixed
  order. Now it takes the card's memory, puts the models it runs
  properly first, the smartest at the top, with a new Intelligence
  column: each model's score on the Artificial Analysis Intelligence
  Index, 0 to 100, read on 2026-12-19. A model they have not scored
  from 0 to 100 shows its score on their Progress Index instead,
  marked `PI`, which is the scale the list is ordered by because it
  covers every rated model (`e` says what both are). Models the
  card runs only with a short window or a low-bit quant come next, and
  the ones that do not fit last. The two distills are on no index, say
  "unrated" and follow the rated models. A model that needs a newer
  llama.cpp than the one installed says so in the list whether or not
  it is on disk. The cursor still starts on the model `kiln start`
  would run, and ★ still marks kiln's default pick, which this does
  not change. Nor does it change the numbered menus of `kiln start`
  and `kiln get`. Where the terminal is too narrow for every column,
  the notes first lose what a mark or the name already says, and then
  Intelligence gives way. See
  [reference.md](reference.md#the-full-screen-app).

- **`kiln start` gives waiting conversations more system RAM.** A
  conversation that is not running is kept in system RAM, and
  llama.cpp keeps 8 GiB of them, oldest dropped first. A long main
  conversation and its subagents do not fit in that, and the one
  dropped is the main conversation, which is then read again from its
  first token. On a 5090, four subagents beside Muse Glimmer's 100K
  main conversation took 83 s, 28 s of it reading the main
  conversation again, and 61 s when it was kept. Every start now
  passes `--cache-ram` with half of system RAM less 4 GiB, 24 GiB at
  most, where that is more than llama.cpp's own (over 24 GB of RAM).
  It costs system RAM: it is a limit, not taken at the start, but
  subagents fill it, and after six minutes of four the server held 25
  to 31 GB on a 52 GB machine, against 12 GB before. Not on macOS,
  where the weights share that memory. `KILN_CACHE_RAM=0` goes back to
  llama.cpp's 8 GiB, and any other number sets it in MiB. See
  [NOTES.md](NOTES.md#slots-and-the-ram-cache).

- **The Python moved into a package, `kiln/`.** It has three layers:
  `kiln/core/` for what serving a model needs, `kiln/backends/` for
  what one engine's files and log mean, and `kiln/features/` for
  everything that can be turned off. There is one entry point,
  `python kiln/__main__.py NAME`, which `kiln.sh`, `kiln.bat` and the
  start scripts use. Nothing changes for `kiln` commands. If you ran a
  script by its path, `scripts/hardware.py --table` say, it still works
  for this release and then goes: use
  `python kiln/__main__.py hardware --table`. The layers and how to add
  a feature are in [CONTRIBUTING.md](CONTRIBUTING.md#the-python-package).

- **`kiln update` keeps the build it replaces by its number** on every
  platform: `llama-bin-b13019/` rather than `llama-bin-backup/`, so the
  next update keeps its own build beside it, not over it. A model can
  run faster on one build than another; the update says how to go
  back. A build whose number cannot be read still goes to
  `llama-bin-backup/`. Builds kept earlier stay until you delete them.

- **Upgrading llama.cpp from `kiln tui` works on macOS and Linux too.**
  `g` and the `Next:` step that upgrades llama.cpp were Windows only.
  The step now appears on every platform for a build too old for a
  model on disk, or one without MTP. `./kiln.sh status` suggests
  `./kiln.sh update` for the same two cases, and `kiln start` names
  `kiln update` when it refuses an older build.

### Fixed

- **An empty model file counted as a model.** A full disk or an
  interrupted copy leaves a file of 0 bytes. `kiln start` picked it,
  stopped the server that was running and then failed. Empty weights,
  parts, MTP heads and projectors are now skipped, named on the status
  board, and downloaded again by `kiln get`.

- **With no internet, kiln showed `https://api.trycloudflare.com` as
  your tunnel** and gave it to Cursor. It now says it could not reach
  Cloudflare.

- **A public tunnel could stay open with no server behind it.** When
  the model server ends by itself, a crash or a kill, kiln now closes
  the tunnel it opened, removes the saved address and gives Cursor its
  own settings back. That holds after `kiln start`, after a restart
  that kept the old tunnel, after `kiln switch`, and on Windows, where
  nothing watched the server once `kiln start` had finished. A small
  background process waits for the server to end; it takes no part in a
  `kiln stop`, a restart or a switch, and ends with the server. Ctrl+C
  closes the tunnel too when an earlier start had opened it, and also
  while the new model is still loading. A tunnel kiln did not open is
  left alone, `cursor_tunnel.sh`'s among them. A start now also refuses
  a port another program holds, rather than taking that program's
  answer for its own, and the TUI's Tunnel row names a tunnel left with
  no server behind it.

- **A proxy in the environment broke kiln's checks of its own
  server.** Local addresses no longer go through it.

- **Windows: `kiln setup` said "Setup complete" after a download had
  failed**, and could leave half a `cloudflared.exe` behind. It now
  says what is missing and exits with an error.

- **Asking for a quant below the usual floor dropped its MTP head and
  vision projector** although they fit.

- **macOS and Linux: `kiln update` stopped halfway could leave no
  llama.cpp.** The old build is put back.

- **Turning a client off gives back what it replaced.** `kiln opencode
  --remove` looks at all of OpenCode's config names, and `kiln pi
  --remove` restores pi's earlier default model.

- `KILN_MIN_CTX` accepts `96K` as well as `98304`.

- **A vision projector whose precision kiln did not know counted as
  none.** When a card could not hold everything, the planner ranked a
  projector by its precision and knew only `f16`, `bf16` and `q8_0`.
  Any projector now ranks above none. No model kiln already had was
  affected.

- **Linux: a start without a tunnel left the last start's tunnel up.**
  With `KILN_NO_TUNNEL=1`, `kiln start` stopped the old tunnel only
  after the new model had loaded, so the old public URL stayed open
  while it loaded, and for good if the load failed. The tunnel now
  stops before the model starts. macOS, Fedora and Windows already did.

- **`kiln tui` and `kiln start` made the server log "unauthorized:
  Invalid API Key" about themselves.** To find out what was on the
  port before sending it the key, kiln asked `/v1/models` without one,
  and llama.cpp logs every such request as a refused key. The app then
  showed a refused request after every start, as if a client had the
  wrong key. llama.cpp names itself in the `Server` header of
  `/health`, which needs no key, so kiln now asks there first and sends
  the key once it has seen the name. A build without the header is
  asked as before, and so is an address given with `--url` that goes
  through a proxy which replaces the header.

- **Every start of Muse Glimmer showed "an error" in Activity.**
  llama.cpp logs one line at error level while it sizes a DFlash
  model's memory, and says in the line that it is normal. The readable
  log leaves it out.

- **A download in `kiln tui` filled Activity with copies of its
  progress bar.** A recent huggingface_hub (seen with 2.4) draws a
  download as two bars on two rows. The app reads the output from a
  file, where there is no second row, so each redraw of the lower bar
  began a new line and one download left dozens of them. The bar is one
  line redrawn in place again: how much has arrived and how fast, then
  a closing line for each bar, the second with the file's size. At a
  terminal, `kiln get` still shows both bars.

- **`kiln update` on Windows stops when a server is running from
  `llama-bin\`.** Windows will not move that folder while a
  llama-server from it is running. The update then went on to write
  the new build over the running one, which can fail partway and leave
  a mix of the two. It now stops with nothing changed and says to run
  `kiln stop` first, and finds that out before the 400 MB download.

- **`kiln update` no longer deletes the build it kept before it knows
  the new one is in.** It sets the old copy aside, and puts it back if
  the move or the new build fails. On Windows, a new build with no
  `llama-server.exe` in it now puts the old one back instead of ending
  the script.

### Removed

- `docs/ci-floor/`, the notes and scripts of a finished CI timing
  study. They are in the git history.

- **The Slurm launch path.** `scripts/unix/slurm-llama.sh` and its
  tunnel helper `scripts/unix/start-cloudflared-once.sh` are gone. They
  were set up for one cluster (a hard-coded checkout path under the
  old repo name, port 8081, six threads), kept a third copy of the
  llama-server command line that had already drifted from the start
  scripts, and nothing tested them. To serve from a batch job, run
  `kiln start` from the job script instead.

## [1.4.1] — 2026-12-07

### Added

- **Delete a model from disk: `kiln rm VARIANT`, or `D` in `kiln tui`.**
  It deletes every quant of that model in `models/`, including the
  finished parts of a split quant whose download stopped, and its MTP
  head and vision projector unless another model on disk shares them.
  A download's unfinished bytes stay in `models/.cache`, so `kiln get`
  still resumes it. It lists the
  files and asks first (`--yes` skips that), and refuses while the
  server is serving or loading that model. It prints the free space
  before and after rather than promising it, since a hard-linked copy
  frees nothing. In the app, `D` (or Del) takes `d`'s place on the
  footer once a model is on disk, and its dialog defaults to Cancel. A
  model with files but nothing that starts (a split quant stopped
  between parts, or a head left without its weights) shows as
  `partial` under On disk, and `D` clears it. `remove` and `delete`
  work as names for the verb too.
- **Estimated speed in `kiln tui`.** A panel under Models gives the
  highlighted model's writing and prefill speed on this machine, MTP
  on and off, from the benchmark, with the date and llama.cpp build it
  was measured on. It flags a figure taken on an older llama.cpp. It
  keeps its place in a short terminal: Activity gives up rows first,
  then the Models list, down to one row (it scrolls, keeping the
  chosen model in view). The gaps between panels now go below 34 rows
  rather than 32, so 32 and 33 rows no longer run off the bottom on a
  wide terminal.
  `kiln-benchmark.json` now keeps each setup's latest speed across
  runs, so measuring one model no longer drops another's numbers from
  the panel. The verdict still compares only the latest run.
- **Starting a model in `kiln tui` that nothing has measured offers to
  benchmark it first**, once per model. Yes measures that model alone,
  MTP on and off, then starts it as asked; a model that fails to start
  in the benchmark is not started. "Just start" starts it straight
  away. It remembers which models it has offered in `.kiln/tui.json`.
- **An abliterated Inkling 2 Mini.** `kiln get inkling-mini-ablit` and
  `kiln start inkling-mini-ablit` serve mrfakename's ablation of
  ggml-org's own `Q8_0` and `IQ4_NL`, as `inkling-2-mini-abliterated`.
  Only the edited tensors were requantized, so the files are the same
  size as stock. Their headers and tensor tables match ggml-org's, and
  every Inkling number carries over. Both builds share ggml-org's
  vision projector, which is byte-identical, so the second one you
  fetch is weights only. On the 5090 it loaded at 144K with vision in
  the same memory as stock, and ran at the same speed. Like stock
  Inkling, it is opt-in. `kiln start` prefers stock when both are on
  disk, and the benchmark picks it only for someone who runs it. The
  Windows menus (item 12), both status boards, OpenCode, pi and
  `kiln tui` all know it.

- **`kiln start` moves Cursor, OpenCode and pi onto the model it
  serves.** Once you have run `kiln opencode` or `kiln pi`, every start,
  from `kiln tui` too, rewrites the `kiln` provider for the server it
  just started and makes that model the default: `model` in OpenCode's
  config, and `defaultProvider` and `defaultModel` in pi's
  `settings.json`. The served model is listed at the context window the
  server actually opened, so a `--no-mtp` start gets the larger window.
  A config without a `kiln` provider is never touched.
  `KILN_NO_CLIENTS=1` skips it, and the benchmark sets that. Cursor's
  chat now starts on the model being served too, once `kiln cursor` has
  been run. `kiln stop` gives the chat back the model it had before,
  unless you have picked another since.
- **From WSL, `kiln opencode` and `kiln pi` set up the Windows side
  too**, once OpenCode or pi has run on Windows, and `kiln start` keeps
  both sides in step. Windows reaches the server in WSL at `127.0.0.1`
  and reads `api_key.txt` through `//wsl.localhost`. `--config` and
  `--url` still write one side only.

### Changed

- **Starting a model notices sooner that it is ready.** On macOS and
  Linux the start checks every half second instead of every 5 s, and a
  check that hangs gives up after 2 s and tries again; with a test
  server that began answering at 6.4 s, "Server is ready." came at
  6.6 s instead of 10 s. On Windows it checks every second instead of every 5 s, and no
  longer sleeps 2 s after stopping the old server, since stopping the
  tunnel now waits for it to exit. The Windows progress line names the
  stage the load is in (the model, the MTP head, the vision projector)
  instead of one stage throughout. `kiln bench` and `kiln quality` no
  longer sleep 3 s after a stop that already waits.
- **Windows counts CPU cores and RAM without starting PowerShell.**
  `hardware.py --recommend` and `--size-model`, which `kiln status`,
  the model picker, `kiln get`, `kiln hardware` and every start run,
  dropped from about 1.5 s to 0.15 s on the test machine.
- **Setup in a Windows checkout from WSL recommends a clone inside
  WSL** first, since a Linux build there reads its models from the
  Windows drive many times slower.
- **Qwen4-35B-A3B is kiln's pick on NVIDIA cards with 32 GB and up.**
  `kiln hardware`, a bare `kiln get`, the picker's default and the
  status board now recommend it there: `Q4_K` with its MTP head and
  vision at 228K on 32 GB, `Q8_0` at 276K on 48 GB. It is picked only
  where it clears the same context bar as before (`KILN_MIN_CTX`), so
  24 GB and smaller cards get exactly the Qwen3.8 plan they got
  before. Off CUDA (Macs, Vulkan) the pick stays Qwen3.8, because Qwen4
  has only been tuned and measured on CUDA. On macOS and Linux a bare
  `kiln start` still runs a Qwen3.8 model already on disk. On Windows
  the picker's Enter default follows the pick, so with only the 27B on
  disk, Enter offers to download Qwen4; choose 3, or answer N and run
  `kiln start base`, to keep the 27B.
- **`kiln get` stops before downloading a model the installed llama.cpp
  cannot run**, and says how to update it: `kiln update` on Windows,
  `mv llama-bin llama-bin-backup && ./kiln.sh setup` elsewhere. Before,
  the download finished and `kiln start` refused it. Qwen4 needs
  b13005, Inkling b12942 and Gemma b11059.
- **`QUANT=` is checked before anything downloads.** A quant the model
  does not have now stops `./kiln.sh get` with the model's own list.
  Since a bare get is Qwen4 on a 32 GB NVIDIA card, it also says how
  to name the 27B (`VARIANT=base QUANT=... ./kiln.sh get`). `kiln
  quality` gives that command for its Q8_0 reference too.
- **The Windows status board shows Qwen4's MTP head and vision
  projector on its own row.** The "shared files" row is the 27B's pair,
  and it is left out when Qwen4 is on disk without the 27B. Before, it
  said "no MTP head" beside a Qwen4 that had one.
- **The wordmark's tagline is now "Pre-configured models for your own
  GPU"**, as on the new logo.
- **Qwen4-35B-A3B heads every model list.** The TUI, both status
  boards, `kiln help`, OpenCode and pi list it first. In the Windows
  picker and the `kiln get` menu it is now choices 1 and 2, so every
  other number moved down by two: the 27B is 3, Gemma 4 is 7 to 10,
  and Inkling 2 Mini is 11 and 12. With several models on disk, a bare
  `kiln start` on macOS and Linux runs Qwen4 first. The Windows board
  always shows a Qwen4 row, even before it is downloaded.
- **The top level holds only what you need to start.** The changelog,
  contributing guide, security policy and NOTES.md moved into `docs/`,
  and the wordmark into `scripts/banner.txt`. What is left at the top is
  the README, the license and the two front doors, `kiln.bat` and
  `kiln.sh`. GitHub looks for the contributing guide and the security
  policy in `docs/` too.
- **The README is a short front door, built around Qwen4-35B-A3B**, with
  the new kiln logo (`docs/logo/`). The detail moved, mostly unchanged,
  into three pages: `docs/models.md` (every model, the per-quant
  tables, choosing a quant), `docs/clients.md` (Cursor, OpenCode, pi,
  WSL, named tunnels) and `docs/reference.md` (the app, the benchmark,
  self-update, environment variables, tuned settings, scripts,
  requirements, troubleshooting and the FAQ).
- **Windows without Python sizes the window as macOS and Linux do.**
  `kiln start base` or `ablit` on a machine with no Python now passes
  `--fit on` and leaves the thread count to llama.cpp, instead of
  running a PowerShell copy of the 27B arithmetic. With Python nothing
  changes, unless `hardware.py` itself fails, which now also falls back
  to `--fit on`.
- **`kiln bench`, `kiln quality` and `kiln clean` need Python.** Their
  steps moved into `scripts/tools.py`, one copy for both platforms.
  Without Python they now stop and say so, as `kiln hardware` does. With
  Python their output and the files they write are unchanged.
- `kiln opencode` and `kiln pi` make the model being served the default.
  `kiln pi --remove` takes a kiln default out of pi's `settings.json`
  rather than asking you to change it.
- **Fewer copies of the same steps.** macOS, Linux and Fedora start
  from one `scripts/unix/start.sh` and set up from one
  `scripts/unix/install.sh`; the per-platform scripts are now one-line
  wrappers. Downloads run from one `scripts/download.py` on every
  platform. Apart from the changes listed here, what kiln prints and
  runs is the same.

### Removed

- `hardware.py` no longer takes `--max-ctx`, `--no-third-party` or
  `--disk-path`, which no kiln script passed. A script of your own that
  does now gets a usage error.
- `hardware.py --detect` and `--recommend` no longer print
  `GPU_VENDOR`, `FREE_DISK_MIB`, `TIER`, `KV_BYTES`, `REC_PREFIX`,
  `REC_ALIAS`, `REC_PARAMS`, `REC_QUANT_GB`, `REC_MIN_CTX` or
  `V_NGRAM`. No kiln script read them.
- The leftover plumbing for llama.cpp's `ngram-mod` drafter, which kiln
  stopped using in 1.4.0.

### Fixed

- **On Windows, reading the server's status no longer takes 16 s while
  nothing runs on its port.** kiln asked 127.0.0.1 and then every
  address of the machine's name, and Windows takes 2 s to refuse each.
  It now checks first whether anything listens on 127.0.0.1: 16.5 s to
  0.75 s per status read on the test machine, so `kiln tui` no longer
  sits on "Reading this machine..." with its keys off, and `kiln
  opencode` finds no server in 0.3 s instead of 16 s.
- **`kiln tui` no longer fills server.log with "Invalid API Key".** Each
  status read asked llama-server for its model list without the key
  first, and current builds log that refusal as a warning: one every
  3 s, about 1,200 an hour. Once llama-server has asked for the key at
  an address, kiln now sends it first there; over five reads of a live
  server, one warning instead of five. The check for another program on
  127.0.0.1 also stopped sending a keyless /health, which builds that
  guard /health logged the same way.
- **`kiln bench` no longer stops your server when it cannot run.** It
  checks for Qwen3.8-27B weights first and, if there are none, says to
  run `kiln get base` (a bare `kiln get` fetches Qwen4 on 32 GB cards);
  any quant `get base` downloads for your card now works. The Windows
  report shows your own GPU instead of a fixed RTX 5090 line, and the
  advice after a run points at `kiln start base --no-mtp` and `kiln
  quality`.
- **`kiln update` on Windows no longer reinstalls a build it already
  has.** When `llama-bin` is on the newest llama.cpp build and its CUDA
  DLLs are all there, it says so and skips the download. If one is
  missing it still reinstalls, so `kiln update` still repairs a damaged
  install.
- **`kiln cursor` from WSL works when your Windows user name has
  letters outside ASCII.** It stopped with "codec can't decode", and
  `kiln tui` said Cursor was not installed. It now reads `%APPDATA%` as
  UTF-16.
- **`start-cloudflared-once.sh` brings up the cluster tunnel again.** It
  exited silently before cloudflared printed its address, could print
  an earlier tunnel's URL, and started a second tunnel when one was up
  without a saved URL. It now waits for the new tunnel's URL, reuses a
  running tunnel, and says when cloudflared is missing or the tunnel
  fails.
- **Help and messages point at commands that exist.** Help lists
  `self-update --release` on both platforms, and a Windows download
  ends by suggesting `kiln start` rather than `launch.bat`.
- **`kiln get` on Windows no longer says "No GPU detected" on a GPU it
  detected.** The tier line was cut at its `)` (`32 GB (RTX 5090`) and
  the no-GPU warning printed after it, because a `)` in the label closed
  cmd's `if` block early. The download menu now prints the whole tier
  and no warning.

## [1.4.0] — 2026-12-06

### Added

- **Qwen4-35B-A3B, opt-in.** `kiln get qwen4-35b` and `kiln start
  qwen4-35b` serve Qwen's Qwen4-35B-A3B: a 35B mixture of experts with
  3B active, an MTP head, vision, and a 1M-token native window. Like
  Gemma and Inkling, kiln never picks it on its own. The weights are
  ggml-org's `Q8_0` and `Q4_K`. Its 11.5 GB n-gram table stays on disk,
  read on demand, so `Q4_K` takes 20.8 GB of VRAM. 32 GB cards get
  `Q4_K` with the MTP head and vision at 228K (392K with `--no-mtp`);
  24 GB gets `Q4_K` alone at 24K, flagged as under the bar. On the 5090
  that generated 186 t/s in `bench.py`, and 216–251 t/s through the
  chat API with the head on (174–179 without), against 122 for
  Qwen3.8-27B with MTP. Its compute buffer grows with context, so it
  launches at `--ubatch-size 512`. On NVIDIA its head drafts two tokens
  ahead, which measured at or above llama.cpp's three. It needs
  llama.cpp b13005 or newer, which has the MTP head fixes (#33702,
  #33778).
  The template's thinking levels are `xhigh`, `high`, `low` and `off`;
  llama-server answers 400 to a request that sends `reasoning_effort:
  "medium"`. The Windows menus have it as item 10, and `hardware.py
  --table qwen4` prints its per-card plan. `hardware.py --max-ctx` now
  defaults to each family's own window instead of a flat 256K, which
  would have capped Qwen4's 392K and 276K plans.
- **An abliterated Qwen4-35B-A3B.** `kiln get qwen4-35b-ablit` and
  `kiln start qwen4-35b-ablit` serve OpenUncensored's ablation, as their
  own `Q4_K_M`, `Q6_K` and `Q8_0`, under the name
  `qwen4-35b-a3b-abliterated`. Its MTP layer and vision tower are
  untouched, so it loads ggml-org's head and projector, and whichever
  Qwen4 build you fetch second is weights only. Less its n-gram table,
  `Q4_K_M` is 20,912 MiB (stock `Q4_K`: 20,387), so a 32 GB card runs it with the
  head and vision at 208K. Refusal removal is the publisher's
  measurement (1 and 0 of 100 at `Q4_K_M`, thinking off and on). On a
  5090 at 208K it passed kiln's tool-call, vision and long-context
  needle checks with 1.8 GB to spare. Nobody has measured its coding
  against stock. Opt-in like stock Qwen4. The
  Windows menus have it as item 11, and both status boards list it on
  its own row.
- **Split downloads.** A quant published in parts
  (`...-00001-of-00003.gguf`) downloads whole: `kiln get` fetches every
  part under its published name, part 1 last, so an interrupted
  download is never taken for a model. Sizing counts all the parts, and
  the status boards list the quant once (on Unix as `... (3 parts)`). Qwen4 is
  the first family that needs it; a registry entry opts in with
  `"split"`.

### Changed

- **Inkling 2 Mini gets its full 256K on a 32 GB NVIDIA card**, up from
  144K. llama.cpp b12801 (#33063) stopped building its attention bias
  in full on CUDA, so it now launches at `--ubatch-size 1024` instead of
  256. On the 5090 that prefilled 8K–32K prompts 62–78% faster, with
  generation unchanged, and a 226K-token prompt used 27.7 of 32.6 GB.
  24 GB NVIDIA cards now clear the 96K bar at 104K (arithmetic, not
  measured). Metal, Vulkan and the CPU still build the bias, so off
  NVIDIA it keeps ubatch 256 and the old windows. kiln reads the
  backend from the llama.cpp build it installed (CUDA if it ships
  ggml's CUDA library), or from `nvidia-smi` on PATH before one is
  installed, except on macOS; `KILN_BACKEND=cuda`, or any other value,
  overrides that. It now needs llama.cpp b12942 or newer on
  every backend, which also fixes a decode slowdown.
- **Inkling 2 Mini runs without a drafter.** `ngram-mod` speculation
  only paid on rewrites of given code (10–13%). Without it, on the
  5090, a replayed agentic session ran 13% faster, a prompt 32K deep 6%
  faster and chat 8–9% faster.
- **Qwen3.8-27B drafts four tokens ahead, sampled, on NVIDIA.** The
  stock 27B launches with `--spec-draft-n-max 4 --spec-draft-sampling
  probabilistic` where the build has that flag (b11368 or newer): on
  the 5090, chat 14–17% faster, a prompt 32K deep 22% faster and a
  replayed agentic session 12% faster. Drafts are accepted by rejection
  sampling, which keeps the model's output distribution; a test that
  detects a change of temperature from 1.0 to 1.1 found no change.
  Older builds, other backends and the abliterated build keep
  greedy drafts at three.
- **Linux and Fedora launch with `--batch-size 4096 --ubatch-size
  1024`**, as `start.bat` and `slurm-llama.sh` always have and as
  kiln's VRAM plan assumes. llama.cpp's own 2048/512 applied before: on
  the 5090, Qwen3.8-27B at its 112K plan prefilled 3.5–4% slower, with
  the same generation speed. A family that pins its own ubatch keeps it.

### Fixed

- **The Unix start scripts warn before serving an abliterated build**,
  as `start.bat` always has.
- **`bench.py` read prefill low.** It warmed up with 256 tokens and took
  the median of one or two runs, so the first full-size prompt's slow
  run set the figure: on one server it read Qwen4's 8K prefill at 4,648
  t/s and its 32K at 7,016. It now warms up with a full-size prompt and
  takes the median of three runs (five with `--thorough`).

## [1.3.0] — 2026-11-21

### Added

- **Inkling 2 Mini, opt-in.** `kiln get inkling-mini` and `kiln start
  inkling-mini` serve Thinking Machines' Inkling 2 Mini, a 26B mixture
  of experts with 3.4B active and vision. Like Gemma, kiln never picks
  it on its own. The weights are ggml-org's `Q8_0` and `IQ4_NL`, since
  unsloth's quants need unsloth's llama.cpp fork. There is no draft
  head, so it runs llama.cpp's n-gram speculation (`--spec-type
  ngram-mod`) instead, which drafts from text already in the context:
  a code rewrite ran at 100-110 t/s instead of 74. It starts at
  `--reasoning-effort medium`, which cut a coding answer from 2-2.5
  minutes to 40-50 seconds; a request's own `reasoning_effort` still
  wins. On 32 GB it runs
  `IQ4_NL` with vision at 144K; 24 GB loads it,
  but under the 96K bar. Its attention bias makes llama.cpp's compute
  buffer grow with context times ubatch, so it launches at
  `--ubatch-size 256`. The registry can now pin a family's ubatch, and
  both start scripts pass it. It needs llama.cpp b12600 or newer, and
  `kiln start` refuses an older build before it stops the running
  server. The Windows menus, both
  status boards and `scripts/hardware.py --table inkling` know it.

### Fixed

- **The CUDA build matches the driver's major version.** Setup on
  Linux took 13.4 or 12.8 by name, so once llama.cpp moved to 13.5 a
  13.x driver got the 12.8 build. `kiln update` on Windows took the
  newest build whatever the driver, so a 12.x driver got a 13.x build
  that, by NVIDIA's rules, cannot start. Both now take the newest build
  of the driver's own major version: 13.5 on a driver reporting 13.4
  (tested on the 5090 on both), 12.8 on Linux or 12.4 on Windows for a
  12.x driver. So Linux setup with any 13.x driver now installs the
  13.5 build, not 12.8; the 5090 ran it at the same speed.
- **`kiln tui` lists what `kiln get` would fetch on a tight card.** A
  model that loads only with less than the 96K window, or only at a
  low-bit quant, showed as "does not fit", while `kiln get` would still
  fetch it with a warning. The row now shows that plan, marked "short
  window" or "low-bit quant".
- **`slurm-llama.sh` passes `--ubatch-size` once.** It added its own
  1024 next to a family's pinned one, which llama.cpp b12600 warns
  about.

## [1.2.0] — 2026-10-15

### Added

- **`kiln pi`** (`./kiln.sh pi`) lists the local models in
  [pi](https://pi.dev), the terminal coding agent. It adds a `kiln`
  provider to pi's `models.json` and takes the same `--print`,
  `--remove` and `--url` as `kiln opencode`. pi's built-in llama.cpp
  provider needs llama-server's router mode, so it lists nothing for a
  server `kiln start` runs. The key is read from `api_key.txt` by a
  command rather than copied. `p` in `kiln tui` runs it.
- **`kiln cursor`** (`./kiln.sh cursor`) sets Cursor up in one step. It
  points Cursor's OpenAI base URL at the tunnel `kiln start` opened,
  turns on the API-key override and lists the downloaded models. After
  that `kiln start` points Cursor at each new tunnel and `kiln stop`
  turns the override off. Changes wait for Cursor to close, which would
  otherwise write its own copy back. From WSL it sets up the Windows
  Cursor. `--off` gives back Cursor's own settings. The key is pasted
  once: Cursor encrypts it, so kiln puts it on the clipboard instead.
  `C` in `kiln tui` runs it. `scripts/unix/cursor_tunnel.sh` now goes
  through it too.
- **Gemma 4, opt-in.** `kiln get gemma-26b` and `kiln start gemma-26b`
  serve Google's Gemma 4. There are four variants: `gemma-31b`,
  `gemma-26b` (26B-A4B MoE), `gemma-12b` and `gemma-e4b`. Each one has
  its own MTP draft head and vision projector, and the same arithmetic
  as Qwen sizes the download and the context to your card. kiln never
  picks Gemma on its own. `kiln hardware`, a bare `kiln get` and a bare
  `kiln start` all stay on Qwen3.8, unless Gemma is the only thing
  downloaded. If a Gemma model is too big for the card, kiln points you
  at a smaller Gemma model. It never suggests E4B, which is weak at
  tool calls. Gemma needs llama.cpp b11059 or newer, and `kiln start`
  refuses an older build before it stops the running server.
  `hardware.py --table gemma` prints the Gemma context table. The sizing
  was checked by loading the 31B, 12B and E4B on a 5090. That showed
  Gemma's attention scratch and its MTP head both cost VRAM per token.
  Counting that keeps the 31B on a 32 GB card from running out of
  memory. The benchmark measures and picks within the model line you
  run, as it already did for abliterated builds, and it never picks
  E4B while anything else was measured.
- **`kiln quality` on Windows**, which only `./kiln.sh` had.
- **`kiln key set` on macOS and Linux.** It used to print the old key
  and change nothing. Only Windows had it.

### Changed

- **Each model family carries its own launch settings.** The registry in
  `scripts/hardware.py` now holds each family's MTP head and projector,
  sampling, draft length, reasoning flag and minimum llama.cpp build.
  The start scripts read these instead of assuming Qwen's. Qwen launches
  with exactly the flags it had before. The four Unix start scripts now
  share one copy of this logic in `lib_select.sh`.

- **Bare `kiln` opens the TUI.** `kiln` with no arguments (`./kiln.sh`
  on macOS and Linux) starts the full-screen app. `kiln status` still
  prints the status board. If the TUI cannot start — no Python, or the
  output is not a terminal — kiln says why and prints the board instead
  of hanging. Unix setup links `kiln` to `~/.local/bin/kiln` without
  sudo. That link resolves back to the checkout, so the command works
  from any directory.
- **`kiln` on PATH on Windows too.** `kiln setup` writes a `kiln.cmd`
  shim into `%USERPROFILE%\.local\bin` and adds that folder to the user
  PATH, so `kiln` runs from any folder in a new terminal. No admin
  rights are needed. The rest of the user PATH is kept as it was:
  `%USERPROFILE%`-style entries stay unexpanded. `kiln path` does only
  this step on every platform, and `kiln path --remove` undoes it. It
  never replaces or deletes a `kiln` that some other tool put there.
  On macOS and Linux, setup now says how to put `~/.local/bin` on PATH
  when it is missing, which it always is on macOS.

### Fixed

- **kiln stops only its own llama-server.** `kiln stop`, `kiln start`,
  the benchmark and the quality run stopped every llama-server on the
  machine (`pkill -x llama-server`, `taskkill /IM llama-server.exe`), and
  the status board counted any of them as kiln's. kiln's server is now
  the one on kiln's port, the same rule as the tunnel, through
  `scripts/unix/lib_server.sh` and `scripts/windows/kiln_server.ps1`.
  Stopping waits for it to exit, because the next launch needs its
  memory.
- **The macOS and Linux start scripts no longer quit on a slow tunnel.**
  They read the tunnel's address once, after 12 seconds, and exited
  when it was not there yet, before printing the API key, leaving the
  server and tunnel running. They now wait up to a minute and carry on
  either way. Ctrl+C while the model loads now stops the server too;
  until the load finished, it kept the GPU.
- **MTP is no longer reported missing on macOS.** The check for it read
  llama-server's help through `grep -q` under `pipefail`, which fails
  whenever grep stops reading first, and macOS's small pipe buffer made
  that likely.
- **Failing commands fail on Windows.** `kiln get VARIANT` and
  `kiln start VARIANT` returned success whatever happened, so `kiln tui`
  showed a failed download as done. Unknown commands return an error.
- **`kiln key set` on Windows keeps the key as typed.** It dropped or
  mangled `! ^ ' % & >`, and still said "key set". Quote the key:
  `kiln key set "YOUR-KEY"`.
- **The API key stays where it belongs.** The key is now sent to a
  server only after it answers as llama-server; before, `kiln tui`,
  `kiln opencode` and `kiln pi` sent it to whatever held port 8080, and
  to the WSL gateway. It no longer lands in `kiln-benchmark.json` when a
  setup fails, and the job logs `kiln tui` keeps are deleted when it
  quits. Keys made on macOS and Linux are 24 bytes, as on Windows and as
  documented, not 16. The file is created readable only by you, and
  locked down again on every start.
- **A small card gets a plan for the model you name.** `kiln get base`
  on a 16 GB card said nothing fits, and Windows then offered the
  31.5 GB download first. It now offers the largest quant that loads,
  says when that is a low-bit one, and defaults to the smallest when
  nothing fits comfortably. Intel Macs are sized for the CPU, not as
  Apple Silicon.
- **Windows paths and locales.** The free-space check reads the drive
  kiln is on, not always `C:`, and works where the decimal mark is a
  comma. A `'` in the folder path works. A `!`, `%`, `[` or `]` is
  refused with a message rather than breaking in odd places. The status
  board shows the tunnel URL again.
- **`kiln tui` copes.** A Python environment broken by an upgraded or
  removed Python is rebuilt instead of failing on every run. Closing
  the window cancels a download or setup still running, as quitting
  does; a model that is serving keeps serving. A benchmark whose results
  file cannot be written, say because OneDrive has it locked, keeps the
  results and says so instead of closing the app.
- **Setup keeps a working llama.cpp.** Linux setup in a Windows
  checkout used from WSL deleted the Windows build; it now stops and
  says how to go on. A new build replaces the old one only once it is
  in place, and a failing `nvidia-smi` is reported instead of ending
  setup without a word.
- **Linux and WSL setup give an NVIDIA card the CUDA build.** Newer
  `nvidia-smi` prints `CUDA UMD Version: 13.4` where it printed `CUDA
  Version: 13.4`, so setup read no CUDA version and fell back to Vulkan
  on every NVIDIA card. `./kiln.sh setup` on Ubuntu and WSL also asked
  for Vulkan outright. Under WSL that build sees no GPU and runs the
  model on the CPU, while CUDA passes straight through: on a 5090 the
  WSL CUDA build matched the Windows one. Setup now takes the CUDA
  build when there is an NVIDIA driver, and Vulkan, then CPU, otherwise.
  An existing `llama-bin/` is kept, so move it aside and re-run setup
  to switch.
- **Fedora setup no longer downloads a Vulkan build from `/releases/latest`.**
  That URL is the empty v0.x line, so `./kiln.sh setup` on Fedora found
  nothing. An NVIDIA card now gets the Ubuntu CUDA build whose toolkit
  the driver can load (12.8 unless the driver reports 13.4 or newer),
  plus the separate cudart tarball. Fedora does not ship those libraries,
  and the server looks for them beside the binary. No NVIDIA card still
  falls through to Vulkan, then CPU. The WSL/Linux installer keeps
  Vulkan and uses the same bNNNN tag lookup.
- **Linux and WSL serve on port 8080 again.** `start_linux.sh` had
  moved to 8081, while `kiln opencode`, the Cursor tunnel and the docs
  all use 8080, so on Linux and WSL they pointed at nothing. The Slurm
  job keeps 8081.
- **Config backups keep the file's permissions.** The `.kiln.bak` that
  `kiln opencode` and `kiln pi` make, and the temporary file each write
  goes through, start with the mode of the file they copy, so a config
  readable only by you never sits in a readable copy.
- **`kiln stop` stops only kiln's tunnel.** It, the macOS and Fedora
  start scripts and the Slurm job ran `pkill -x cloudflared`, and on
  Windows `kiln stop` and `kiln start` ran `taskkill /IM cloudflared.exe`.
  That stopped every cloudflared on the machine: a named tunnel, a
  tunnel run as a Windows service, or T3 Code's remote access. kiln now
  stops only the quick tunnel to its own port, matched by its command
  line, through `scripts/unix/lib_tunnel.sh` and
  `scripts/windows/kiln_tunnel.ps1`. `kiln tui` uses the same rule
  before it shows a tunnel URL, so another program's tunnel no longer
  makes an old URL look live.
- **`./kiln.sh get` on Fedora and Debian.** A plain `pip install` into
  the system Python is refused there. The download uses `huggingface_hub`
  when it is already installed, and otherwise installs it for the user.
- **`kiln update` and `kiln setup` on Windows.** llama.cpp moved its
  Windows CUDA builds from 13.3 to 13.4 at b11000. Both scripts were
  pinned to 13.3, so `kiln update` failed with a 404. `kiln setup` also
  read `/releases/latest`, which has no Windows CUDA build at all. Both
  now take the newest bNNNN release. From it they take the newest CUDA
  build that has a cudart zip of the same version, and they download
  that zip too. `kiln setup` also failed to parse, with
  `... was unexpected at this time`, in two places. One was its download
  progress line. The other was the cloudflared block, which breaks on
  the `(x86)` in the install path even when cloudflared is already
  installed.
- **The Windows status board shows the llama.cpp build again.** Newer
  builds print `version: 0.6.0-dev (build 11624, ...)`, and the board
  showed `build 0.6.0-dev`.
- **macOS setup downloads llama.cpp again.** `install_mac.sh` read
  `/releases/latest`, which is now the v0.x line with no binaries, and
  wanted a `.zip` where the Mac builds are now `.tar.gz`. It found
  nothing and exited without a message. It now uses the same bNNNN
  lookup as Linux and Fedora. Apple Silicon gets the Metal build, also
  from a shell running under Rosetta. Intel gets the x64 build, which
  llama.cpp compiles without Metal, so it runs on the CPU. Homebrew
  installs cloudflared from homebrew-core, where Cloudflare's tap moved
  it, and the direct download creates `/usr/local/bin` when it is
  missing. The README now asks for macOS 13.3, the oldest release those
  builds load on.
- **`kiln start` on macOS with the 9B or 4B.** macOS runs the start
  script with its stock bash 3.2, which treats an empty array as unset
  under `set -u`. A model with no MTP head and no projector left the
  extra flags empty, and the launch died with `EXTRA[@]: unbound
  variable`. The sampling flags now always fill that list, and
  `start_mac.sh` expands both of its arrays in a form bash 3.2 accepts
  when one is empty.

## [1.1.0] — 2026-10-01

### Added

- **`kiln tui`** (`./kiln.sh tui`) is the status board and the everyday
  commands as a full-screen terminal app. You can start, switch and stop
  models, download one, copy the URL and API key Cursor needs, set up
  OpenCode, and update kiln, with each command's output shown as it
  runs. It runs the same kiln commands rather than reimplementing them.
  The first run offers to install Textual into `.kiln/`, a folder inside
  the checkout. It needs Python 3.9+. A model started from it keeps
  serving after you quit. It is also item 9 on the Windows menu.
- **A benchmark in `kiln tui`** (press `b`, or `scripts/bench.py`)
  starts each downloaded model with and without the MTP head through
  `kiln start`, with the tunnel off. It times prefill, generation, MTP
  acceptance and, on a thorough run, generation 32K tokens deep. Then it
  recommends the fastest setup that keeps 96K of context, and starts
  the one you pick. Setups whose runs overlap are called a tie, and the
  abliterated build is only measured and picked if it is the one you
  run. `p` copies the results as a markdown table for a hardware report.
  Unlike `kiln bench`, it measures what MTP is worth.
- **`KILN_NO_TUNNEL=1`** makes every start script skip the Cloudflare
  tunnel. `l` in `kiln tui` sets it for the next start.
- **`./kiln.sh start --no-mtp`** trades the MTP draft head for a larger
  context window on macOS and Linux, as `kiln start --no-mtp` already
  did on Windows.
- **A warning when another program holds the server's port.** On
  Windows a WSL or Docker container publishing 8080 takes
  `127.0.0.1:8080` ahead of llama-server, so localhost and the tunnel
  reach that program instead. `kiln tui` says so and finds the server by
  the machine's name.
- **`.github/scripts/test_control.py`, `test_bench.py` and
  `test_tui.py`** run in CI. They check that only the fixed command list
  reaches a command line, that a benchmark never opens a tunnel and
  always frees the GPU, and that the app's keys do what they say.
- **`kiln self-update`** (`./kiln.sh self-update`) updates kiln itself
  from GitHub. By default it moves to the newest `vX.Y.Z` release.
  `--main` follows every change on `main` instead and is remembered.
  `--check` only reports. The update is a git fast-forward, so `models/`,
  `llama-bin/` and `api_key.txt` are never touched. It refuses, changing
  nothing, when there are local edits, local commits or another branch
  checked out. It is also item 8 on the Windows menu.
- **A `kiln` row on the status board** shows the version you are on, and
  the newest release when there is a newer one. It asks GitHub at most
  once a day with `git ls-remote`. `KILN_NO_UPDATE_CHECK=1` turns that
  off.
- **`.github/scripts/test_selfupdate.py`** runs in CI against throwaway
  repositories and checks that every refusal leaves HEAD where it was.
- **`kiln opencode`** (`./kiln.sh opencode`) — lists the downloaded
  Qwen builds in OpenCode as `kiln/<alias>`, each with the context window
  `kiln start` would open for it. Works on Windows, WSL and Linux, and
  works out the WSL-to-Windows address itself. Merges into an existing
  config rather than replacing it, and references `api_key.txt` instead
  of copying the key. `--remove` undoes it. Refuses, leaving the file
  untouched, when the config cannot be parsed or the key file is missing.
- **A Python job in CI** that byte-compiles every script and runs
  `.github/scripts/test_opencode.py`.
- **`kiln hardware`** — reads the GPU and prints the model, quant, MTP
  head, vision projector and context window that fit it, which is exactly
  what `kiln get` will download. Available as `kiln hardware` and
  `./kiln.sh hardware`.
- **`scripts/hardware.py`** — the model registry and the sizing
  arithmetic, shared by every script on both platforms. Holds the repos,
  the quant ladders with exact byte counts, and the per-family KV-cache
  model. Also generates the context tables in `README.md`, so the docs
  cannot drift from the code.
- **Two smaller model families**, for cards a 27B has no business on:
  `9b` and `4b`, Empero's Apache-2.0 distillations of Qwen3.8-2.4T-A95B.
  Both are third-party rather than Qwen releases, and are labelled as such
  everywhere they are offered. Both are text-only — no MTP head, no vision.
- **Six more 27B quants.** The ladder is now the eleven `UD-*` names
  present in both the unsloth and huihui-ai repos, rather than five.
- **The q4_0 MTP head and the q8_0 vision projector.** 1.4 GB and 0.3 GB
  smaller than the ones used before, and the reason a 24 GB card can now
  keep speculative decoding.

### Changed

- **The default model and context window are chosen from your GPU, not
  assumed.** `kiln get` used to default to `UD-Q5_K_XL` on every machine —
  right on the 32 GB card this repo was tuned on, a guaranteed OOM on a
  12 GB one. Downloads, launches and menus now default to what fits, and
  say what they picked. An explicit `QUANT=` or `VARIANT=` still wins.
- **24 GB cards no longer have to choose between MTP and quant quality.**
  `UD-IQ4_XS` with the q4_0 head reaches ~104K with speculative decoding
  on. The README previously recommended giving up MTP for `UD-Q4_K_XL` at
  72K; that advice predated the smaller head.
- **`kiln start` prefers the tier's quant among the files on disk** and
  prints a one-line note when a better one exists, but never re-picks
  weights behind your back.
- The three Unix start scripts and `slurm-llama.sh` now share
  `lib_select.sh` instead of each carrying its own hardcoded quant, MTP
  filename and context.
- **The root `kiln.bat` exits on the same line that calls the CLI.** An
  update that rewrites the file can no longer leave cmd reading half a
  line of the new version.

### Fixed

- The `kiln setup` and `kiln update` lines of the README quick start had
  run together onto one line.
- **The documented 131K context on a 32 GB card was never what the code
  produced.** The probe computes 114688 with `UD-Q5_K_XL` + the q8_0 head
  + f16 vision; 131072 is what loaded when tried by hand. The comment
  claiming the 0.85 safety factor reproduced 131072 was wrong, and every
  131K in the README has been corrected to the computed figure.
- **`start_mac.sh` and `start_fedora.sh` exited silently when the vision
  projector was absent.** `[ -f "$MMPROJ" ] && EXTRA+=(...)` returns
  non-zero under `set -euo pipefail`, killing the script before it printed
  anything. Same bug in `slurm-llama.sh`.
- **The Unix scripts could not find Python on Windows shells.** `command
  -v python3` resolves to the Microsoft Store alias stub, which exits 0
  and prints nothing, so every lookup silently fell back. `lib_python.sh`
  now verifies the interpreter answers, and strips the CR that Windows
  Python puts on each line — a trailing `
` made `V_MTP` compare unequal
  to `1` while still printing as `1`.
- **The status board's "shared files" row** reported "no MTP head" on
  machines given the q4_0 head, because it matched the q8_0 filename only.

## [1.0.0] — 2026-09-03

First tagged release. The repo has been usable for months; this marks the
point where the Qwen3.8 path, the API key, and the `kiln` CLI are all in
place across every platform.

### Added

- **`kiln`, a single entry point on every platform.** Prints a status
  board of what is installed, downloaded and running, names the one thing
  to do next, and offers a menu. Verbs for every step: `status`, `setup`,
  `update`, `get`, `start`, `stop`, `key`, `bench`, `clean`. `kiln.bat` on
  Windows, `./kiln.sh` on macOS and Linux — the latter detects your
  distribution and dispatches to the right platform script.
- **A `scripts/` layout.** The repo root was 36 loose files; it is now the
  entry point plus documentation, with `scripts/windows/` and
  `scripts/unix/` holding the rest.
- **Shared libraries** — `lib_variants`, `lib_api_key`, `lib_ui` — so the
  Windows and shell script families no longer duplicate variant
  definitions or key handling.
- **Abliterated build** alongside the stock one, selectable at launch with
  `kiln start ablit` or `VARIANT=ablit`. Both builds share one copy of the
  MTP head and vision projector, so the second download is weights-only.
- **`scripts/unix/slurm-llama.sh`**, to run the server as a Slurm batch job so the GPU
  shows as allocated in `squeue`.
- **`kiln quality`**, scoring each quant against `Q8_0` by
  KL-divergence rather than perplexity.
- **`kiln bench`** — quant speed, ubatch sweep, KV precision and
  throughput vs. context depth.
- **`kiln clean`**, to reclaim space from superseded GGUFs. Requires
  typing `DELETE`.

### Changed

- **Default model is now Qwen3.8-27B**, replacing Qwen3.6-35B-A3B. Better
  coding scores, native MTP, and a hybrid-attention stack that makes long
  context far cheaper.
- **MTP speculative decoding is wired up by default** via
  `--spec-type draft-mtp`, which needs llama.cpp **b9180+**
  ([PR #22673](https://github.com/ggml-org/llama.cpp/pull/22673)).
- **Context is sized from your actual hardware.** `probe_hardware.ps1`
  reads VRAM and the weight files on disk and computes the window that
  fits; the shell scripts use llama.cpp's `--fit on`. No card is
  hardcoded any more.
- **KV cache precision raised to `q8_0`** from the `q4_0` used in the
  Qwen3.6 setup. In a 75%-linear-attention stack, low-bit KV error
  accumulates along the sequence instead of being re-anchored each token.
- **`--parallel 1`** rather than llama.cpp's auto default, which splits
  the KV cache across slots and hands a single-user Cursor session only
  `ctx/N` of its own context window.

### Removed

- **Legacy Windows forwarders** `run.bat`, `start_windows.bat` and
  `download_model.bat`. Use `kiln` instead.
- The `qwen` command is now `kiln`. It collided with Alibaba's official
  Qwen Code CLI and tied the tool to a single model family.

### Security

- **All platforms now generate an API key** into `api_key.txt` and serve
  with `--api-key-file`. The file is locked to the invoking account on
  every launch (`chmod 600`; `icacls /inheritance:r` on Windows). See
  [SECURITY.md](SECURITY.md).

### Fixed

- A batch of cmd.exe bugs that were latent in shipped scripts: unescaped
  parentheses inside `( )` blocks aborting the launcher, `::` comments
  inside blocks, `for /f` splitting `nvidia-smi` options on commas,
  `timeout /t` spinning when stdin is redirected, and
  `if COND set A & set B` running the second `set` unconditionally. All
  are written up in [NOTES.md](NOTES.md).
- Line endings pinned in `.gitattributes` — a `.sh` checked out with CRLF
  fails on Linux with `\r: command not found`.

## Earlier

- **2026-07-21** — Slurm launch path and a `cloudflared` helper.
- **2026-04-25** — Fedora support (thanks @EmeryJJ).
- **2026-04-24** — Initial local model setup, Windows start scripts, and
  Cursor instructions.

[1.4.2]: https://github.com/Lampsdad/kiln-local-llm/releases/tag/v1.4.2
[1.4.1]: https://github.com/Lampsdad/kiln-local-llm/releases/tag/v1.4.1
[1.4.0]: https://github.com/Lampsdad/kiln-local-llm/releases/tag/v1.4.0
[1.3.0]: https://github.com/Lampsdad/kiln-local-llm/releases/tag/v1.3.0
[1.2.0]: https://github.com/Lampsdad/kiln-local-llm/releases/tag/v1.2.0
[1.1.0]: https://github.com/Lampsdad/kiln-local-llm/releases/tag/v1.1.0
[1.0.0]: https://github.com/Lampsdad/kiln-local-llm/releases/tag/v1.0.0
