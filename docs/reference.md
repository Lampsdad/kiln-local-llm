# Reference

The detail the [README](../README.md) leaves out. Models have their own
page, [models.md](models.md), and so do clients,
[clients.md](clients.md).

- [Commands in detail](#commands-in-detail)
- [kiln doctor](#kiln-doctor)
- [kiln optimize](#kiln-optimize)
- [The full-screen app](#the-full-screen-app)
- [Finding the right setup for your GPU](#finding-the-right-setup-for-your-gpu)
- [Keeping kiln up to date](#keeping-kiln-up-to-date)
- [Environment variables](#environment-variables)
- [Tuned server settings](#tuned-server-settings)
- [Scripts](#scripts)
- [Requirements](#requirements)
- [Troubleshooting](#troubleshooting)
- [FAQ](#faq)

---

## Commands in detail

A bare `kiln start` on Windows opens a picker that defaults to what
`kiln hardware` recommends. On macOS and Linux it runs
the best model already on disk: Qwen4 first, then Qwen3.8, Gemma 4,
Inkling 2 Mini and Muse Glimmer.

`kiln default VARIANT` makes a model of your own choosing the one a
bare `kiln start` goes to. On macOS and Linux it is the model that
starts; on Windows it is what Enter picks in the picker, and what
`start.bat` runs when it is given no name. `kiln tui` opens on it, and
its `n` key starts it. `kiln default` alone shows the setting, and
`kiln default none` takes it out, which puts kiln's own order back. It
is kept in `.kiln/config.json`. A default that is not downloaded is
kept and waits: until `kiln get` has fetched it, a bare start runs what
is on disk, as it does after `kiln rm` deletes your default. Naming a
model, as in `kiln start ablit`, always starts that one.

`kiln slots N` lets the server run up to N conversations at once, so
that an agent's subagents, or two apps, do not wait their turn. Without
it kiln starts the server with one slot, and they do. The slots share
the one window the server opens, where a plain `--parallel N` would
give each a part of it. `kiln slots` alone shows the setting and what
kiln suggests for the model a bare start runs. With multiple slots it
shows the adjusted shared window and the budget for one conversation.
`kiln slots 1` goes back to one at a time. Kiln saves the setting in
`.kiln/config.json` for the next start. A start opens no more slots than its model's window has
room for, counting 96K tokens for the main conversation and 32K for
each other slot, four at most: a 228K window gets four and a 112K
window stays at one, whatever is set. What it gains and what it costs
is under [Agents and subagents](#agents-and-subagents), and the
measurements are in
[NOTES.md](NOTES.md#slots-and-the-ram-cache).

On Windows, `kiln setup` puts `kiln` on your PATH. It writes a small `kiln.cmd`
into `%USERPROFILE%\.local\bin` and adds that folder to your user PATH,
with no admin rights. Open a new terminal and `kiln` works from any
folder. `kiln path` does only that step, and `kiln path --remove` undoes
it.

On macOS and Linux, `./kiln.sh setup` links `kiln` into `~/.local/bin`
(no sudo), so the same commands then work from any directory as `kiln`.
If that folder is not on your PATH yet, setup prints the line that adds it.
`./kiln.sh path` does only the linking, and `--remove` undoes it.
The verbs are the same as on Windows. `kiln.sh` detects macOS,
Fedora/RHEL/CentOS (from `/etc/os-release`) or any other Linux, WSL
included, and passes that to the setup, update and start scripts.

`kiln update` replaces `llama-bin/` with the newest llama.cpp build
for this machine, picked as setup picks it, and keeps the build it
replaces by its number: b13019 goes to `llama-bin-b13019/`. A model can
run faster on one build than another, so to go back, stop the server and
swap the folders (`kiln update` says how). Builds kept
earlier stay until you delete them. It downloads nothing when the newest
build is already installed and whole. Like every verb, it acts on the
kiln checkout, whichever folder you type it in. `kiln get` runs it
first when the model you ask for needs a newer build than
`llama-bin/` holds, and at a terminal it asks first. On macOS and
Linux a model already serving keeps running on the old build until its
next start. On Windows, stop the server first (`kiln stop`): Windows
will not move `llama-bin\` while a server is running from it, and the
update stops, before it downloads anything, without changing anything.

Override the model and the quant with environment variables:

```bash
VARIANT=base QUANT=UD-Q4_K_XL ./kiln.sh get
```

Use `kiln get --dry-run` on Windows or `./kiln.sh get --dry-run` on
macOS and Linux to preview the files and estimated download size without
installing packages or updating llama.cpp.
On macOS and Linux a normal download asks for confirmation at a terminal.
Ctrl+D means no, and `kiln get both` asks once, with the total of the two.
Use `--yes` to skip the download question, and the one about upgrading
llama.cpp for a model that needs a newer build. Scripts with closed input
run unattended.
On Windows, `kiln get base` asks for the quant instead, and `--yes`
takes every default without asking.

If kiln cannot read the llama.cpp build, it shows the required build
and warns that compatibility is unverified. The download can continue.
A known incompatible build still blocks the download until upgraded.

`kiln rm VARIANT` deletes a model's files from `models/`: every quant
of it there, including the finished parts of a split quant whose
download stopped. Unfinished bytes stay in `models/.cache`, so
`kiln get` can still resume.
It also deletes the model's MTP head and vision projector, unless
another model on disk uses the same file (the stock and abliterated
builds share theirs). It lists the files and asks first; `--yes` skips
the question. It refuses while the server is serving that model, or is
still loading one. `kiln get` brings it back.

A file with another name, a hard link made to save space, keeps its
space in use until every name is gone. So when one of the files has
other names, `kiln rm` looks for them, lists them in its question and
deletes them too. Windows lists a file's names itself; on Linux and
macOS kiln looks through your home folder and then the rest of that
disk, for 30 s at most, and says how many names it did not find. It
keeps a name another model in `models/` uses, and deletes each name
only while it is still the same file.

Use `kiln rm VARIANT --dry-run` to review the files and hard links
without deleting anything; it works while the model is being served
too. Plain `--yes` stops before deleting any
files if links outside `models/` would keep space in use. Run
`kiln rm VARIANT` without flags to review those links while the
original path still exists. The app deletes only the outside names
you approved. If links remain after removal, kiln reports how much
space they still hold and exits with an error.

Every platform serves every model, with its MTP head and vision
projector where it has them, behind the generated API key.
`kiln/core/hardware.py` sizes the context window on all of them.

### kiln doctor

Run `kiln doctor` in the checkout you start the server from, or press
`h` in the app. The report stays under Activity. While a model serves,
`a` switches back to the dashboard.

| Command | What it checks |
|---|---|
| `kiln doctor` | Local setup, server, clients, chat and tool calling |
| `kiln doctor --no-inference` | The same checks without generating replies |
| `kiln doctor --json` | The same report as JSON, also works with `--no-inference` |

**Setup.** The report includes the platform, Python, the local kiln
revision when available, GPU memory,
system RAM, disk space and installed llama.cpp build. On NVIDIA it
also looks for the driver version and free VRAM. With the server
stopped, the memory estimate uses the model kiln would start. Without
a complete model it checks space for a fresh recommended download.

**Files.** Doctor checks the serving model when it recognizes it, or
the default model on disk. It reads the GGUF headers of the weights,
including split parts, and any selected draft model and projector. It
compares the combined weight size to the catalog. A difference is a
warning because local conversions can differ. It does no full-file
checksum.

**Local server.** Doctor checks the loopback port, the model list
with this checkout's key, and the running context and slots when the
server reports them. With a recognized model it sends two small fixed
requests, each with a 30-second socket timeout. The first needs an
assistant reply. The second needs a single call to a made-up
`kiln_echo` function with the requested argument. Nothing executes.
These requests can queue behind other work, affect the prompt cache
and appear in server statistics. Use `--no-inference` to skip both.

**Clients.** Doctor reads the local OpenCode and pi provider settings
on the side where you run it. It checks the address, key reference
and listed model without running client commands. For Cursor it checks
pending changes and compares the saved override with kiln's record.
The tunnel check looks at the local process and its log, and warns when
a tunnel is still open with no server behind it (`kiln stop` closes it).
Doctor never
contacts a client URL or tests the public route, Cursor's encrypted key
or a running editor. A custom endpoint can explain a warning.

**Sharing the report.** Both formats omit the API key, client URLs,
local paths, log lines and generated text. Review the hardware and
model details before posting. Doctor starts or stops no services,
writes no settings and uploads nothing. A stopped or loading server
counts as a failed check. Exit code 1 means a check failed, 0 means
none failed, and 2 means the arguments were invalid. Warnings and
skipped checks alone leave the exit code at 0.

### kiln optimize

`kiln start` automatically adjusts the context window. On NVIDIA it
checks memory use after the previous server exits. Desktop and driver
usage up to the usual 1,536 MiB reserve is already in the estimate.
If other applications use more, kiln sizes the window with the
remaining VRAM. `kiln hardware` still describes the card's capacity.

When the server exits before it is ready and the current log shows
an allocation failure, kiln tries a smaller window up to twice. Each
step takes three quarters of the last window, rounded down to a 4K
block, with an 8K minimum for retries. For example, a 128K window
can fall to 96K, then 72K. These retries work on every platform
when Python and an explicit window are available. With `--fit on`,
llama.cpp still handles sizing.

The model, quant, draft head and vision projector stay as chosen.
Fewer slots may fit in a smaller window. A forced `KILN_SLOTS` still
wins. Clients and the tunnel wait for the successful attempt. A
running server is never restarted by the optimizer.

| Command | What it does |
|---|---|
| `kiln optimize` | List working windows and slot counts, most recent first. |
| `kiln optimize --reset` | Forget launch history so the next start tries the full estimate again. |
| `kiln optimize --restore` | With the server stopped, restore the most recent successful older llama.cpp build available on this platform. |

Once the server is ready, kiln keeps up to 32 successful settings in
`.kiln/optimize.json`. A recovered window applies only to a matching
platform, GPU, backend, build, model files, slot settings and memory
budget. When other apps release memory and a larger window fits, kiln
tries the larger estimate again. A window that shrank because another
app took memory during the load is not saved. Unknown hardware or build
numbers skip saving. To skip optimization for one start, set `KILN_NO_OPTIMIZE=1`.
The TUI benchmark does this for every trial.

What the last start chose, and why, is kept in
`.kiln/optimize-last.json`, and `kiln tui` shows it on the
[Window line](#the-full-screen-app) of Run statistics: the full
estimate, less for the VRAM other apps held (`932K of 960K · 1.9 GB in
use by other apps`), a window that worked before, or less after
running out of memory. `w` in `kiln tui` turns the optimizer on or off
(`kiln enable optimize`, `kiln disable optimize`) from the next start.

Restoring requires a saved success and a matching `llama-bin-bNNNNN`
backup from `kiln update`. Kiln checks the build number and keeps the
current build under its own number. It refuses to overwrite an existing
backup. Run `kiln start` after restoring. Resetting the history also
clears the record used for restore, leaving the folders on disk.

The TUI warns when VRAM is at least 97% full and three substantial
replies in a row each generate at less than a quarter of the earlier
median speed. It needs at least five earlier replies in this run.
This can indicate spilling into system memory. Close other GPU apps
and check whether throughput recovers.

### kiln switch

`kiln switch 9b` replaces the model that is serving and keeps the
address, the key and, when one is open, the public tunnel URL. Clients
need no change. The steps:

1. **Checks first.** While the current model still serves, kiln checks
   that the new model's files are complete and readable, every split
   part and any draft head and projector. It also checks that the
   installed llama.cpp is new enough and that the model's window fits
   this GPU. If a check fails, nothing changes.
2. **Waits for replies.** Requests that are being answered finish
   first, for up to 120 seconds (`--wait SECONDS`). `--force` stops
   them. kiln reads only whether each slot is busy, never what it
   holds.
3. **Restarts.** The old server stops and the new one starts through
   the same launcher as `kiln start`, with the same flags, port and
   key, and the same [automatic recovery](#kiln-optimize). One GPU
   runs one model, so the API pauses while the new model loads. On an
   RTX 5090 the whole switch took about a minute from Muse Glimmer to
   Qwen4 read from disk, and 36 s back to Glimmer, which was still in
   memory. A public tunnel stays open at the same URL.
   With `KILN_NO_TUNNEL=1` or the tunnel turned off, it closes. It also
   closes, as after `kiln start`, within about ten seconds of the
   server ending by itself.
4. **Verifies, then tells the clients.** Only when the new server
   answers with this checkout's key, and serves the model and quant
   that were asked for, does kiln point OpenCode, pi, Cursor and the
   judge at it.
5. **Restores on failure.** If the new model does not load, kiln starts
   the previous model again, once.

| Command | What it does |
|---|---|
| `kiln switch` | List the installed models and quants, and the previous setup. |
| `kiln switch 9b` | Switch to 9b, using the best quant on disk. |
| `kiln switch 9b --quant Q8_0` | Switch to a named quant that is installed. |
| `kiln switch base --no-mtp` | Switch without the draft head, for a larger window. |
| `kiln switch --back` | Go back to the previous model, quant and draft setting. |
| `kiln switch --cancel` | Stop a switch that is in progress. `c` in the app does the same. |

**Cancelling.** If the old model has not stopped yet, it keeps serving.
After that, kiln stops the load and leaves nothing running, as
`kiln stop` does. It prints a `kiln switch` command with the previous
quant and draft setting so you can bring the same setup back.
Running `kiln stop` during a switch cancels it the same way.

**What it refuses.** kiln switches only a server it started and can
verify with its key. It refuses while a model is still loading, when
another program answers on the port, or when the running model or its
weights are not on disk, because then nothing could restore it. One
switch runs at a time in each checkout.

**With nothing serving**, `kiln switch 9b` checks the files the same way
and then runs `kiln start 9b`, with the quant and draft setting asked
for. The tunnel and the clients are set up as a start sets them up.

`.kiln/switch.json` keeps the current and previous setups. A normal
`kiln start` updates it, and a benchmark run does not. Your default
model (`kiln default`) is unchanged. In the app, `s` on another model
while one serves asks to switch instead of starting. Quitting the app
lets a switch finish, as it does a start.

What this is not: clients cannot pick a model and have kiln load it,
and an idle model is not unloaded to free the GPU. A switch is
something you run.

### Turning features off

Everything past serving a model is a feature, and each can be turned
off. `kiln features` lists them, `kiln disable NAME` turns one off and
`kiln enable NAME` turns it back on. The switches are kept in
`.kiln/config.json`; with no file, every feature is on except `judge`,
which waits for `kiln enable judge`.

| Feature | Off means |
|---|---|
| `opencode`, `pi` | No `kiln opencode` / `kiln pi`, no board hint or TUI key for it, and `kiln start` no longer moves it onto the model served. |
| `clients` | `kiln start` leaves OpenCode and pi on the model they were on, as `KILN_NO_CLIENTS=1` does. |
| `tunnel` | `kiln start` opens no tunnel, as `KILN_NO_TUNNEL=1` does, and the board and TUI drop the tunnel's rows and the `l` and `t` keys. A tunnel that is up is closed as you turn it off, and Cursor's override goes off with it, as on `kiln stop`. `cursor_tunnel.sh` opens none either. |
| `cursor` | No `kiln cursor`, no hint or `C` key, and starts and stops leave Cursor alone. Turning it off first gives Cursor its own settings back, as `kiln cursor --off` does (with Cursor open, the moment it closes). With nothing left that needs a public URL, a start from the TUI opens no tunnel unless you press `l`. |
| `selfupdate` | No daily check for a newer kiln, so no notice on the board and no `U` key. `kiln self-update` still runs when you type it. |
| `doctor` | No `kiln doctor` command or `h` key in the TUI. |
| `optimize` | Starts use the original hardware estimate. No automatic retries, saved settings, slowdown warning or `kiln optimize` command. `w` in `kiln tui` turns it off and on. |
| `switch` | No `kiln switch` or `kiln switch --cancel`. In `kiln tui`, starting another model while one serves goes back to stopping the first and starting the second, as before kiln switch. |
| `community` | No `kiln share`, and `kiln hardware` and the TUI's Estimated speed panel stop showing what others measured. |
| `bench` | No `kiln bench` or `kiln quality`, and no benchmark in the TUI, so none of its fidelity check (`v`) or bandwidth estimate either. `tui` needs it. |
| `tui` | No `kiln tui`; `kiln` with no command prints the status board. |
| `judge` | Off unless you turn it on (`j` in `kiln tui`). On, `kiln start` runs a small service on `127.0.0.1:8081` beside the model, opens two slots where the window has room for a second, and puts the judge's plugin, extension or hook into each of OpenCode, pi and Cursor that kiln has connected, so each tool call that could change something is allowed, asked about or denied. Turned on while a model serves, it starts at once, on the slots that server has. Turning it off stops the service and takes all three out. See [clients.md](clients.md#auto-approve-with-a-local-judge). |

Serving a model is never a feature: `kiln setup`, `kiln update`,
`kiln get`, `kiln start`, `kiln stop` and the status board always run.

A feature that another one needs stays on: `kiln disable bench` names
`tui` and the command that turns it off first. Turning on a feature
whose requirement is off names the command that turns that on, and so
does a command of a feature that is off. `client_config`, the code
`opencode`, `pi` and `clients` share, is a switch too, but `kiln
features` lists it only when it is off. A `.kiln/config.json` kiln
cannot read is named once, and kiln runs on its defaults. Without
Python every feature counts as on.

### Agents and subagents

A coding agent that hands work to subagents sends the server several
conversations: its own, and one for each subagent. llama.cpp runs each
conversation in a slot.

**One slot** is what kiln starts with. One conversation runs at a
time and a request that arrives meanwhile waits. Each time the next
request belongs to another conversation, the server puts the old one's
state away in system RAM and brings the new one's back, which takes
from a fraction of a second to a few seconds: about 4 s at 440K tokens
on a 5090. Subagents then run one after another. What they buy is a
shorter main conversation, not speed.

**More slots** come with `kiln slots N`: the main conversation and up
to N-1 subagents run at once, in the one window the server opens. One
GPU writes for several conversations little faster in all than for
one, so the gain is in the waiting more than in the speed. On an RTX
5090, with a 70K to 100K main conversation handing work to four
subagents, the main conversation had its answer back in about three
quarters of the time one slot took: 44 s against 61 s for Muse
Glimmer, 38 s against 50 s for Qwen4-35B-A3B (medians of three runs).
With two or three subagents the gain was smaller, and for Qwen4 at
three there was none. What changes most is a short request beside
working subagents: with two of them writing, a judge question was
answered in 2 to 3 s instead of 6, and another conversation's reply
began in about 1 s instead of 5. The measurements are in
[NOTES.md](NOTES.md#slots-and-the-ram-cache).

**How many.** `kiln slots` says what the window of the model you
start has room for, and `e` in `kiln tui` lists it for every model on
disk. kiln counts 96K tokens for the main conversation and 32K for
each other slot, and suggests four at most. A window with no room to
share stays at one whatever is set, because conversations that
together hold more than the window make llama.cpp stop one and read
it again later, which is slower than taking turns. By model and card,
the window kiln plans and then the slots it suggests (the subagents
are the slots less one):

| Model | 12 GB | 16 GB | 24 GB | 32 GB | 48 GB |
|---|---|---|---|---|---|
| Qwen4-35B-A3B | - | - | 24K · **1** | 228K · **4** | 276K · **4** |
| Qwen4-35B-A3B abliterated | - | - | - | 208K · **4** | 268K · **4** |
| Qwen3.8-27B | 12K · **1** | 100K · **1** | 104K · **1** | 112K · **1** | 256K · **4** |
| Qwen3.8-27B abliterated | 12K · **1** | 100K · **1** | 100K · **1** | 116K · **1** | 256K · **4** |
| Qwen3.8-9B distill | 112K · **1** | 168K · **3** | 256K · **4** | 256K · **4** | 256K · **4** |
| Qwen3.8-4B distill | 212K · **4** | 256K · **4** | 256K · **4** | 256K · **4** | 256K · **4** |
| Gemma 4 31B | - | 24K · **1** | 108K · **1** | 112K · **1** | 128K · **2** |
| Gemma 4 26B-A4B | - | 128K · **2** | 100K · **1** | 176K · **3** | 256K · **4** |
| Gemma 4 12B | 140K · **2** | 172K · **3** | 256K · **4** | 256K · **4** | 256K · **4** |
| Gemma 4 E4B | 116K · **1** | 128K · **2** | 128K · **2** | 128K · **2** | 128K · **2** |
| Inkling 2 Mini | - | - | 104K · **1** | 256K · **4** | 256K · **4** |
| Inkling 2 Mini abliterated | - | - | 104K · **1** | 256K · **4** | 256K · **4** |
| Muse Glimmer 1.5 30B | - | - | 268K · **4** | 960K · **4** | 1024K · **4** |

Only Qwen4-35B-A3B and Muse Glimmer on the 32 GB card were run with
subagents. Every other cell follows from the window.

**What it costs.** Mostly window. The conversations share the one
window, so kiln tells OpenCode and pi the window less 32K for each
other slot: a main conversation that fills what it was told then
leaves the subagents their room. On a 32 GB card with four slots,
Qwen4-35B-A3B's main conversation is told 124K where one slot gives
it 228K, and with two slots 192K. Muse Glimmer is told 840K of its
960K. A client compacts a conversation as it nears what it was told,
so set no more slots than you use. Each slot past the first also
takes about 96 MiB of the card: with four, Glimmer's window is 936K
and Qwen4's 220K. One conversation at a time is no slower: one
subagent took the same time on four slots as on one, within the spread
of three runs, and so did a judge question on an idle server (1.0 to
1.3 s).

**Where the waiting conversations are kept.** A conversation that is
not in a slot is kept in system RAM, up to `--cache-ram`, and the
oldest is dropped first: the main conversation, while its subagents
work. Dropped, it is read again from its first token: 28 s for Muse
Glimmer's 100K main conversation beside four subagents on a 5090, and
151 s at 380K. llama.cpp keeps 8 GiB. kiln now asks for half of system
RAM less 4 GiB, 24 GiB at most, on every start, with one slot or
several. It is a limit and not taken up front, but subagents fill it:
after six minutes of four of them the server held 25 to 31 GB of
system RAM on a 52 GB machine, where at llama.cpp's limit it held
12 GB. Restarting the server gives it back. `KILN_CACHE_RAM=0` goes
back to llama.cpp's own, and any other number sets the limit in MiB.

**With the judge on**, `kiln start` opens two slots where the window
has room for a second (a window of 128K or more with one slot), with
no `kiln slots` needed; `kiln slots N` can ask for more, and
`KILN_SLOTS` still wins for one start. The judge asks the served model
one short question for each tool call, and on one slot that question
waits behind whatever a subagent is writing:
with two subagents writing short replies an answer took 6 s, and with
replies of 2,048 tokens 36 s, past the 30 s the plugin waits, so those
tool calls came back to you as prompts. On four slots the same took 2
to 3 s and 2 s. Keep the subagents to one fewer than the slots, which
is what kiln suggests: the judge's question then finds the main
conversation's slot free while it waits for its subagents. With three
subagents on four slots an answer took 3 to 4 s, and with four, 6 to
7 s, as on one slot.

---

## The full-screen app

```bat
kiln tui
```

Bare `kiln` opens this app. `kiln status` prints the board. `kiln tui`
(`./kiln.sh tui`) is the same full-screen view of the status board.
It shows what is installed, downloaded and running, the
URL and key Cursor needs, what each model would cost on this GPU, and
the same `Next:` step the board gives. Each key runs the matching kiln
command and shows its output as it happens:

```text
n  next step     s  start      x  stop        d  download
b  benchmark     k  copy key   u  copy URL    ?  every key
s  on another model while one serves: switch to it (kiln switch)
c  cancel what is running (a switch: asked first, c again ends it)
h  run kiln doctor and leave the report under Activity
j  turn the judge on or off (asked first)
w  turn the window optimizer on or off (asked first)
D  delete the chosen model's files (Del too)
f  make the chosen model your default (again: undo)
e  explain Run statistics, the Intelligence column and the rows
m  start with or without the draft model (MTP head, DFlash)
l  start with or without the tunnel
```

**Server** names the model serving, its window and, with
[`kiln slots`](#agents-and-subagents) above one, how many
conversations it runs at once. On a narrow panel the line leaves out
what does not fit, vision first, rather than wrap. With the judge on
(`j`, or `kiln enable judge`), a **Judge** row counts the tool calls it
allowed, asked you about and denied since it started. The **Start**
row says what `s` would start; on another model while one serves it
is **Switch**, and `s` asks to [switch](#kiln-switch) instead of
stopping one model and starting the other.

**Models** lists what this machine runs first, the smartest of those
at the top. Under them come the models it runs only with a short
window or a low-bit quant, then the ones that do not fit. The cursor
starts on the model `kiln start` would run, wherever that is in the
list.

- **Context** is the window the card can give the model. When other
  apps hold VRAM on an NVIDIA card, a start can open a smaller one
  ([kiln optimize](#kiln-optimize)); the Server line shows the window
  the server opened, and Run statistics' Window line says why.
- **Intelligence** is how capable the model is: its score on the
  Artificial Analysis
  [Intelligence Index v5.1](https://artificialanalysis.ai/evaluations/artificial-analysis-intelligence-index),
  read on 2026-12-19. That is the 0 to 100 number most people know: a
  weighted average of nine evaluations of knowledge work, coding,
  science and general knowledge. Higher is smarter. The number is the
  full-precision model at its best-scoring effort level, not the quant
  kiln runs.
- **PI 298** is a model Artificial Analysis has not scored from 0 to
  100 (that day it had scored three of kiln's: Muse Glimmer 1.5 31,
  Qwen4-35B-A3B 24, Inkling 2 Mini 19). The cell then shows its score
  on their
  [Progress Index v1](https://artificialanalysis.ai/models/open-source/small),
  marked `PI` because it is another scale: o3-mini (high) is 220 and
  GPT-5.5 (xhigh) is 320, so it cannot be set beside the 0 to 100
  numbers. The Progress Index has a score for every rated model, which
  is why the list is ordered by it; both indexes put the models they
  share in the same order, and a few points between two models is not
  a difference to lean on. `e` says all this in the app.
- **unrated** is a model no index lists (the two distills). It comes
  after the rated models that fit as well as it does, which says
  nothing about how good it is.
- An abliterated build has the score of the model it was made from and
  sits under it.
- **★** is kiln's own pick for the card, the one `kiln get` fetches
  when no model is named. It is chosen from the models kiln was tuned
  on and leaves out the ones you ask for by name, so it is not always
  the top row.
- **◆** is your default, the model a bare `kiln start` runs. `f` gives
  it to the chosen model, and `f` on the default itself takes it away
  again; `kiln default` does the same from the command line. A setup
  you take from the benchmark (`a`, Use selected) becomes your default
  too, with its quant and draft model remembered for `kiln tui`.

Under 100 columns the list keeps its first four columns. Between that
and the width all six need, the notes first lose what the row says
anyway ("best fit" has its ★, "your default" its ◆, "abliterated" is in
the name). If a note nothing else makes still has no room beside it,
Intelligence goes and the notes stay whole.

A download shows its progress at the bottom of Activity, as one line
redrawn once a second. What the line says is huggingface_hub's own. A
recent one shows how much has arrived and how fast, and leaves the
file's size on a closing line; an older one shows a percentage and the
time left as well.

While a model serves, the bottom of the screen is a dashboard of two
panels, half each: Activity, with the server's log, and Run statistics,
with numbers like these:

```text
Now      idle · last reply 152 t/s
Speed    ▅▆▇▆▇█▇▆▅▇  133–521 t/s · last 10 replies
Prompt   1.1k t/s · first token 0.9 s
Cache    98% of prompt tokens reused
MTP      41% kept · avg 2.2 tokens
Agents   1 slot · 76 switches, 57 s · 69 waited
Session  41 requests · up 1 h 12 m
Tokens   1.2M in · 86k out
Context  ███░░░░░░░░░  61k of 233k
Window   228K · the full estimate
GPU      97% · 29.4/32 GB · 412 W · 64°C
All time 1.2k requests · 48M in · 3.1M out
```

`e` explains every line in the app. In short:

- **Activity:** what happened to the server, a readable line for each
  thing, with the time of day: it started, loaded the model, is
  listening, refused a key, failed a request or had one cancelled. The
  same thing again is the same line counted (`×3`), not a new line. A
  request that went well has no line here, since what it cost is in
  the numbers beside it. `v` shows the log as llama-server wrote it,
  every request's timings included.
- **Run statistics:** numbers only, counted since the server started,
  never what a prompt or a reply said, so the screen is safe to share.
  - **Now:** what the server is doing.
  - **Speed:** a bar for each of the last replies (up to 20), oldest
    on the left, as tall as its speed beside the fastest; then the
    slowest and the fastest of them.
  - **Prompt:** how fast the last prompt was read, and the time to the
    reply's first token. The speed is of the part the server had to
    read, so it is small when nearly all of the prompt came from the
    cache.
  - **Cache:** how much of every prompt the server still had from the
    request before, and did not read again.
  - **MTP** (or **DFlash**, by the draft model's name): how many of
    its drafted tokens the last reply kept, and how many at a time.
  - **Agents:** how many slots the server has, and how conversations
    shared them; see below.
  - **Session**, **Tokens**, **Context:** requests answered (and any
    that failed), tokens read and written, and how full the window is
    with the conversation the server holds now.
  - **Window:** the window the server opened, and what the
    [optimizer](#kiln-optimize) did to it at the start; see below.
  - **GPU:** load, memory, power and temperature (NVIDIA only).
  - **All time:** every run on this machine.

  A line too long for the panel leaves out its last figures, and a
  panel too short for every line drops the all-time line first, then
  the GPU's, so the speeds stay. The Agents line outlasts the token
  counts and the speeds, and so does the Window line when the window is
  smaller than kiln planned or under 96K; when it has nothing to
  explain it goes before the speeds.
- **Narrow terminals:** under 100 columns, `a` switches between the log
  and the numbers.
- **Other jobs:** a download, a benchmark or any other job still takes
  Activity while it runs, progress bar included. Once it is done,
  Activity goes back to the dashboard, and `a` shows the job's output
  again. If the job fails, its output stays.

**The Agents line** counts what the log shows of conversations sharing
the server. `switches` is how many requests came from another
conversation than the one before, with the time changing over took in
all, and `waited` is how many had to wait for another to finish. The
line starts with the number of slots, and with more than one, the most
requests that have run at once (`4 slots · up to 3 at once`): under
the slots, fewer would do. With one slot and nothing shared yet it
says `1 slot · one conversation at a time`. The log does not say which
app or subagent a request is from, so that is all kiln can count, and
the counts appear only once two conversations have shared the server.
With one slot, requests that have waited and a model whose window has
room for more, they end with the `kiln slots N` to try. Nothing here
is kept for all time. What slots are and what they change is under
[Agents and subagents](#agents-and-subagents).

**The Window line** says why the window is the size it is. With the
optimizer on it is one of: `the full estimate`; `932K of 960K · 1.9 GB
in use by other apps`, where other apps held VRAM at the start; `a
window that worked before`, a smaller one kiln remembered under the
same pressure; or `after running out of memory`, a retry. With it off
the line says `optimizer off: no VRAM check`, and with
`KILN_NO_OPTIMIZE` set where kiln tui runs, `optimizer off here`. A
window under the 96K kiln sizes models for is marked in yellow:
agents need room, so close what holds the VRAM and start again, or
pick a smaller quant. `w` turns the optimizer on or off.

All time is kept in `.kiln/usage.json`. It counts each request once,
from the log. Requests served while kiln tui was closed are added the
next time it opens, unless the server restarted in between, which
starts a new log. A request the client gave up on part way (Stop in
the client, say) counts with the tokens it had got to, and is left out
of the speeds. "In" counts the prompt tokens the server worked
through; tokens it reused from its prompt cache are not counted.
Delete the file to start again from zero.

`D` takes `d`'s place on the footer once a model is on disk. It lists
the files it would delete and asks, with Cancel as the default, and
runs `kiln rm`. Where a file is hard-linked, it first looks for the
file's other names, as `kiln rm` does, lists up to three in the same
question, and deletes the ones it lists, so the space is freed. With
more than three it deletes nothing and points you to `kiln rm`, which
shows them all. It will not delete the
model being served; stop it first with `x`.

Under the models, **Estimated speed** gives the highlighted model's
writing and prefill speed, with and without its MTP head, as the
benchmark measured them on this machine, and when. A model it has not
measured says so. The first time you start a model from the app that
nothing has measured on this machine, it asks whether to benchmark it
first. Yes measures that model alone (a few minutes), then starts it.
It asks once per model. The panel keeps its place in a short
terminal: Activity gives up rows first, then the Models list, down to
one row. While a model serves, Activity stops giving up rows at six
lines of Run statistics, and the Models list gives up its rows
before those (at 120x30 that is five or six lines, where it was two).
The panel's fidelity lines go first where there is no room for both; the
benchmark screen (`b`) still has them.
The list scrolls and keeps the chosen model in view. The panel stays
on screen down to 24 rows; under 28, the bottom of Activity can run
off it.

A model you start from it keeps serving after you quit, and a start
or switch under way finishes. It opens no network port, so it works
over SSH too.

Starting a model from it, or with `kiln start`, also moves Cursor,
OpenCode and pi onto that model, once you have connected each of them
(`C`, `o` and `p`, or `kiln cursor`, `kiln opencode` and `kiln pi`).
From WSL that includes OpenCode and pi on Windows. See
[Using with OpenCode](clients.md#using-with-opencode).

It needs one library that is not part of Python:
[Textual](https://textual.textualize.io). The first `kiln tui` offers
to install it into `.kiln/` inside this folder and nowhere else. Delete
that folder to remove it. It needs Python 3.9 or newer. The rest of
kiln still runs on 3.8.

---

## Finding the right setup for your GPU

Press `b` in `kiln tui` to benchmark. It starts each downloaded model
the way `kiln start` would, with and without the MTP head, and times
real requests against it. The abliterated build is listed but not
ticked unless it is the one you run: it is the same size and speed as
the stock model, so measuring both tells you nothing about your GPU.

| Column | What it measures |
|---|---|
| Context | the window the server actually opened |
| Load | seconds from start to serving |
| Prefill t/s | how fast it reads an 8K-token prompt (a slightly shorter one where the window is only 8K) |
| Gen t/s | how fast it writes, which is the speed you notice in Cursor |
| MTP accept | the share of drafted tokens the model kept (headed DFlash accept for Muse Glimmer) |
| Agreement | with verification enabled, how often the setup picks the same next token as its named reference |
| Deep t/s | thorough runs only: writing speed with 32K tokens already in context |
| VRAM | memory in use once loaded |

It recommends the fastest setup that still opens at least 96K of context
(`KILN_MIN_CTX` moves that bar), because Cursor's agent sends tens of
thousands of tokens. MTP speed swings from run to run with how
predictable the text is, so when another setup's runs overlap the
pick's, it says the two are a tie rather than crowning one. Choose any
row and press `a` to start it. It also becomes the default for `s`. A
quick run takes about a minute and a half per setup. The tunnel stays
off while it measures, and the server is stopped when it finishes.

`p` copies the results as a markdown table, ready to paste into a
[hardware report](https://github.com/Lampsdad/kiln-local-llm/issues/new?template=hardware_report.yml).
`kiln share` makes a [community report](#sharing-your-speeds) of the same
results, which `kiln hardware` shows to others with your GPU.
The results are saved in `kiln-benchmark.json`, which also keeps each
setup's latest speed across runs for Estimated speed. The same
benchmark runs without the app:

| Command | What it does |
|---|---|
| `python kiln/__main__.py bench --list` | the setups on this machine |
| `python kiln/__main__.py bench` | measure the ones `--list` marks |
| `python kiln/__main__.py bench base-nomtp` | or name them |
| `python kiln/__main__.py bench --fidelity` | include the on-device fidelity check |
| `python kiln/__main__.py bench --report` | the last results, as markdown |

`kiln bench` is a different tool. It sweeps quants, batch sizes and KV
precision with llama-bench, which cannot run speculative decoding, so it
does not show what MTP is worth.

### On-device fidelity check

In the benchmark screen, press `v` to enable **Verify fidelity**, select
the setups to compare, then press `r`. Quick and thorough runs both
support verification. Speed-only runs skip the extra inference. All
requests go to the local server and the reference ships with kiln.
`kiln quality` is a different check: the KL divergence of each
Qwen3.8-27B quant against Q8_0.

**Agreement** counts how often your setup and the stock model choose the
same next token at 128 fixed prefixes. **Drift** estimates how much their
predicted probabilities differ. Lower drift means closer predictions.
Kiln ships published BF16 samples for Qwen4-35B-A3B and Qwen3.8-27B.
The Qwen3.8 reference reconstructs predictions
from captured hidden states and the stock output weights. Both Qwen
abliterated builds use their stock model as the comparison, so their
scores include the effect of the weight edits.

Each sample uses one passage and at most 320 tokens of context. Compare
quants or settings against the same reference. A high agreement score on
one passage leaves general task accuracy and long-context recall untested.
Each position moves the score by about 0.8 percentage points. The model
panel names the reference used for each catalog and local measurement,
including earlier Qwen4 checks against Q8_0.

To compare two installed quants, select both in the benchmark with
`space`. Each row starts its named quant, and `a` starts the measured quant
you choose. If only one fits on disk at a time, verify them in successive runs. The verdict and copied report include earlier
local checks for the same variant with their quant, MTP setting, context,
speed and agreement. Kiln keeps up to 32 configurations on the same GPU
in `kiln-benchmark.json`. The Qwen4 BF16 comparison took about seven
seconds after model load on an RTX 5090. Laptop timing depends on the
backend and offload. [Sample sources and measurement details](NOTES.md#published-bf16-fidelity-references)

**Bandwidth estimate** compares measured MTP-off generation speed to
the GPU's peak bandwidth divided by the weight bytes active per token.
This models generation with the active weights on one GPU. KV-cache
traffic, CPU offload and compute costs can substantially change actual
performance. Unknown GPU configurations get the raw tokens per second.
[Measurement details](NOTES.md#qwen4-fidelity-reference)

### Sharing your speeds

`kiln share` (`./kiln.sh share`) turns what the benchmark measured into a
report for other people with the same GPU. It reads
`kiln-benchmark.json`, saves the report as `kiln-community-report.json`,
prints it, and prints a link. The link opens a new GitHub issue with the
report already in the form. Review the report locally first. Opening
the prefilled link sends the report to GitHub. Pressing Submit publishes
it. If the report is too long for a link, kiln prints the plain form
link and asks you to paste the file. `kiln share --json` prints the
report without creating a report file. Even this preview creates the
local ID on first use.

A report holds the GPU's name and memory, the platform (Linux, WSL,
Windows or macOS), the kiln release and llama.cpp build, and for each
model, quant and draft setting: the generation and prefill speeds, the
draft acceptance, the window that loaded and the day it was measured.
A setup that failed to load says only that. There are no file paths,
host or user names, keys, addresses or error messages. It also holds a
random id that kiln keeps in `.kiln/community.json`, so a newer report
from the same checkout replaces its older one instead of counting twice.

Reports a maintainer accepts go into `kiln/core/community.json`, which
ships with kiln. `kiln hardware` then shows a "Reported for the RTX
5090 32 GB" section under its recommendation: each model's median
speed, the range across machines, how many machines it comes from, the
windows that loaded and how many machines it failed to load on. One
machine never shows a range. A card is its name and its memory to the
GB, so an 8 GB and a 16 GB RTX 4060 Ti are two cards. On AMD, kiln
reads no model name ("AMD GPU (ROCm)"), so AMD cards of the same size
share a row. `kiln tui`'s Estimated
speed panel shows the same for a model it has not measured here yet.
Once the benchmark has measured it, this machine's own figures replace
them. Turn both off with `kiln disable community`.

Maintainers: copy an issue's body to a file, or pipe it in, and run
`python .github/scripts/community_table.py add FILE` (`-` reads stdin).
It checks the report and keeps only the fields kiln reads, refusing a
model or quant kiln does not list and a number outside plain bounds.
Then it appends the report to `.github/community/reports.jsonl`, keeping
the same report only once. `python .github/scripts/community_table.py
build` then rewrites `kiln/core/community.json`. A test fails when the
shipped table and the reports disagree. Nothing in this reaches the
network.


---

## Keeping kiln up to date

| Command | What it does |
|---|---|
| `kiln self-update` | move to the newest release |
| `kiln self-update --check` | only say whether there is one |
| `kiln self-update --main` | follow every change on main instead |
| `kiln self-update --release` | go back to releases |

`./kiln.sh self-update` takes the same flags. This is not the same as
`kiln update`, which upgrades llama.cpp.

By default kiln follows **releases**. It moves only when a new `vX.Y.Z`
is tagged, never to work in progress on `main`. With `--main` you get
every change the day it lands, and that choice is remembered until
`--release` switches back.

The update is a git fast-forward, so `models/`, `llama-bin/` and
`api_key.txt` are never touched. When it cannot update safely, it
changes nothing and says why. That happens when a tracked file has local
edits (it shows how to `git stash` them), when `main` has commits of
your own, or when another branch is checked out. It needs the
`git clone` install, because a "Download ZIP" copy has no history to
update from. If a server is running, restart it afterwards.

The first row of the status board shows the version you are on and
says when a newer release is out. To find out, it asks GitHub once a day
with `git ls-remote`, which downloads nothing, and gives up after a few
seconds when offline. Set `KILN_NO_UPDATE_CHECK=1` to turn the check off.

---

## Environment variables

On macOS and Linux, put the variable in front of the command:
`KILN_NO_TUNNEL=1 ./kiln.sh start`. On Windows, set it first. It then
lasts until you close that window. In cmd, `set KILN_NO_TUNNEL=1`, then
`kiln start`. In PowerShell, `$env:KILN_NO_TUNNEL=1; kiln start`.

| Variable | What it does |
|---|---|
| `KILN_MIN_CTX` | The context bar kiln sizes for, in tokens (`98304`, or `96K`): 96K unless set. Lower favours quant quality, higher favours the window. See [models.md](models.md#trading-context-against-quality). |
| `KILN_NO_OPTIMIZE=1` | Skip [automatic sizing adjustments and recovery](#kiln-optimize) for this launch. |
| `KILN_NO_TUNNEL=1` | `kiln start` opens no tunnel: no public URL, though the server still listens on your LAN, behind the key. Cursor cannot reach it then. `l` in the app does the same. For good: `kiln disable tunnel`. |
| `KILN_SLOTS` | The slots this one start opens, 1 to 8, whatever `kiln slots` saved and whatever the window has room for. The benchmark sets it to 1. |
| `KILN_CACHE_RAM` | What `kiln start` passes as `--cache-ram`, in MiB. `0` leaves llama.cpp's own 8 GiB. Unset, kiln sizes it from system RAM. |
| `KILN_NO_CLIENTS=1` | `kiln start` leaves OpenCode and pi on the model they were on, and the judge's plugin where it is. The benchmark sets it. |
| `KILN_NO_JUDGE=1` | `kiln start` starts no judge, with the `judge` feature on. |
| `KILN_JUDGE_PORT` | The port the judge listens on, on `127.0.0.1`: 8081 unless set. Give OpenCode and pi the same address as `KILN_JUDGE_URL`; Cursor's hook is given it by the next start. |
| `KILN_JUDGE_URL` | Read by the plugin inside OpenCode, pi's extension and Cursor's hook: where the judge is. `http://127.0.0.1:8081` unless set. |
| `KILN_JUDGE_TIMEOUT_MS` | Read by the OpenCode plugin and pi's extension: how long they wait for an answer before they ask you instead. 30000 unless set. |
| `KILN_JUDGE_PROVIDERS` | Read by the OpenCode plugin and pi's extension: the providers whose sessions are judged, separated by commas. `kiln` unless set; `*` judges every session. |
| `KILN_JUDGE_LIFT_ASK=1` | Read by the plugin: a judge's allow also clears a prompt that one of your own OpenCode `ask` rules would have shown. Without it, your rules still ask. |
| `KILN_BACKEND` | `cuda` sizes every model for CUDA, and any other value for another backend. It overrides what kiln reads from the build in `llama-bin/`. |
| `KILN_NO_UPDATE_CHECK=1` | The status board stops asking GitHub once a day whether there is a newer release. |
| `NO_COLOR` | Turns off colour on the Windows status board and CLI. |
| `QUANT` | The quant `kiln start` loads, such as `UD-Q4_K_XL`, and on macOS and Linux also the one `kiln get` downloads. Name the model too, with `VARIANT` or as an argument. |
| `VARIANT` | macOS and Linux: the model `kiln get` downloads and `kiln start` runs, by variant id (`base`, `gemma-26b`, ...), as an argument does. |
| `PI_CODING_AGENT_DIR` | Where pi keeps `models.json`, if not `~/.pi/agent/`. `kiln pi` writes there. |

---

## Tuned server settings

| Flag | Value | Why |
|---|---|---|
| `--n-gpu-layers` | 99 | every layer on the GPU |
| `--ctx-size` | detected | computed from your VRAM by `kiln/core/hardware.py` on every platform. Without Python, or if `hardware.py` fails, kiln passes `--fit on` and llama.cpp sizes it. If no GPU can be read, Windows assumes a 32 GB card (114,688 tokens) and macOS/Linux pass `--fit on` |
| `--flash-attn` | `auto` | not `on` — gated attention at 256 head-dim falls back cleanly instead of erroring |
| `--cache-type-k/v` | `q8_0` | halves KV vs f16; **not** `q4_0`, see the [recurrent-layer note](models.md#what-makes-qwen38-27b-different) |
| `--parallel` | `1` | **the easy win.** A plain `--parallel N` splits the KV cache across slots, so each request gets `ctx/N`. Single-user Cursor wants the whole window in one slot. |
| `--parallel N --kv-unified` | with `kiln slots N` | up to N conversations at once in one shared window, for subagents. Only where the build has `--kv-unified`, and no more than the window has room for; see [Agents and subagents](#agents-and-subagents) |
| `--slot-prompt-similarity` | `0.5` with `kiln slots N` | a request takes over a slot that already holds half of its prompt, and the one idle longest otherwise. llama.cpp's own is a tenth, which a system prompt shared with the main conversation can meet |
| `--cache-ram` | half of system RAM less 4 GiB, 24 GiB at most | the system RAM for conversations that are not in a slot. llama.cpp's own 8 GiB does not hold a long conversation and its subagents, and the one it drops is read again from its first token. Not on macOS, where the weights share that memory, and not where the build lacks the flag or that sum is under llama.cpp's 8 GiB. `KILN_CACHE_RAM` sets it |
| `--batch-size` / `--ubatch-size` | 4096 / 1024 | larger prefill batches; a 32 GB card has the bandwidth and headroom. Windows and Linux; macOS keeps llama.cpp's 2048 / 512. Qwen4 pins 512, and Inkling 256 off NVIDIA |
| `--spec-type` | `draft-mtp` | the model's MTP head, where it has one and the build knows the flag (b9180). Muse Glimmer's draft model is a DFlash drafter instead: `draft-dflash2`, at `--spec-draft-n-max 15`. `--no-mtp` leaves either out |
| `--threads` | detected on Windows | Windows with Python: physical cores only — with everything on GPU, counting SMT siblings just adds contention. Windows without Python, and macOS/Linux: llama.cpp's default |
| `--jinja` | on | correct tool-call parsing for agentic use |
| `--reasoning-format` | `deepseek` | puts chain-of-thought in `message.reasoning_content` so thinking tokens stay out of code output |
| sampling | per model | each model's published values. Qwen3.8 and Qwen4: temp 1.0, top-p 0.95, top-k 20, min-p 0.0. Gemma 4 and Muse Glimmer: the same with top-k 64. Inkling: temp 1.0 with top-p and top-k off |
| `--api-key-file` | `api_key.txt` | see [Security](../README.md#security-in-brief) |

The batch sizes and KV precision are reasoned from the architecture,
**not measured**. `kiln bench` measures them so you can
confirm or override.

---

## Scripts

You only ever type `kiln` (or `./kiln.sh`). Everything below sits in
`scripts/` or `kiln/` and is dispatched for you — this table is a map
for people who want to read or change it.

```text
kiln.bat / kiln.sh     the front door you type
scripts/windows/       everything cmd.exe runs
scripts/unix/          everything macOS and Linux run
kiln/                  the Python: core/, backends/ and features/
docs/                  models, clients and reference pages, the changelog,
                       contributing guide, security policy, the logo, and
                       NOTES.md: why the tuned constants are what they are
```

**The CLI**

| Script | Purpose |
|---|---|
| `kiln.bat` | Windows front door. A shim onto `scripts/windows/kiln.bat`. |
| `kiln.sh` | macOS/Linux front door. Detects the platform and dispatches to `scripts/unix/`. |
| `scripts/windows/kiln.bat` | The real CLI. No arguments open the TUI; `status` prints the board. |

**Windows** (`scripts/windows/`)

| Script | Purpose |
|---|---|
| `install.bat` | One-time setup: llama.cpp binaries, cloudflared, `models/`. Takes the newest CUDA build of the newest bNNNN release, with its matching cudart. |
| `update.bat` | Upgrade llama.cpp to the latest release and its matching cudart, backing up the old build. Verifies MTP support afterward. Behind `kiln update`, and `kiln get` for a model that needs a newer build. |
| `download.bat` | Finds Python and runs `download.py`, which asks for the model (argument 1 skips that) and the quant, and checks free space. Resumable. |
| `launch.bat` | Model picker: every build, Qwen4, Qwen3.8, Gemma, Inkling and Muse Glimmer, downloading first if needed. Takes a variant name (`base`, `gemma-26b`, ...) to skip the menu. Without Python it offers the two Qwen3.8-27B builds. |
| `start.bat` | Tuned launcher. Auto-detects build, quant, MTP, vision, VRAM and cores. Context comes from `hardware.py`; without Python it passes `--fit on`, and with no GPU readable it assumes a 32 GB card (114,688). |
| `sweep.bat` | `kiln bench`: quant speed, ubatch sweep, KV precision, throughput vs depth. `kiln quality`: KL-divergence of each Qwen3.8-27B quant against Q8_0. |
| `cleanup.bat` | Reclaim space from superseded GGUFs. Requires typing `DELETE`. |
| `lib_variants.bat` | Resolves a build to its repo, filename prefix, Cursor alias, MTP head, projector and launch flags. Reads the registry from `hardware.py`. |
| `lib_api_key.bat` | Generates the API key, locks the file to your account, hands back `API_KEY`. |
| `lib_python.bat` | Finds a Python that actually runs, skipping the Microsoft Store stub, and hands back `PY_EXE`. |
| `lib_ui.bat` | ANSI palette for the CLI. Degrades to empty strings under `NO_COLOR`. |
| `kiln_server.ps1` | Finds or stops kiln's own llama-server, the one on kiln's port, and no other `llama-server.exe`. Behind `kiln stop`, the status board and `start.bat`. |
| `kiln_tunnel.ps1` | Finds or stops kiln's own Cloudflare tunnel, the one forwarding to kiln's port, and no other `cloudflared.exe`. Behind `kiln stop` and `start.bat`. |
| `kiln_key_acl.ps1` | Makes `api_key.txt` readable only by your account, and checks that it is. Run by `lib_api_key.bat`. |
| `kiln_path.ps1` | Puts `kiln` on PATH: a `kiln.cmd` shim in `%USERPROFILE%\.local\bin`, and that folder on the user PATH. Behind `kiln path` and `kiln setup`. |

**Python** (`kiln/`)

Everything runs through one entry point,
`kiln/__main__.py NAME [ARGS]`. The code sits in three layers: `core/`
for what serving a model needs, `backends/` for what one engine's files
and log mean, and `features/` for everything that can be turned off.
[CONTRIBUTING.md](CONTRIBUTING.md#the-python-package) has the rules.

| Script | Purpose |
|---|---|
| `__main__.py` | The one entry point: runs the module that NAME stands for. `kiln.sh`, `kiln.bat`, the start scripts and kiln's own child processes all come in here. |
| `core/hardware.py` | Sizes the model, quant, MTP and context. Provides the hardware CLI and generates the tables in the README and [models.md](models.md). |
| `core/models.py` / `core/probes.py` | The model registry and the probes for the GPU, CPU, memory, disk and installed llama.cpp build. |
| `core/menus.py` | The menus of `kiln start` and `kiln get` on Windows: their words, and the order, names and builds from the registry. `launch.bat` prints the first through `board picker`. |
| `core/inventory.py` | Lists the model directory once per operation and shares file metadata across model discovery, sizing and removal previews. |
| `core/download.py` | Downloads a build's weights, MTP head and vision projector, sized to this GPU. Behind `download.sh` and `download.bat`, which keep each platform's wording. |
| `core/tools.py` | The steps of `kiln clean`, behind `cleanup.sh` and `cleanup.bat`, which keep each platform's wording. Also `kiln rm`, `kiln default` and `kiln slots`, which `kiln.sh` and `kiln.bat` run directly. |
| `core/links.py` | Every name of a hard-linked file, so that `kiln rm` frees a model's space and not just its name in `models/`. Asks Windows for them; looks through the disk elsewhere. |
| `core/control.py` | Reads the same state as the status board and runs kiln commands for `kiln tui` and the benchmark, from a fixed list. |
| `core/server.py` | The API key, what answers on kiln's port, and the URL a client on this machine should use. |
| `core/plan.py` | What kiln would serve from this checkout: the files on disk for each model, the window `kiln start` would open, and the models a client config lists. |
| `core/board.py` | `kiln status`, on both platforms: what is installed, on disk and running, and the one thing to do next. `kiln.sh` and `kiln.bat` print a short version of their own without Python. |
| `core/community.py` | The community table: what a `kiln share` report may hold and the checks a posted one passes, the table built from accepted reports (`community.json`), and the lines `kiln hardware` and `kiln tui` show from it. |
| `core/platform.py` | Windows, WSL, Linux or macOS, and from WSL the Windows side: each side's home folder, environment and paths. |
| `core/paths.py` / `core/util.py` | Where the checkout and its files are; small helpers the features share. |
| `core/features.py` / `core/config.py` | The feature switches: `kiln features`, `kiln enable`, `kiln disable`, kept in `.kiln/config.json`. Each feature module declares itself with `FEATURE = Feature(...)`: its verbs, the hooks the start and stop scripts run (`hooks ready` before the tunnel, `hooks ready URL` after it, `hooks stop`), its board rows and Next hint, its TUI keys and the features it needs. The same file holds the default model (`kiln default`) and the slot count (`kiln slots`). |
| `core/usage.py` | The dashboard's numbers, in a shape any engine can produce: requests, tokens, speeds, MTP and context, for the session and for all time (`.kiln/usage.json`). |
| `backends/gguf.py` | Reads a GGUF file's tensors from its header, for the bytes a token reads (the benchmark's bandwidth estimate). |
| `backends/llamacpp/serverlog.py` | Reads llama-server's `server.log` as it is written, for the dashboard: each request's timings as usage events, and the readable log. |
| `features/cursor.py` | Points Cursor at kiln's tunnel, lists the models and starts the chat on the one served, keeps it on each new tunnel, and gives Cursor's own settings back. Behind `kiln cursor`, and run by `kiln start` and `kiln stop`. |
| `features/opencode.py` | Writes the `kiln` provider into OpenCode's config, on both sides of WSL. Detects Windows, WSL or Linux and works out the server URL. Behind `kiln opencode`. |
| `features/pi_agent.py` | Writes the `kiln` provider into pi's `models.json`, with the same server probe and context sizing as `opencode.py`. Behind `kiln pi`. |
| `features/client_config.py` | What `opencode.py` and `pi_agent.py` share: reading and writing a client's JSON config safely, on each side of WSL. |
| `features/clients.py` | A ready hook (see `core/features.py`): once the server answers, moves every OpenCode and pi config kiln set up onto the model served. |
| `features/tunnel.py` | The tunnel as a feature, and its facts for the TUI: whether `cloudflared` is installed, the tunnel's URL, why the last start had none. Leaves a small process behind each start and switch that closes the tunnel if the server ends by itself. |
| `features/doctor.py` | Setup checks, local model requests and the shareable `kiln doctor` report. |
| `features/optimize.py` | Live memory budget, startup retries, working settings and llama.cpp build restoration. |
| `features/switch.py` | `kiln switch`: checks the new model while the old one serves, waits for replies in progress, restarts through the launcher on the same port and key, verifies, then moves the clients; restores the previous model once if the load fails. |
| `features/community.py` | `kiln share`: turns `kiln-benchmark.json` into a report and a prefilled GitHub issue link. Sends nothing. |
| `features/selfupdate.py` | Fast-forwards the checkout to the newest release, or to `main` if you opted in. Refuses rather than overwrite local edits or commits. Behind `kiln self-update` and the board's `kiln` row. |
| `features/bench.py` | The benchmark: starts each setup with `kiln start`, times real requests, recommends one. Also runs on its own. |
| `features/fidelity.py` | The benchmark's fidelity check (`bench --fidelity`, `v` in the benchmark): scores a server against a model line's reference in `fidelity_data/`, and records references (`kiln/__main__.py fidelity record`). |
| `features/sweep.py` | The steps of `kiln bench` and `kiln quality`, behind `sweep.sh` and `sweep.bat`. |
| `features/tui.py` / `features/tui_app.py` | `kiln tui`. `tui.py` installs Textual into `.kiln/` on first run and `tui_app.py` runs the dashboard. |
| `features/tui_activity.py` / `features/tui_bench.py` / `features/tui_widgets.py` | The Activity log reader, benchmark screen and shared widgets. |

**macOS and Linux** (`scripts/unix/`)

| Script | Purpose |
|---|---|
| `install.sh` | One-time setup. `install_mac.sh` / `install_linux.sh` / `install_fedora.sh` run it for their platform. |
| `update.sh` | `kiln update`: the newest llama.cpp build into `llama-bin/`, keeping the old one by its number in `llama-bin-bNNNNN/`. `kiln get` runs it for a model that needs a newer build. |
| `lib_llama_bin.sh` | Installs the newest llama.cpp build into `llama-bin/`: on NVIDIA the CUDA build matched to the driver, otherwise Vulkan, then CPU; Metal on Apple Silicon. Behind `install.sh` and `update.sh`. |
| `lib_tunnel.sh` | Finds or stops kiln's own Cloudflare tunnel, the one forwarding to kiln's port, and no other `cloudflared`. Behind `kiln stop` and `start.sh`. |
| `lib_server.sh` | Finds or stops kiln's own llama-server, the one on kiln's port, and reads the tunnel's URL. Behind `kiln stop`, `start.sh` and `sweep.sh`. |
| `lib_features.sh` | Asks `features.py` which features are on, and runs their hooks. Behind `kiln.sh` and `start.sh`. |
| `kiln_path.sh` | Links `~/.local/bin/kiln` to this checkout's `kiln.sh`. Behind `kiln path` and `install.sh`. |
| `download.sh` | Picks the model this GPU is sized for, then runs `download.py`. `QUANT=` and `VARIANT=` override. |
| `start.sh` | Tuned launcher. Context comes from `hardware.py`, falling back to `--fit on`. `start_mac.sh` / `start_linux.sh` / `start_fedora.sh` run it for their platform. |
| `cursor_tunnel.sh` | Runs a quick tunnel to port 8080 on its own, for a systemd service, and points Cursor at each new URL once `kiln cursor` has been run. Turns Cursor's override off when it stops. Opens no tunnel while the tunnel is turned off, and leaves Cursor alone while Cursor is. |
| `sweep.sh` / `cleanup.sh` | Shell twins of the Windows tools. |
| `lib_variants.sh` / `lib_api_key.sh` | Shell twins of the Windows libraries. |
| `lib_select.sh` | Picks the weights, MTP head, vision projector and context for a launch, and builds the per-family server flags. Used by `start.sh`. |
| `lib_python.sh` | Finds a Python that actually runs, and strips the CR that Windows Python puts on every line. |

---

## Requirements

**Windows:** Windows 10/11, NVIDIA GPU with a CUDA 13 driver, Python 3.8+
(3.9+ for the full-screen app that bare `kiln` opens), and git, which
`kiln self-update` needs. Setup puts cloudflared in
`C:\Program Files (x86)\cloudflared`, which takes an Administrator prompt,
unless there is already one on your PATH.
**macOS:** macOS 13.3+, which llama.cpp's builds require. Apple Silicon runs on
Metal. Intel runs on the CPU: llama.cpp's Intel build has no Metal. Python 3.8+
(the Xcode Command Line Tools include one), `curl`. Without Homebrew,
setup uses `sudo` to put cloudflared in `/usr/local/bin`.
**Linux:** Python 3.8+ with `pip` (`kiln get` uses it to install
`huggingface_hub`), `curl` and `tar`. With an NVIDIA driver and
`nvidia-smi`, setup installs the CUDA build; without one, the Vulkan
build, then the CPU build. `unzip` is needed only by `kiln quality`. On
Fedora, setup may use `sudo` to put cloudflared in `/usr/local/bin`.

Disk: Qwen4-35B-A3B's weights take 33–59 GB; `Q4_K`, kiln's pick on a
32 GB card, is a 33 GB download. Qwen3.8-27B takes about 25 GB (21 GB of
weights plus 4 GB for the MTP head and vision projector). Other models'
weights take 3–10 GB (the distills), 4–35 GB (Gemma 4) and 18–28 GB
(Inkling 2 Mini). Muse Glimmer 1.5 is 19 GB with its drafter and
projector. `kiln get` compares that with the free space before it starts.

---

## Troubleshooting

Start with [`kiln doctor`](#kiln-doctor). Follow the suggested fix and
run it again to check the result.

**Model loads but generation is slow.** Check that MTP actually engaged —
`server.log` should mention the draft model. If `--spec-type draft-mtp`
was rejected, your llama.cpp predates b9180. Run `kiln update`.

**Out of memory at load.** If [automatic retries](#kiln-optimize) run
out, close other GPU apps. Start without the MTP head (`kiln start
--no-mtp`), or use the next quant down. kiln loads the best quant on
disk, so on Windows download the smaller one with `kiln get` and move
the larger file out of `models\`. On macOS and Linux, for the 27B,
run `VARIANT=base QUANT=UD-Q4_K_XL ./kiln.sh get`, then
`QUANT=UD-Q4_K_XL ./kiln.sh start base`. See the [quant
tables](models.md).

**"these weights do not leave room for any context" (Windows).** The
fixed costs alone exceed your VRAM. Take a smaller quant. macOS and
Linux pass `--fit on` instead and leave the sizing to llama.cpp.

**Sudden catastrophic slowdown on Windows.** When VRAM is exceeded, the
NVIDIA driver silently spills to system RAM instead of failing. Set
*NVIDIA Control Panel → Manage 3D Settings → CUDA - Sysmem Fallback
Policy* to **Prefer No Sysmem Fallback** for `llama-server.exe` so you get
a clean OOM instead of a 50× slowdown.

**Cursor says the model is unreachable.** Run `kiln status`. If the
server is up but there is no tunnel, the tunnel did not come up
(Cloudflare sometimes refuses a new one for a few minutes), so run
`kiln start` again. Once you have run `kiln cursor`, every start
updates Cursor's URL; if you set Cursor up by hand, paste the new URL
yourself. Then check that Cursor's key matches `kiln key show`.

**Requests to Qwen4-35B-A3B fail with a 400 error.** The client sent
`reasoning_effort` as `medium`, `minimal` or `max`, which Qwen4's chat
template does not have. Send `low`, `high`, `xhigh` or `none` instead.
Whether Cursor sends one of those is unknown; see
[clients.md](clients.md#qwen4-35b-a3b-in-cursor). Muse Glimmer 1.5
answers 400 to `minimal` and `max`: its template takes `low`, `medium`,
`high` and `xhigh`.

---

## FAQ

The Cursor questions are in [clients.md](clients.md#cursor-questions).

**Why not just use Ollama or LM Studio?**

Use those if you want any model running in two minutes. Use this if you
want *these* models running *well*:

- **MTP speculative decoding, actually wired up.** Qwen trains
  multi-token-prediction heads into Qwen3.8 and Qwen4 and ships them as
  a separate GGUF. Loaded as a draft model, it is the single largest generation
  speedup available for this architecture. Most front-ends do not expose
  `--spec-type draft-mtp` at all.
- **Settings derived from the architecture, not copied from a 7B guide.**
  Qwen3.8 is 75% linear attention, which changes what KV precision and
  context sizing should be. The reasoning is written down in [models.md](models.md#what-makes-qwen38-27b-different).
- **Sized to your actual GPU, before you download it.** `kiln
  hardware` reads your VRAM and picks the model, quant, MTP head and
  context window that fit, rather than assuming a card you may not own.
  On a 12 GB card that means a different *model*, not just a smaller
  context.
- **A measurement path, not just claims.** `kiln bench`
  and `kiln quality` let you check every tuning decision here against your own hardware and your
  own copies of the files.
- **Remote access built in.** A Cloudflare tunnel plus a generated API
  key, so you can point Cursor at your desktop GPU from a laptop.

**Will it run on a 3090, 4090 or 7900 XTX (24 GB)?** Yes. `kiln` picks
`UD-IQ4_XS` with the smaller q4_0 MTP head, which keeps speculative
decoding at about 104K context — you do not have to choose between them.
Run `kiln hardware` to see it for your card.

**Will it run on 16 GB, or 12 GB?** Yes, but not the 27B — `kiln` moves
you to one of the smaller distills instead. See
[the README's table](../README.md#which-model-your-card-gets).

**Why did `kiln` pick a different model or quant than the docs show?**
Because the docs show a few common NVIDIA cards, and yours is not one
of them. What `kiln hardware` prints wins over any number written here;
the tables are that same calculation run ahead of time.

**How fast is it?** That depends on your card, quant and draft acceptance
rate, so this repo ships a measurement path rather than a number. The
benchmark in `kiln tui` (press `b`) measures each setup as `kiln start`
runs it, MTP included. MTP speculative decoding is the single largest
lever — confirm it engaged before comparing anything.

**Why Qwen4-35B-A3B, and not the 27B?** On a 32 GB card Qwen4 fits
228K with its MTP head and vision, where the 27B fits 112K, and on the
5090 it generated faster ([measurements](models.md#qwen4-35b-a3b)).
On a 24 GB card it leaves 24K of context, too little for agentic
coding, and off NVIDIA it has not been tuned or measured, so kiln picks
Qwen3.8 there. Nobody has yet measured its coding against the 27B's,
and `kiln start base` still runs the 27B. Gemma 4, Inkling 2 Mini and
Muse Glimmer 1.5 also fit, and stay opt-in.

**Are the abliterated builds safe to expose?** See [what abliteration
costs](models.md#what-abliteration-costs) and [SECURITY.md](SECURITY.md).
