# Contributing

Thanks for looking. This repo has a deliberately narrow goal: run a
short list of open-weight models **well** on a single consumer GPU, and
serve them to Cursor, OpenCode and pi. It is not trying to become a
general model launcher — Ollama and LM Studio already do that.
Contributions that make *these* models faster, or that make the setup
work on hardware it currently fails on, are the ones that fit.

## The most useful thing you can send

**A hardware report.** The context-window table in the README is
*computed* from the sizing formula in [`NOTES.md`](NOTES.md), and only the
RTX 5090 row has been validated by hand. If you ran this on a 3090, a
4090, a 7900 XTX or an Apple Silicon machine, open a
[hardware report](https://github.com/Lampsdad/kiln-local-llm/issues/new?template=hardware_report.yml) with the
window that actually loaded. That is how the table stops being an
estimate.

If you have run the benchmark (`b` in `kiln tui`), `kiln share` prepares
a [community report](https://github.com/Lampsdad/kiln-local-llm/issues/new?template=community_report.yml)
with the speeds and windows it measured. `kiln hardware` then shows them
to everyone with the same GPU.

## Ground rules for tuned values

Several constants here are load-bearing and were derived from the
architecture rather than guessed:

- the `0.85` allocation-slack factor and `34,816` bytes/token in
  `kiln/core/hardware.py`
- `q8_0` KV cache precision (**not** `q4_0` — see the recurrent-layer note
  in [models.md](models.md#what-makes-qwen38-27b-different))
- `--parallel 1` unless `kiln slots` says more, what a slot is counted
  at (`SLOT_CTX`, `SLOT_MIB`) and the `--cache-ram` sizing in
  `kiln/core/hardware.py`, and the 4096/1024 batch sizes

If you change one, say what you measured. `kiln bench`
and `kiln quality` exist so that these can be checked rather than argued about. A PR that changes a number with a reason beats one that
changes it with a preference.

## Layout, and the one rule that matters

```
kiln.bat / kiln.sh     the front door
scripts/windows/       everything cmd.exe runs
scripts/unix/          everything macOS and Linux run
kiln/                  the Python, one package: core/, backends/, features/
scripts/banner.txt     the wordmark
docs/                  this guide, the changelog, the security policy, NOTES.md
```

**Every script sets its working directory to the repo root, not to its
own directory.** `models/`, `llama-bin/`, `api_key.txt` and `server.log`
all live at the root and are referenced relatively, so a script that
skips this resolves them into `scripts/windows/` and silently does the
wrong thing. The Python finds the root through `kiln/core/paths.py`
instead.

```bat
cd /d "%~dp0..\.."
```

```bash
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR/../.."
```

Because the working directory is the repo root, a shell script must
source its libraries through `$SCRIPT_DIR`, not `./`:

```bash
. "$SCRIPT_DIR/lib_variants.sh"
```

Batch files call siblings with `%~dp0`, which is already relative to the
calling script, so those need no adjustment.

## The Python package

All of kiln's Python is in `kiln/`, in three layers:

```
kiln/core/       what serving a model needs: models (the registry),
                 hardware (sizing), probes (this machine's GPU, cores
                 and RAM), inventory (the models folder), download,
                 server, control, plan, board, community, platform,
                 paths, links, config, usage, tools, util, and features
                 (the feature registry)
kiln/backends/   what one engine's files and output mean: gguf.py, and
                 llamacpp/serverlog.py for llama-server's log
kiln/features/   everything that can be turned off: the clients, the
                 tunnel, Cursor, self-update, the benchmark, the TUI
```

What serving a model needs, and what several features share, goes in
core. Code that reads one engine's formats goes in backends. Anything a
user could do without goes in features, so that it can be turned off.

**One entry point.** Every script, and every child process kiln starts,
runs `python kiln/__main__.py NAME [ARGS]`. `MODULES` in that file maps
each NAME to its module, which then runs as `__main__` with ARGS.
`features`, `enable`, `disable`, `hooks` and `next` all go to
`kiln/core/features.py`. Run the file, never the folder:
`python kiln` would write `kiln/__pycache__` into the checkout.

**How a feature declares itself.** A feature's module ends with
`FEATURE = Feature(...)` (`kiln/core/features.py`), which says what it
adds:

- `verbs`: its kiln verbs. While it is off, `kiln.sh` and `kiln.bat`
  answer them with the command that turns it on.
- `hooks`: `(event, order, function)` for each step it takes when the
  server becomes ready or stops. A ready hook ordered before the tunnel
  runs once the server answers; one ordered after it gets the public
  URL. No hook may take the tunnel's own order, `TUNNEL_ORDER`.
- `board_rows` and `slow_facts`: its facts on the TUI board.
- `diagnose` optionally contributes one check to `kiln doctor`.
  Keep it read-only. Both report formats print its text, so leave
  out keys, paths, URLs and raw errors.
- `next_hint`: its line in the status board's `Next:` hint.
- `tui_actions` and `tui_keys`: what the TUI may run for it, and the
  keys hidden while it is off.
- `requires`: the features it imports or cannot work without. It is
  off while any of them is off.
- `off`: what `kiln disable` undoes as it turns the feature off, since
  its verbs cannot be run afterwards. Cursor gives Cursor's own
  settings back there.
- `shared`: set for code other features are built on, with nothing of
  its own to turn off (`client_config`). `kiln features` lists it only
  when it is off.

A feature can span several modules. `sweep.py` and `fidelity.py`
belong to `bench`. The `tui` feature owns `tui_app.py`, `tui_bench.py`,
`tui_activity.py` and `tui_widgets.py`. Only the module named in
the registry declares `FEATURE`. Every other module in `kiln/features/`
is listed with its feature in `OWNED_BY` in
`.github/scripts/test_layers.py`.

**Adding a feature:**

1. Write `kiln/features/NAME.py`, ending with its `FEATURE`.
2. Add it to `TABLE` in `kiln/core/features.py`, under the name its
   `FEATURE` gives. That order is the order of the `Next:` hints and
   the TUI rows.
3. If it has a command line, add it to `MODULES` in `kiln/__main__.py`.
4. For each verb, add a branch to `kiln.sh` and to
   `scripts/windows/kiln.bat` that runs it through
   `kiln/__main__.py run`, which checks the feature is on first
   (`need_feature` does, for a verb with work to do before Python
   runs it), and add the verb to both help texts.
5. Say what turning it off changes, in the table under
   [Turning features off](reference.md#turning-features-off).

**The layer rule.** Core never imports `kiln.features`; the one
exception is the registry's loader in `kiln/core/features.py`.
Backends import core only. A feature imports core, backends, its own
modules and the features it names in `requires=`. The shell scripts
reach a feature only through `kiln/__main__.py`, never by its module's
path. `.github/scripts/test_layers.py` enforces this. A feature that
turns out to need another one declares it in `requires=`, so that
turning the other off turns it off too.

## Shell and batch conventions

Both script families are maintained in parallel — a change to
`scripts/unix/start.sh` usually needs the matching change in
`scripts/windows/start.bat`.

- **Line endings are enforced by CI.** `.sh` must be LF, `.bat` and `.ps1`
  must be CRLF. `.gitattributes` pins this regardless of your
  `core.autocrlf`; do not fight it.
- **cmd.exe has traps** that have already bitten this repo — unescaped
  parentheses inside `( )` blocks, `::` comments in blocks, `for /f`
  splitting on commas, `timeout /t` failing under redirected stdin. They
  are all written up in [`NOTES.md`](NOTES.md). Read that section before
  editing a `.bat`.
- Shell scripts must pass `bash -n` and
  `shellcheck --severity=error`.
- Call sibling scripts as `call "%~dp0foo.bat"`, never bare `call foo.bat`.

## Adding a model variant

`MODELS` in `kiln/core/models.py` is the only place that knows what a
build *is*: repo, filename prefix, Cursor alias, quant ladder with byte
sizes, MTP head, vision projector, sampling, draft length, minimum
llama.cpp build and, where it matters, ubatch, a default reasoning
effort (`effort`) and, for a publisher that splits each quant into
parts, how many (`split`). A split quant keeps its published names in
`models/`: llama-server is given part 1 and finds the others by name.
`kiln get` fetches part 1 last. Discovery checks that every part is
present and nonempty, and sizing counts all parts. `lib_variants.bat` and
`lib_variants.sh` read it, and everything else is variant-blind. A new
variant is an entry there, plus its place in `DISK_ORDER`, and in
`FAMILY_ORDER` or `SIBLINGS` if kiln may pick or suggest it. What the
Windows menus say about it goes in `kiln/core/menus.py`, and its name in
the help of `kiln.sh` and `kiln.bat` and in the README, which
`.github/scripts/test_menus.py` checks. The Gemma 4
entries are the template for a new architecture. NOTES.md says how
their sizing was measured. Load a new architecture at two contexts and
two ubatch sizes before trusting the arithmetic. Inkling 2 Mini's
compute buffer turned out to grow with context times ubatch, and only
a load showed it. Qwen4-35B-A3B's grows with context too.
`.github/scripts/test_hardware.py` checks that the new entry's files
do not collide with an existing one.

## What never gets committed

Weights, `llama-bin/`, logs, and `api_key.txt`. `.gitignore` covers them
and CI fails if any get tracked anyway.

## Cutting a release

`kiln self-update` moves people to the newest `vX.Y.Z` tag, not to the
tip of `main`. A merge to `main` reaches only the people who opted in
with `--main`. Everyone else gets it at the next tag:

1. In `docs/CHANGELOG.md`, rename `[Unreleased]` to the new version and
   today's date, and start an empty `[Unreleased]` above it.
2. Commit that to `main` and wait for CI to pass.
3. Tag that commit and push the tag:

```bash
git tag -a v1.2.0 -m "v1.2.0"
git push origin v1.2.0
```

Publishing a GitHub release for the tag is optional. Self-update only
reads the tag.

- **Tag commits on `main`.** Users fast-forward their `main` to the
  tag, which only works if the tag is on its history.
- **Never move a tag once it is pushed.** Anyone who already updated to
  it is left on a commit the new tag does not descend from, and their
  next update refuses. Ship the fix as the next patch version instead.
- **Only exact `vMAJOR.MINOR.PATCH` names count.** `v1.2.0-rc1` or
  `test` is ignored, so a tag like that never reaches anyone.

Bump the patch number for fixes and the minor number for new commands
or changed defaults. Bump the major number when an update means
re-downloading weights or relearning commands.

## Running the checks locally

```bash
bash -n $(git ls-files '*.sh')
shellcheck --severity=error $(git ls-files '*.sh')
python3 .github/scripts/run_tests.py   # app tests skip without Textual
```

Add `-j 8` to run up to eight test processes at once, as CI does.
Omit it for a serial run. Set `KILN_REQUIRE_TEXTUAL=1` to fail if
Textual is missing. Run from the repository root with a Python that
has the Textual version requested by `kiln/features/tui.py`.

CI discovers every `test_*.py` in `.github/scripts/`. Linux runs the
whole suite on each Python version. On macOS and Windows, extra runners
take groups of slow files listed in `run_tests.py`. New files go to
the main group automatically. Each process gets a private temporary
directory. Keep test fixtures independent of execution order and avoid
fixed ports or writes to the shared copy.

**The tests run in a private copy.** Every test file, and `run_tests.py`,
imports `hermetic` before anything else. It copies the checkout to a
temporary folder without your models, key, `llama-bin/` or `.kiln/`,
gives the tests a home of their own, and runs the same command there, so
no test can reach your settings or those of Cursor, OpenCode and pi.
Uncommitted changes are copied too. A real `nvidia-smi` is replaced by
one that finds no driver: a run asks for the GPU some 25 times, and
while its driver hangs each would leave a process nothing can end.
Other programs on PATH are not hidden. `test_layers.py` fails when a new
test file does not import `hermetic` first.

To run one file, or one test, name it from the scripts folder:

```bash
cd .github/scripts
python3 -m unittest test_switch
python3 -m unittest test_story_b.Switching.test_force_does_not_wait_for_a_reply
```

**The story tests** check what kiln promises its users. `test_story_a.py`
(setup, downloads, the key, updates) and `test_story_b.py` (start, stop,
switch, clients, the judge) run `./kiln.sh` itself with stand-in programs,
on macOS and Linux. When you change something a user can see, change the
criterion in [user-stories/acceptance.md](user-stories/acceptance.md) and
its test with it.

The runner lists the five longest test runs at the end of the log.
When splitting a suite, keep shared fixtures together and reserve
separate ports for concurrent services. Compare the complete test names
and skip counts with a serial run before changing the worker groups.

`kiln tui` runs kiln commands rather than reimplementing them. A new
verb reaches it through `build_args` in `kiln/core/control.py`, the one
place a request becomes a command line: a core verb is in `ACTIONS`
there, a feature's in its `tui_actions`. Keep everything in it a
literal or a registry key.

Open an issue before a large change so you do not build something that
does not fit the scope above.
