<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo/kiln-lockup-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/logo/kiln-lockup-light.svg">
    <img alt="kiln" src="docs/logo/kiln-lockup-light.svg" width="260">
  </picture>
</p>
<p align="center"><em>Pre-configured models for your own GPU</em></p>

kiln runs open-weight coding models on your own GPU. It installs
llama.cpp, picks a model, quant and context window that fit your card,
starts `llama-server` with tuned settings and an API key, and connects
Cursor, OpenCode or pi to it. The models come from the
[Qwen, Gemma, Inkling and Muse Glimmer](#supported-models) families, and
you can run any of them by name. It works on Windows, macOS and Linux.

[![CI](https://github.com/Lampsdad/kiln-local-llm/actions/workflows/ci.yml/badge.svg)](https://github.com/Lampsdad/kiln-local-llm/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Lampsdad/kiln-local-llm)](https://github.com/Lampsdad/kiln-local-llm/releases/latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20macOS%20%7C%20Linux-lightgrey)

<p align="center">
  <img alt="The kiln app on an RTX 5090: the server, this machine, and the models it can run with their context windows and intelligence scores" src="docs/images/tui.png" width="820">
</p>

## Quick start

**Windows**

```bat
git clone https://github.com/Lampsdad/kiln-local-llm
cd kiln-local-llm
kiln
```

**macOS and Linux**

```bash
git clone https://github.com/Lampsdad/kiln-local-llm
cd kiln-local-llm
./kiln.sh
```

`kiln` with no command opens a full-screen terminal app (TUI), and
`kiln status` prints the status board. Both end with a `Next:` line:
the first thing still missing, from installing llama.cpp to downloading
the model to starting it. Follow it until a model is serving.
`kiln setup` also puts `kiln` on your PATH through `~/.local/bin`, on
Windows too, so it then runs from any folder. On macOS and Linux,
`./kiln.sh` takes the same commands.

You need git, Python 3.8+ (3.9+ for the app) and, on Windows, an NVIDIA
GPU. The rest is in [Requirements](docs/reference.md#requirements).

On Windows, on an RTX 5090 with two models downloaded, the board looks
like this:

```text
 ------------------------------------------------------------
  kiln           v1.4.2
  llama.cpp      installed  build 13019
  MTP support    available
  cloudflared    installed
  GPU            NVIDIA GeForce RTX 5090, 32607 MiB
  profile        32 GB (RTX 5090)  runs qwen4-35b Q4_K at 228K ctx
  disk free      392 GB  on C:
 ------------------------------------------------------------
  Qwen4-35B-A3B  Q4_K   MTP head   vision
  Qwen3.8-27B    UD-Q5_K_XL
   abliterated   UD-Q5_K_XL
   9B distill    not downloaded
   4B distill    not downloaded
  shared files   MTP head   vision
 ------------------------------------------------------------
  server         stopped
  API key        xxxxxx...xxxx   kiln key show
  tunnel         none
 ------------------------------------------------------------

 Next:  kiln start    start a model
```

On Windows, colour is automatic and honours `NO_COLOR`. The macOS and
Linux board has no colour, lists only the weights on disk, and has no
`disk free`, `shared files` or `tunnel` row.

## What kiln does

- **Sizes the model to your card.** It works out the quant and the
  context window from your GPU's memory. On NVIDIA it also counts what
  other apps are using, and tries a smaller window if a load runs out.
- **Speeds up replies.** Where a model has a draft head or a drafter,
  kiln downloads it with the weights and turns it on.
- **Switches models in place.** `kiln switch` keeps the address, the key
  and the tunnel, and brings the old model back if the new one fails.
- **Keeps your clients pointed at it.** Each start moves Cursor,
  OpenCode and pi onto the model being served.
- **Runs subagents side by side**, if you turn it on with `kiln slots`.
- **Checks tool calls locally**, if you turn on
  [the judge](docs/clients.md#auto-approve-with-a-local-judge).
- **Shows what is going on.** The app has live speeds, cache and context
  use, and a benchmark for your own card. `kiln doctor` finds setup
  problems.

## Which model your card gets

For common NVIDIA cards:

**What each card is recommended**

| Card | Tier | Model | Quant | MTP | Vision | Context |
|---|---|---|---|---|---|---|
| 12 GB | 12GB | Qwen3.8-9B distill | `Q5_K_M` | off | off | 112K |
| 16 GB | 16GB | Qwen3.8-9B distill | `Q8_0` | off | off | 168K |
| 24 GB | 24GB | Qwen3.8-27B | `UD-IQ4_XS` | q4_0 | f16 | 104K |
| 32 GB | 32GB | **Muse Glimmer 1.5 30B** | `Q4_K` | DFlash | q4_1 | 960K |
| 48 GB | 48GB | **Muse Glimmer 1.5 30B** | `Q4_K` | DFlash | q4_1 | 1024K |

**On 32 GB and up, get Muse Glimmer by name:**

```bash
kiln get glimmer-30b
kiln default glimmer-30b
kiln start
```

It scores highest of the models here on the Artificial Analysis
Intelligence Index (31, against 24 for Qwen4-35B-A3B), has by far the
longest window, and wrote new code at 165–186 tokens a second on an
RTX 5090. It always thinks before it answers, and it needs llama.cpp
b13489 or newer, which `kiln get` offers to install.

With no model named, `kiln get` still downloads Qwen4-35B-A3B on these
cards (`Q4_K` at 228K on 32 GB, `Q8_0` at 276K on 48 GB). That is the
one to use if you want to turn thinking off.

**For your own card**, run `kiln hardware` (`./kiln.sh hardware`). It
reads your GPU and prints what a bare `kiln get` would download, and the
speeds other people measured on the same GPU, once someone has posted
theirs with `kiln share`. On a Mac or another non-NVIDIA GPU with 24 GB
or more, that is Qwen3.8-27B.

**Any model that fits will run.** Name it and kiln sizes it to your
card. This is the context window each family gets, at the size and quant
kiln would choose:

| Family | 12 GB | 16 GB | 24 GB | 32 GB | 48 GB |
|---|---|---|---|---|---|
| Muse Glimmer 1.5 | — | — | 268K | 960K | 1024K |
| Qwen4 | — | — | 24K | 228K | 276K |
| Qwen3.8 | 112K | 168K | 104K | 112K | 256K |
| Gemma 4 | 140K | 172K | 100K | 112K | 128K |
| Inkling 2 Mini | — | — | 104K | 256K | 256K |

A dash means it does not fit. These windows are calculated for NVIDIA
cards; only 32 GB has been checked on real hardware (an RTX 5090).

kiln aims for at least 96K of context, because coding agents fill a
short window quickly, and picks a smaller model at a good quant over a
big one at a bad one. `KILN_MIN_CTX` moves that bar
([trading context against quality](docs/models.md#trading-context-against-quality)).
Every quant on every card, and the speeds measured so far:
[docs/models.md](docs/models.md).

## Supported models

Name any model by its variant id: `kiln get gemma-26b`, then
`kiln start gemma-26b`.

| Variant id | Model | Active params | MTP | Vision | Fits | Needs llama.cpp | Picked for you | Model name in Cursor |
|---|---|---|---|---|---|---|---|---|
| `qwen4-35b` | Qwen4-35B-A3B | 3B | yes | yes | 32 GB+ | b13005 | NVIDIA, 32 GB+ | `qwen4-35b-a3b` * |
| `qwen4-35b-ablit` | Qwen4-35B-A3B abliterated | 3B | yes | yes | 32 GB+ | b13005 | opt-in | `qwen4-35b-a3b-abliterated` * |
| `base` | Qwen3.8-27B | 27B | yes | yes | 24 GB+ | b9180 (MTP) | 24 GB, and 32 GB+ off NVIDIA | `qwen3.8-27b` |
| `ablit` | Qwen3.8-27B abliterated | 27B | yes | yes | 24 GB+ | b9180 (MTP) | opt-in | `qwen3.8-27b-abliterated` |
| `9b` | Qwen3.8-9B distill | 9B | no | no | 12 GB+ | — | 12–16 GB | `qwen3.8-9b` |
| `4b` | Qwen3.8-4B distill | 4B | no | no | the smallest cards | — | below the 12 GB tier | `qwen3.8-4b` |
| `gemma-31b` | Gemma 4 31B | 31B | yes | yes | 32 GB+ | b11059 | opt-in | `gemma-4-31b` |
| `gemma-26b` | Gemma 4 26B-A4B | 3.8B | yes | yes | 24 GB+ | b11059 | opt-in | `gemma-4-26b-a4b` |
| `gemma-12b` | Gemma 4 12B | 12B | yes | yes | 12 GB+ | b11059 | opt-in | `gemma-4-12b` |
| `gemma-e4b` | Gemma 4 E4B | — | yes | yes | 12 GB+ | b11059 | opt-in | `gemma-4-e4b` |
| `inkling-mini` | Inkling 2 Mini | 3.4B | no | yes | 24 GB+ on NVIDIA, 32 GB elsewhere | b12942 | opt-in | `inkling-2-mini` |
| `inkling-mini-ablit` | Inkling 2 Mini abliterated | 3.4B | no | yes | 24 GB+ on NVIDIA, 32 GB elsewhere | b12942 | opt-in | `inkling-2-mini-abliterated` |
| `glimmer-30b` | Muse Glimmer 1.5 30B | 30B | a DFlash drafter | yes | 24 GB+ | b13489 | by name; recommended on 32 GB+ | `muse-glimmer-1.5-30b` * |

\* Not yet tried in Cursor; see [Connect a client](#connect-a-client).

- **Opt-in:** kiln never picks it for you, though on macOS and Linux a
  bare `kiln start` runs it when it is first on disk in kiln's own order.
- **MTP** is a draft head that guesses the next few tokens, so replies
  come faster. Muse Glimmer has a separate drafter that does the same job.
- **The distills** are third-party (empero-ai), not Qwen releases.
- **The abliterated builds** have had their refusal behaviour removed,
  with no published safety evaluation. Read
  [what abliteration costs](docs/models.md#what-abliteration-costs)
  before you tunnel one.
- **Needs llama.cpp:** the oldest build that runs the model. `kiln get`
  offers to upgrade an older one first, and `kiln start` refuses it.
  Where the table says *(MTP)*, only the draft head needs that build.
  [Updating](#updating-and-uninstalling) says how to upgrade by hand.

Each model's tables, measurements and quirks: [docs/models.md](docs/models.md).

## Everyday commands

| Task | Windows | macOS / Linux |
|---|---|---|
| Open the app | `kiln` | `./kiln.sh` |
| Print the status board | `kiln status` | `./kiln.sh status` |
| Check the setup and test a model reply | `kiln doctor` | `./kiln.sh doctor` |
| Show working context windows | `kiln optimize` | `./kiln.sh optimize` |
| Install llama.cpp and cloudflared, and put kiln on PATH | `kiln setup` | `./kiln.sh setup` |
| What this GPU can run | `kiln hardware` | `./kiln.sh hardware` |
| Prepare your measured speeds to post for others | `kiln share` | `./kiln.sh share` |
| Preview a download | `kiln get --dry-run` | `./kiln.sh get --dry-run` |
| Download what kiln recommends | `kiln get` | `./kiln.sh get` |
| Download a named model | `kiln get gemma-26b` | `./kiln.sh get gemma-26b` |
| Preview a removal, including hard links | `kiln rm gemma-12b --dry-run` | `./kiln.sh rm gemma-12b --dry-run` |
| Delete a model's files | `kiln rm gemma-12b` | `./kiln.sh rm gemma-12b` |
| Serve a model | `kiln start` | `./kiln.sh start` |
| Serve a named model | `kiln start gemma-26b` | `./kiln.sh start gemma-26b` |
| Change the serving model, same address and tunnel | `kiln switch glimmer-30b` | `./kiln.sh switch glimmer-30b` |
| Make a model your default for `kiln start` | `kiln default gemma-26b` | `./kiln.sh default gemma-26b` |
| Let subagents run at once, not in turn | `kiln slots 4` | `./kiln.sh slots 4` |
| Trade the draft head for a larger window | `kiln start --no-mtp` | `./kiln.sh start --no-mtp` |
| Stop the server and the tunnel | `kiln stop` | `./kiln.sh stop` |
| Print the API key | `kiln key show` | `./kiln.sh key show` |
| Connect Cursor, OpenCode or pi | `kiln cursor`, `kiln opencode`, `kiln pi` | `./kiln.sh cursor`, `./kiln.sh opencode`, `./kiln.sh pi` |
| Qwen3.8-27B quant speed and throughput sweep | `kiln bench` | `./kiln.sh bench` |
| KL-divergence of each Qwen3.8-27B quant vs Q8_0 | `kiln quality` | `./kiln.sh quality` |
| Reclaim disk from superseded GGUFs | `kiln clean` | `./kiln.sh clean` |
| Update kiln itself | `kiln self-update` | `./kiln.sh self-update` |
| Upgrade llama.cpp | `kiln update` | `./kiln.sh update` |
| Put kiln on PATH, or take it off | `kiln path`, `kiln path --remove` | `./kiln.sh path`, `./kiln.sh path --remove` |
| List the features, and which are on | `kiln features` | `./kiln.sh features` |
| Turn a feature off, or back on | `kiln disable tunnel`, `kiln enable tunnel` | `./kiln.sh disable tunnel`, `./kiln.sh enable tunnel` |
| Have a local judge approve tool calls in OpenCode, pi and Cursor | `kiln enable judge`, then `kiln judge` | `./kiln.sh enable judge`, then `./kiln.sh judge` |
| Every command and model | `kiln help` | `./kiln.sh help` |

With no model named, `kiln start` on Windows opens a picker that
defaults to what `kiln hardware` recommends. On macOS and Linux it runs
the first model on disk, in [kiln's own order](docs/reference.md#commands-in-detail).
`kiln default VARIANT` puts a model of your own choosing first in both,
and `kiln default none` undoes it.

The rest, from the app's keys to every script:
[docs/reference.md](docs/reference.md). Which features can be turned
off, and what that changes:
[Turning features off](docs/reference.md#turning-features-off).

## Connect a client

Connect each client once. After that, every `kiln start` moves it onto
the model it serves. Details, WSL and fixed tunnel URLs:
[docs/clients.md](docs/clients.md).

**Cursor.** `kiln cursor` points Cursor's *Override OpenAI Base URL* at
the tunnel `kiln start` opened, adds every model you have downloaded,
and starts Cursor's chat on the one being served. Each later start
writes the new tunnel URL in; `kiln stop` turns the override off. Quit
Cursor for a change to stick. Paste the API key once, into *Settings →
Models → OpenAI API Key*; kiln copies it to the clipboard.
`kiln cursor --off` undoes all of it.

The models marked \* [above](#supported-models) have not been tried in
Cursor. They accept only some thinking levels, and nobody has checked
which one Cursor sends. If every request fails with a 400 error, serve
another model
([details](docs/clients.md#qwen4-35b-a3b-in-cursor)).

**OpenCode.** `kiln opencode` adds a `kiln` provider to OpenCode's
global config, lists every model you have downloaded at the context
window it would get, and makes the one being served the default. The
API key is referenced from `api_key.txt`, not copied. Restart OpenCode
afterwards. `kiln opencode --remove` undoes it. `kiln enable judge`
adds a local check on each tool call, so OpenCode can run the safe ones
and stop for the rest:
[the judge](docs/clients.md#auto-approve-with-a-local-judge).

**pi.** `kiln pi` does the same for [pi](https://pi.dev)'s
`models.json`; a running pi picks it up the next time `/model` opens.
`kiln pi --remove` undoes it. From WSL, both commands set up the
Windows side too.

## Security in brief

The quick-tunnel URL is **public**. So every start script generates a
random key into `api_key.txt`, locked to your account, and llama-server
rejects requests without it. The server also binds `0.0.0.0`, so the
key protects you on any shared network too.

| Command | What it does |
|---|---|
| `kiln key show` | print it (also generates it the first time) |
| `kiln key rotate` | throw it away and make a new one |
| `kiln key set "MY-SECRET"` | use a passphrase you choose instead |

`kiln key set` takes one line of plain ASCII letters, digits and signs,
with no space at either end. Quote the key, as above, so the shell passes
it whole. On Windows it also cannot contain a double quote. A new key
takes effect on the next server start, and you paste it into Cursor again.

To stay off the internet, set `KILN_NO_TUNNEL=1` before `kiln start`
([how](docs/reference.md#environment-variables)), or press `l` in the
app; `kiln disable tunnel` keeps it off for good. OpenCode and pi still
work then; Cursor does not. The threat model is in
[docs/SECURITY.md](docs/SECURITY.md).

## Updating and uninstalling

**kiln itself.** `kiln self-update` moves to the newest release. It is a
git fast-forward, so `models/`, `llama-bin/` and `api_key.txt` are never
touched. `--check` only says whether there is one
([more](docs/reference.md#keeping-kiln-up-to-date)).

**llama.cpp.** Newer models need newer builds; the
[table above](#supported-models) gives the oldest one for each.
`kiln update` fetches the newest build, on every platform and from any
folder, and keeps the old one by its number, in `llama-bin-b13019/` for
b13019. A model can run
faster on one build than another, so the old one is there to go back to.
`kiln get` runs it for you when the model you ask for needs a newer
build than the one you have, and asks first at a terminal.

**Uninstalling.**

1. Stop the server: `kiln stop`.
2. Undo the client setup: `kiln cursor --off`, `kiln opencode --remove`
   and `kiln pi --remove`.
3. Take kiln off PATH: `kiln path --remove`.
4. Delete the checkout. That removes `models/`, `llama-bin/`, `.kiln/`
   (the app's Textual install, your settings and the usage totals) and
   `api_key.txt`.
5. If setup installed cloudflared, remove it too: on Windows,
   `C:\Program Files (x86)\cloudflared`; on Linux,
   `~/.local/bin/cloudflared`, or `/usr/local/bin/cloudflared` on
   Fedora; on macOS, with Homebrew (`brew uninstall cloudflared`) or
   from `/usr/local/bin/cloudflared`.
6. If nothing else uses them, remove the `huggingface_hub` and
   `hf_transfer` packages that `kiln get` installed with pip.

## Troubleshooting

Run **`kiln doctor`** (`./kiln.sh doctor` on macOS and Linux), or press
`h` in the app. It checks the installation, model files and client
settings. With a supported model serving locally, it also asks for a
short reply and a tool call. It never runs the tool. The last line
suggests what to fix first.

Use `kiln doctor --no-inference` to leave a busy model alone, or
`kiln doctor --json` for a [report you can share](docs/reference.md#kiln-doctor).

**Out of memory at load.** On NVIDIA, kiln checks how much memory
other apps are using before it starts the model. If the server exits
with an allocation error, kiln tries up to two smaller windows and
remembers the one that worked, unless another app had taken the memory
in the meantime. Run [`kiln optimize`](docs/reference.md#kiln-optimize)
to see them. If the model still fails to load, close other GPU apps,
start without the draft head (`kiln start --no-mtp`), or get a smaller
quant with `kiln get`.

**Trouble after a llama.cpp update.** With the server stopped,
`kiln optimize --restore` brings back the most recent older build
that started successfully and still has a local backup.

**Every request fails with a 400 error.** The client may be sending a
thinking level (`reasoning_effort`) the model does not have. Qwen4
refuses `medium`, `minimal` and `max`; Muse Glimmer refuses `minimal`
and `max`. Both take `low`, `high` and `xhigh`.

**Cursor says the model is unreachable.** Run `kiln status`. If the
server is up but there is no tunnel, the tunnel did not come up
(Cloudflare sometimes refuses a new one for a few minutes), so run
`kiln start` again. Then check that Cursor's key matches `kiln key show`.

**Sudden catastrophic slowdown on Windows.** When VRAM is exceeded, the
NVIDIA driver silently spills to system RAM instead of failing. Set
*NVIDIA Control Panel → Manage 3D Settings → CUDA - Sysmem Fallback
Policy* to **Prefer No Sysmem Fallback** for `llama-server.exe`.

More, and the FAQ: [docs/reference.md](docs/reference.md#troubleshooting).

## Documentation

- [docs/models.md](docs/models.md): every model, per-quant tables,
  measurements, choosing a quant.
- [docs/clients.md](docs/clients.md): Cursor, OpenCode and pi in full,
  WSL, named tunnels.
- [docs/reference.md](docs/reference.md): the app and its dashboard,
  the benchmark, turning features off, self-update, environment
  variables, tuned settings, scripts, requirements, troubleshooting and
  FAQ.
- [docs/NOTES.md](docs/NOTES.md): why the tuned constants are what they
  are, and the measurements behind them.
- [docs/user-stories/](docs/user-stories/README.md): what kiln promises,
  story by story, with the test behind each promise.
- [docs/SECURITY.md](docs/SECURITY.md) and
  [docs/CHANGELOG.md](docs/CHANGELOG.md).

## Contributing

Hardware reports are the most useful contribution — the GPU table is
computed, and only the RTX 5090 row is hand-validated. If you ran this on
a different card, [tell us what
loaded](https://github.com/Lampsdad/kiln-local-llm/issues/new?template=hardware_report.yml).

See [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md) for conventions, and
[docs/NOTES.md](docs/NOTES.md) for the reasoning behind the tuned constants and a
list of cmd.exe traps already found the hard way.

## License

MIT — see [LICENSE](LICENSE).

Model weights are governed by their own licenses. Each model card
gives the terms:

- Qwen4-35B-A3B: [Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B),
  from [ggml-org](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF),
  Apache-2.0.
- Qwen3.8-27B: [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B),
  as converted by
  [unsloth](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) and
  [ggml-org](https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF) (MTP
  head).
- The distills: empero-ai's
  [9B](https://huggingface.co/empero-ai/Qwen3.8-9B-Distill-GGUF) and
  [4B](https://huggingface.co/empero-ai/Qwen3.8-4B-Distill-GGUF),
  Apache-2.0.
- Gemma 4: [Google](https://huggingface.co/collections/google/gemma-4),
  from unsloth's GGUF repos, Apache-2.0.
- Inkling 2 Mini:
  [Thinking Machines](https://huggingface.co/thinkingmachines/Inkling-2-Mini),
  from [ggml-org](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF),
  Apache-2.0.
- Muse Glimmer 1.5:
  [Meta](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B), from
  its own [GGUF repo](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF),
  Apache-2.0.
- The abliterated builds:
  [OpenUncensored](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF)
  (Qwen4-35B-A3B),
  [huihui-ai](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF)
  (Qwen3.8-27B) and
  [mrfakename](https://huggingface.co/mrfakename/Inkling-2-Mini-abliterated-GGUF)
  (Inkling 2 Mini).
