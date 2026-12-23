<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo/kiln-lockup-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/logo/kiln-lockup-light.svg">
    <img alt="kiln" src="docs/logo/kiln-lockup-light.svg" width="260">
  </picture>
</p>
<p align="center"><em>Pre-configured models for your own GPU</em></p>

kiln runs open-weight coding models on your own GPU. It installs
llama.cpp, picks the model, quant and context window that fit your card
(Qwen4-35B-A3B on NVIDIA cards with 32 GB and up, Qwen3.8 on smaller
cards and on Macs), starts `llama-server` with tuned settings and an
API key, and connects Cursor, OpenCode or pi to it. It runs on Windows,
macOS and Linux.

[![CI](https://github.com/Lampsdad/kiln-local-llm/actions/workflows/ci.yml/badge.svg)](https://github.com/Lampsdad/kiln-local-llm/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Lampsdad/kiln-local-llm)](https://github.com/Lampsdad/kiln-local-llm/releases/latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20macOS%20%7C%20Linux-lightgrey)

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

On Windows, on an RTX 5090 with Qwen4 and the 27B downloaded, the board
looks like this:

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

## Why Qwen4-35B-A3B

Qwen's [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
(Apache-2.0, released 2026-12-03) is a 35B mixture of experts with 3B
parameters active per token. It has an MTP head and takes images.

- **Twice the window.** Of its 40 layers, only 10 keep a cache: 13.6 KB
  a token, against 34 KB for Qwen3.8-27B. On a 32 GB card that is
  `Q4_K` with its MTP head and vision at 228K, where the 27B gets 112K.
- **Fast on the 5090.** Measured at b12973 (WSL, CUDA 13.5) with
  `bench.py --thorough`, Qwen4 at `Q4_K`, with VRAM as it prints it
  (MiB / 1024):

| Setup | Context | Prefill t/s | Generate t/s | At 32K deep | VRAM |
|---|---|---|---|---|---|
| Qwen4-35B-A3B, MTP | 228K | 4,648 | 186 | 168 | 27.5 GB |
| Qwen3.8-27B `UD-Q5_K_XL`, MTP | 112K | 3,303 | 122 | 72 | 28.0 GB |

The 8K prefill figure with the head (4,648) is probably low. Through
the chat API, writing new code ran 216–218 t/s with the head. These
figures are at llama.cpp's draft length of 3; on NVIDIA kiln now drafts
2 ahead.

Not known yet: how it runs off CUDA, where it has not been tuned or
measured; how it works in Cursor, where it has not been tried
([below](#connect-a-client)); and how its coding compares with the
27B's, which nobody has measured. Every measurement is in
[docs/models.md](docs/models.md#qwen4-35b-a3b).

## Which model your card gets

Run `kiln hardware` (`./kiln.sh hardware`). It reads your GPU, picks the
model, quant, MTP head and context window that fit, and prints exactly
what `kiln get` would download. Under that it shows the speeds other
people measured on the same GPU, once someone has posted theirs with
`kiln share`. Run ahead of time for common NVIDIA cards:

**What each card is recommended**

| Card | Tier | Model | Quant | MTP | Vision | Context |
|---|---|---|---|---|---|---|
| 12 GB | 12GB | Qwen3.8-9B distill | `Q5_K_M` | off | off | 112K |
| 16 GB | 16GB | Qwen3.8-9B distill | `Q8_0` | off | off | 168K |
| 24 GB | 24GB | Qwen3.8-27B | `UD-IQ4_XS` | q4_0 | f16 | 104K |
| 32 GB | 32GB | Qwen4-35B-A3B | `Q4_K` | q8_0 | q8_0 | 228K |
| 48 GB | 48GB | Qwen4-35B-A3B | `Q8_0` | q8_0 | q8_0 | 276K |

- **32 GB and up, on NVIDIA** — Qwen4-35B-A3B. The 27B still runs when
  you ask for it (`kiln get base`): `UD-Q5_K_XL` at 112K on 32 GB,
  `UD-Q8_K_XL` at 256K on 48 GB. On a Mac or another non-NVIDIA GPU,
  kiln picks the 27B.
- **24 GB (3090 / 4090 / 7900 XTX)** — `UD-IQ4_XS` with the **q4_0** MTP
  head. The q4_0 head is 1.7 GB instead of 3.2 GB, and keeps the 1.5–2x
  speedup at a better quant than dropping it would buy.
- **16 GB and below** — a 27B is the wrong model for the card. Below
  `UD-IQ4_XS` it gets noticeably worse at the tool-calling that agentic
  coding is mostly made of, so `kiln` moves you to a smaller model at a
  good quant rather than a big one at a bad one.

kiln sizes for a 96K context bar; `KILN_MIN_CTX` moves it
([trading context against quality](docs/models.md#trading-context-against-quality)).
Every quant on every card: [docs/models.md](docs/models.md).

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
| `glimmer-30b` | Muse Glimmer 1.5 30B | 30B | a DFlash drafter | yes | 24 GB+ | b13489 | opt-in | `muse-glimmer-1.5-30b` * |

\* Qwen4 and Muse Glimmer have not been tried in Cursor; see [Connect a client](#connect-a-client).

- **Opt-in:** kiln never picks it for you, though on macOS and Linux a
  bare `kiln start` runs it when it is the best model on disk.
- **The distills** are third-party (empero-ai), not Qwen releases.
- **The abliterated builds** have had their refusal behaviour removed,
  with no published safety evaluation. Read
  [what abliteration costs](docs/models.md#what-abliteration-costs)
  before you tunnel one.
- **Needs llama.cpp:** for Qwen4, Gemma 4, Inkling 2 Mini and Muse
  Glimmer, `kiln get` upgrades an older build before it downloads, and
  `kiln start` refuses one. The 27B's MTP head needs b9180.
  [Updating](#updating-and-uninstalling) says how to upgrade.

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
| Download a named model | `kiln get base` | `./kiln.sh get base` |
| Download both Qwen3.8-27B builds | `kiln get both` | `./kiln.sh get both` |
| Preview a removal, including hard links | `kiln rm gemma-12b --dry-run` | `./kiln.sh rm gemma-12b --dry-run` |
| Delete a model's files | `kiln rm gemma-12b` | `./kiln.sh rm gemma-12b` |
| Serve a model | `kiln start` | `./kiln.sh start` |
| Serve a named model | `kiln start ablit` | `./kiln.sh start ablit` |
| Change the serving model, same address and tunnel | `kiln switch 9b` | `./kiln.sh switch 9b` |
| Make a model your default for `kiln start` | `kiln default ablit` | `./kiln.sh default ablit` |
| Let subagents run at once, not in turn | `kiln slots 4` | `./kiln.sh slots 4` |
| Trade the MTP head for a larger window | `kiln start --no-mtp` | `./kiln.sh start --no-mtp` |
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
the best model already on disk: Qwen4 first, then Qwen3.8, Gemma 4,
Inkling 2 Mini and Muse Glimmer. `kiln default VARIANT` puts a model of
your own choosing first in both, and `kiln default none` undoes it.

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

**Qwen4-35B-A3B has not been tried in Cursor.** Its chat template has
no `medium`, `minimal` or `max` thinking level, so a request that sends
one of those as `reasoning_effort` gets a 400 error from llama-server.
Nobody has checked what Cursor sends. If it is one of those, every
request fails; serve the 27B instead (`kiln get base`, then
`kiln start base`). Muse Glimmer 1.5 has not been tried either, and its
template takes only `low`, `medium`, `high` and `xhigh`.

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

**llama.cpp.** Muse Glimmer 1.5 needs b13489 or newer, Qwen4 b13005,
Inkling 2 Mini b12942, Gemma 4 b11059 and the 27B's MTP head b9180. `kiln update` fetches the
newest build, on every platform and from any folder, and keeps the old
one by its number, in `llama-bin-b13019/` for b13019. A model can run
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
start without the MTP head (`kiln start --no-mtp`), or get a smaller
quant with `kiln get`.

**Trouble after a llama.cpp update.** With the server stopped,
`kiln optimize --restore` brings back the most recent older build
that started successfully and still has a local backup.

**Requests to Qwen4 fail with a 400 error.** The client sent
`reasoning_effort` as `medium`, `minimal` or `max`. Send `low`, `high`,
`xhigh` or `none` instead, or serve the 27B. Muse Glimmer 1.5 refuses
`minimal` and `max` the same way.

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
