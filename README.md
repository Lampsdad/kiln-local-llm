# Local LLM setup for Cursor IDE

**Run Qwen3.8-27B locally on your own GPU and use it inside Cursor as a
free, private, drop-in replacement for GPT and Claude.** A self-hosted,
OpenAI-compatible llama.cpp server with MTP speculative decoding, vision,
and a 112K context window on a single 32 GB card — no subscription, no
code leaving your machine. Stock or abliterated, picked at launch.

[![CI](https://github.com/Lampsdad/kiln-local-llm/actions/workflows/ci.yml/badge.svg)](https://github.com/Lampsdad/kiln-local-llm/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Stars](https://img.shields.io/github/stars/Lampsdad/kiln-local-llm?style=flat)](https://github.com/Lampsdad/kiln-local-llm/stargazers)
![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20macOS%20%7C%20Linux-lightgrey)

```bat
kiln
```

One command. Bare `kiln` opens the full-screen TUI. `kiln status`
prints what is installed, downloaded and running. macOS and Linux use
the same front door: `./kiln.sh` (same verbs). Setup puts `kiln` on
your PATH through `~/.local/bin`, on Windows too, so it runs from any
folder.

**Contents** — [Why not Ollama?](#why-not-just-use-ollama-or-lm-studio) ·
[Will this run on my GPU?](#will-this-run-on-my-gpu) ·
[Quick start](#quick-start) ·
[Why Qwen3.8 is different](#what-makes-qwen38-27b-different) ·
[Choosing a build](#choosing-a-build) ·
[Gemma 4 (opt-in)](#gemma-4-opt-in) ·
[Inkling 2 Mini (opt-in)](#inkling-2-mini-opt-in) ·
[Qwen4-35B-A3B](#qwen4-35b-a3b) ·
[Choosing a quant](#choosing-a-quant) ·
[Using with Cursor](#using-with-cursor) ·
[Using with OpenCode](#using-with-opencode) ·
[Using with pi](#using-with-pi) ·
[Security](#security) ·
[Scripts](#scripts) ·
[Tuned settings](#tuned-server-settings) ·
[Troubleshooting](#troubleshooting) ·
[FAQ](#faq)

---

## Why not just use Ollama or LM Studio?

Use those if you want any model running in two minutes. Use this if you
want *this* model running *well*:

- **MTP speculative decoding, actually wired up.** Qwen trains
  multi-token-prediction heads into Qwen3.8 and ships them as a separate
  GGUF. Loaded as a draft model, it is the single largest generation
  speedup available for this architecture. Most front-ends do not expose
  `--spec-type draft-mtp` at all.
- **Settings derived from the architecture, not copied from a 7B guide.**
  Qwen3.8 is 75% linear attention, which changes what KV precision and
  context sizing should be. The reasoning is written down below.
- **Sized to your actual GPU, before you download 21 GB.** `kiln
  hardware` reads your VRAM and picks the model, quant, MTP head and
  context window that fit, rather than assuming a card you may not own.
  On a 12 GB card that means a different *model*, not just a smaller
  context.
- **A measurement path, not just claims.** `kiln bench`
  (`benchmark.{bat,sh}`) and `kiln quality` (`quality.{bat,sh}`) let you
  check every tuning decision here against your own hardware and your
  own copies of the files.
- **Remote access built in.** A Cloudflare tunnel plus a generated API
  key, so you can point Cursor at your desktop GPU from a laptop.

---

## Will this run on my GPU?

Ask it:

| Windows | macOS / Linux |
|---|---|
| `kiln hardware` | `./kiln.sh hardware` |

It reads your GPU, picks the model, quant, MTP head and context window
that fit, and prints exactly what `kiln get` would download. Everything
below is that same calculation, run ahead of time for common cards — you
should not need to read it.

**Qwen3.8-27B** (with MTP q8_0 + vision f16)

| Quant | 12 GB | 16 GB | 24 GB | 32 GB | 48 GB |
|---|---|---|---|---|---|
| `UD-Q8_K_XL` | — | — | — | — | 256K |
| `Q8_0` | — | — | — | — | 256K |
| `UD-Q6_K_XL` | — | — | — | 8K | 256K |
| `UD-Q5_K_XL` | — | — | — | 112K | 256K |
| `UD-Q4_K_XL` | — | — | — | 192K | 256K |
| `UD-IQ4_XS` | — | — | 68K | 256K | 256K |
| `UD-Q3_K_XL` | — | — | 96K | 256K | 256K |
| `UD-IQ3_S` | — | — | 120K | 256K | 256K |
| `UD-IQ3_XXS` | — | — | 148K | 256K | 256K |
| `UD-Q2_K_XL` | — | — | 172K | 256K | 256K |
| `UD-IQ2_S` | — | 4K | 208K | 256K | 256K |

**Qwen3.8-9B distill** (text-only)

| Quant | 12 GB | 16 GB | 24 GB | 32 GB | 48 GB |
|---|---|---|---|---|---|
| `Q8_0` | — | 168K | 256K | 256K | 256K |
| `Q6_K` | 68K | 256K | 256K | 256K | 256K |
| `Q5_K_M` | 112K | 256K | 256K | 256K | 256K |
| `Q4_K_M` | 156K | 256K | 256K | 256K | 256K |

**Qwen3.8-4B distill** (text-only)

| Quant | 12 GB | 16 GB | 24 GB | 32 GB | 48 GB |
|---|---|---|---|---|---|
| `Q8_0` | 212K | 256K | 256K | 256K | 256K |
| `Q6_K` | 256K | 256K | 256K | 256K | 256K |
| `Q5_K_M` | 256K | 256K | 256K | 256K | 256K |
| `Q4_K_M` | 256K | 256K | 256K | 256K | 256K |

Every cell above assumes the q8_0 MTP head and the f16 vision
projector. The recommendation below may take the smaller q4_0
head (-1.4 GB) or drop vision, so it can show a larger window
than the matching cell above.

**What each card is recommended**

| Card | Tier | Model | Quant | MTP | Vision | Context |
|---|---|---|---|---|---|---|
| 12 GB | 12GB | Qwen3.8-9B distill | `Q5_K_M` | off | off | 112K |
| 16 GB | 16GB | Qwen3.8-9B distill | `Q8_0` | off | off | 168K |
| 24 GB | 24GB | Qwen3.8-27B | `UD-IQ4_XS` | q4_0 | f16 | 104K |
| 32 GB | 32GB | Qwen4-35B-A3B | `Q4_K` | q8_0 | q8_0 | 228K |
| 48 GB | 48GB | Qwen4-35B-A3B | `Q8_0` | q8_0 | q8_0 | 276K |

**Reading this:**

- **32 GB and up, on NVIDIA** — Qwen4-35B-A3B with its MTP head and
  vision: `Q4_K` at 228K on 32 GB, `Q8_0` at 276K on 48 GB. The 27B,
  which kiln picked here before Qwen4, still runs when you ask for it
  (`kiln get base`): `UD-Q5_K_XL` at 112K on 32 GB, `UD-Q8_K_XL` at 256K
  on 48 GB. On a Mac or another non-NVIDIA GPU, kiln picks the 27B,
  because Qwen4 has only been tuned and measured on CUDA.
- **24 GB (3090 / 4090 / 7900 XTX)** — `UD-IQ4_XS` with the **q4_0** MTP
  head. Earlier versions of this README told you to give up MTP here;
  that was wrong. The q4_0 head is 1.7 GB instead of 3.2 GB, and
  keeps the 1.5–2x speedup at a better quant than dropping it would buy.
- **16 GB and below** — a 27B is the wrong model for the card. Below
  `UD-IQ4_XS` it gets noticeably worse at the tool-calling that agentic
  coding is mostly made of, so `kiln` moves you to a smaller model at a
  good quant rather than a big one at a bad one.

### The smaller models

Qwen shipped no small dense sibling in the 3.8 family — the official
lineup is 27B, Flash-Next (a 180B MoE) and 2.4T-A95B. So for 16 GB and
under, `kiln` offers two **third-party** builds:

| Build | What it is | License |
|---|---|---|
| `9b` | [empero-ai/Qwen3.8-9B-Distill-GGUF](https://huggingface.co/empero-ai/Qwen3.8-9B-Distill-GGUF) — Qwen3.8-2.4T-A95B distilled into the Qwen3.5-9B architecture | Apache-2.0 |
| `4b` | [empero-ai/Qwen3.8-4B-Distill-GGUF](https://huggingface.co/empero-ai/Qwen3.8-4B-Distill-GGUF) — the same, at 4B | Apache-2.0 |

These are **not Qwen releases** and have not been evaluated here. Both
are text-only: their GGUF repos ship no vision projector and no MTP
head, so vision and the speculative-decoding speedup are unavailable
whatever card you run them on. Every surface that offers them says so.
They are still the better answer than a 27B at 2 bits.

### Trading context against quality

`kiln` maximises quant quality subject to clearing a context floor,
which defaults to 96K — enough for agentic coding, and the bar that
reproduces the hand-validated 32 GB configuration. Move it if your job
is different. On macOS and Linux:

```bash
KILN_MIN_CTX=32768  kiln hardware    # short prompts, best quant
KILN_MIN_CTX=200000 kiln hardware    # window over everything
```

On Windows, set it first. It then lasts until you close that window,
so a `kiln get` there uses it too. In cmd:

```bat
set KILN_MIN_CTX=32768
kiln hardware
```

In PowerShell:

```powershell
$env:KILN_MIN_CTX=32768; kiln hardware
```

---

## Quick start

### Windows

```bat
git clone https://github.com/Lampsdad/kiln-local-llm
cd kiln-local-llm
kiln
```

That is the whole install. Bare `kiln` opens the full-screen TUI.
`kiln status` prints the status board, which tells you the one thing
to do next. On Windows it looks like this:

```text
  _     _  _        
 | | __(_)| | _ __  
 | |/ /| || || '_ \ 
 |   < | || || | | |
 |_|\_\|_||_||_| |_|  local models, fired on your own GPU

 ------------------------------------------------------------
  kiln           v1.4.0
  llama.cpp      installed  build 13019
  MTP support    available
  cloudflared    installed
  GPU            NVIDIA GeForce RTX 5090, 32607 MiB
  profile        32 GB (RTX 5090)  runs base UD-Q5_K_XL at 112K ctx
  disk free      392 GB  on C:
 ------------------------------------------------------------
  Qwen4-35B-A3B  not downloaded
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

The `Next:` line is the first unmet dependency, so following it
repeatedly walks you from an empty checkout to a served model. On
Windows, colour is automatic and honours `NO_COLOR`. The macOS and
Linux board has no colour, lists only the weights on disk, and has no
`disk free`, `shared files` or `tunnel` row.

Every step is also a verb, if you would rather drive it yourself:

| Command | What it does |
|---|---|
| `kiln status` | just the board |
| `kiln setup` | llama.cpp, cloudflared, models |
| `kiln hardware` | what this GPU can run, and at what context |
| `kiln update` | upgrade llama.cpp (needed for MTP) |
| `kiln get both` | download the stock and abliterated weights |
| `kiln start` | pick a model and serve it |
| `kiln start ablit` | skip the picker |
| `kiln start --no-mtp` | trade the MTP head for a larger window |
| `kiln stop` | stop the server and the tunnel |
| `kiln key show` | print the API key for Cursor ([`rotate` and `set`](#security)) |
| `kiln cursor` | point Cursor at the model, and keep it there |
| `kiln opencode` | list the local models in OpenCode |
| `kiln pi` | list the local models in pi |
| `kiln bench` | quant speed and throughput sweep |
| `kiln quality` | KL-divergence of each Qwen3.8-27B quant vs Q8_0 |
| `kiln clean` | reclaim disk from superseded GGUFs |
| `kiln self-update` | update kiln itself to the newest release |
| `kiln tui` | all of the above as a full-screen app |
| `kiln path` | put kiln on PATH, so it runs from any folder |
| `kiln help` | every command and model |

A bare `kiln start` on Windows opens a picker that defaults to what
`kiln hardware` recommends. On macOS and Linux it runs
the best model already on disk: Qwen4 first, then Qwen3.8, Gemma 4
and Inkling 2 Mini.

`kiln setup` puts `kiln` on your PATH. It writes a small `kiln.cmd`
into `%USERPROFILE%\.local\bin` and adds that folder to your user PATH,
with no admin rights. Open a new terminal and `kiln` works from any
folder. `kiln path` does only that step, and `kiln path --remove` undoes
it.

### macOS and Linux

```bash
git clone https://github.com/Lampsdad/kiln-local-llm
cd kiln-local-llm
./kiln.sh                 # full-screen TUI
```

Bare `./kiln.sh` opens the TUI. `./kiln.sh status` prints the status
board. `./kiln.sh setup` links `kiln` into `~/.local/bin` (no sudo), so
the same commands then work from any directory as `kiln`. If that
folder is not on your PATH yet, setup prints the line that adds it.
`./kiln.sh path` does only the linking, and `--remove` undoes it.
The verbs are the same as on Windows, except that there is no `kiln
update`. `kiln.sh` detects macOS, Fedora/RHEL/CentOS (from
`/etc/os-release`) or any other Linux, and passes that to the setup
and start scripts:

```bash
./kiln.sh status          # print the status board
./kiln.sh setup           # llama.cpp, cloudflared, models/; links kiln onto PATH
./kiln.sh hardware        # what this GPU can run, and at what context
./kiln.sh get both        # download the stock and abliterated weights
./kiln.sh start           # serve a model (Cursor, OpenCode, pi)
./kiln.sh start ablit     # or the abliterated build
./kiln.sh stop
./kiln.sh key show
./kiln.sh cursor          # point Cursor at the model, and keep it there
./kiln.sh opencode        # list the local models in OpenCode
./kiln.sh pi              # list the local models in pi
./kiln.sh bench           # quant speed and throughput sweep
./kiln.sh quality         # KL-divergence of each Qwen3.8-27B quant vs Q8_0
./kiln.sh clean           # reclaim disk from superseded GGUFs
./kiln.sh self-update     # update kiln itself to the newest release
./kiln.sh start --no-mtp  # trade the MTP head for a larger window
./kiln.sh tui             # full-screen app, which is also the default
./kiln.sh path            # put kiln on PATH (setup does this)
./kiln.sh help            # every command and model
```

Override the quant with an environment variable:

```bash
QUANT=UD-Q4_K_XL ./kiln.sh get
```

Every platform serves every model, with its MTP head and vision
projector where it has them, behind the generated API key.
`scripts/hardware.py` sizes the context window on all of them.

To run the server as a Slurm job, see `scripts/unix/slurm-llama.sh`.
It is set up for one cluster, so edit it first
([docs/NOTES.md](docs/NOTES.md#slurm)).

### The full-screen app

```bat
kiln tui
```

Bare `kiln` opens this app. `kiln status` prints the board. `kiln tui`
(`./kiln.sh tui`) is the same full-screen view of the status board. It shows what is installed, downloaded and running, the
URL and key Cursor needs, what each model would cost on this GPU, and
the same `Next:` step the board gives. Each key runs the matching kiln
command and shows its output as it happens:

```text
n  next step     s  start      x  stop        d  download
b  benchmark     k  copy key   u  copy URL    ?  every key
m  start with or without the MTP head   l  with or without the tunnel
```

A model you start from it keeps serving after you quit. It opens no
network port, so it works over SSH too.

Starting a model from it, or with `kiln start`, also moves Cursor,
OpenCode and pi onto that model, once you have connected each of them
(`C`, `o` and `p`, or `kiln cursor`, `kiln opencode` and `kiln pi`).
From WSL that includes OpenCode and pi on Windows. See
[Using with OpenCode](#using-with-opencode).

It needs one library that is not part of Python:
[Textual](https://textual.textualize.io). The first `kiln tui` offers
to install it into `.kiln/` inside this folder and nowhere else. Delete
that folder to remove it. It needs Python 3.9 or newer. The rest of
kiln still runs on 3.8.

### Finding the right setup for your GPU

Press `b` in `kiln tui` to benchmark. It starts each downloaded model
the way `kiln start` would, with and without the MTP head, and times
real requests against it. The abliterated build is listed but not
ticked unless it is the one you run: it is the same size and speed as
the stock model, so measuring both tells you nothing about your GPU.

| Column | What it measures |
|---|---|
| Context | the window the server actually opened |
| Load | seconds from start to serving |
| Prefill t/s | how fast it reads an 8K-token prompt |
| Gen t/s | how fast it writes, which is the speed you notice in Cursor |
| MTP accept | the share of drafted tokens the model kept |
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
The results are saved in `kiln-benchmark.json`. The same benchmark runs
without the app:

| Command | What it does |
|---|---|
| `python scripts/bench.py --list` | the setups on this machine |
| `python scripts/bench.py` | measure the ones `--list` marks |
| `python scripts/bench.py base-nomtp` | or name them |
| `python scripts/bench.py --report` | the last results, as markdown |

`kiln bench` is a different tool. It sweeps quants, batch sizes and KV
precision with llama-bench, which cannot run speculative decoding, so it
does not show what MTP is worth.

### Keeping kiln up to date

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

## What makes Qwen3.8-27B different

Three architectural facts drive nearly every setting in this repo.

**1. It is 75% linear attention.** The layer stack is
`16 × (3 × GatedDeltaNet → 1 × GatedAttention)` — 64 layers total, of
which only **16 hold a KV cache**. The other 48 carry a small fixed-size
recurrent state.

Two consequences:

- **Long context is unusually cheap.** KV cost is
  `16 layers × 4 KV heads × 256 head-dim × 2 (K+V)` = 32,768
  elements/token → **64 KiB/token at f16, 34 KiB at q8_0**. A comparable
  dense transformer with all 64 layers cached would cost four times as
  much. This is why the tables above show 112K where a normal 27B would
  give you 16K.
- **Low-bit KV hurts more than usual.** In recurrent layers, error
  accumulates *along the sequence* instead of being re-anchored against a
  cache each token. This repo uses `q8_0` KV, not the `q4_0` that older
  Qwen3.6 setups used.

**2. MTP is trained into the weights but ships as a separate file.**
Qwen trains multi-token-prediction heads directly into the model. In
llama.cpp these load as a *draft model* for speculative decoding:

```text
--spec-type draft-mtp --spec-draft-model models/mtp-Qwen3.8-27B-Q8_0.gguf --spec-draft-n-max 3
```

This needs **llama.cpp b9180 or newer**
([PR #22673](https://github.com/ggml-org/llama.cpp/pull/22673), merged
2026-05-16). Older builds reject the flag outright. The MTP head is only
published by `ggml-org/Qwen3.8-27B-GGUF`, so it is paired with unsloth
weights — both are conversions of the same upstream checkpoint, so vocab
and hidden dims match.

On NVIDIA, the stock 27B drafts four tokens ahead and samples its
drafts (`--spec-draft-n-max 4 --spec-draft-sampling probabilistic`,
llama.cpp b11368+). Rejection sampling keeps the output distribution
unchanged. On an RTX 5090 this ran 12–22% faster than llama.cpp's
default of three greedy drafts. The abliterated 27B, other backends
and older builds keep that default. Details:
[docs/NOTES.md](docs/NOTES.md).

**3. The vocab is enormous — 248,320 tokens, untied embeddings.** That is
`248320 × 5120` for the input embedding *and* again for the output head:
roughly 2.5B params, ~9% of the model, concentrated in two tensors. Naive
quants crush them.

> **Use Unsloth `UD-*_XL` quants.** The `_XL` suffix means embed/output
> are kept at higher precision. This is why `UD-Q4_K_XL` (17.6 GB) is
> *larger* than plain `Q4_K_M` (17.1 GB) — and on a vocab this size, that
> difference does real work.

It is also a native VLM (images and video), so `--mmproj` is wired up by
default.

---

## Choosing a build

Two variants of the 27B are wired up. On Windows, a bare `kiln start`
lists both in its picker, marks which are on disk, and downloads the
one you pick; on macOS and Linux it runs whichever is on disk, the
stock one when both are, unless Qwen4 is on disk too. (The smaller distills are
[above](#the-smaller-models), and Gemma 4, Inkling 2 Mini and
Qwen4-35B-A3B are [below](#gemma-4-opt-in).)

| | Stock | Abliterated |
|---|---|---|
| Weights | [`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) | [`huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF`](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF) |
| Cursor model name | `qwen3.8-27b` | `qwen3.8-27b-abliterated` |
| Refusal behaviour | as Qwen shipped it | ablated |
| Weights on disk at `UD-Q5_K_XL` | ~21 GB | ~21 GB |
| `kiln start` argument | `base` | `ablit` |

**They cost less together than apart.** huihui-ai's `UD-*` quants are
re-ablations of the same unsloth GGUFs this repo already used, with the
ablation confined to layers 18–51 and the MTP head and vision tower left
alone. So both builds share one copy of `mtp-Qwen3.8-27B-Q8_0.gguf`
(3.2 GB) and `mmproj-F16.gguf` (0.93 GB) — the second build you download
is weights-only. It also means the quant names, the file sizes, and the
context table above apply unchanged to both.

**Only one runs at a time.** They share port 8080, and the start script
stops any running server before starting the next, so `kiln start` is a
switch rather than a way to serve both at once. The distinct `--alias`
values are what keep them apart in Cursor's model list — you will not
silently be talking to the other one.

**What abliteration actually costs.** It is refusal-direction ablation,
not fine-tuning: the refusal direction is projected out of the residual
stream. Keeping layers 0–17 untouched is what preserves most of the
coding and tool-calling ability, but this is still a modified model with
no published evaluation of its behaviour, and it will answer things the
stock build declines. If you expose it through the Cloudflare tunnel,
the generated API key is the only thing between it and the open
internet — see [Security](#security).

Reach for the stock build unless you have a specific reason not to; it is
what the tuning numbers below were measured on.

---

## Gemma 4 (opt-in)

Google's [Gemma 4](https://huggingface.co/collections/google/gemma-4)
is wired up as another model line. **kiln never picks it for you.**
`kiln hardware` and a bare `kiln get` stay on Qwen4 or Qwen3.8. On
macOS and Linux so does a bare `kiln start` while any Qwen4 or Qwen3.8
model is on disk; with only Gemma downloaded, that is what it runs. On
Windows a bare `kiln start` opens the picker, which defaults to what
`kiln hardware` recommends. Otherwise
Gemma runs when you name it, and `kiln get` sizes it to this GPU like
any other model:

```bat
kiln get gemma-26b
kiln start gemma-26b
```

| Variant | Model | What it is | Cursor model name |
|---|---|---|---|
| `gemma-31b` | Gemma 4 31B | dense; the quality pick for 32 GB and up | `gemma-4-31b` |
| `gemma-26b` | Gemma 4 26B-A4B | mixture of experts, 3.8B active per token; the 24 GB pick | `gemma-4-26b-a4b` |
| `gemma-12b` | Gemma 4 12B | dense; for 12–16 GB | `gemma-4-12b` |
| `gemma-e4b` | Gemma 4 E4B | small and quick, but weak at tool calls | `gemma-4-e4b` |

All four come from unsloth's GGUF repos (Apache-2.0). Each has its own
MTP draft head (Google's "assistant" drafter) and its own vision
projector. Nothing is shared with the Qwen builds. E4B is there if you
ask for it, but kiln never suggests it, even to someone running Gemma
on a card too small for the 12B. It scores 42% on Tau2 to the 31B's 77%,
and tool calls are most of what Cursor sends.

**It needs llama.cpp b11059 or newer.** On Windows that is
`kiln update`. On macOS and Linux, `mv llama-bin llama-bin-backup &&
./kiln.sh setup`, which keeps the old build in `llama-bin-backup/`.
`kiln start` refuses an older build, and does so before it stops the
server you are running. Gemma's MTP support is older than that, but the
fixes for its draft head (b10742), its vision tower (b10798) and
required tool calls (b11059) came later.

**What each card runs, if you ask for Gemma 4**

| Card | Model | Quant | MTP | Vision | Context |
|---|---|---|---|---|---|
| 12 GB | Gemma 4 12B | `IQ4_XS` | off | f16 | 140K |
| 16 GB | Gemma 4 12B | `UD-Q5_K_XL` | q8_0 | f16 | 172K |
| 24 GB | Gemma 4 26B-A4B | `UD-Q4_K_XL` | q8_0 | f16 | 100K |
| 32 GB | Gemma 4 31B | `UD-Q4_K_XL` | q8_0 | f16 | 112K |
| 48 GB | Gemma 4 31B | `UD-Q8_K_XL` | q8_0 | f16 | 128K |

`python scripts/hardware.py --table gemma` prints the full per-quant
matrix. The sizing was checked on an RTX 5090 by loading the 31B, 12B
and E4B at two or more context sizes each
([docs/NOTES.md](docs/NOTES.md#gemma-4)). The 26B-A4B was not loaded,
and only a 32 GB card was used, so the other rows are the same
arithmetic. The three that were loaded ran at:

| Build | Gen t/s, MTP on | Gen t/s, MTP off | MTP accept |
|---|---|---|---|
| 31B `UD-Q5_K_XL` | 145–148 | 58 | 63% |
| 12B `UD-Q8_K_XL` | 190–212 | 85 | 53–62% |
| E4B `UD-Q8_K_XL` | 273–279 | 166 | 43–45% |

Each figure is an 800-token answer to a coding prompt, with thinking on.
Tool calls with `tool_choice` set to `auto` and to `required` both came
back as proper tool calls.

**How it differs from Qwen3.8:**

- **Sliding-window attention instead of DeltaNet.** Gemma has five
  local layers (1,024-token window) for every global layer. Only the
  global layers grow with context, so the same sizing arithmetic
  applies. Each token costs more than the KV cache alone, though,
  because flash attention keeps an f16 copy of one global layer's K
  and V. kiln counts that, and the MTP head pays it again. Without it,
  the 31B `UD-Q5_K_XL` with MTP and vision would have been sized to
  108K on a 32 GB card and run out of memory. The numbers are in
  `scripts/hardware.py`, above the Gemma entries.
- **It thinks only when asked**, so `kiln start` passes
  `--reasoning on`. Qwen's template thinks by default. Either way the
  thinking lands in `reasoning_content`, not in your code.
- **Google's sampling**: temperature 1.0, top-p 0.95, top-k 64.
- **Draft length 4**, the setting unsloth measured, rather than Qwen's 3.
- **E4B keeps its per-layer embedding table in system RAM** (1.5–2.9 GB,
  depending on the quant), so it needs that much less VRAM than its
  file size suggests.

---

## Inkling 2 Mini (opt-in)

Thinking Machines' [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
(Apache-2.0, released 2026-11-20) is a third opt-in line. It is a
26B mixture of experts with 3.4B parameters active per token, and it
takes images. Like Gemma, **kiln never picks it for you**: a bare `kiln
get` never fetches it. On macOS and Linux a bare `kiln start` runs it
only when no Qwen4, Qwen3.8 or Gemma model is on disk, and on Windows it
opens the picker. Otherwise it runs when you name it, and `kiln get`
sizes it to this GPU like any other model. The `-ablit` id is the
abliterated one:

```bat
kiln get inkling-mini
kiln start inkling-mini

kiln get inkling-mini-ablit
kiln start inkling-mini-ablit
```

| Variant | Model | What it is | Cursor model name |
|---|---|---|---|
| `inkling-mini` | Inkling 2 Mini | mixture of experts, 3.4B active; 24 GB and up on NVIDIA, 32 GB elsewhere | `inkling-2-mini` |
| `inkling-mini-ablit` | Inkling 2 Mini abliterated | the same files with refusal behaviour ablated | `inkling-2-mini-abliterated` |

The weights come from [ggml-org's GGUF repo](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF):
`Q8_0` and an imatrix `IQ4_NL`, plus a BF16 or Q8_0 vision projector.
unsloth's UD quants are not used. They are laid out for unsloth's own
llama.cpp fork, and the llama.cpp kiln installs is upstream's, which
loads only ggml-org's layout. There is no draft head, and kiln runs it
without a drafter; see below.

**It needs llama.cpp b12942 or newer.** b12600 is the first build that
loads it ([#32694](https://github.com/ggml-org/llama.cpp/pull/32694)).
b12801 added [#33063](https://github.com/ggml-org/llama.cpp/pull/33063),
which gives it far more context on NVIDIA (below). b12942 also fixes a
slower decode in b12816–b12941 (#33424). On Windows that is `kiln update`. On macOS and
Linux, `mv llama-bin llama-bin-backup && ./kiln.sh setup`. `kiln start`
refuses an older build before it stops the running server.

**What each card runs, if you ask for Inkling 2 Mini**

| Card | Model | Quant | MTP | Vision | Context |
|---|---|---|---|---|---|
| 12 GB | — | — | — | — | does not fit |
| 16 GB | — | — | — | — | does not fit |
| 24 GB | Inkling 2 Mini | `IQ4_NL` | off | bf16 | 104K |
| 32 GB | Inkling 2 Mini | `IQ4_NL` | off | bf16 | 256K |
| 48 GB | Inkling 2 Mini | `Q8_0` | off | bf16 | 256K |

These are NVIDIA cards. `python scripts/hardware.py --table inkling`
prints the per-quant matrix. 256K is the model's own limit. `Q8_0`
reaches 52K on a 32 GB card with vision, 72K without. Only the 32 GB
row was loaded. The 24 GB and 48 GB rows, and `Q8_0` anywhere, are the
same arithmetic, not measured.

**On a Mac, an AMD card or the CPU**, llama.cpp still builds the
attention bias in full (below), so kiln sizes Inkling as it used to:
144K where an NVIDIA card gets 256K. On 24 GB that leaves 48K, about
half the 96K window kiln wants for Cursor's agent. `kiln get` warns
that the window is short, `kiln start` points at the Qwen build that
fits, and either one still serves Inkling if you ask. kiln reads the
backend from the build in `llama-bin/` (CUDA if it ships ggml's CUDA
library) and, before one is installed, takes an NVIDIA driver
(`nvidia-smi`) to mean the CUDA build. `KILN_BACKEND=cuda`, or any
other value, overrides that.

Measured on the 5090 at b12973 (WSL), `IQ4_NL` with the BF16 projector
at 256K and ubatch 1024:

| | |
|---|---|
| Whole card in use after a 226K-token prompt | 27.7 of 32.6 GB |
| Prefill, one 226K-token prompt | about 1,390 t/s, the same at ubatch 512 |
| Prefill against ubatch 256, same context | 78% faster on an 8K prompt, 62% on 32K |
| Generation 32K deep, ubatch 256 / 512 / 1024 | 112.7 / 109.5 / 107.3 t/s, within noise |

It found a password hidden in that 226K-token prompt, and passed the
tool-call and vision checks.

Measured on the 5090 at b12600, `IQ4_NL`, at the 144K plan and ubatch
256 that kiln used before:

| | |
|---|---|
| Whole card in use, desktop included, `kiln start` at 144K with vision | 29,367 of 32,607 MiB; 29,895 after a 123K-token prompt |
| Generation | 71 t/s on a short prompt, 50 t/s at 123K tokens deep |
| Prefill, `llama-bench` (no projector, `-b 4096 -ub 256`) | 1,192 t/s over 16K tokens, 1,027 over 32K |
| Prefill, `kiln start`, one 123K-token prompt | 551 t/s |
| Windows, `kiln.bat start` on the CUDA 13.5 build | 30,105 MiB at load; 83 t/s; a 115K-token prompt at 665 t/s |

Tool calls with `tool_choice` set to `auto` and to `required` both came
back as proper tool calls, and it described an image correctly. With a
password hidden at the end of a 123K-token prompt, it found it.

**Against Qwen3.8-27B on the same card** (b12600, `llama-bench`, q8_0
KV): with Qwen's MTP head off, Inkling generates 77 t/s to Qwen's 65,
and 60 to 49 at 96K deep. kiln runs Qwen with its head, at 98–134 t/s
on the same prompts, so Qwen is the faster of the two. Qwen also reads
prompts 2.5–3.6× faster: 3,508 against 1,437 t/s for a 4K prompt, and
3,072 against 855 with 32K already in context. Those Inkling figures
are at ubatch 256; at 1024 it reads 8K–32K prompts 62–78% faster.
Inkling's tokenizer needs 8–15% more tokens for the same text, so its
256K holds about what 220–240K of Qwen's would. Inkling often answers
sooner anyway, because it thinks less: 10–11 s against 15–17 s for a
short explanation. Why it is not faster than 3.4B active suggests is in
`docs/NOTES.md`.

**How it differs:**

- **It is a looped transformer.** Layers 6–17 of its 24 run three times
  per token, and each pass keeps its own KV cache. Five of every six
  layers use a 1,024-token sliding window, so only 8 global layer
  passes grow with context, and its KV cache is just 17 KB a token.
- **Its attention bias used to be expensive.** It has no RoPE. A
  learned relative-position bias carries the positions, and llama.cpp
  built that bias in full: context × ubatch × 24 heads, in f32, twice.
  That cost about 200 bytes per token of context per ubatch row, three
  times the KV cache at ubatch 256. So kiln ran Inkling at
  `--ubatch-size 256`, and a 32 GB card got 144K. Since b12801
  ([#33063](https://github.com/ggml-org/llama.cpp/pull/33063)), flash
  attention on NVIDIA reads the bias by index instead, and the cost is
  about 10 bytes per row at ubatch 1024. So on NVIDIA **Inkling runs at
  `--ubatch-size 1024`**, like everything else, and gets the full 256K
  on 32 GB. Metal, Vulkan and the CPU still build the bias in full, so
  there kiln keeps 256. The measurements are in `scripts/hardware.py`,
  above the Inkling entry.
- **It always thinks.** The template's default reasoning effort is
  `high`, and the thinking lands in `reasoning_content`. A client can
  send `reasoning_effort` (`none` to `max`), as a request field or in
  `chat_template_kwargs`. **kiln starts it at `medium`**
  (`--reasoning-effort medium`). On a coding prompt that cut the answer
  from 2–2.5 minutes at `high` to 40–50 seconds, and `low` took 22–33.
  `high` passed more of that prompt's tests (two answers at each level),
  so ask for it on a hard problem; a request's own `reasoning_effort`
  wins. `kiln pi` gives Inkling's entries pi's OpenAI-style
  `reasoning_effort`, so pi's `/thinking` levels reach it: `off` sends
  `none`, and `low`, `medium`, `high` and `max` go as they are.
- **No drafter.** Until 2026-12 kiln ran llama.cpp's `ngram-mod`
  speculation, which drafts from matching text earlier in the context.
  Measured twice against no drafter on the 5090, only rewriting given
  code was faster with it, by 10–13%. Without it, a replayed agentic
  session ran 13% faster (`ngram-mod` accepted 7% of its drafts), a
  prompt 32K deep 6% faster and chat 8–9% faster. unsloth's DSpark
  drafter loads on upstream llama.cpp too, and is faster still, but is
  not used yet: see docs/NOTES.md.
- **Plain sampling**: temperature 1.0 with top-p and top-k off. That is
  the checkpoint's own `generation_config.json`, and what unsloth
  recommends.

**The abliterated build** is [mrfakename's
ablation](https://huggingface.co/mrfakename/Inkling-2-Mini-abliterated-GGUF)
of ggml-org's own `Q8_0` and `IQ4_NL`. It is the same arrangement as the
Qwen pair. Only the edited tensors were requantized, so the files are
the same size, the table above applies unchanged, and both builds share
one vision projector. Whichever you fetch second is weights only. The
edit projects a single refusal direction out of the attention outputs
on layers 8–23 and the expert down-projections on layers 6–23, and
leaves layers 0–5 alone. By the publisher's count it took refusals on
100 harmful prompts from 100 to 1. On the 5090 (at b12608, under the
earlier 144K plan) it loaded at 144K with vision in the same memory as
stock, at the same speed, and its tool calls and image description
worked. Nobody has measured its coding against stock, and it answers
what stock declines. The Qwen notes on
[what abliteration costs](#choosing-a-build) and the [security
warning](#security) apply to it too.

---

## Qwen4-35B-A3B

Qwen's [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
(Apache-2.0, released 2026-12-03) is a 35B mixture of experts with 3B
parameters active per token. It has an MTP head and takes images, and
its native window is 1M tokens. **It is kiln's pick on NVIDIA cards
with 32 GB and up**: `kiln hardware` recommends it and a bare `kiln get`
fetches it there. It heads every model list, so once it is on disk a
bare `kiln start` on macOS and Linux runs it ahead of the others, and
on Windows it is the picker's first choice. On smaller cards and off
NVIDIA it runs when you name it, and `kiln get` sizes it to this GPU
like any other model. The `-ablit` id is the abliterated one:

```bat
kiln get qwen4-35b
kiln start qwen4-35b

kiln get qwen4-35b-ablit
kiln start qwen4-35b-ablit
```

| Variant | Model | What it is | Cursor model name |
|---|---|---|---|
| `qwen4-35b` | Qwen4-35B-A3B | mixture of experts, 3B active, MTP and vision; 32 GB and up (24 GB gets a short window) | `qwen4-35b-a3b` |
| `qwen4-35b-ablit` | Qwen4-35B-A3B abliterated | OpenUncensored's ablation, refusal behaviour removed; 32 GB and up | `qwen4-35b-a3b-abliterated` |

The weights come from [ggml-org's GGUF repo](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF):
`Q8_0` and `Q4_K`, plus a Q8_0 or Q4_0 MTP head and a Q8_0 vision
projector. Each quant is published as three files, and `kiln get`
fetches all three, the first part last, and llama.cpp loads them as
one model. The status board lists them as one quant (on macOS and
Linux, `Qwen4-35B-A3B-Q4_K.gguf (3 parts)`). unsloth's UD
quants come in parts too, but laid out in subfolders, which kiln does
not fetch. bartowski's are single files down to `IQ1_M`, the size a
24 GB card would need, but they come without an MTP head.

**It needs llama.cpp b13005 or newer.** b12969 is the first build
that loads it ([#33626](https://github.com/ggml-org/llama.cpp/pull/33626));
b13004 and b13005 fix its MTP head
([#33702](https://github.com/ggml-org/llama.cpp/pull/33702),
[#33778](https://github.com/ggml-org/llama.cpp/pull/33778)), which then
drafts better. On Windows
that is `kiln update`. On macOS and Linux, `mv llama-bin
llama-bin-backup && ./kiln.sh setup`. `kiln start` refuses an older
build before it stops the running server.

**What each card runs, if you ask for Qwen4-35B-A3B**

| Card | Model | Quant | MTP | Vision | Context |
|---|---|---|---|---|---|
| 12 GB | — | — | — | — | does not fit |
| 16 GB | — | — | — | — | does not fit |
| 24 GB | Qwen4-35B-A3B | `Q4_K` | off | off | 24K, under the 96K bar |
| 32 GB | Qwen4-35B-A3B | `Q4_K` | q8_0 | q8_0 | 228K |
| 48 GB | Qwen4-35B-A3B | `Q8_0` | q8_0 | q8_0 | 276K |

`python scripts/hardware.py --table qwen4` prints the per-quant
matrix. On 32 GB, `kiln start qwen4-35b --no-mtp` trades the head for
392K. Only the 32 GB row was loaded; the others are the same
arithmetic, not measured. 24 GB is offered but flagged:
`Q4_K` alone leaves 24K, too little for agentic coding.

**Measured on the 5090** at b12973 (WSL, CUDA 13.5), `Q4_K`, with
Qwen3.8-27B and Inkling on the same build for comparison.
`bench.py --thorough`, with VRAM as it prints it (MiB / 1024):

| Setup | Context | Prefill t/s | Generate t/s | At 32K deep | VRAM |
|---|---|---|---|---|---|
| Qwen4-35B-A3B, MTP | 228K | 4,648 | 186 | 168 | 27.5 GB |
| Qwen4-35B-A3B, no MTP | 392K | 8,053 | 178 | 154 | 27.8 GB |
| Qwen3.8-27B `UD-Q5_K_XL`, MTP | 112K | 3,303 | 122 | 72 | 28.0 GB |
| Qwen3.8-27B, no MTP | 200K | 3,395 | 67 | 62 | 28.7 GB |
| Inkling 2 Mini `IQ4_NL`, ubatch 256 | 144K | 2,808 | 120 | 109 | 21.6 GB |

The 8K prefill figure with the head (4,648) is probably low: the same
run prefilled 32K at 7,016, against 8,045 without the head. Treat the
head's prefill cost as about 13%, not 42%.
The benchmark's prompt continues raw source code. The MTP head gets 40%
of its drafts accepted on it, so the benchmark shows the head as close
to a tie. Through the chat API it wins: writing new code ran 216–218
t/s against 174–177 without it, and rewriting code 250–251 against
177–179 (51–65% accepted). So kiln keeps the head by default.
On NVIDIA it drafts two tokens ahead (`--spec-draft-n-max 2`),
unsloth's setting for a 5090, rather than llama.cpp's 3: in four
runs here 2 was at or above 3 each time, by 2–11% on a prompt 32K
deep. Other backends keep 3, and so does the abliterated build. The
figures above are at 3.

It found a password hidden in a 186K-token prompt, which it read at
5,256 t/s, at the 32 GB plan with the head and projector loaded
(28,788 MiB in `nvidia-smi` afterwards). Tool calls with `tool_choice`
set to `auto` and to `required` came back as proper tool calls, a tool
result round-trip worked, and it described an image correctly.

**How it differs:**

- **Sparse attention, and a small cache.** Of its 40 layers, 30 are
  linear-attention (Gated DeltaNet, a fixed state) and 10 attend, each
  query reading at most 2,048 tokens that an indexer picks. Only those
  10 keep a cache: 13.6 KB a token with the indexer's keys, against
  34 KB for Qwen3.8-27B. That is why it fits twice the window.
- **An 11.5 GB n-gram table that stays on disk.** The model looks up
  bigram and trigram embeddings in a table of 160 million rows (20B
  parameters). llama.cpp maps it and reads the rows it needs, so it
  costs no VRAM and little RAM, only disk space: `Q4_K` is a 33 GB
  download of which 19,861 MiB goes to the GPU. kiln budgets the file
  less its n-gram table, 20,387 MiB: llama.cpp also keeps the token
  embedding in system RAM.
- **Its compute buffer grows with context**: about 4 KB a token at
  `--ubatch-size 512`, and more at 1024. So **Qwen4 runs at
  `--ubatch-size 512`** on every backend, not kiln's usual 1024. 1024
  prefilled no faster.
- **Thinking levels are `xhigh`, `high`, `low` and `off`.** The template
  thinks at `high` by default, and kiln leaves it there. On a coding
  prompt, `off` answered in 15–19 s, `low` in 47–92 s, and `high` and
  `xhigh` in about 2 minutes.
  One `high` run spent its whole 32K-token budget thinking. **A client
  that sends `reasoning_effort` as `medium`, `minimal` or `max` gets a
  400 error** from llama-server, because the template has no such
  level. Send `low`, `high`, `xhigh` or `none` instead. As a template
  argument, `"reasoning_effort": "off"` is a 500; turn thinking off with
  the request field (`"reasoning_effort": "none"`) or with
  `enable_thinking: false`, which is what pi sends.
- **Sampling**: Qwen's thinking-mode values, the same as Qwen3.8.
- **Not yet tried in Cursor.** Tool calls, vision and thinking were
  checked through the API, but what `reasoning_effort` Cursor sends is
  unknown. If it sends `medium`, every request fails with the 400
  above.

**The abliterated build** is [OpenUncensored's
ablation](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF),
as their own `Q4_K_M`, `Q6_K` and `Q8_0`. Of the many uncensored Qwen4
uploads in its first days, it is the one with a published method and an
evaluation of the files themselves. The edit projects two refusal
directions (one for thinking on, one for off) out of what layers 8–33
write to the residual stream. The n-gram table, the router, the MTP
layer, the vision tower and layers 0–7 and 34–39 are untouched, and
the edit itself is published, so it can be checked. By the publisher's
count, on 100 held-out harmful prompts, `Q4_K_M` refused 1 with
thinking off and 0 with it on, where stock refuses 97 and 99, and
scored 70.0% on a 300-question MMLU sample (71.3% unquantized). On a
5090 it passed the same tool-call, vision and 196K-token needle checks
as stock. It decoded faster than stock in chat and at long context, and
the same on tool-call turns. The numbers are in [docs/NOTES.md](docs/NOTES.md).
Nobody has measured its coding quality against stock.

Its MTP layer and projector are unchanged, so kiln loads ggml-org's
head and projector for it: whichever build you fetch second is weights
only. Its quants are not ggml-org's, though. `Q4_K_M` keeps the
attention at 4–6 bits where ggml-org's `Q4_K` keeps it at 8, and its
n-gram table is 14 GB on disk rather than 11.5. Less that table it is
20,912 MiB to `Q4_K`'s 20,387, so the 32 GB plan is 208K rather than 228K.
`Q6_K` and `Q8_0` are for 48 GB cards. It answers what stock declines;
the notes on [what abliteration costs](#choosing-a-build) and the
[security warning](#security) apply to it too.

---

## Choosing a quant

| Quant | Size | Rough quality loss vs BF16 | Notes |
|---|---|---|---|
| `Q8_0` | 29.0 GB | ~0.01% | reference for benchmarking only |
| `UD-Q6_K_XL` | 25.3 GB | ~0.05% | needs 48 GB to keep the MTP head |
| **`UD-Q5_K_XL`** | **20.9 GB** | **~0.2%** | **default — best quality that keeps MTP on 32 GB** |
| `UD-Q4_K_XL` | 17.6 GB | ~0.7% | 192K on 32 GB with MTP |
| `UD-IQ4_XS` | 14.3 GB | ~1% | **24 GB pick** — keeps MTP with the q4_0 head |
| `UD-Q3_K_XL` | 13.1 GB | ~2% | more window on 24 GB, weaker tool-calling |
| `UD-IQ3_XXS` | 10.9 GB | ~3% | below the floor `kiln` will pick on its own |

Eleven quants are available for both 27B builds; the full ladder is in
`scripts/hardware.py`, and `kiln get` lists every one with the context it
would leave on your card. `kiln` will not choose below `UD-IQ4_XS` by
itself — see the note about the quality floor above.

The quality-loss column is a **general pattern for 27B-class dense
models, not a measurement of Qwen3.8**. To measure it on your own
files, run `kiln quality` (`./kiln.sh quality` on Unix) — it scores
each Qwen3.8-27B quant you have against Q8_0 by KL-divergence.

Why KL-divergence rather than perplexity: for agentic coding the failure
mode is not worse prose, it is **malformed tool-call JSON and dropped
instructions on step 12 of a 20-step task**. Perplexity can look fine
while the argmax token flips; KLD and the "same top token" rate catch
that.

### VRAM budget at the default (UD-Q5_K_XL, 112K ctx, 32 GB card)

```text
weights  UD-Q5_K_XL        19.44 GiB
MTP head Q8_0               2.95 GiB
mmproj   F16                0.86 GiB
KV @112K q8_0 (16 layers)   3.72 GiB
MTP draft KV                0.50 GiB
DeltaNet recurrent state    0.15 GiB
compute buffer             ~2.00 GiB
─────────────────────────────────────
total                     ~29.6 GiB   of ~30.3 GiB usable
```

---

## Using with Cursor

| Windows | WSL, Linux, macOS |
|---|---|
| `kiln cursor` | `./kiln.sh cursor` |

Run it once. It points Cursor's *Override OpenAI Base URL* at the
tunnel `kiln start` opened, turns on *Use OpenAI API Key*, adds every
build you have downloaded to Cursor's model list, and starts Cursor's
chat on the one being served. `C` in `kiln tui` does the same.

- **It keeps Cursor on the tunnel and the model.** The quick tunnel's
  address changes every time it starts. From now on `kiln start` writes
  each new one into Cursor and starts the chat on the model it serves.
  `kiln stop` turns the override off and gives the chat back the model
  it was on before, so Cursor's own models work while no tunnel is up.
  A model you pick yourself in the meantime is left alone.
- **Cursor has to be closed for the change to stick.** It keeps these
  settings in memory and writes them back when it quits. `kiln cursor`
  waits for you to quit it. From `kiln start`, `kiln stop` and `kiln tui`
  nothing waits: the change is made the moment Cursor closes.
- **Paste the API key once.** Cursor encrypts its OpenAI key, so kiln does
  not write it. It copies the key to the clipboard and says where it goes:
  *Settings → Models → OpenAI API Key*. You do this again only after
  `kiln key rotate`.
- **`kiln cursor --off` undoes all of it.** Your own base URL (OpenRouter,
  say), toggle and chat model come back, and the models kiln added go.
  `--status` shows what Cursor points at; `--print` shows what would
  change.
- **From WSL it sets up the Cursor on Windows**, which is the one you run.
  Run it before any tunnel is up and it waits for the next `kiln start`.

To do it by hand instead: *Settings → Models*, check *Override OpenAI Base
URL* and paste the tunnel URL with `/v1` appended, paste the API key, add
`qwen3.8-27b` as a model, and update the URL after each restart.

| Cursor feature | Works? |
|---|---|
| Chat (`Ctrl+L`) | Yes |
| Inline edit (`Ctrl+K`) | Yes |
| Composer / multi-file | Yes |
| `@Codebase` | Yes |
| Tab autocomplete | No — requires a Cursor-hosted model |

### Getting a URL that does not change

The quick tunnel is zero-setup but rotates its hostname on every restart.
For a stable address, register a
[named Cloudflare tunnel](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/):
you get a fixed subdomain on a domain you control, and can put a
Cloudflare Access policy in front of it instead of relying on the API key
alone. Worth the fifteen minutes if you use this daily. Point Cursor at
it with `kiln cursor --url https://llm.example.com/v1`.

---

## Using with OpenCode

| Windows | WSL, Linux, macOS |
|---|---|
| `kiln opencode` | `./kiln.sh opencode` |

This adds a `kiln` provider to OpenCode's global config
(`~/.config/opencode/`, which is `C:\Users\<you>\.config\opencode` on
Windows) and leaves everything else in that file alone. If a model is
being served, OpenCode's default `model` becomes it. **Restart OpenCode
afterwards** — it reads its config only at startup, and the desktop app
keeps running in the tray after its window closes. `/models` switches,
or run `opencode -m kiln/qwen3.8-27b`.

- **`kiln start` keeps it on the model it serves.** Run `kiln opencode`
  once. After that, every `kiln start`, from `kiln tui` too, rewrites the
  `kiln` provider for the server it just started and makes that model
  OpenCode's default, at the context window it actually opened. A config
  without a `kiln` provider is never touched. `KILN_NO_CLIENTS=1
  ./kiln.sh start` skips it for one start on macOS and Linux. On
  Windows, `set KILN_NO_CLIENTS=1` in cmd, or `$env:KILN_NO_CLIENTS=1`
  in PowerShell, skips it for every start in that window until you
  close it. The benchmark always skips it.
- **Every build you have downloaded is listed**, each with the context
  window `kiln start` would open for it on your card, so OpenCode
  compacts before llama-server runs out of room. Only the build that is
  running answers; switching builds needs no re-run.
- **The API key is referenced, not copied.** The config points at
  `api_key.txt`, so `kiln key rotate` takes effect in OpenCode on its
  next start. If you move or delete the repo, OpenCode refuses to load
  its config until you re-run `kiln opencode`, or undo it first with
  `kiln opencode --remove`.
- **Re-run it after downloading another build.** It replaces its own
  entry and nothing else. The first time it edits an existing file it
  saves the original, comments included, as `*.kiln.bak`.
- **It refuses rather than guesses.** A config it cannot parse, a
  `provider` section that is not an object, or a missing `api_key.txt`
  stops it with an explanation and the file untouched.

**WSL counts as a separate machine.** OpenCode in WSL and OpenCode on
Windows keep separate configs. Run from WSL, `kiln opencode` writes both,
the Windows one once OpenCode has run on Windows, and `kiln start` in WSL
keeps both on the model it serves. The Windows config reaches the server
at `127.0.0.1` and reads `api_key.txt` through
`//wsl.localhost/<distro>/...`. Run on Windows, it writes the Windows
config only. It works out the address for you:

| Server runs in | OpenCode runs in | URL written |
|---|---|---|
| Windows | Windows | `127.0.0.1` |
| WSL or Linux | the same place | `127.0.0.1` |
| WSL | Windows | `127.0.0.1` (WSL forwards it) |
| Windows | WSL, mirrored networking | `127.0.0.1` |
| Windows | WSL, NAT networking (the default) | the Windows host IP |

The last row is the fragile one: that IP changes whenever WSL restarts,
and Windows Firewall may block it. Setting `networkingMode=mirrored`
under `[wsl2]` in `%USERPROFILE%\.wslconfig`, then running
`wsl --shutdown` and re-running `./kiln.sh opencode`, moves you to
`127.0.0.1` for good.

It only trusts what answers like llama-server, so another service on
port 8080 is not mistaken for yours. One case it works around: WSL
forwards anything published on 8080 inside WSL (a Docker container, say)
to Windows' `127.0.0.1:8080`, which then shadows llama-server for every
Windows client. OpenCode is pointed at the machine name instead, but the
Cloudflare tunnel still forwards to `localhost` and breaks, so move the
other service off 8080.

To point at a server on another machine or behind a named tunnel, pin
the address with `kiln opencode --url https://llm.example.com/v1`, or use
`--print` to see the block without writing it.

---

## Using with pi

[pi](https://pi.dev) is a small terminal coding agent. Install it with
`npm install -g --ignore-scripts @earendil-works/pi-coding-agent`, which
needs Node 22.19 or newer. The older `@mariozechner/pi-coding-agent`
package is deprecated. Then:

| Windows | WSL, Linux, macOS |
|---|---|
| `kiln pi` | `./kiln.sh pi` |

This adds a `kiln` provider to pi's `models.json` (`~/.pi/agent/`, which
is `C:\Users\<you>\.pi\agent` on Windows, or `$PI_CODING_AGENT_DIR`) and
leaves everything else in that file alone. If a model is being served,
it also becomes pi's default, in `settings.json` beside it. pi reads
`models.json` again whenever `/model` opens, so a running pi needs no
restart. Pick a model there, or run `pi --model kiln/qwen3.8-27b`.

- **`kiln start` keeps it on the model it serves**, as for OpenCode:
  each start rewrites the provider and pi's default model.
  `kiln pi --remove` takes the default out with the provider.
- **Use this rather than pi's built-in llama.cpp provider.** That one
  drives llama-server's router mode. `kiln start` serves a single model
  with its MTP draft head, so it would list nothing. The `kiln` provider
  sends llama-server the same settings pi's own provider does.
- **Every build you have downloaded is listed**, with the context window
  `kiln start` would open for it, the same as for OpenCode.
- **Thinking levels.** For Qwen3.8, Qwen4 and Gemma, `/thinking`
  offers `off` and `medium`, which turn thinking off and on through
  the chat template. For Inkling it offers `off`, `low`, `medium`,
  `high` and `max`, sent as `reasoning_effort` (`off` is `none`).
- **The API key is referenced, not copied.** pi runs `cat` on
  `api_key.txt` for every request it sends to a kiln model, so `kiln key
  rotate` takes effect at once, with no re-run. On Windows pi runs that
  command through Git Bash, which it needs anyway. `kiln pi` says so
  when pi would fall back to WSL's bash or cmd, which cannot run it.
- **It refuses rather than guesses**, as `kiln opencode` does. pi
  rejects all of `models.json` when any part of it is invalid, which
  would hide your other providers too, so CI checks every write against
  pi's schema.

pi in WSL and pi on Windows are separate installs. As with OpenCode,
`kiln pi` from WSL writes both (the Windows one once pi has run there),
and `kiln start` in WSL keeps both on the model it serves. pi on Windows
reads the key in WSL with Git Bash, through `//wsl.localhost`. The
address is worked out as in the [OpenCode table](#using-with-opencode),
and `--url`, `--print` and `--remove` work the same way.

---

## Security

The quick-tunnel URL is **public** — anyone who guesses or scrapes the
hostname can reach it. Every start script therefore generates a random
key into `api_key.txt` and passes it via `--api-key-file`. Requests
without it are rejected. Cursor makes you fill in an API-key field
anyway, so this costs nothing.

The key is 24 bytes from the platform CSPRNG, and the file is locked to
your account on both platforms — `chmod 600` on Unix, and on Windows
`icacls /inheritance:r /grant:r` so other accounts on the machine cannot
read it. That lockdown is reapplied on every launch, so a key written
before this existed gets fixed the next time you start the server.

| Command | What it does |
|---|---|
| `kiln key show` | print it (also generates it the first time) |
| `kiln key rotate` | throw it away and make a new one |
| `kiln key set "MY-SECRET"` | use a passphrase you choose instead |

`kiln key set` accepts anything on one line — llama-server compares it
verbatim. Quote the key, as above, so the shell passes it whole. On
Windows it also cannot contain a double quote, which cmd cannot pass.
Rotating or setting takes effect on the next server start, and
you have to paste the new value into Cursor.

The server also binds `0.0.0.0`, so the key is what protects you on any
shared network, not just over the tunnel.

---

## Scripts

You only ever type `kiln` (or `./kiln.sh`). Everything below sits in
`scripts/` and is dispatched for you — this table is a map for people
who want to read or change it.

```text
kiln.bat / kiln.sh     the front door you type
scripts/windows/       everything cmd.exe runs
scripts/unix/          everything macOS and Linux run
docs/                  changelog, contributing guide, security policy, and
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
| `update.bat` | Upgrade llama.cpp to the latest release and its matching cudart, backing up the old build. Verifies MTP support afterward. |
| `download.bat` | Finds Python and runs `download.py`, which asks for the model (argument 1 skips that) and the quant, and checks free space. Resumable. |
| `launch.bat` | Model picker: every build, Qwen, Gemma, Inkling and Qwen4, downloading first if needed. Takes a variant name (`base`, `gemma-26b`, ...) to skip the menu. |
| `start.bat` | Tuned launcher. Auto-detects build, quant, MTP, vision, VRAM and cores. Context comes from `hardware.py`; without Python it passes `--fit on`, and with no GPU readable it assumes a 32 GB card (114,688). |
| `benchmark.bat` | Quant speed, ubatch sweep, KV precision, throughput vs depth. |
| `quality.bat` | KL-divergence of each Qwen3.8-27B quant against Q8_0. |
| `cleanup.bat` | Reclaim space from superseded GGUFs. Requires typing `DELETE`. |
| `lib_variants.bat` | Resolves a build to its repo, filename prefix, Cursor alias, MTP head, projector and launch flags. Reads the registry from `hardware.py`. |
| `lib_api_key.bat` | Generates the API key, locks the file to your account, hands back `API_KEY`. |
| `lib_python.bat` | Finds a Python that actually runs, skipping the Microsoft Store stub, and hands back `PY_EXE`. |
| `lib_ui.bat` | ANSI palette for the CLI. Degrades to empty strings under `NO_COLOR`. |
| `kiln_server.ps1` | Finds or stops kiln's own llama-server, the one on kiln's port, and no other `llama-server.exe`. Behind `kiln stop`, the status board and `start.bat`. |
| `kiln_tunnel.ps1` | Finds or stops kiln's own Cloudflare tunnel, the one forwarding to kiln's port, and no other `cloudflared.exe`. Behind `kiln stop` and `start.bat`. |
| `kiln_path.ps1` | Puts `kiln` on PATH: a `kiln.cmd` shim in `%USERPROFILE%\.local\bin`, and that folder on the user PATH. Behind `kiln path` and `kiln setup`. |

**Shared** (`scripts/`)

| Script | Purpose |
|---|---|
| `hardware.py` | The model registry and the sizing arithmetic. Detects the GPU, picks model + quant + MTP + context, and generates the tables above. Used by every other script on both platforms. |
| `cursor.py` | Points Cursor at kiln's tunnel, lists the models and starts the chat on the one served, keeps it on each new tunnel, and gives Cursor's own settings back. Behind `kiln cursor`, and run by `kiln start` and `kiln stop`. |
| `opencode.py` | Writes the `kiln` provider into OpenCode's config, on both sides of WSL. Detects Windows, WSL or Linux and works out the server URL. Behind `kiln opencode`. |
| `pi_agent.py` | Writes the `kiln` provider into pi's `models.json`, with the same server probe and context sizing as `opencode.py`. Behind `kiln pi`. |
| `clients.py` | Run by `kiln start` once the server answers: moves every OpenCode and pi config kiln set up onto the model served. |
| `selfupdate.py` | Fast-forwards the checkout to the newest release, or to `main` if you opted in. Refuses rather than overwrite local edits or commits. Behind `kiln self-update` and the board's `kiln` row. |
| `control.py` | Reads the same state as the status board and runs kiln commands for `kiln tui` and the benchmark, from a fixed list. |
| `download.py` | Downloads a build's weights, MTP head and vision projector, sized to this GPU. Behind `download.sh` and `download.bat`, which keep each platform's wording. |
| `tools.py` | The steps of `kiln bench`, `kiln quality` and `kiln clean`, behind `benchmark` / `quality` / `cleanup` `.sh` and `.bat`, which keep each platform's wording. |
| `bench.py` | The benchmark: starts each setup with `kiln start`, times real requests, recommends one. Also runs on its own. |
| `tui.py` / `tui_app.py` | `kiln tui`. `tui.py` installs Textual into `.kiln/` on first run, and `tui_app.py` is the app. |

**macOS and Linux** (`scripts/unix/`)

| Script | Purpose |
|---|---|
| `install.sh` | One-time setup. `install_mac.sh` / `install_linux.sh` / `install_fedora.sh` run it for their platform. |
| `lib_llama_bin.sh` | Installs the newest llama.cpp build into `llama-bin/`: on NVIDIA the CUDA build matched to the driver, otherwise Vulkan, then CPU; Metal on Apple Silicon. Behind `install.sh`. |
| `lib_tunnel.sh` | Finds or stops kiln's own Cloudflare tunnel, the one forwarding to kiln's port, and no other `cloudflared`. Behind `kiln stop`, `start.sh` and the Slurm job. |
| `lib_server.sh` | Finds or stops kiln's own llama-server, the one on kiln's port, reads the tunnel's URL, and moves OpenCode and pi onto the model served. Behind `kiln stop`, the status board, `start.sh`, `benchmark.sh` and `quality.sh`. |
| `kiln_path.sh` | Links `~/.local/bin/kiln` to this checkout's `kiln.sh`. Behind `kiln path` and `install.sh`. |
| `download.sh` | Picks the model this GPU is sized for, then runs `download.py`. `QUANT=` and `VARIANT=` override. |
| `start.sh` | Tuned launcher. Context comes from `hardware.py`, falling back to `--fit on`. `start_mac.sh` / `start_linux.sh` / `start_fedora.sh` run it for their platform. |
| `slurm-llama.sh` | Run the server as a Slurm job so the GPU shows as allocated. Set up for one cluster; edit it first. |
| `start-cloudflared-once.sh` | Bring up a tunnel on its own, for the Slurm job's port 8081. Set up for one cluster; edit it first. |
| `cursor_tunnel.sh` | Runs a quick tunnel to port 8080 on its own, for a systemd service, and points Cursor at each new URL once `kiln cursor` has been run. Turns Cursor's override off when it stops. |
| `benchmark.sh` / `quality.sh` / `cleanup.sh` | Shell twins of the Windows tools. |
| `lib_variants.sh` / `lib_api_key.sh` | Shell twins of the Windows libraries. |
| `lib_select.sh` | Picks the weights, MTP head, vision projector and context for a launch, and builds the per-family server flags. Shared by `start.sh` and the Slurm job. |
| `lib_python.sh` | Finds a Python that actually runs, and strips the CR that Windows Python puts on every line. |

---

## Tuned server settings

| Flag | Value | Why |
|---|---|---|
| `--n-gpu-layers` | 99 | every layer on the GPU |
| `--ctx-size` | detected | computed from your VRAM by `scripts/hardware.py` on every platform. Without Python, or if `hardware.py` fails, kiln passes `--fit on` and llama.cpp sizes it. If no GPU can be read, Windows assumes a 32 GB card (114,688 tokens) and macOS/Linux pass `--fit on` |
| `--flash-attn` | `auto` | not `on` — gated attention at 256 head-dim falls back cleanly instead of erroring |
| `--cache-type-k/v` | `q8_0` | halves KV vs f16; **not** `q4_0`, see the recurrent-layer note above |
| `--parallel` | `1` | **the easy win.** The default (`-1` = auto) splits the KV cache across slots, so each request gets `ctx/N`. Single-user Cursor wants the whole window in one slot. |
| `--batch-size` / `--ubatch-size` | 4096 / 1024 | larger prefill batches; a 32 GB card has the bandwidth and headroom. Windows and Linux; macOS keeps llama.cpp's 2048 / 512. Qwen4 pins 512, and Inkling 256 off NVIDIA |
| `--threads` | detected on Windows | Windows with Python: physical cores only — with everything on GPU, counting SMT siblings just adds contention. Windows without Python, and macOS/Linux: llama.cpp's default |
| `--jinja` | on | correct tool-call parsing for agentic use |
| `--reasoning-format` | `deepseek` | puts chain-of-thought in `message.reasoning_content` so thinking tokens stay out of code output |
| sampling | per model | each model's published values. Qwen3.8 and Qwen4: temp 1.0, top-p 0.95, top-k 20, min-p 0.0. Gemma 4: the same with top-k 64. Inkling: temp 1.0 with top-p and top-k off |
| `--api-key-file` | `api_key.txt` | see Security |

The batch sizes and KV precision are reasoned from the architecture,
**not measured**. `kiln bench` (`benchmark.{bat,sh}`) measures them so
you can confirm or override.

---

## Troubleshooting

**Model loads but generation is slow.** Check that MTP actually engaged —
`server.log` should mention the draft model. If `--spec-type draft-mtp`
was rejected, your llama.cpp predates b9180. Run `kiln update` on
Windows, or `mv llama-bin llama-bin-backup && ./kiln.sh setup` on
macOS and Linux.

**Out of memory at load.** The launcher sizes context to your card, but
its estimate is not exact. Start without the MTP head (`kiln start
--no-mtp`), or use the next quant down. kiln loads the best quant on
disk, so on Windows download the smaller one with `kiln get` and move
the larger file out of `models\`. On macOS and Linux, run
`QUANT=UD-Q4_K_XL ./kiln.sh get`, then `QUANT=UD-Q4_K_XL ./kiln.sh
start`. See the GPU table above.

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

---

## FAQ

**Can I use a local LLM with Cursor?** Yes. Cursor lets you override the
OpenAI base URL and add a custom model name, which is all an
OpenAI-compatible server needs. That is what this repo sets up.

**Do I still need a Cursor subscription?** You still need a Cursor
account, and some Cursor features are gated by your plan no matter which
model serves the tokens. But chat, inline edit, Composer and `@Codebase`
run against your own GPU here, so they do not consume request quota.

**Does my code leave my machine?** The model runs on your GPU. Cursor
itself still talks to Cursor's servers for editor features, and it
calls the model from those servers through the Cloudflare tunnel, so
with Cursor your prompts and completions pass through both. For a fully
local path, use a local client without the tunnel — see the next
question.

**Can I run it without a tunnel?** Yes. Set `KILN_NO_TUNNEL=1` before
`kiln start` (on Windows, the way [`KILN_MIN_CTX` is
set](#trading-context-against-quality)), or press `l` in the app. The
server then answers at `http://localhost:8080/v1`, still behind the
API key. OpenCode, pi and other local clients work that way. Cursor
does not: it calls custom models from its own servers, so it needs the
tunnel.

**Does Tab autocomplete work?** No. Cursor's Tab model is hosted by Cursor
and cannot be pointed at a custom endpoint. Chat, `Ctrl+K`, Composer and
`@Codebase` all work.

**Will it run on a 3090, 4090 or 7900 XTX (24 GB)?** Yes. `kiln` picks
`UD-IQ4_XS` with the smaller q4_0 MTP head, which keeps speculative
decoding at about 104K context — you do not have to choose between them.
Run `kiln hardware` to see it for your card.

**Will it run on 16 GB, or 12 GB?** Yes, but not the 27B — `kiln` moves
you to one of the smaller distills instead. See
[the tables above](#will-this-run-on-my-gpu).

**Why did `kiln` pick a different quant than the README's default?**
Because the default is for a 32 GB card and yours is not one. What `kiln
hardware` prints wins over any number written here; the tables are that
same calculation run ahead of time.

**Does this work with VS Code, Continue, Cline, Roo Code, Zed or Aider?**
Yes. The server is a plain OpenAI-compatible endpoint, so anything that
accepts a base URL, an API key and a model name will talk to it. Only the
Cursor-specific setup steps differ. OpenCode gets a one-command setup:
see [Using with OpenCode](#using-with-opencode).

**How fast is it?** That depends on your card, quant and draft acceptance
rate, so this repo ships a measurement path rather than a number. The
benchmark in `kiln tui` (press `b`) measures each setup as `kiln start`
runs it, MTP included. MTP speculative decoding is the single largest
lever — confirm it engaged before comparing anything.

**Why Qwen3.8-27B and not a bigger model?** Qwen3.8-27B is the default
because kiln's settings were tuned and measured on it. The opt-in
models also fit, but nobody has yet measured their coding in Cursor
against it. See [what makes it
different](#what-makes-qwen38-27b-different).

**Are the abliterated builds safe to expose?** Qwen3.8's, Inkling's
and Qwen4's have all had their refusal behaviour removed, and none has
a published safety evaluation. If you tunnel one, your API key is the
only control in front of it. Read [docs/SECURITY.md](docs/SECURITY.md) first.

---

## Contributing

Hardware reports are the most useful contribution — the GPU table is
computed, and only the RTX 5090 row is hand-validated. If you ran this on
a different card, [tell us what
loaded](https://github.com/Lampsdad/kiln-local-llm/issues/new?template=hardware_report.yml).

See [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md) for conventions, and
[docs/NOTES.md](docs/NOTES.md) for the reasoning behind the tuned constants and a
list of cmd.exe traps already found the hard way.

---

## Requirements

**Windows:** Windows 10/11, NVIDIA GPU with a CUDA 13 driver, Python 3.8+
(3.9+ for the full-screen app that bare `kiln` opens), and git, which
`kiln self-update` needs.
**macOS:** macOS 13.3+, which llama.cpp's builds require. Apple Silicon runs on
Metal. Intel runs on the CPU: llama.cpp's Intel build has no Metal. Python 3.8+
(the Xcode Command Line Tools include one), `curl`. Without Homebrew,
setup uses `sudo` to put cloudflared in `/usr/local/bin`.
**Linux:** Python 3.8+ with `pip` (`kiln get` uses it to install
`huggingface_hub`), `curl` and `tar`. With an NVIDIA driver and
`nvidia-smi`, setup installs the CUDA build; without one, the Vulkan
build, then the CPU build. `unzip` is needed only by `kiln quality`. On
Fedora, setup may use `sudo` to put cloudflared in `/usr/local/bin`.

Disk: about 25 GB for the default (21 GB of weights plus 4 GB for the
MTP head and vision projector). Other models' weights take 3–10 GB (the
distills), 4–35 GB (Gemma 4), 18–28 GB (Inkling 2 Mini) and 33–59 GB
(Qwen4-35B-A3B). On Windows, `kiln get` checks free space before it
starts.

---

## License

MIT — see [LICENSE](LICENSE).

Model weights are governed by their own licenses. Each model card
gives the terms:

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
- Qwen4-35B-A3B: [Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B),
  from [ggml-org](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF),
  Apache-2.0.
- The abliterated builds:
  [huihui-ai](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF)
  (Qwen3.8-27B),
  [mrfakename](https://huggingface.co/mrfakename/Inkling-2-Mini-abliterated-GGUF)
  (Inkling 2 Mini) and
  [OpenUncensored](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF)
  (Qwen4-35B-A3B).
