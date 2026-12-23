# Models

kiln picks the model, quant and context window for your GPU. On an
NVIDIA card with 32 GB or more that is Qwen4-35B-A3B. On 24 GB and
smaller cards, and on Macs and other non-NVIDIA GPUs, it is Qwen3.8: the
27B, or a 9B or 4B distill. Gemma 4, Inkling 2 Mini and Muse Glimmer 1.5
run when you name them. The
[README](../README.md#supported-models) lists every model in one table.
This page has the detail.

- [Qwen4-35B-A3B](#qwen4-35b-a3b)
- [Qwen3.8](#qwen38): [every card and quant](#qwen38-on-every-card),
  [what makes the 27B different](#what-makes-qwen38-27b-different),
  [stock and abliterated](#the-27b-stock-and-abliterated),
  [the smaller models](#the-smaller-models) and
  [choosing a quant](#choosing-a-quant-for-qwen38-27b)
- [Gemma 4 (opt-in)](#gemma-4-opt-in)
- [Inkling 2 Mini (opt-in)](#inkling-2-mini-opt-in)
- [Muse Glimmer 1.5 (opt-in)](#muse-glimmer-15-opt-in)
- [Trading context against quality](#trading-context-against-quality)
- [What abliteration costs](#what-abliteration-costs)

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
drafts better. `kiln get` upgrades an older build before it
downloads, and `kiln update` does it on its own. `kiln start` refuses
an older build before it stops the running server.

For a local comparison, press `b` in `kiln tui`, enable verification
with `v`, then run the selected setups with `r`. The benchmark measures
next-token agreement with stock BF16 and shows your context window and
generation speed alongside it. [Benchmark reference](reference.md#on-device-fidelity-check)

Per quant, and per card (`python kiln/__main__.py hardware --table qwen4`):

**Qwen4-35B-A3B** (with MTP q8_0 + vision q8_0)

| Quant | 12 GB | 16 GB | 24 GB | 32 GB | 48 GB |
|---|---|---|---|---|---|
| `Q8_0` | — | — | — | — | 276K |
| `Q4_K` | — | — | — | 228K | 876K |

**What each card runs, if you ask for Qwen4-35B-A3B**

| Card | Model | Quant | MTP | Vision | Context |
|---|---|---|---|---|---|
| 12 GB | — | — | — | — | does not fit |
| 16 GB | — | — | — | — | does not fit |
| 24 GB | Qwen4-35B-A3B | `Q4_K` | off | off | 24K, under the 96K bar |
| 32 GB | Qwen4-35B-A3B | `Q4_K` | q8_0 | q8_0 | 228K |
| 48 GB | Qwen4-35B-A3B | `Q8_0` | q8_0 | q8_0 | 276K |

On 32 GB, `kiln start qwen4-35b --no-mtp` trades the head for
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
  above ([clients.md](clients.md#qwen4-35b-a3b-in-cursor)).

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
the same on tool-call turns. The numbers are in [NOTES.md](NOTES.md).
Nobody has measured its coding quality against stock.

Its MTP layer and projector are unchanged, so kiln loads ggml-org's
head and projector for it: whichever build you fetch second is weights
only. Its quants are not ggml-org's, though. `Q4_K_M` keeps the
attention at 4–6 bits where ggml-org's `Q4_K` keeps it at 8, and its
n-gram table is 14 GB on disk rather than 11.5. Less that table it is
20,912 MiB to `Q4_K`'s 20,387, so the 32 GB plan is 208K rather than 228K.
`Q6_K` and `Q8_0` are for 48 GB cards. It answers what stock declines;
see [what abliteration costs](#what-abliteration-costs).

---

## Qwen3.8

Qwen3.8 is kiln's pick wherever Qwen4 does not clear the context bar,
which on NVIDIA means 24 GB and smaller cards, and on Macs and other
non-NVIDIA GPUs whatever their size: the 27B where it fits, and a
third-party distill on smaller cards. Qwen4 has only been tuned and
measured on CUDA, so it is not picked off it.

### Qwen3.8 on every card

`kiln hardware` runs this calculation for your own card. Here it is run
ahead of time for common ones (`python kiln/__main__.py hardware --table`).
The last table is what `kiln hardware` picks for each card, and what a
bare `kiln get` downloads. On 32 GB and up the
[README](../README.md#which-model-your-card-gets) recommends getting
[Muse Glimmer 1.5](#muse-glimmer-15-opt-in) by name instead.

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

### What makes Qwen3.8-27B different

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
[NOTES.md](NOTES.md).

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

### The 27B, stock and abliterated

Two variants of the 27B are wired up. On Windows, a bare `kiln start`
lists both in its picker, marks which are on disk, and downloads the
one you pick; on macOS and Linux it runs whichever is on disk, the
stock one when both are, unless Qwen4 is on disk too. `kiln get both` downloads the two
27B builds, stock first. (The smaller distills are
[below](#the-smaller-models), and Qwen4-35B-A3B is
[above](#qwen4-35b-a3b).)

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

**The abliterated build is a modified model.** Keeping layers 0–17
untouched is what preserves most of its coding and tool-calling
ability. The rest of what that costs is in
[what abliteration costs](#what-abliteration-costs).

Reach for the stock build unless you have a specific reason not to; it is
what the tuning numbers below were measured on.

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

### Choosing a quant for Qwen3.8-27B

| Quant | Size | Rough quality loss vs BF16 | Notes |
|---|---|---|---|
| `Q8_0` | 29.0 GB | ~0.01% | reference for benchmarking only |
| `UD-Q6_K_XL` | 25.3 GB | ~0.05% | needs 48 GB to keep the MTP head |
| **`UD-Q5_K_XL`** | **20.9 GB** | **~0.2%** | **the 27B's default on 32 GB — best quality that keeps MTP** |
| `UD-Q4_K_XL` | 17.6 GB | ~0.7% | 192K on 32 GB with MTP |
| `UD-IQ4_XS` | 14.3 GB | ~1% | **24 GB pick** — keeps MTP with the q4_0 head |
| `UD-Q3_K_XL` | 13.1 GB | ~2% | more window on 24 GB, weaker tool-calling |
| `UD-IQ3_XXS` | 10.9 GB | ~3% | below the floor `kiln` will pick on its own |

Eleven quants are available for both 27B builds; the full ladder is in
`kiln/core/hardware.py`, and `kiln get base` (or `ablit`) lists every one
with the context it would leave on your card. `kiln` will not choose
below `UD-IQ4_XS` by itself — see the 16 GB note in the
[README](../README.md#which-model-your-card-gets).

The quality-loss column is a **general pattern for 27B-class dense
models, not a measurement of Qwen3.8**. To measure it on your own
files, run `kiln quality` (`./kiln.sh quality` on Unix) — it scores
each Qwen3.8-27B quant you have against Q8_0 by KL-divergence.

Why KL-divergence rather than perplexity: for agentic coding the failure
mode is not worse prose, it is **malformed tool-call JSON and dropped
instructions on step 12 of a 20-step task**. Perplexity can look fine
while the argmax token flips; KLD and the "same top token" rate catch
that.

#### VRAM budget for the 27B (UD-Q5_K_XL, 112K ctx, 32 GB card)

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

**It needs llama.cpp b11059 or newer.** `kiln get` upgrades an older
build before it downloads, and `kiln update` does it on its own. Both
keep the old build by its number, in `llama-bin-bNNNNN/`. `kiln start` refuses an
older build, and does so before it stops the server you are running.
Gemma's MTP support is older than that, but the fixes for its draft head (b10742), its vision tower (b10798) and
required tool calls (b11059) came later.

Per quant, and per card (`python kiln/__main__.py hardware --table gemma`):

**Gemma 4 31B** (with MTP q8_0 + vision f16)

| Quant | 12 GB | 16 GB | 24 GB | 32 GB | 48 GB |
|---|---|---|---|---|---|
| `UD-Q8_K_XL` | — | — | — | — | 128K |
| `Q8_0` | — | — | — | — | 156K |
| `UD-Q6_K_XL` | — | — | — | — | 224K |
| `UD-Q5_K_XL` | — | — | — | 72K | 256K |
| `UD-Q4_K_XL` | — | — | — | 112K | 256K |
| `IQ4_XS` | — | — | 32K | 144K | 256K |
| `UD-Q3_K_XL` | — | — | 48K | 156K | 256K |
| `UD-IQ3_XXS` | — | — | 92K | 200K | 256K |
| `UD-Q2_K_XL` | — | — | 92K | 204K | 256K |
| `UD-IQ2_M` | — | — | 108K | 216K | 256K |

**Gemma 4 26B-A4B** (with MTP q8_0 + vision f16)

| Quant | 12 GB | 16 GB | 24 GB | 32 GB | 48 GB |
|---|---|---|---|---|---|
| `UD-Q8_K_XL` | — | — | — | 20K | 256K |
| `Q8_0` | — | — | — | 48K | 256K |
| `UD-Q6_K_XL` | — | — | — | 176K | 256K |
| `UD-Q5_K_XL` | — | — | — | 252K | 256K |
| `UD-Q4_K_XL` | — | — | 100K | 256K | 256K |
| `UD-IQ4_XS` | — | — | 224K | 256K | 256K |
| `UD-Q3_K_XL` | — | — | 248K | 256K | 256K |
| `UD-IQ3_XXS` | — | — | 256K | 256K | 256K |
| `UD-Q2_K_XL` | — | 24K | 256K | 256K | 256K |
| `UD-IQ2_M` | — | 44K | 256K | 256K | 256K |

**Gemma 4 12B** (with MTP q8_0 + vision f16)

| Quant | 12 GB | 16 GB | 24 GB | 32 GB | 48 GB |
|---|---|---|---|---|---|
| `UD-Q8_K_XL` | — | — | 256K | 256K | 256K |
| `Q8_0` | — | — | 256K | 256K | 256K |
| `UD-Q6_K_XL` | — | 72K | 256K | 256K | 256K |
| `UD-Q5_K_XL` | — | 172K | 256K | 256K | 256K |
| `UD-Q4_K_XL` | 24K | 232K | 256K | 256K | 256K |
| `IQ4_XS` | 72K | 256K | 256K | 256K | 256K |
| `UD-Q3_K_XL` | 88K | 256K | 256K | 256K | 256K |
| `UD-IQ3_XXS` | 156K | 256K | 256K | 256K | 256K |
| `UD-Q2_K_XL` | 156K | 256K | 256K | 256K | 256K |
| `UD-IQ2_M` | 176K | 256K | 256K | 256K | 256K |

**Gemma 4 E4B** (with MTP q8_0 + vision f16)

| Quant | 12 GB | 16 GB | 24 GB | 32 GB | 48 GB |
|---|---|---|---|---|---|
| `UD-Q8_K_XL` | 76K | 128K | 128K | 128K | 128K |
| `Q8_0` | 100K | 128K | 128K | 128K | 128K |
| `UD-Q6_K_XL` | 128K | 128K | 128K | 128K | 128K |
| `UD-Q5_K_XL` | 128K | 128K | 128K | 128K | 128K |
| `UD-Q4_K_XL` | 128K | 128K | 128K | 128K | 128K |
| `IQ4_XS` | 128K | 128K | 128K | 128K | 128K |
| `UD-Q3_K_XL` | 128K | 128K | 128K | 128K | 128K |
| `UD-IQ3_XXS` | 128K | 128K | 128K | 128K | 128K |
| `UD-Q2_K_XL` | 128K | 128K | 128K | 128K | 128K |
| `UD-IQ2_M` | 128K | 128K | 128K | 128K | 128K |

**What each card runs, if you ask for Gemma 4**

| Card | Model | Quant | MTP | Vision | Context |
|---|---|---|---|---|---|
| 12 GB | Gemma 4 12B | `IQ4_XS` | off | f16 | 140K |
| 16 GB | Gemma 4 12B | `UD-Q5_K_XL` | q8_0 | f16 | 172K |
| 24 GB | Gemma 4 26B-A4B | `UD-Q4_K_XL` | q8_0 | f16 | 100K |
| 32 GB | Gemma 4 31B | `UD-Q4_K_XL` | q8_0 | f16 | 112K |
| 48 GB | Gemma 4 31B | `UD-Q8_K_XL` | q8_0 | f16 | 128K |

The sizing was checked on an RTX 5090 by loading the 31B, 12B
and E4B at two or more context sizes each
([NOTES.md](NOTES.md#gemma-4)). The 26B-A4B was not loaded,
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
  `kiln/core/hardware.py`, above the Gemma entries.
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
(Apache-2.0, released 2026-11-20) is another opt-in line. It is a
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
slower decode in b12816–b12941 (#33424). `kiln get` upgrades an older
build before it downloads, and `kiln update` does it on its own.
`kiln start` refuses an older build before it stops the running server.

Per quant, and per card (`python kiln/__main__.py hardware --table inkling`):

**Inkling 2 Mini** (with vision bf16)

| Quant | 12 GB | 16 GB | 24 GB | 32 GB | 48 GB |
|---|---|---|---|---|---|
| `Q8_0` | — | — | — | 52K | 256K |
| `IQ4_NL` | — | — | 104K | 256K | 256K |

**What each card runs, if you ask for Inkling 2 Mini**

| Card | Model | Quant | MTP | Vision | Context |
|---|---|---|---|---|---|
| 12 GB | — | — | — | — | does not fit |
| 16 GB | — | — | — | — | does not fit |
| 24 GB | Inkling 2 Mini | `IQ4_NL` | off | bf16 | 104K |
| 32 GB | Inkling 2 Mini | `IQ4_NL` | off | bf16 | 256K |
| 48 GB | Inkling 2 Mini | `Q8_0` | off | bf16 | 256K |

These are NVIDIA cards. 256K is the model's own limit. `Q8_0`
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
  there kiln keeps 256. The measurements are in `kiln/core/hardware.py`,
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
what stock declines. The notes on
[what abliteration costs](#what-abliteration-costs) apply to it too.

## Muse Glimmer 1.5 (opt-in)

Meta's [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)
(Apache-2.0, released 2026-12-18) is another opt-in line. It is a dense
30B with a 1M-token window, it takes images, and it comes with a
drafter of its own. Like Gemma and Inkling, **kiln never picks it for
you**: a bare `kiln get` never fetches it. On macOS and Linux a bare
`kiln start` runs it only when it is the only model on disk, and on
Windows it opens the picker. Otherwise it runs when you name it:

```bat
kiln get glimmer-30b
kiln start glimmer-30b
```

| Variant | Model | What it is | Cursor model name |
|---|---|---|---|
| `glimmer-30b` | Muse Glimmer 1.5 30B | dense, trained for 4 bits; 24 GB and up | `muse-glimmer-1.5-30b` |

The files come from [Meta's own GGUF repo](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF),
which has one quant. Meta trained the model to run at 4 bits and
publishes those trained weights as `Q4_K` (15.7 GB), with the vision
projector (1.7 GB) and the drafter (1.9 GB) that were trained beside
them: 19.2 GB in all. Meta reports 2.0% average accuracy lost against
the full-precision model for this file, and about 3% more for a 4-bit
file requantized the usual way. ggml-org, unsloth and bartowski publish
other quants. kiln does not offer them yet: a model here is one repo,
so there is no `Q8_0` for 48 GB cards.

**It needs llama.cpp b13489 or newer**, the first build that loads its
vision projector ([#35153](https://github.com/ggml-org/llama.cpp/pull/35153)).
`kiln get` upgrades an older build before it downloads, and `kiln
update` does it on its own. `kiln start` refuses an older build before
it stops the running server.

Per card (`python kiln/__main__.py hardware --table glimmer`):

**Muse Glimmer 1.5 30B** (with DFlash q4_k + vision q4_1)

| Quant | 12 GB | 16 GB | 24 GB | 32 GB | 48 GB |
|---|---|---|---|---|---|
| `Q4_K` | — | — | 268K | 960K | 1024K |

**What each card runs, if you ask for Muse Glimmer 1.5**

| Card | Model | Quant | DFlash | Vision | Context |
|---|---|---|---|---|---|
| 12 GB | — | — | — | — | does not fit |
| 16 GB | — | — | — | — | does not fit |
| 24 GB | Muse Glimmer 1.5 30B | `Q4_K` | q4_k | q4_1 | 268K |
| 32 GB | Muse Glimmer 1.5 30B | `Q4_K` | q4_k | q4_1 | 960K |
| 48 GB | Muse Glimmer 1.5 30B | `Q4_K` | q4_k | q4_1 | 1024K |

These are NVIDIA cards. 1024K is the model's own limit. Only the 32 GB
row was loaded; the 24 GB and 48 GB rows are the same arithmetic, not
measured. Nothing was measured on a Mac, an AMD card or the CPU, where
kiln sizes it the same way.

Measured on the 5090 at b13489 (WSL, CUDA 13.5), `Q4_K` at 960K with
the drafter and the projector, as `kiln start glimmer-30b` runs it:

| | |
|---|---|
| Whole card in use after loading, desktop included | 30,523–30,661 of 32,607 MiB |
| The same after a 921K-token prompt | 30,738 MiB |
| Generation, 1,500 tokens of new code | 165–186 t/s with the drafter, 86 without |
| Prefill, one prompt | 4,213 t/s over 48K tokens, 2,690 over 239K, 1,514 over 921K |

The memory figures, the 921K-token prompt and the 165 t/s are from
`kiln start` itself. The rest are from a llama-server started by hand
with the same flags, and the 86 t/s from one with no drafter and a
smaller window.

It found a password hidden in the 239K-token prompt and in the
921K-token one, which took ten minutes to read. Tool calls came back
as proper tool calls (one, two in a turn, and with `tool_choice` set
to `required`), and it described an image correctly.

**How it differs:**

- **Its window costs little.** Of its 52 layers, 39 look back only
  2,048 tokens. The other 13 keep a cache that grows with the prompt,
  at 7 KB a token, against 34 KB for Qwen3.8-27B. That is how a 32 GB
  card holds 960K.
- **A DFlash drafter instead of an MTP head.** The drafter is a
  separate small model that reads the main model's state and proposes
  up to 15 tokens at once, and the main model keeps the ones it agrees
  with. kiln runs it as `--spec-type draft-dflash2` and calls it DFlash
  where other models say MTP. It doubled generation speed here. The
  log's draft acceptance reads low for it, about 15% on code, because
  most of each block is thrown away; that is how it runs when it is
  working. `kiln start --no-mtp` turns it off, which on a 32 GB card
  raises the window from 960K to the full 1024K.
- **It always thinks, and has four levels.** The template reads
  `reasoning_effort` as `low`, `medium`, `high` or `xhigh`, and starts
  at `xhigh`, which Meta recommends for coding and agents. kiln leaves
  that alone. **llama-server answers a request that sends `minimal` or
  `max` with a 400 error**, and nothing turns thinking off: the
  template ignores `enable_thinking`, and `none` still thinks. `kiln
  pi` gives it pi's `low`, `medium`, `high` and `xhigh`. It has not
  been tried in Cursor ([clients.md](clients.md#qwen4-35b-a3b-in-cursor)).
- **Sampling** is the model card's: temperature 1.0, top-p 0.95,
  top-k 64.

Not known yet: how its coding compares with Qwen4's or the 27B's,
which nobody here has measured, and how it runs off NVIDIA.

---

## Trading context against quality

`kiln` maximises quant quality subject to clearing a context floor,
which defaults to 96K — enough for agentic coding, and the bar that
reproduces the 27B's hand-validated 32 GB configuration. Qwen4 is
picked only where it clears it too. Move it if your job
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

## What abliteration costs

Three models come in an abliterated build: Qwen4-35B-A3B
(`qwen4-35b-ablit`), Qwen3.8-27B (`ablit`) and Inkling 2 Mini
(`inkling-mini-ablit`). `kiln hardware` never recommends one.

It is refusal-direction ablation, not fine-tuning; each model's section
says which layers its publisher edited. Each is still a modified model,
none has a published safety evaluation, and each will answer things
the stock build declines. If you expose one through the Cloudflare
tunnel, the generated API key is the only thing between it and the open
internet. Read [SECURITY.md](SECURITY.md) first.
