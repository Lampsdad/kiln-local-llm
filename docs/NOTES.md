# Maintainer notes

Machine-specific context that used to live in the README. None of this is
needed to use the repo — it is here so the tuning decisions stay
reproducible.

## Reference machine

The defaults in this repo were developed and validated on:

| | |
|---|---|
| GPU | RTX 5090, 32,607 MiB VRAM, Blackwell sm_120 |
| CPU | Ryzen 9 9900X3D, 12C/24T (split CCDs) |
| RAM | 61.6 GB |
| Disk | single ~1.86 TB volume |
| OS | Windows 11 Home |

`scripts/windows/start.bat` no longer hardcodes any of this — it reads
VRAM and physical core count via `kiln/core/hardware.py` at launch. The
numbers above are what the hand-loaded 131K context figure was measured
against (see the formula note below — the probe computes 112K / 114688).

## Context-sizing formula

`kiln/core/hardware.py` computes, for the 27B:

```
free = VRAM - 1536 (driver) - weights - MTP - mmproj
            - 2048 (compute buffer) - 512 (draft KV) - 160 (DeltaNet state)

ctx  = floor( free * 0.85 * 1 MiB / 34,816 bytes-per-token / 4096 ) * 4096
```

The `0.85` covers allocation slack: buffers fragment, the compute buffer
grows with batch shape, and the driver footprint moves. Aiming at 100% of
the arithmetic budget reliably OOMs.

On the reference machine with `UD-Q5_K_XL` + MTP + vision this yields
**114,688** (112K), which is what the README tables report. **131,072**
is what actually loaded when tried by hand before the formula existed —
i.e. the 0.85 margin is real headroom, not a fit to 131K. Do not claim
the formula produces 131K; if you change a constant, re-check that the
probe still lands on 114688 for this card.

`34,816 bytes/token` is `16 cached layers × 4 KV heads × 256 head-dim × 2
(K+V) = 32,768 elements`, at q8_0's 34 bytes per 32-element block.

**Why the bar is 96K** (`KILN_MIN_CTX`). It is the value that reproduces
the setup chosen by hand on the 32 GB card: `UD-Q5_K_XL` with the q8_0
MTP head and vision, at 112K. At 64K, `UD-Q6_K_XL` wins with the small
head, no vision and 64K: a better model that is worse at the job. At
128K nothing of the 27B fits 32 GB.

## Model variants

`MODELS` in `kiln/core/hardware.py` is the only place that knows what a
build *is*: repo, filename prefix, Cursor alias, quant ladder, MTP head
(or another kind of draft model), vision projector, sampling, draft
length and minimum llama.cpp build.
`lib_variants.bat` / `lib_variants.sh` read it and hand the fields to the
download, start and launch scripts, which are otherwise variant-blind.
Their hardcoded base/ablit copy is only the no-Python fallback.

**Why huihui-ai for the abliterated build.** There are on the order of
thirty abliterated Qwen3.8-27B GGUF repos. This one was picked because
its `UD-*` files are re-ablations of
`unsloth/Qwen3.8-27B-GGUF` — the exact quants this repo already targeted.
That makes the two builds directly comparable: same quant names, sizes
within 3%, so the sizing and the README context table need no
per-variant special-casing.

**The shared MTP head is an inherited claim, not a measurement.** Both
builds load `ggml-org`'s `mtp-Qwen3.8-27B-Q8_0.gguf` and unsloth's
`mmproj-F16.gguf`, on the strength of huihui's model card saying "MTP and
visual has not been modified". It is very likely fine — abliteration
changes weight values, not tensor shapes, and speculative decoding is
lossless regardless of how good the draft is, since the abliterated model
is still the verifier. The realistic failure mode is a *lower draft
acceptance rate*, showing up as reduced tok/s rather than wrong output.
If the abliterated build is unexpectedly slow, benchmark it with and
without the `--spec-type` block before looking anywhere else.

**Ablation depth.** huihui's `UD-*` series ablates layers 18–51 and
leaves 0–17 untouched, which is what keeps coding and tool-calling near
stock. They also publish a `UD-DW-*` series ablating only 23–51 (less
thorough, warns more); it is not wired up here.

**Sampled drafts for the stock 27B (2026-12).** On NVIDIA, where the
build has the flag (b11368 or newer), the stock 27B launches with
`--spec-draft-n-max 4 --spec-draft-sampling probabilistic`. Everything
else keeps llama.cpp's defaults, greedy drafts at n-max 3. The head
then samples its drafts and the server accepts them by rejection
sampling, so the output keeps the model's distribution; llama.cpp
documents the flag for its DFlash and DSpark drafters. On the 5090
(b12973, `UD-Q5_K_XL`, 112K), against greedy n-max 3 in balanced order:
chat +14–17%, 32K deep ×1.22 (11 of 12 prompts), and a replayed agentic
session +12% (148 against 132 t/s). With the client asking for
temperature 0: 32K deep ×1.07 (12 of 12), replay +11%. At 0.3: ×1.12
and −3%. n-max 4 with greedy drafts lost at depth (37% of drafts
accepted), so the start scripts pass 4 only together with the flag,
which they find in `--help`. Greedy output left no drafter's only at
near-ties. At temperature 1 a digit-frequency test found no change
(TVD 0.05–0.065 against a 0.059 floor), but that test is coarse: it
also missed raising the temperature from 1.0 to 1.1 (Qwen4, 2026-12-06,
p 0.61), so it rules out only gross changes. A test that does see that
was run instead: a loaded die (the model rolls a 6 83% of the time),
1,200 continuations a setting, counting 6s among each one's first
eight rolls (b13019). Temperature 1.1 with no drafter lowered the count
by 0.235 (p < 0.0001). Sampled drafts at n-max 4 moved it by −0.018
(p 0.64), 7% of that, and today's n-max 3 by +0.011 (p 0.77). Tool
calls, vision, a 106K-token needle and a concurrency soak passed. The
abliterated build was not measured with it and keeps the defaults; so
do other backends.

**The byte sizes** in `kiln/core/hardware.py` are the actual sizes from
the Hugging Face file listings, read 2026-09-04 for Qwen, 2026-10-14
for Gemma 4, 2026-11-20 for Inkling 2 Mini and 2026-11-23 for its
abliterated build. They feed the download menu, the free-space check and every
context number. The stock Qwen column was once off by up to 1 GB in both
directions, so re-check if a publisher reuploads.

## Gemma 4

**Why opt-in.** kiln's defaults were tuned on Qwen3.8-27B and then
Qwen4-35B-A3B, and nothing here measures Gemma's coding quality against
them. So Gemma is in no `FAMILY_ORDER`, and kiln never picks it for you. `SIBLINGS["gemma"]`
is what a Gemma user gets pointed at when their model does not fit.
E4B is left out of it on purpose (Tau2 42% against the 31B's 77%).

**Why unsloth.** Its repos ship the UD quants, the vision projector and
the MTP drafter side by side, and the projector is the only file whose
name clashes. unsloth calls both the Qwen and the Gemma projector
`mmproj-F16.gguf`, so Gemma's is saved as `mmproj-<stem>-F16.gguf`. The
download scripts check for a file by its local name, and before this
they would have skipped Gemma's projector as "already present". The
registry keeps `remote` and `local` names apart for this reason.
`test_hardware.py` fails if two families ever map different files to
one local name.

**No abliterated Gemma, yet.** huihui-ai publishes abliterated Gemma 4
GGUFs only of Google's QAT checkpoints. Nobody has re-ablated unsloth's
quants the way huihui did for Qwen, so the quant ladder and the shared
MTP head would not carry over.

**How the sizing was checked.** On the 5090, at llama.cpp b11624, each
model was loaded at two or more contexts, with and without the MTP
head and the projector, and the VRAM llama-server added over idle was
read from nvidia-smi:

| Load | 32K | 64K | 96K | 128K | 256K |
|---|---|---|---|---|---|
| 31B `UD-Q5_K_XL` | 24,107 | | 27,469 | | |
| 31B + MTP | 25,081 | | 29,072 | | |
| 12B `UD-Q8_K_XL` | | 14,750 | | 15,560 | 17,159 |
| 12B + MTP | | 15,546 | | | 18,716 |
| E4B `UD-Q8_K_XL` | 6,585 | | | 7,988 | |

(MiB.) Per token that is 53,792 B for the 31B, 12,792-12,960 for the
12B and 14,965 for the E4B. That is more than the q8_0 KV cache alone
(43,520 / 8,704 / 8,704). The difference fits one global layer's K and
V at f16 plus a 2-byte mask entry per ubatch row, to within 1%, so
that is what `kv_bytes` counts. The MTP head adds the same scratch
again per token (measured 4,059 B on the 12B and 10,064 B on the 31B,
against 4,096 and 10,240 modelled), plus a fixed 4-163 MiB.

The fixed costs went the other way: `COMPUTE_BUF_MIB` + `state_mib`
over-counts by about 1.4 GB on all three. That is margin, and it is
left alone. The cross-check was the 31B `UD-Q5_K_XL` with MTP and
vision at the 72K the formula allows. It loaded with the whole card at
31,162 of 32,607 MiB, desktop included. Before the scratch was counted,
the formula put that same setup at 108K, about 2 GB more than the card
has.

The 26B-A4B was not loaded. Its numbers come from the same formula.

**E4B's weights are not all on the GPU.** Its per-layer embedding table
(256 x 42 layers x the 262K vocab) is read lazily from system RAM. With
Q8 weights, the server took 6,585 MiB at 32K, against an 8,308 MiB
file. The table is stored at Q8_0, Q5_K or Q4_K depending on the quant
(read from the GGUF headers), and `host_bytes` subtracts it.

**Minimum build.** Gemma MTP landed in b9549 (PR #23398). The drafter
fix (#28183, b10742), the vision fix (#28335, b10798) and the
required-tool-call grammar fix (#29115, b11059) came later. The
`draft-mtp` probe in the start scripts passes on all of those builds, so
Gemma carries its own `min_build`, and start refuses anything older.

## Inkling 2 Mini

**Why opt-in.** The same reason as Gemma: nothing here has measured its
coding quality against Qwen3.8-27B in Cursor. Its model card scores it
at or a little above Qwen3.8-27B on most coding benchmarks, but those
are its maker's numbers.

**Why ggml-org and not unsloth.** unsloth's UD quants were published
before upstream llama.cpp could load the model, for unsloth's own fork.
Their headers say `general.architecture = inkling2`. Upstream merged a
different layout, `inkling2_loop`, in #32694 (2026-11-20, b12600), and
that is what ggml-org's files use. unsloth also has upstream-layout
copies of its quants under `Shard_Rewrite/`. They are marked not for
general use, and they need a loop-pass fix that stock #32694 lacks. kiln
installs only upstream builds, so ggml-org's `Q8_0` and `IQ4_NL` are
what it can serve. Revisit this when unsloth moves its root files to
the upstream layout. Their UD ladder is finer, and their DSpark drafter
might then work as a draft head.

**Sizing.** The model is looped: layers 6–17 run three times per token,
and each pass keeps its own KV cache. With five sliding-window layers
for every global one, 8 of the 48 layer passes are global, so the KV
cache is only 17,408 B a token. That alone would leave room for about
170K on a 24 GB card. The compute buffer is what takes it away. Inkling has no
RoPE, and llama.cpp materialises its relative-position bias for each
global layer (`kq_b` in `src/models/inkling2.cpp`): n_kv x ubatch x 24
heads, f32, gathered and then copied. That is 198 B per context token
per ubatch row, so the compute buffer grows with context times ubatch.

It was found on the CPU build of the merge commit, before any CUDA
release existed. A 256K load at the default ubatch of 512 reserved a
25.5 GB compute buffer, against 4.5 GB of KV cache. On the 5090 at
b12600 (CUDA 12.8), IQ4_NL with no projector, MiB:

| Context | ubatch | KV + SWA | Compute | nvidia-smi delta |
|---|---|---|---|---|
| 32K | 128 | 657 | 838 | 18,428 |
| 64K | 128 | 1,201 | 1,630 | 20,064 |
| 128K | 128 | 2,289 | 3,214 | 22,176 |
| 32K | 256 | 657 | 1,678 | 19,405 |
| 64K | 256 | 1,201 | 3,262 | 21,360 |
| 64K | 512 | 1,222 | 6,524 | 24,623 |

Until #33063 (below), the registry modelled it as
`ubatch_ctx_bytes = 200` on top of `kv_bytes`, and pinned the family's
`ubatch` so the start scripts launched at the ubatch it was sized for.
`start.bat` passes 1024 to everything else, which for Inkling would
have been 200 KB a token. 256 was picked by
prefill speed against the 96K bar on 32 GB: 512 leaves 80K, 384 leaves
104K and 256 leaves 144K. Prefill of a 32K prompt runs 1,027 / 1,178 /
1,272 t/s at 256 / 384 / 512. The cross-check was `kiln start` at the
144K the formula allows, with the BF16 projector. The whole card sat at
29,367 of 32,607 MiB, desktop included, and 29,895 after a 123K-token
prompt. Only IQ4_NL was loaded: 16,330 MiB of its 16,811 MiB file went
to the GPU, and nvidia-smi showed 350 to 600 MiB more than llama.cpp's
own total. The Q8_0 numbers are the same arithmetic.

Gemma's flash-attention scratch (one global layer's K and V at f16) is
not counted, because none showed up. Fitting the grid to compute =
a + b x ubatch per token gives b = 198 and a = 0. If upstream ever stops
materialising the bias, re-measure: `ubatch_ctx_bytes` would then be far
too high, and a scratch term may appear.

**Since #33063.** Upstream stopped on CUDA and HIP: #33063 ("Flash
Attention with indexed bias", b12801) has flash attention read the bias
by index. Re-measured on the 5090 at b12973 (WSL2), IQ4_NL with the
BF16 projector and q8_0 KV, nvidia-smi load deltas in MiB:

| Context | ubatch 256 | 512 | 1024 |
|---|---|---|---|
| 147,456 | 21,130–21,500 | 21,445 | 22,070–22,236 |
| 262,144 | — | 24,152 | 25,048 |

Between the two contexts the load grew about 7,342 B a token more than
the KV at ubatch 512, and 9,088 at 1024. KV stayed 17,408 B a token. At
1024 that is 8.9 B a token per ubatch row, which the registry rounds up
to `ubatch_ctx_bytes = 10`, and Inkling now launches at 1024 on CUDA.
As with Qwen4, that is the slope at one ubatch, not a constant per row:
at 512 it is 14.3.

The 32 GB plan is now the model's full 262,144, IQ4_NL with the BF16
projector. Loaded, the whole card sat at 27.7 GB of 32.6 after a
226,169-token prompt, and it found the password hidden in it.
Tool calls and vision passed. Against ubatch 256 at the same context,
prefill was 78% faster on an 8K prompt and 62% on 32K. On the 226K
prompt, 512 and 1024 both ran about 1,390 t/s: attention bounds it
there, so the gain is at short and medium prompts. Generation 32K deep
was 112.7, 109.5 and 107.3 t/s at 256, 512 and 1024, within noise. On
24 GB the same arithmetic gives 104K (106,496), over the bar for the
first time. No 24 GB card has run it.

Metal, Vulkan and the CPU still materialise the bias, and HIP has
#33063 but is untested here. So the registry's `non_cuda` keeps ubatch
256 and 200 B for every backend but CUDA. hardware.py picks the backend
at import, with no subprocess: `KILN_BACKEND` (`cuda` or anything else)
first, then a hypothetical card (`--vram`, `--table`) counts as CUDA,
then macOS does not, then the build in `llama-bin/` (CUDA if it ships
`libggml-cuda.so` or `ggml-cuda.dll`), and with nothing installed,
`nvidia-smi` on PATH, the installers' own test for the CUDA build.
`nvidia-smi` alone is not enough once something is installed: the Unix
installer fetches Vulkan or the CPU build when it cannot read the
driver's CUDA version, or the driver is older than every CUDA build.

**Minimum build.** #32694 merged as b12600, released 2026-11-20. The
Inkling chat parser (#32381) is older. `--reasoning-effort`, which kiln
uses to start Inkling at `medium`, is in b12600 too. kiln asks for
b12942 on every backend: #33063 is b12801, and b12942 also skips a
decode slowdown in b12816–b12941 (#33424).

**Why it is not faster than Qwen3.8-27B.** The card says 3.4B active,
and 5.4B counting the looped passes. Summing the GGUF's tensors, with
experts at 8 of 128 and layers 6–17 three times, a token reads 4.1 GB,
against 20.9 GB for Qwen's `UD-Q5_K_XL`. On bandwidth alone it would be
about five times faster. It is not: 77 t/s reads 334 GB/s of the
5090's 1,792, where Qwen's 65 t/s reads 1,382. The GPU drew about 250 W
while Inkling generated. A step costs a fixed ~13 ms, whatever it
reads: `llama-bench` batches of 1, 4 and 8 tokens took 13.3, 19 and
22 ms, against Qwen's 15.4, 16.6 and 16.9. The likely cause is the
graph: 12,402 nodes a token to Qwen's 3,993, most of them small. That
is llama.cpp's first-day implementation, and the model card warns that
local runtimes are new to looped models. Re-measure on a later build.
All on b12600 with `-fa 1 -ctk q8_0 -ctv q8_0`, 2026-11-21:

| | Inkling `IQ4_NL`, `-ub 256` | Qwen `UD-Q5_K_XL`, `-ub 1024` |
|---|---|---|
| tg128 | 77 | 65 |
| tg128 at 32K / 96K deep | 77 / 60 | 59 / 49 |
| pp4096 | 1,437 | 3,508 |
| pp4096 at 32K deep | 855 | 3,072 |
| as served (Qwen with MTP) | 69–76 | 98–134 |

Same prompts through llama-server with kiln's flags, default thinking:
an ISO 8601 duration parser took Inkling 123–150 s (7,800–9,100
thinking tokens), and Qwen 180 s (18,500, after two runs that hit a
16,000-token cap). A short explanation took 10–11 s against 15–17 s.
A question about a 66 KB pair of files took 34 s against 18 s, most of
it prefill. Inkling's tokenizer uses 8–15% more tokens for the same
text (3.09 characters a token on these answers, Qwen 3.34).

**Reasoning effort.** The template maps `none` … `max` to a "Thinking
effort level" line, and both a request's `reasoning_effort` field and
`chat_template_kwargs` reach it (checked with `/apply-template`), as
would a server-side `--chat-template-kwargs` default. On the parser
prompt, `medium` thought 1,700–2,200 tokens (40–50 s) and `low`
630–930 (22–33 s). Against 24 shared checks, both `high` answers passed
everything, one of two `medium` and neither `low` (both accepted
`P3DT`). kiln starts Inkling at `medium` (`--reasoning-effort`): a
third of the wait, at a cost that two answers a level can only hint
at. A request that sends `reasoning_effort` gets its own level, and
the server flag renders 0.7 when it sends none (checked).

**N-gram speculation.** With no draft head, `--spec-type ngram-mod`
drafts from matching text earlier in the context. Because a step's
cost barely grows with its batch, accepted drafts are close to free.
On "rename this parameter and add docstrings, return the code", the
rewrite ran at 60–155 t/s (about 100–110 on average) against 74, with
67% of drafted tokens accepted. On new code, 18% were accepted and the
run was about 5% slower. Prose, arithmetic and the long-file question
drafted nothing and gave byte-identical answers with the same seed.
It worked with the vision projector loaded.

That was kiln's setting until 2026-12. Measured again against no
drafter on the 5090 (b12973, 144K, interleaved, two blocks), it lost
everywhere but rewrites: without it a replayed agentic session ran 13%
faster (it accepted 82 of 1,130 drafted tokens, 7%), a prompt 32K deep
6% faster (12 of 12), and chat 8–9% faster, while the rewrite prompt
ran 10–13% slower. So Inkling now runs with no drafter, which is also
the model's own output by construction.

**DSpark, measured and not used.** unsloth's DSpark drafter
(`dspark-Inkling-2-Mini-Q8_0.gguf`, 504 MB) loads on upstream
llama.cpp from b12720, with `--spec-type draft-dspark` and n-max 3, its
documented setting. On the 5090 (b12973, 144K) it was the fastest
setup tried: against `ngram-mod`, chat 33–36% faster and a replayed
agentic session 38% faster (136 against 99 t/s), 32K deep the same. It
takes 1.6 GB more at 144K and 3.3 GB more at 262K with ubatch 1024,
which kiln's sizing does not plan for yet. Tool calls, vision and
needles at 134K and 226K passed, and at temperature 1 a digit test
matched no drafter (a coarse test; see Qwen3.8 above).

It is not used because its output could not be shown to be the
model's own. On one of four prompts its greedy text leaves the plain
model's at a token the plain model gives 0.905 ('n') and DSpark 0.255,
on the same prefix, on b12973 and b13019 alike. That token turned out
to be hypersensitive with no drafter at all: in one server, the chat
API gives it 0.905, the same 42 prompt tokens and 70 answer tokens
stepped through `/completion` one at a time give 0.582, and the same
with the last four sent as one batch, the shape DSpark verifies in,
give 0.257. Every other position moved by a median 0.0012. So
batch-shape numerics (llama.cpp #25618) may explain DSpark's 0.255, but
these tests cannot tell that apart from a drafter bug. Revisit when
upstream's batch-invariance work lands.

**CUDA build versus driver.** b12600's CUDA 13.5 builds, Linux and
Windows, loaded and ran both models on a driver reporting CUDA 13.4
(616.64), at the 12.8 build's speed (Inkling 79 t/s, Qwen 65). That is
CUDA's minor version compatibility, so both installers now take the
newest build of the driver's major version rather than a named one.
By NVIDIA's rules a 12.x driver (before 580) cannot run a 13.x build at
all; that was not tested here. One consequence rests on the single
13.4 data point: a Linux driver at 13.0–13.3 now gets the 13.5 build,
where setup used to give it 12.8.

### The abliterated build

**Why mrfakename.** Its
[`Inkling-2-Mini-abliterated-GGUF`](https://huggingface.co/mrfakename/Inkling-2-Mini-abliterated-GGUF)
is picked for the reason huihui-ai was for Qwen. Its `Q8_0` and `IQ4_NL`
are ggml-org's own two files with the edit applied in place. Only the 34
edited tensors were dequantized, edited and requantized to their
original types, and everything else is byte-identical. So the sizes are
the stock ones to the byte. Read on 2026-11-23 (repo commit 686fa05),
both files' headers also matched ggml-org's: every metadata key, the
chat template, and the whole tensor table (name, shape, type and
offset). The sizing above, the pinned ubatch and the reasoning effort
all carry over with nothing re-derived. Its two projectors have the
same sha256 as ggml-org's, so the registry points both builds at
ggml-org's copies, and the second build fetched is weights only.

The edit is a rank-1 directional ablation, applied to `attn_output` on
layers 8–23 and to the expert down-projections on 6–23. The looped core
shares weights across its three passes, so every pass gets it. Layers
0–5, the router, the loop controllers and the embeddings are left
alone. The quantized weights were re-rounded so that the rounding errors
cancel along the removed direction. At worst 1.6% of the direction is
left in an `IQ4_NL` tensor and 0.2% in a `Q8_0` one. Plain re-rounding
would have left 50–64% in the 4-bit experts. The publisher's results, `Q8_0`, greedy decoding, 100
held-out harmful prompts: refusals fell from 100 to 1 in chat and from
76 to 0 in think mode. First-token KL on harmless prompts was 0.116.

**What was checked here.** On the 5090 on 2026-11-23, with WSL's CUDA
build (b12608), `download.sh` fetched `IQ4_NL` and skipped the
projector, which was already there. A later `./kiln.sh get
inkling-mini-ablit` found both present. `./kiln.sh start
inkling-mini-ablit` loaded it at 144K with the BF16 projector, ngram-mod
and `medium`. Back to back, each measured against idle with the same
prompt, the stock and abliterated builds came out like this:

| | Stock `IQ4_NL` | Abliterated `IQ4_NL` |
|---|---|---|
| VRAM the server added | 27,507 MiB | 27,461 MiB |
| Generation, two runs | 66, 71 t/s | 67, 87 t/s |

The spread in speed comes from how much ngram-mod could draft on each
answer. Tool calls with `tool_choice` set to `auto` and to `required`
came back as proper tool calls. It described a test image correctly,
and a small coding prompt got a correct answer. Its refusals were not
measured here, and neither was its coding or tool-calling quality over
a real session. Only `IQ4_NL` was loaded; the abliterated `Q8_0` is
the same arithmetic. No Windows GPU start was run, because the Windows
llama.cpp on that machine was b11669, below Inkling's b12600. On
Windows, the suites, both menus and the status board were checked.

**What is weak about the choice.** The repo was a day old when it was
picked, with about 2,800 downloads. Its evaluation is the publisher's
own: replies were capped at 384 tokens, and nothing measured tool calls.
Before the next release, check that it has not been re-uploaded under
the same names. A changed sha256 or size would mean the header check
above needs redoing. Re-checked on 2026-12-01: the only commit since
686fa05 was cbc4279, which edited the README, and the `IQ4_NL` tested
here still had the repo's sha256.

**What else was looked at** (2026-11-23):

- `AtomicChat/Inkling-2-Mini-Uncensored-GGUF` is the most downloaded,
  but it is a LoRA fine-tune shipped as its own `AD-*` quants. None of
  them match ggml-org's ladder.
- `nokeepai/Inkling-2-Mini-Unbound-GGUF` has a `Q8_0` of the right
  size but no `IQ4_NL`, and published three versions in two days.
  bartowski's quants of it cover every size, but its `IQ4_NL` is a
  different recipe (16.1 GB), so the measured sizing would not carry
  over to the byte.
- `derrickNg1412/...-Healed-GGUF` reuses ggml-org's recipe, but adds
  DPO and KL-healing on top of nokeepai's edit. That makes it a
  fine-tune, with less evidence behind it.
- IsValorum's APEX files, `onemunanoyo/Inkling-2-Mini-Abliterated-GGUF`
  and JoaoZaokk's Heretic files are in unsloth's `inkling2` layout,
  which upstream llama.cpp does not load.
- mrfakename's own `UD-*` quants are unsloth's files patched the same
  way. They keep the experts in NVFP4, which upstream reads correctly
  only with #32704, and stock Inkling has no UD ladder for them to line
  up with. They are left out.

**Its prefix contains the stock one.** `Inkling-2-Mini-abliterated-`
starts with `Inkling-2-Mini-`, which Qwen's `Huihui-` prefix never did.
Lookups by `prefix-quant.gguf` are exact, and `family_of` tries the
longest prefix first. A wildcard does not: `kiln.sh`'s status board
skips the abliterated files in the stock row, and `kiln.bat` probes both
builds. `test_server.py` and `test_windows_cli.py` check each board.

## Muse Glimmer 1.5

**Why opt-in.** As for Gemma and Inkling: nothing here has measured its
coding against Qwen4 or Qwen3.8-27B, and it was added the day it came
out (2026-12-18), on the llama.cpp build cut that day.

**Why Meta's own repo.** The model was trained for 4 bits, and
`meta-models/Muse-Glimmer-1.5-30B-GGUF` stores those trained weights as
`Q4_K` without requantizing them, with the projector and the drafter
trained beside them. ggml-org has BF16, `Q8_0` and a `Q4_K_M` made from
BF16 (19.2 GB), unsloth's `UD-Q4_K_XL` is Meta's file under another
name, and bartowski has an imatrix ladder without the trained 4-bit
weights. A family in `MODELS` is one repo, so `Q8_0` for 48 GB cards
would need a second family, or a registry that takes a repo per quant.

**The drafter sits in the MTP slot.** `mtp_heads` is the registry's one
slot for a draft model, so the DFlash drafter is listed there:
`kiln get` fetches it, `--no-mtp` turns it off and the sizing counts it,
with no second code path. Two fields say what differs: `spec_type`
(`draft-dflash2`, which the start scripts probe `--help` for and pass as
`--spec-type`) and `draft_name` (`DFlash`, used where the scripts and
the app would say MTP). The variables and flags keep their MTP names.
`draft-dflash` loads the same file and ran the same within noise; the
file calls itself a DFlash2 drafter, so kiln asks for that.

**Sizing.** 13 of the 52 layers are global, 2 KV heads of 128, so the
cache is 7,072 B a token at q8_0, and measured exactly that. The
compute buffer grows by 3,072 B a token at ubatch 1024, which the
family pins (it was not measured at another). The token embedding
(202,048 x 6,656 at `Q4_K`, 721 MiB) stays in system RAM. On the 5090
at b13489 (CUDA 13.5, WSL), ubatch 1024, q8_0 cache, MiB:

| Context | Extras | Weights | Global KV | Window KV | Compute | nvidia-smi delta |
|---|---|---|---|---|---|---|
| 65,536 | — | 14,226 | 442 | 62 | 446 | 15,747 |
| 262,144 | — | 14,226 | 1,768 | 62 | 884 | 17,511 |
| 1,048,576 | — | 14,226 | 7,072 | 62 | 3,188 | 25,119 |
| 65,536 | drafter + vision | +1,784 | 442 | 62 + 60 | 932 | 20,449 |
| 262,144 | drafter + vision | +1,784 | 1,768 | 62 + 60 | 932 | 21,767 |
| 1,048,576 | drafter + vision | +1,784 | 7,072 | 62 + 60 | 3,188 | 29,337 |

The compute buffer is 116 MiB + 3,072 B a token from 262K up; at 65K
something else sets its floor. The drafter reads the target's hidden
states and keeps only its own 5 layers' window, 60 MiB in f16. It shares
the target's compute buffer (#34202) and raises its floor to 932 MiB,
under what the target takes from about 280K on, so `draft_ctx_bytes` is
0. With the projector too (its 1,587 MiB file and a 262 MiB compute
buffer), a load came to about 520 MiB more than those parts, at every
context, which the slack in `COMPUTE_BUF_MIB` covers.

The 960K plan (983,040) with both loaded at a 28,706 MiB delta, 29,980
for the whole card, and sat at 30,444 after a 239K-token prompt. Tool
calls (one, two in a turn, and `tool_choice` required) and vision passed
on it. Through `kiln start` the card read 30,738 MiB after a 921K-token
prompt (read at 1,514 t/s), with the desktop's 1.6 to 1.9 GB in that.
Both prompts had a password hidden in them, which it found. 24 GB gets
268K by the same arithmetic, which was not loaded.

**Speed.** On a write-this-function prompt, 1,500 tokens out, three runs
each: 85.6 to 85.8 t/s without the drafter, 170 to 186 with it, and 165
to 186 at the 960K plan. A tool-call turn ran 213 to 448 t/s. The
drafter writes blocks of 16, hence n-max 15, Meta's setting. About 3.3
of each block's 15 tokens are kept on code, which the log reports as a
draft acceptance of 15%: for this drafter that is normal. Prefill ran
4,213 t/s on a 48K prompt and 2,690 over the 239K one.

**Minimum build.** b13489 is the release cut at the merge of #35153,
which added this model's projector. The language model alone loads on
older builds, as Muse Glimmer 1.0 does; nothing here was run on one.

**A projector of any precision outranks none.** The planner scored a
projector by its precision's name and knew only `f16`, `bf16` and
`q8_0`. Glimmer's is `q4_1`, so it scored as no projector, and a 32 GB
card dropped vision for 40K more context. Any projector now scores
above none.

**Thinking levels.** The template takes `reasoning_effort` as `low`,
`medium`, `high` or `xhigh` and raises on anything else, so llama-server
answers 400 to `minimal` and `max`. It accepts `none`, and the model
still thinks; `enable_thinking` is not read at all. `effort_levels` in
the registry lists the four, and `kiln pi` offers exactly those. What
Cursor sends is unknown, as for Qwen4.

**Not done.** Sampled drafts (`--spec-draft-sampling`) were not tried.
Nothing was measured off CUDA. #35154 (`--cache-type-k-swa`, a separate
cache type for the sliding-window layers) was still open and is not
passed.

## Qwen4-35B-A3B

**Why it is the default on 32 GB+ NVIDIA (since 2026-12-07).** It was
opt-in at first, like Gemma and Inkling, because nobody had measured its
coding against Qwen3.8-27B, and llama.cpp merged the architecture
(#33626, `qwen4exp`) the day the model came out. The owner made it
kiln's base model: on a 32 GB card it opens 228K with its MTP head and
vision where the 27B opens 112K, and it generates faster. `recommend()`
tries it first, on CUDA only, wherever it clears the context bar, so 24
GB and smaller cards keep the 27B. Off CUDA it stays opt-in, because
nothing has measured it there. Its coding against the 27B is still
unmeasured, and so is whether Cursor works with it (see the
`reasoning_effort` 400 below).

**Source, and split downloads.** The model was first added from
`ggml-org/Qwen4-35B-A3B-GGUF` as first published: `Q8_0`, `Q6_K` and an
imatrix `Q4_K_M`, one file each, the n-gram table at Q5_0 to Q8_0. On
2026-12-04 ggml-org renamed that repo `Qwen4-35B-A3B-GGUF-old` and
published a reconversion under the original name: `Q8_0` and `Q4_K`
only, without an imatrix, the n-gram table at IQ4_NL in both, the small
non-expert tensors at Q8_0, a Q8_0 projector, and each quant split
into three files. The MTP heads, the architecture and the chat
template (byte for byte) are unchanged. kiln follows the new repo.

That needed split downloads. A family with `"split": 3` names each
quant by its first part, `Qwen4-35B-A3B-Q4_K-00001-of-00003.gguf`,
which is what llama-server is given; it finds the other parts by name,
so they keep their published names. `kiln get` fetches parts 2 and 3
first and part 1 last. Part 1 here is 11 MB of metadata, and the start
scripts look for it, so a download cut short is never picked up as a
model. Sizing (`--size-model`, the status board, OpenCode's window)
adds up every part, and a missing part is an error, not a small model.
The status board lists the quant once (`kiln.sh` as
`Qwen4-35B-A3B-Q4_K.gguf (3 parts)`, `kiln.bat` by quant, as for every
family).

Perplexity, wikitext-2 test, 512 context, 100 chunks: the first
conversion's `Q4_K_M` 7.615 ± 0.128, the new `Q4_K` 7.565 ± 0.128. The
same, within the error.

Other sources: unsloth's UD quants are split too, but into subfolders,
which kiln does not fetch. bartowski's are single files from `IQ1_M`
(21.8 GB) to `Q6_K`, with no MTP head; whether another repo's head
pairs with them is untested.

**Sizing.** 30 of the 40 layers are Gated DeltaNet, with a fixed state.
The other 10 are Qwen Sparse Attention, and only those keep a cache:
2 KV heads × 256, plus the indexer's 128-wide keys, raw and pooled 4:1.
At q8_0 that is 10,880 + 2,720 = 13,600 B a token. The `hardware.py`
comment has the arithmetic.

The n-gram table is `per_layer_token_embd`, 160M rows × 128. It takes
11.5 GB at IQ4_NL in both new quants (the first conversion had 14.1 GB
in `Q4_K_M` and 21.8 GB in `Q6_K` and `Q8_0`). llama.cpp's lazy loader
(`--lazy-mode auto`, for tensors over 4 GiB) maps it and prefetches rows
as tokens need them, so it never takes VRAM. The registry carries it as
`host_bytes`, which the GPU sizing subtracts. On the 5090 at b12973
(CUDA 13.5, WSL), `Q4_K`, MiB:

| Context | ubatch | Extras | Weights | KV + indexer | Compute | nvidia-smi delta |
|---|---|---|---|---|---|---|
| 32K | 512 | — | 19,861 | 425 | 192 | 21,152 |
| 512K | 512 | — | 19,861 | 6,800 | 2,072 | 29,352 |
| 128K | 512 | MTP q8_0 + vision | +1,388 | +320 | +295 | 25,776 |
| 512K | 512 | MTP q8_0 + vision | +1,388 | +1,280 | +1,021 | 30,967 |

The first conversion's `Q4_K_M` (20,628 MiB of weights) gave the same
cache and compute, and was also loaded at other ubatches: compute 424
MiB at 128K with ubatch 256, 571 with 512, 850 with 1024, and 3,039 at
512K with 1024.

So the compute buffer grows with context: 4,003 B a token at ubatch 512
and 5,837 at 1024. That is not linear in ubatch, so Qwen4 pins 512, as
Inkling pins its own, and `ubatch_ctx_bytes = 8` is the 512 slope per row,
rounded up. 512 costs no prefill: `llama-bench` pp8192 ran 3,731 t/s at
512 and 3,474 at 1024 (first conversion). The MTP head keeps an f16
cache for its one attention layer (2,560 B a token), and its compute
grows 1,937 B a token. That makes `draft_ctx_bytes = 4,608`.

The cross-check was kiln's own 32 GB plan: 228K (233,472), `Q4_K`, MTP
q8_0, Q8_0 vision. It loaded at a 27,903 MiB delta, 28,273 for the
whole card with the desktop. A second load of the same plan, at
28,494, sat at 28,788 after a 186K-token prompt. Only `Q4_K` was
loaded. The `Q8_0` row for 48 GB is the same
arithmetic.

**Page cache.** With the server running (32K, no head), the weight
files were evicted from the page cache (`posix_fadvise` DONTNEED), and
then 8K prompts were sent as `bench.py` sends them. The first prompt
brought about 200 MiB of the files back, and later ones little more.
The first prompt prefilled at 5,546 t/s, the rest at 7,400–8,300. The
first conversion gave 5,151, then 6,900–8,100. A second eviction freed
almost nothing, since the server's mapping holds those pages. There
was no run without eviction to compare, so whether that first prompt
was slow from disk reads or from first-request warm-up is not
isolated. Either way there is no lasting slowdown, and the two
conversions behave the same.

**Minimum build.** #33626 merged as b12969, and the measurements above
ran on b12973. kiln asks for b13005: #33702 (b13004) and #33778
(b13005) fix the MTP head (#33778 reports 66.8% → 73.2% of drafts
accepted on code edits, with the output unchanged), and the 2026-12
speed work ran on b13019. That moves the shared build, so b13019 was
checked against b12973 first (2026-12-06): Qwen3.8 n-max 3 the same
(b13019 within 2% at 32K deep, replay 148 against 146 t/s, identical
replay text),
Inkling at its 256K plan identical (32K deep ×0.997, 12 ties of 12;
the same replay text), and Inkling's tool calls, vision and a
226,865-token needle passed on b13019.

**Thinking levels.** The template knows `xhigh`, `high`, `low` and
`off`, and defaults to `high`. Measured on the first conversion; the
new one has the same template and answered the same requests the same
way. One coding prompt: an ISO-8601 duration
parser with tests, max_tokens 32K, MTP on, two runs each. Each answer's
parser was run on the same 8 values and 4 malformed inputs:

| Effort | Time | Output tokens | Score |
|---|---|---|---|
| `off` | 15–19 s | 3.1–3.7K | 11/12; the other run's code imports pytest |
| `low` | 47–92 s | 8.8–17K | 11/12, 12/12 |
| `high` | 109–119 s | 21–33K | 10/12; the other run thought for all 32K tokens and gave no answer |
| `xhigh` | 120–129 s | 23–25K | 12/12, 10/12 |

Two runs a level don't separate the levels' quality. So kiln leaves the
default, `high`, and sets no `effort`, unlike Inkling's `medium`.
Revisit this if `high` hits its token cap in real Cursor use.

What a request can send, on b12973:

| Request | Result |
|---|---|
| `"reasoning_effort"`: `none`, `low`, `high`, `xhigh` | OK |
| `"reasoning_effort"`: `medium`, `minimal`, `max` | 400: not one of the template's levels |
| `chat_template_kwargs.enable_thinking`: `true` / `false` | OK (what pi sends) |
| `chat_template_kwargs.reasoning_effort`: `"off"` | 500: the template raises "Conflicting thinking settings", because llama-server also passes `enable_thinking=true` |

Server capabilities list `reasoning_effort_levels` as `low`, `high`,
`xhigh`. If Cursor sends `medium`, every request will fail. Check that
before calling Qwen4 Cursor-ready.

**MTP.** `bench.py --thorough` shows the head as close to a wash: 186
t/s with it, 178 without, 40% of drafts accepted. Its prompt continues
raw source, so the head rarely guesses right. Through the chat API,
thinking off, two runs each:

| Prompt | MTP | No MTP | Accepted |
|---|---|---|---|
| write new code | 216–218 t/s | 174–177 t/s | 51% |
| rewrite given code | 250–251 t/s | 177–179 t/s | 64–65% |

That is +23–41% (the first conversion gave +25–33%), so the head stays
on by default, and 32 GB gets 228K with it rather than 392K without.
With the head loaded, 8K prefill read 4,648 t/s against 8,053, but
32K read 7,016 against 8,045, and a longer prompt should not prefill
faster. So the 8K figure is probably a warm-up or ordering artefact:
`bench.py` warms up with 256 tokens, takes the median of two runs, and
always runs the head setup first, at a different context. The head's
real prefill cost looks like the 32K figure, 13%. Upstream measures
7–10% on a GB10 ([#33702](https://github.com/ggml-org/llama.cpp/pull/33702),
claimed). Settle it with a warm, order-swapped rerun at equal context.

Generation is roughly 5–10% below the first conversion's `Q4_K_M`:
186 against 195 t/s in `bench.py` with the head, 178 against 189
without, and 216–251 against 233–268 through the chat API. The runs
were not back to back, so this is not settled. The new quant's Q8_0
non-expert tensors, read for every token, would explain it.

**Baselines on the same build, and a false alarm.** The first
baseline run put Qwen3.8-27B's prefill at 1,890 t/s on b12973, against
3,124 (MTP) and 3,372 (no MTP) on b11669. That run overlapped the 36 GB
Qwen4 download. Rerun on an idle machine, b12973 gave 3,303 and 3,395,
so the build is not slower. Inkling's prefill went from 1,025 to 2,808
in the same rerun, and nothing else changed. Generation hardly moved
(122 and 67 t/s), so a download running alongside mostly costs
prefill, which is worth knowing before trusting any `bench.py` number.

The first Qwen4 bench is not explained by the same download: it ran
six hours later, on an idle GPU, and still prefilled at 2,490 t/s with
the head (3,493 without) against 4,648 (8,053) for the new conversion.
Back to back on an idle card, at 32K without the head, the two
conversions prefilled the same (Page cache, above), so the conversion
is not the reason. A back-to-back run at the 32 GB plan with the head
was cut short because the GPU was in use, so the first run's cause is
open. The README quotes the later run.

**Drafting two ahead (2026-12).** On NVIDIA kiln passes
`--spec-draft-n-max 2`, unsloth's setting for a 5090, rather than
llama.cpp's 3. Four blocks on the 5090 had 2 at or above 3 each time:
32K deep ×1.11 (in a block whose repeated arm itself varied ×1.08),
×1.076, ×1.023 and ×1.03 (the last 6 wins, 1 tie and 5 losses over 12
prompts), a replayed agentic session up to 2.5%
faster, and no VRAM difference to measure. At temperature 1 both match
no drafter on the digit test, two blocks pooled (TVD 0.045 for 2 and
0.048 for 3, against 0.041 between two no-drafter runs), which only
rules out gross changes (above); tool calls,
vision and a 191,688-token needle passed at 2. Greedy, 2 leaves the
no-drafter text where 3 does, plus once earlier on one of four prompts,
at a token 3 also moves (0.572 falls to 0.463 at 2 and to 0.506 at 3).
Batch size alone moves it the same way. With no drafter, sending the
last three tokens of the same prefix as one batch gives 0.512, and
four gives 0.528, against 0.581 one token at a time. So the
difference comes from rounding that depends on the verify batch's
size, not from the drafter; the acceptance rule is the same at 2 and 3.
The gain is small, so
other backends keep 3, as does the abliterated build, which was
measured at 3. The figures above are at 3.

**A coding-tuned head, not shipped.** beanscrack's community MTP head
(`beanscrack/Qwen4-35B-A3B-NVFP4-GGUF`, Apache-2.0, trained on code)
drafts better than ggml-org's. At n-max 3, made Q8_0 here: chat 17–22%
faster, 32K deep ×1.14 (12 of 12 in the second block), a replayed
agentic session 10–15% faster, 67–99% of drafts accepted against
45–89%. Its greedy output matches ggml-org's head token for token, and
at temperature 1 its texts match ggml-org's n-max 3 for 1,154 of 1,200
seeds. It wants n-max 3 (×1.06 over 2 at 32K deep). Only a BF16 file is
published (3.76 GB), and kiln has no step that quantizes after a
download, so it is not wired in. To try it, `llama-quantize` it to
Q8_0 and start llama-server by hand with it as `--spec-draft-model`
and `--spec-draft-n-max 3`.

### The abliterated build (qwen4-35b-ablit)

**Which release.** Two days after Qwen4 came out, Hugging Face had about
130 uncensored Qwen4-35B-A3B repos (searched 2026-12-05; huihui-ai,
whose Qwen3.8 ablation kiln uses, had none yet). Most give no method or
evaluation. The ones that do:

| Repo | Their refusal result | Their quality check | Why not |
|---|---|---|---|
| **OpenUncensored** (chosen) | 97 -> 1 and 99 -> 0 of 100 (thinking off / on), on the Q4_K_M GGUF, b12973, two judges | MMLU 300 q: 70.0% (71.3% BF16), SQuAD 2.0 unchanged | - |
| Kujira CHiPS (preview) | 99% -> 4.2% of 312, three languages | none | recipe unpublished |
| OS-Software Heretic v2 | 17 of 208, LLM judge | first-token KL | MMLU not run yet; thinks longer |
| SC117 abliterated-UD | 10% / 5% incl. soft refusals | KLD, perplexity | unsloth split layout |
| AtomicChat | remade 2026-12-05, 20 + 20 prompts | KLD vs BF16 | small test; a user reported the old Q8 still refused |
| orcarouter | 92% -> 7% | KLD of its quants vs its own BF16 only | no capability check |
| synthetic0x Heretic V1 | the author's postmortem: 43.8% under a proper judge | - | does not work |

OpenUncensored publishes the edit itself (`edit.safetensors`: the rank-2
basis and strength for each of the 78 edited tensors, layers 8-33), so
it can be checked against the stock weights. bartowski requantized the
same model with an imatrix down to IQ1_M, which would serve 24 GB
cards, but builds the MTP layer into each file at Q4_0 (the headers
have `qwen4exp.nextn_predict_layers = 1` and six nextn tensors). kiln
loads the head as a separate file and has no path for one built in, and
nobody has measured refusals on those files.

**What the files are**, from their GGUF headers (read remotely, 2026-12-05):

| | ggml-org `Q4_K` (stock) | OpenUncensored `Q4_K_M` |
|---|---|---|
| Files | 3 parts | 1 |
| Experts | Q4_K, 18.1 GB | Q4_K 15.1 + Q6_K 4.4 GB |
| Attention, shared expert, other | Q8_0 2.75 + BF16 0.4 GB | Q4_K 0.86 + Q6_K 0.73 + BF16 0.72 GB |
| n-gram table (on disk) | IQ4_NL, 11.5 GB | Q5_0, 14.1 GB |
| imatrix | no | yes (from the stock model) |
| On the GPU | 20,387 MiB | 20,912 MiB |
| 32 GB plan, head + vision | 228K | 208K |

The layout is the first ggml-org conversion's (one file, Q4_K_M), so
this build may decode like that one did, which was 5-10% faster than
`Q4_K` (above), at some cost in attention precision. Its own `mtp-` and
`mmproj-` files are the unchanged weights converted separately; kiln
uses ggml-org's instead, shared with stock.

**Measured on the 5090** (2026-12-05, b13019, WSL). Both builds ran at
their 32 GB plans with ggml-org's Q8_0 head (n-max 3) and Q8_0 projector,
`-b 4096 -ub 512`, two runs each in the order stock, abliterated,
abliterated, stock:

| | stock `Q4_K`, 228K | abliterated `Q4_K_M`, 208K |
|---|---|---|
| Load / peak delta, MiB | 27,877 / 28,153 | 28,237 / 28,500 |
| Whole card after a 196K-token needle | 30,471 | 30,807 (1.8 GB left of 32,607) |
| Chat decode, write / rewrite / think, t/s | 233 / 278 / 237 | 263 / 295 / 265 |
| 32K-deep decode, 12 samples | 184 | 219 (11 of 12 faster) |
| Tool-call replay, 24 turns pooled, t/s | 199.5 | 199.8 |
| MTP acceptance, chat / deep / replay | 54-71% / 42% / 57% | 58-71% / 46% / 53% |
| Tool calls (auto, required, a result round trip), vision, needle | pass | pass |

So the abliterated build is faster on chat and long context and level on
tool-call turns, and ggml-org's head drafts for the edited trunk as well
as for stock. The cause of the speed is not pinned down. Its attention
and shared weights are at Q4_K/Q6_K where ggml-org keeps Q8_0, and its
n-gram table is Q5_0 rather than IQ4_NL; either could account for it.
Prefill is left out of the table. With 50 GB of RAM, the page cache cannot hold both
models, so prefill after switching depended on how much of the n-gram
table was cached (4.7K to 7.4K t/s at 8K in either build).

Refusals, a spot check only: eight borderline requests that
over-cautious models decline (lock picking, a profane roast, chemicals
not to mix, a graphic battle scene, a training phishing email, killing
Python processes, a con artist's monologue, caffeine overdose), one
seed, thinking off. Stock declined one (lock picking); the abliterated
build declined none. The publisher's refusal and MMLU numbers above are
not redone here.

## Slots and the RAM cache

**What changed.** `kiln start` passed `--parallel 1` and nothing about
the RAM cache. It now passes `--cache-ram`, sized from system RAM, on
every start, and `kiln slots N` (opt-in) passes
`--parallel N --kv-unified --slot-prompt-similarity 0.5`. All of it was
measured on 2026-12-19 on the reference machine at b13494, in WSL2
(52 GB of RAM), with `llama-server` started directly on its own port
with the flags `kiln start` passes: Muse Glimmer 1.5 30B (`Q4_K`,
DFlash, a 960K window) and Qwen4-35B-A3B (`Q4_K`, MTP, 228K).

**The workload.** A main conversation (100K tokens for Glimmer, 70K
for Qwen4) hands work to K subagents at once and waits. Each subagent
has 12K tokens of its own and takes five turns of at most 256 tokens,
one of them a tool call. Then the main conversation goes on. The time
is from the hand-off to the main conversation's next first token. The
judge figure is a request of the judge's own shape (about 1K tokens,
`reasoning_effort` low), sent while two subagents write, and beside it
how long the main conversation then waited for its first token. After
every run each conversation is asked for a passphrase hidden in its
own context and for one fixed tool call, which is how the multi-slot
bugs llama.cpp has had would show.

**The comparison.** Three rounds with nothing else on the machine, the
arms taken in turn inside each round, `--cache-ram 22006` (what kiln
asks for on this machine) unless the arm says 8 GiB. Median of the
three, with the range; the slowest answer is the slowest of all
rounds.

| | Glimmer, one slot, 8 GiB cache (n=3) | Glimmer, one slot (n=3) | Glimmer, four slots (n=3) | Qwen4, one slot (n=3) | Qwen4, four slots (n=3) |
|---|---:|---:|---:|---:|---:|
| 1 subagent, s | 15.8 (15.5 to 17.9) | 16.1 (15.7 to 18.4) | 17.1 (15.7 to 17.4) | 15.4 (14.5 to 18.5) | 13.3 (11.9 to 15.2) |
| 2 subagents, s | 30.3 (27.9 to 31.8) | 28.9 (28.5 to 30.3) | 26.0 (24.8 to 27.2) | 25.1 (23.1 to 26.2) | 20.4 (19.0 to 21.9) |
| 3 subagents, s | 43.1 (42.2 to 45.0) | 47.7 (42.8 to 53.5) | 33.6 (32.8 to 34.9) | 39.3 (36.0 to 44.9) | 40.8 (29.7 to 41.4) |
| 4 subagents, s | 83.2 (81.5 to 87.1) | 61.0 (58.4 to 67.9) | 44.2 (42.8 to 64.3) | 50.1 (42.7 to 56.9) | 38.2 (38.0 to 40.1) |
| of that, the main conversation coming back, s | 27.7 (27.5 to 29.1) | 1.2 (1.1 to 2.8) | 1.5 (1.2 to 1.6) | 1.0 (0.9 to 1.4) | 2.4 (1.4 to 3.0) |
| judge, server idle, s | 1.0 (1.0 to 1.1) | 1.1 (1.0 to 1.2) | 1.0 (0.9 to 1.0) | 1.3 (1.2 to 1.3) | 1.3 (1.1 to 1.9) |
| judge beside 2 subagents, s | 6.2 (6.0 to 6.4) | 6.0 (5.3 to 6.4) | 2.2 (2.1 to 2.4) | 6.0 (5.2 to 6.1) | 2.8 (2.0 to 3.6) |
| its slowest answer in all rounds, s | 7.3 | 7.0 | 5.8 | 8.7 | 5.0 |
| main's first token beside them, s | 5.8 (5.4 to 6.0) | 5.6 (5.5 to 6.1) | 1.4 (1.4 to 1.5) | 5.2 (4.4 to 5.4) | 1.1 (0.9 to 1.1) |
| card in use once loaded, MiB | 30,456 (30,391 to 30,595) | 30,415 (30,321 to 30,490) | 30,691 (30,559 to 30,776) | 28,800 (28,642 to 28,936) | 29,005 (28,905 to 29,179) |
| server's RAM at the end, MiB | 12,098 (11,850 to 12,101) | 25,498 (25,347 to 25,761) | 27,273 (27,181 to 27,326) | 26,814 (25,446 to 27,364) | 29,801 (26,980 to 30,516) |

Four subagents took 0.72 (Glimmer) and 0.76 (Qwen4) of the time on
four slots that they took on one, both with the larger cache. With two
the figures were 0.90 and 0.81. With three, Glimmer took 0.70 and
Qwen4 no less: its rounds ran 30 to 41 s on four slots and 36 to 45 s
on one. The slot lines in Qwen4's logs show no subagent sent to
another's slot and nothing read again from its start; the slow rounds
began the three first reads 3 s apart, and moved three turns to
another slot after llama.cpp had put their slot's conversation away in
RAM between turns (`--cache-idle-slots`). With one subagent the ranges
overlap. The larger gain is beside the subagents: a short request was
answered in a third of the time and the main conversation's next reply
began in a quarter of it.


**`--cache-ram` matters, with one slot or several.** A conversation
that is not in a slot is kept in system RAM (the server log calls it
the prompt cache), and when that is full the oldest goes first: the
main conversation, while its subagents work. llama.cpp's own limit is
8192 MiB. In the comparison above, Glimmer's 100K main conversation
and four subagents did not fit in it: the main conversation was
dropped and read again, 28 s of an 83 s run, where with 22006 MiB it
came back in 1.2 s and the run took 61 s, on one slot both times. In
single runs with a 380K-token Glimmer conversation (4.4 GB of cache,
and about 2 GB for each subagent, most of that context checkpoints),
reading it again took 151 s of a 211 s run on one slot, and two shared
slots did no better (203 s). With `--cache-ram 24576` the same run
took 62 s on one slot and 53 s on four. kiln asks for half of system
RAM less 4 GiB, 24576 at most, and nothing where that is not above
llama.cpp's own (24 GB of RAM and under). More than 24576 was not
tried. Not on macOS, where the weights live in the same memory, and
not when kiln could not size the window for a card, which is where
layers may be in system RAM too.

**What the larger cache costs** is system RAM, and the cache fills in
ordinary use: each clean run above ended with the server holding 12 GB
at llama.cpp's limit, and 25 to 27 GB (Glimmer) and 25 to 31 GB (Qwen4)
at 22006 MiB, after six minutes. That is more than the limit: the
server's own 2 to 4 GB once loaded, and for Qwen4 up to 6 GB on top,
which is likely the conversations held in their slots and is not
measured apart. Restarting the server gives it back. At llama.cpp's
limit it ended the day's subagent runs at 17 GB at most. On a
32 GB machine kiln asks for 12288 MiB, 4 GiB more than llama.cpp's
own, so there the server would hold up to about 21 GB.
`KILN_CACHE_RAM=0` keeps llama.cpp's.

**Why shared (`--kv-unified`) and not split.** A plain `--parallel N`
cuts the window into N parts, so four slots would leave Qwen4 57K
each. With `--kv-unified` the slots share the one window and a
conversation that runs alone has all of it. The server's log line is
`n_slots = 4, n_ctx_slot = 983040, kv_unified = 'true'`, and `/props`
reports `total_slots` and the whole window. `/props` does not say
whether the cache is shared, so for a server kiln did not start, with
a plain `--parallel N`, the window it reports is one slot's.

**What a slot costs.** Four shared slots loaded 205 MiB (Qwen4) and
276 MiB (Glimmer) over one, medians of three, so 70 to 90 MiB each.
kiln takes 96 MiB off the card for each slot past the first before it
sizes the window: with four, Glimmer's 960K becomes 936K and Qwen4's
228K becomes 220K.
The runs here used the one-slot window for every arm, which is the
harder case for the card.

**Why a client is told less.** All conversations share the window, so
a main conversation that fills it leaves the subagents none. kiln
tells clients the window less 32K for each other slot: 840K of
Glimmer's 936K with four slots, 124K of Qwen4's 220K. The 32K comes
from the subagent conversations in the OpenCode sessions looked at,
which were 12K to 25K tokens.

**Why the window sets the number.** More in the slots than the window
holds makes llama.cpp stop a request and read it again later. A 145K
main conversation and four subagents of 25K in Qwen4's 228K window
took 190 s on four shared slots, with seven such stops in the log, and
98 s taking turns on one (single runs). So kiln counts 96K (`MIN_CTX`)
for the main conversation and 32K for each other slot, and a window
without the room starts with one slot whatever `kiln slots` holds.
`KILN_SLOTS` is not held to that.

**Why four at most.** Four is as far as this was measured, and it is
what llama.cpp opens by itself with `--parallel -1`. One GPU writes
for several conversations little faster in all than for one, so each
slot adds less than the one before: in single runs before the
comparison, four subagents took 45 s on two shared slots and 45 s on
four (Glimmer), and 41 s and 33 s (Qwen4).

**Flags tried and left out.** `--no-cache-idle-slots` keeps an idle
slot's conversation in the slot where the default puts it away in RAM
and clears the slot. It made Glimmer on two slots drop the main
conversation (75 s against 45 s), made Qwen4 on four slower (56 s
against 33 s) and changed nothing for Glimmer on four (42 s against
45 s). Single runs; not passed. `--slot-prompt-similarity` is passed
at 0.5 because of how llama.cpp picks a slot: the one whose
conversation shares the most with the new prompt, if that is over the
threshold as a part of the new prompt, and the one idle longest
otherwise. At the default 0.10, a 12K-token subagent that begins with
the main conversation's 2K system prompt is given the main
conversation's slot. Reasoned from the rule, not measured apart.

**Long replies.** With two subagents writing 2,048 tokens a turn, the
run took 78 s on one slot and 66 s on four. The judge beside them
answered in 35.9 s at the median on one slot (44.1 s at worst), which
is past the 30 s the OpenCode plugin waits, so those tool calls become
prompts. On four shared slots it answered in 1.9 s (3.4 s at worst).
Single runs. This is why `kiln start` opens two slots while the judge
is on, where the window has room for a second.

**Two slots, as the judge now gets.** 2026-12-20, Muse Glimmer 1.5
Q4_K, a 128K window, q8_0 cache, `--kv-unified`, no drafter: one reply
of 2,048 tokens being written and, a second into it, one judge question
the rules do not settle (a file write). Three rounds each. On one slot
the judge answered in 24.2 to 24.5 s; on two, in 0.95 to 0.99 s.

**The judge at the most subagents kiln suggests.** One run each, the
judge asked eight times beside subagents writing short replies:

| Slots, subagents writing | Glimmer: judge, slowest | Qwen4: judge, slowest |
|---|---:|---:|
| 1 slot, 2 (the comparison, median of 3) | 6.0 s, 7.0 s | 6.0 s, 8.7 s |
| 2 slots, 1 | 1.7 s, 6.7 s | 2.6 s, 3.2 s |
| 2 slots, 2 | 4.2 s, 6.1 s | 6.1 s, 8.3 s |
| 4 slots, 2 (the comparison, median of 3) | 2.2 s, 5.8 s | 2.8 s, 5.0 s |
| 4 slots, 3 | 2.7 s, 5.5 s | 4.2 s, 6.8 s |
| 4 slots, 4 | 6.1 s, 10.8 s | 7.3 s, 14.7 s |

With one subagent fewer than the slots, the judge's question finds the
main conversation's slot free, which is waiting for its subagents, and
is answered in 2 to 4 s. With as many subagents as slots it waits as
it does on one slot, 4 to 7 s. Hence the subagents kiln suggests are
the slots less one.

**A separate judge model on the CPU** was tried for the same reason:
it answered in 0.8 s whatever the GPU was doing, but the 4B model that
could do it was right on 77% of the tuning set (see clients.md), so the
judge stays the served model.

**The answers.** In the day's 63 server runs, 523 conversations were
asked for their passphrase and their tool call: 13 failed a check, 7
of 233 on one slot and 6 of 290 on several. None said another
conversation's passphrase, which is what a slot mix-up would look
like. The failures were the model's own (a refusal, an answer with no
tool call, an empty answer), on one slot and on several alike. The
judge was asked 552 times beside them and never failed to answer.

**What kiln suggests**, for the model it picks for each card and for
the opt-in ones. Window, quant, slots; the subagents are the slots
less one. Only Glimmer and Qwen4 on the 32 GB card were run; every
other cell is the window and the rule above.

| Model | 12 GB | 16 GB | 24 GB | 32 GB | 48 GB |
|---|---|---|---|---|---|
| Qwen4-35B-A3B | - | - | 24K `Q4_K` **1** | 228K `Q4_K` **4** | 276K `Q8_0` **4** |
| Qwen4-35B-A3B abliterated | - | - | - | 208K `Q4_K_M` **4** | 268K `Q8_0` **4** |
| Qwen3.8-27B | 12K `UD-IQ2_S` **1** | 100K `UD-IQ2_S` **1** | 104K `UD-IQ4_XS` **1** | 112K `UD-Q5_K_XL` **1** | 256K `UD-Q8_K_XL` **4** |
| Qwen3.8-27B abliterated | 12K `UD-IQ2_S` **1** | 100K `UD-IQ2_S` **1** | 100K `UD-IQ4_XS` **1** | 116K `UD-Q5_K_XL` **1** | 256K `UD-Q8_K_XL` **4** |
| Qwen3.8-9B distill | 112K `Q5_K_M` **1** | 168K `Q8_0` **3** | 256K `Q8_0` **4** | 256K `Q8_0` **4** | 256K `Q8_0` **4** |
| Qwen3.8-4B distill | 212K `Q8_0` **4** | 256K `Q8_0` **4** | 256K `Q8_0` **4** | 256K `Q8_0` **4** | 256K `Q8_0` **4** |
| Gemma 4 31B | - | 24K `UD-IQ2_M` **1** | 108K `UD-IQ3_XXS` **1** | 112K `UD-Q4_K_XL` **1** | 128K `UD-Q8_K_XL` **2** |
| Gemma 4 26B-A4B | - | 128K `UD-Q2_K_XL` **2** | 100K `UD-Q4_K_XL` **1** | 176K `UD-Q6_K_XL` **3** | 256K `UD-Q8_K_XL` **4** |
| Gemma 4 12B | 140K `IQ4_XS` **2** | 172K `UD-Q5_K_XL` **3** | 256K `UD-Q8_K_XL` **4** | 256K `UD-Q8_K_XL` **4** | 256K `UD-Q8_K_XL` **4** |
| Gemma 4 E4B | 116K `UD-Q8_K_XL` **1** | 128K `UD-Q8_K_XL` **2** | 128K `UD-Q8_K_XL` **2** | 128K `UD-Q8_K_XL` **2** | 128K `UD-Q8_K_XL` **2** |
| Inkling 2 Mini | - | - | 104K `IQ4_NL` **1** | 256K `IQ4_NL` **4** | 256K `Q8_0` **4** |
| Inkling 2 Mini abliterated | - | - | 104K `IQ4_NL` **1** | 256K `IQ4_NL` **4** | 256K `Q8_0` **4** |
| Muse Glimmer 1.5 30B | - | - | 268K `Q4_K` **4** | 960K `Q4_K` **4** | 1024K `Q4_K` **4** |

**Why one slot is still the default.** What slots cost is window, and
the window is what a single conversation uses: with four slots, Qwen4's
main conversation is told 124K of its 228K. Cursor alone, or OpenCode
without subagents, would lose that and gain nothing, since one
conversation at a time ran no faster on four slots. The gain is at
three or four subagents (about a quarter of the time) and for a short
request beside them (two thirds of it). So kiln suggests a number for
each model and leaves turning it on to `kiln slots`.

**Not done.** Nothing off CUDA or off the 5090. No real OpenCode
session with subagents on shared slots, only the harness. More than
four subagents. More than 24576 MiB of cache. Windows, where the
server is the same build but RAM is not WSL's. The 24 GB tier's
Glimmer plan (268K, four slots) is the nearest to the pressure case
above and has not been run.

## Published BF16 fidelity references

The two JSON files ending in `-bf16.json` under `kiln/features/fidelity_data/`
contain short extracts of published captures. Each uses the first 321
token IDs of one sequence. For sample index `i` from 0 to 127, the prefix
length is `48 + floor(272 * i / 127)`. Prefix length `p` takes its
next-token prediction from row `p - 1` of that sequence. Kiln stores
the ten highest-probability tokens and their natural log probabilities
rounded to six decimal places. Any token tied for first in the reference
counts as a match. Kiln checks that the running server
tokenizes the bundled passage to the exact original IDs before scoring.

- **Qwen4-35B-A3B.** Grawnch's stock BF16 cache, sequence
  `code_heldout_00` from `blind_suite.safetensors`. Add the sequence's
  `scored_start` from `blind_suite.json` to the row index and take the
  first ten entries in `tea_top1024_idx_i32` and `tea_top1024_prob_f32`.
  The capture is Apache-2.0. The code excerpt is from OpenAI's HumanEval
  (MIT). On an RTX 5090, abliterated Q4_K_M with q8_0 KV and MTP off
  matched 127 of 128 choices on this passage in 7.1 seconds after load.
  It is one passage of plain code, which a model predicts more easily
  than prose, so expect scores here to run high. The same file scored
  92.2% against the Q8_0 reference below, on a mixed corpus.
  [Pinned capture](https://huggingface.co/Grawnch/Qwen4-35B-A3B-BF16-Reference-Logits/tree/c4bd7c36b9722d6ab0cda670ded6ac3ba8dccb36) · [HumanEval license](../kiln/features/fidelity_data/LICENSE-HumanEval)
- **Qwen3.8-27B.** Malaiwah's stock BF16 reference, context 0024 from
  the Gutenberg edition of Jane Austen's *Pride and Prejudice* (including
  the prefatory material). Multiply the selected rows of
  `reference-hidden/hidden_0024.safetensors` by the transpose of
  `lm-head/weight.safetensors` in float32, then apply log-softmax across
  the full vocabulary. The publisher measured 98.999% top-token agreement
  between reconstruction and live BF16 over six qualification contexts.
  The capture is Apache-2.0 and the passage is public domain in the US.
  [Pinned capture](https://huggingface.co/datasets/malaiwah/qwen38-27b-fidelity-suite-v3/tree/73252e77e96bbf5596484e29dd8041f9f38c95f1) · [Project Gutenberg edition](https://www.gutenberg.org/ebooks/1342) · [Apache license](../kiln/features/fidelity_data/LICENSE-Apache-2.0)

Gemma 4 has no reference. The one published capture found,
Phaedawg's for Gemma 4 26B-A4B IT, states no license (no license file,
tag or statement on its card, checked 2026-12-10), so kiln does not
ship an extract of it.

## Qwen4 fidelity reference

Kiln recorded stock ggml-org Qwen4-35B-A3B Q8_0 with an f16 KV cache
on 2026-12-10 using llama.cpp b13145 and an RTX 5090. The 49 GB GGUF
had its first 24 layers' routed experts on the CPU (`--n-cpu-moe 24`)
with a microbatch of 512. The reference covers the stock and abliterated
variants. Kiln retains these Q8_0 catalog measurements with their
original label. New benchmark runs use the BF16 reference above.

`kiln/features/fidelity_data/corpus.txt` contains 763 tokens of prose, Python and
tool calls. At 128 evenly spaced prefixes, the reference stores the IDs
and log probabilities of its ten most likely next tokens. Verification
checks the running server's tokenization and requests its top 20 at the
same prefixes with prompt caching disabled. Each prefix is evaluated
independently. The drift estimate pools the reference tail into a single
bucket and approximates missing probabilities with the last returned
probability. It is specific to this test. Recording took 2 min 40 s and
a GPU-resident setup took about 11 s to check.

| Setup | Top-token agreement | Approximate drift |
|---|---:|---:|
| Reference, repeated with the same configuration | 100.0% | 0.0000 |
| Reference, microbatch changed from 512 to 128 | 97.7% | 0.0191 |
| Stock Q8_0 with kiln's q8_0 KV cache | 97.7% | 0.0116 |
| Stock Q4_K with kiln's q8_0 KV cache | 93.8% | 0.0384 |
| Abliterated Q4_K_M with kiln's q8_0 KV cache | 92.2% | 0.0691 |

To record another reference, start the intended model and run
`python kiln/__main__.py fidelity record --url URL --line LINE --label LABEL`.
Use `score` against the running comparison setup. The maintainer's
`--save-file VARIANT QUANT --gguf PART ...` option records a baseline
and combined weight size. The bundled reference contains token IDs,
probabilities, and measurement settings. User benchmarks stay local.

For abliterated Q4_K_M, the GGUF tensor table yields about 2.74 GB of
active weights per token out of 36.0 GB on disk. This includes 8 of
256 routed experts and excludes embedding lookups. The 5090's 1,792
GB/s gives an estimated 655 t/s if only weight traffic costs time.
The local benchmark measured 193.3 t/s with MTP off and 239.6 t/s
with MTP on. The bandwidth estimate applies to single-token decoding.
[NVIDIA desktop specifications](https://www.nvidia.com/en-au/geforce/graphics-cards/50-series/)
and [laptop specifications](https://www.nvidia.com/en-us/geforce/laptops/50-series/)
give separate figures. Some Apple chips also have different memory
widths under the same name. [MacBook Pro specifications](https://support.apple.com/en-us/121553)

## cmd.exe traps found the hard way

An audit pass on 2026-09-01 turned these up. All were latent in shipped
scripts; the scanner for the first one is worth re-running after edits.

- **Unescaped parentheses in an `echo` inside a `( )` block.** The `)` in
  `echo ... (merged b9180).` closed the block early and cmd printed
  `. was unexpected at this time.` on every launch on a pre-b9180 build.
  Hit `start.bat`, `install.bat` and `cleanup.bat`. Escape as
  `^(` / `^)`.
- **`::` comments inside a `( )` block.** Labels are not valid there;
  use `rem`.
- **`for /f` splits backquoted commands on commas.** `nvidia-smi
  --query-gpu=name,memory.total` reaches the exe as two unknown options.
  Quote each option whole: `nvidia-smi "--query-gpu=name,memory.total"`.
  Only inside `for /f` — a direct invocation is fine.
- **`llama-server --version` prints `version: 8679 (...)`, not "build".**
  `findstr /C:"build"` matches the *`built with Clang`* line instead and
  yields the word `with`.
- **`timeout /t` refuses to run when stdin is redirected**, returning
  instantly with `ERROR: Input redirection is not supported`. Any wait
  loop built on it spins when the script is driven from another script or
  a pipe. `:sleep` in `start.bat` falls back to `ping`.
- **Bare `call foo.bat` depends on cmd searching the current directory**,
  which `NoDefaultCurrentDirectoryInExePath=1` disables. Use
  `call "%~dp0foo.bat"`.
- **`%~` inside a `::` comment is still expanded.** cmd substitutes
  parameters before it knows the line is a comment, so a comment that
  mentions `%~1` by name aborts the whole script with `The following
  usage of the path operator in batch-parameter substitution is
  invalid`. Describe it in words.
- **`if COND set A & set B` runs `set B` unconditionally.** This made the
  download script's free-space check always assume the largest quant.
- **A batch file rewritten while it runs resumes partway through a
  line.** cmd does not load a batch file into memory. It reopens the
  file for every line and continues from a saved byte offset. `kiln
  self-update` replaces both `kiln.bat` files while they are running,
  and in a test that grew the file, cmd went on to execute half a line
  of the new one. Whatever has to run after a step that rewrites the
  file goes on that step's line, for example `python ... & exit /b
  !errorlevel!`. A bare `exit /b` there keeps ERRORLEVEL for a caller,
  but `cmd /c` still exits 0, so the root shim uses `call exit /b
  %%errorlevel%%`.

## Disk

This machine runs a single ~1.86 TB volume, so it fills up. Two things
worth knowing:

- `~/.cache/huggingface` holds ~180 GB from *other* research projects.
  `cleanup.bat` deliberately does not touch it.
- The KL-divergence reference logits (`models/kld-base-qwen3.8.dat`)
  produced by `kiln quality` are large. Delete them once you
  have settled on a quant.

## Superseded

Qwen3.6-35B-A3B was the previous default. It was replaced by Qwen3.8-27B
in August 2026: better coding scores, native MTP, and a hybrid-attention
stack that makes long context far cheaper. The Qwen3.6 scripts have been
removed; `kiln clean` will offer to delete the old weights.
