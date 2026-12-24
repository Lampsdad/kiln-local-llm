# 01 · Choosing a model on a metered connection

**Pass with friction** · Linux · Gemini Helium · `core@4f2182b` · [All stories](README.md)

As a student with a 12 GB RTX 3060 and a monthly data cap, I want to see what fits and how much it costs to download before I commit.

## What would count as success

The recommended model, quant and size are visible before transfer. The next step changes after setup. A plain `get` selects the same files the recommendation implies.

## What happened

1. With no runtime or weights and a simulated NVIDIA adapter reporting 12,288 MiB, `./kiln.sh status` recommended setup. The profile already showed `9b Q5_K_M` at 112K.
2. `./kiln.sh hardware` estimated **6.6 GB** for the third-party Qwen3.8-9B distill, 114,688 tokens, no MTP or vision. This matches the [12 GB recommendation](../../README.md#which-model-your-card-gets).
3. A stub reporting llama.cpp b13500 and MTP support changed the next step to `./kiln.sh get`. The model recommendation stayed the same. All these commands exited 0.
4. `./kiln.sh get --help` exited 1 with “unknown variant”. In a separate replay with a fake Hugging Face library, plain `get` requested exactly one file, `Qwen3.8-9B-Q5_K_M.gguf`. It went straight to the transfer without showing the estimated size.

## Where the guidance falls short

Following only the status prompts skips the cost estimate. The estimate is available via `hardware`. Mention that command beside the download hint or add a preview that lists the expected files and total bytes without fetching anything.

A second check left a zero-byte file with the expected name. Status advised starting the model, while `./kiln.sh doctor --no-inference` correctly flagged unreadable data and recommended moving the file aside before downloading again. A simple empty-file check could redirect the user to Doctor sooner.

**Evidence and limits.** The two related checks in `python3 -B .github/scripts/test_hardware.py Sizing.test_qwen_numbers_the_docs_quote Report.test_unix_wording` passed. See the [status logic](https://github.com/Lampsdad/kiln-local-llm/blob/4f2182b1449dec422819be90812bb3dcbf0001cd/kiln.sh#L349), [Unix download path](https://github.com/Lampsdad/kiln-local-llm/blob/4f2182b1449dec422819be90812bb3dcbf0001cd/kiln/core/download.py#L210) and [file checks](https://github.com/Lampsdad/kiln-local-llm/blob/4f2182b1449dec422819be90812bb3dcbf0001cd/kiln/features/doctor.py#L211). The setup and transfer were simulated. No real weights, GPU allocation or inference were tested.
