# 10 · Reclaiming space from hard-linked weights

**Pass with friction** · Linux temporary filesystem · Gemini Helium · `core@4f2182b` · [All stories](README.md)

As a lab administrator, I want to reclaim space without deleting a running model, another model's shared files or an outside file name I never approved.

## What would count as success

Before removal I can review which names will disappear. Declining preserves them. Automated removal respects the approved scope, and the result tells me if another name still holds space.

## What happened

- **Protection.** A serving model blocked removal even with `--yes`. The shared MTP head survived removal of the first variant. A locked first split part stopped deletion before later parts were touched.
- **Interactive.** The prompt listed a second name outside `models/`. Answering `n` left both names and exited 0. End of input also kept both and exited 1. Confirming removed the reviewed names.
- **Pre-approved names.** With the app's simulated review list, Kiln checked file identity again. It kept an unrelated file, an unlisted second link and a name belonging to another model in `models/`.
- **Unattended.** Plain `--yes` removed the model's entry and kept the outside link. It exited 1 and reported the space still held.

## Does the space actually return?

I repeated the two deletion paths using separate, fully allocated 64 MiB temporary files, each with two names. Free space increased by **67,108,864 bytes** after interactive approval and **zero bytes** after plain `--yes`. In the latter case, rerunning interactively exited 0 with “Nothing to delete”. The outside link still existed. The original model path was gone, so discovery could no longer start there.

Use interactive review on the first attempt when reclaiming space matters. The automated warning should explain that a later retry cannot locate the surviving links through the deleted path. A preview that preserves the original path would make recovery easier.

**Replay and limits.** The agent passed 16 removal tests. The independent run added the serving-state check, giving 17 passes with `python3 -B .github/scripts/test_tools.py Remove RemoveHardLinks Serving -v`. See the [fixtures](https://github.com/Lampsdad/kiln-local-llm/blob/4f2182b1449dec422819be90812bb3dcbf0001cd/.github/scripts/test_tools.py#L174) and [deletion logic](https://github.com/Lampsdad/kiln-local-llm/blob/4f2182b1449dec422819be90812bb3dcbf0001cd/kiln/core/tools.py#L221). Discovery stayed inside temporary directories. Windows enumeration and full-disk scan times were outside scope.
