# 04 · Giving Cursor its settings back

**Partial** · Temporary Cursor profile · Gemini Helium · `core@4f2182b` · [All stories](README.md)

As a returning Cursor user with a custom provider and manually curated model list, I want the editor to follow a new tunnel and recover my preferences when I disconnect.

## What would count as success

Kiln should wait for the editor to close, apply only the latest pending change, respect manual choices and restore the original URL, chat selection and model toggles on `kiln cursor --off`.

## What happened

- The fixture began with an OpenRouter URL, an existing model and a disabled `qwen3.8-27b`. Connecting saved the settings, selected the test tunnel and made the served 27B available.
- With Cursor marked open, a new tunnel followed by a stop queued only one worker. The database stayed unchanged until close. Applying the pending operation restored the old URL. Separate cases preserved later choices of URL and chat model.
- A full disconnect removed models added by Kiln and stopped following future tunnels. **The prior disabled state did not return.** The command still printed “Cursor has its own settings back”.

## Reproduction and recommended fix

The 33 tests in `python3 -B .github/scripts/test_cursor.py Connecting Following TheChat WhileCursorIsOpen -v` passed. The [disconnect test](https://github.com/Lampsdad/kiln-local-llm/blob/4f2182b1449dec422819be90812bb3dcbf0001cd/.github/scripts/test_cursor.py#L119) checks the URL, enabled list and additions. It does not compare the disabled list.

I repeated the [fixture](https://github.com/Lampsdad/kiln-local-llm/blob/4f2182b1449dec422819be90812bb3dcbf0001cd/.github/scripts/test_cursor.py#L32) with `qwen3.8-27b` also in `userAddedModels`. After connecting and running `--off`, the model remained listed **and enabled**. It had started listed and disabled. [Connection](https://github.com/Lampsdad/kiln-local-llm/blob/4f2182b1449dec422819be90812bb3dcbf0001cd/kiln/features/cursor.py#L394) clears the disabled flag, while [disconnect](https://github.com/Lampsdad/kiln-local-llm/blob/4f2182b1449dec422819be90812bb3dcbf0001cd/kiln/features/cursor.py#L430) removes only entries Kiln added.

Track which pre-existing toggles Kiln changed and restore them when the user has left them alone. Until then, recheck previously disabled models after disconnecting.

**Limits.** The SQLite writes were real. The editor process, clipboard, tunnel, model service and worker launch were simulated. No Cursor chat was sent.
