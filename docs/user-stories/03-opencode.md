# 03 · Trying OpenCode without losing the old default

**Partial** · Linux and a loopback test server · Gemini Helium · `core@4f2182b` · [All stories](README.md)

As a developer with a working OpenCode setup, I want to try Kiln without a public tunnel or a copied API key, then return to my previous provider and default model.

## What would count as success

Preview is read-only. Connection uses the local endpoint and a key-file reference. Removal preserves the existing provider, its settings and my original model unless I choose another one.

## What happened

The agent started with a commented JSONC file, mode `0600`, containing an existing provider, its default model and an allowlist that excluded Kiln.

1. `kiln opencode --print` showed a loopback URL and a file reference. It wrote no backup or configuration.
2. With the test server answering, the connection saved the original file as `*.kiln.bak`, including comments and permissions. The active file became plain JSON. Reconnecting left both files byte-identical. The Kiln key stayed out of the config.
3. Kiln warned that the allowlist hid its provider, **then selected that hidden provider's model** as the default. The command exited 0.
4. `kiln opencode --remove` kept the other provider but deleted the `model` field. OpenCode no longer had the user's explicit default.

## What reproduces it

I replayed the flow with the [OpenCode fixture](https://github.com/Lampsdad/kiln-local-llm/blob/4f2182b1449dec422819be90812bb3dcbf0001cd/.github/scripts/test_opencode.py#L175) using `Base.run_cli("--url", url)` against `serve(FakeLlama)`, followed by `Base.run_cli("--remove")`. A visible provider produced the same loss. With no server, the old default survived. A manual change to another provider after connecting also survived. All eight tests in `python3 -B .github/scripts/test_opencode.py WriteTest RemoveTest -v` passed. The existing removal case starts with no server.

**Recovery and fix.** Copy just the previous `model` value from the original backup if it is still current. [Connection and removal](https://github.com/Lampsdad/kiln-local-llm/blob/4f2182b1449dec422819be90812bb3dcbf0001cd/kiln/features/opencode.py#L189) should remember the displaced value, restore it only while Kiln owns the selection, and avoid selecting hidden providers.

**Limits.** The [disabled-tunnel test](https://github.com/Lampsdad/kiln-local-llm/blob/4f2182b1449dec422819be90812bb3dcbf0001cd/.github/scripts/test_features.py#L821) passed separately. The client was simulated. Turning off the public tunnel still allows LAN access as described in the [reference](../reference.md#environment-variables).
