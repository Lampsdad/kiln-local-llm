# 06 · Switching during a pair-programming session

**Pass with friction** · Linux launcher and simulated services · Gemini Helium · `core@4f2182b` · [All stories](README.md)

As a pair-programming host, I want to switch from the 27B model to a faster 9B without interrupting an active reply or making my partner reconnect to a different address.

## What would count as success

A busy server stays up until it is safe to switch. Clients move only after verification. The URL, key and default survive. Returning to the previous setup restores the quant and draft setting. A failed load makes one recovery attempt.

## What happened

- **Busy.** `kiln switch 9b --wait 0` exited 1 with “still busy”. The event log showed no shutdown or launch. Cancelling while waiting also left the 27B serving.
- **Ready.** The recorded order was release, launch `qwen3.8-9b Q8_0`, notify local clients, then notify tunnel clients. The URL and key stayed the same. `kiln switch --back` restored `base UD-Q5_K_XL` with MTP off. The saved default stayed `4b`.
- **Failed load.** Kiln restarted the 27B once before notifying clients. It reported the recovery and exited 1 because the requested switch failed. If recovery also failed, it closed the abandoned tunnel.
- **Cancel during load.** After releasing the 27B, cancellation stopped the new load and left no server. The restart hint was `kiln start base`, omitting the earlier quant and MTP choice.

## Better recovery instructions

Show the exact restart command when the earlier setup is known. In a follow-up fixture with no server, `kiln switch base --quant UD-Q5_K_XL --no-mtp` passed both settings to the launcher. The shorter hint can select different settings. Even a successful switch pauses the API during loading.

**Replay and limits.** All 24 tests in `python3 -B .github/scripts/test_switch.py Switching Launchers -v` passed. See the [launcher traces](https://github.com/Lampsdad/kiln-local-llm/blob/4f2182b1449dec422819be90812bb3dcbf0001cd/.github/scripts/test_switch.py#L547) and [cancellation handling](https://github.com/Lampsdad/kiln-local-llm/blob/4f2182b1449dec422819be90812bb3dcbf0001cd/kiln/features/switch.py#L239). Service operations and tunnel state were simulated. Live connection continuity and outage duration remain untested.
