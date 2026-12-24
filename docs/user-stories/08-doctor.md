# 08 · Collecting diagnostics without interrupting work

**Pass with friction** · Loopback HTTP fixture · Gemini Helium · `core@4f2182b` · [All stories](README.md)

As a help desk engineer, I want a report I can review without adding requests to a busy model. Later, I need to confirm that chat and tool calling work.

## What would count as success

The passive check makes zero generation requests. The full check verifies both replies without executing a tool. The report omits the key, paths, client URLs and generated text, and offers an appropriate next action.

## What happened

| Situation | Exit | Generation requests | Result |
| --- | ---: | ---: | --- |
| Ready, `kiln doctor --json --no-inference` | 0 | 0 | Read health, models and properties. Inference marked skipped. |
| Ready, `kiln doctor --json` | 0 | 2 | Verified assistant text and a single `kiln_echo` call. Nothing executed. |
| Wrong key | 1 | 0 | Reported rejection and suggested restarting with the checkout's key. |
| Loading, health returned HTTP 503 | 1 | 0 | Stopped after the health request. The server row advised waiting. |

The fixture deliberately included a private marker in the chat reply. Neither that marker nor the tested paths and URLs appeared in the JSON. Hardware and model details remain visible.

## When the advice conflicts

With a 503 **and** a memory-fit warning, the overall `next` field recommended a smaller model. The loading row still said to wait. I replaced the tiny fixture's reported weight size with the catalog size. With ample free memory, the summary advised waiting. With 15,000 of 16,384 MiB occupied it advised freeing memory. The warning takes precedence whenever both occur.

Prefer “Wait and retry” during a known load, with memory advice as a second step if the load fails. For a healthy server handling other work, explicitly request `--no-inference`. A loading response and a busy request queue are different conditions.

**Replay and limits.** All 18 tests in `python3 -B .github/scripts/test_doctor.py -v` passed. See the [HTTP fixture](https://github.com/Lampsdad/kiln-local-llm/blob/4f2182b1449dec422819be90812bb3dcbf0001cd/.github/scripts/test_doctor.py#L63), [health handling](https://github.com/Lampsdad/kiln-local-llm/blob/4f2182b1449dec422819be90812bb3dcbf0001cd/kiln/features/doctor.py#L41) and [priority order](https://github.com/Lampsdad/kiln-local-llm/blob/4f2182b1449dec422819be90812bb3dcbf0001cd/kiln/features/doctor.py#L329). The fixture did not exercise a saturated live queue or an external endpoint.
