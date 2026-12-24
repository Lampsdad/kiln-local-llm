# 05 · Planning a main chat and three coding subagents

**Pass** · Simulated 32 GB and 12 GB GPUs · Gemini Helium · `core@4f2182b` · [All stories](README.md)

As an engineering lead using pi, I want to run four conversations when the GPU can support them and know how much context the main agent keeps.

## What would count as success

The setting should survive a restart, pi should receive the usable context, and a smaller model window should reduce concurrency without erasing the preference.

## What happened

The agent checked the slot limits and passed synthetic server responses through the client configuration code. I then replayed the full sizing calculation using 32,607 MiB, Qwen4 Q4_K and the registry sizes for its q8_0 MTP head and vision projector.

| Slots | Planned shared window | Context pi receives |
| ---: | ---: | ---: |
| 1 | 228K | 228K |
| 2 | 224K | 192K |
| 4 | 220K | 124K |

The 124K figure matches the [reference](../reference.md#agents-and-subagents). Three extra slots cost about 288 MiB of GPU memory, reducing the shared window to 220K. Reserving 32K for each subagent leaves **126,976 tokens** for one conversation. The resulting pi reply cap was 31,744 tokens. Subtracting the reservations directly from 228K would overstate the budget by 8K.

On the 12 GB fixture, the 9B Q5_K_M model had a 112K window. A saved preference of four yielded one slot and stayed saved. In a separate check, `KILN_SLOTS=4` forced four even at 112K and left a saved value of two intact.

**Practical choice.** Use `kiln slots 4` for automatic fallback across models. Reserve the environment override for an intentional one-start experiment. Kiln could show the adjusted shared window alongside the per-chat limit to explain the difference.

**Evidence and limits.** All 12 tests passed. They covered [nine slot command cases](https://github.com/Lampsdad/kiln-local-llm/blob/4f2182b1449dec422819be90812bb3dcbf0001cd/.github/scripts/test_tools.py#L387), [the cost of more slots](https://github.com/Lampsdad/kiln-local-llm/blob/4f2182b1449dec422819be90812bb3dcbf0001cd/.github/scripts/test_hardware.py#L1080), [the cap on small windows](https://github.com/Lampsdad/kiln-local-llm/blob/4f2182b1449dec422819be90812bb3dcbf0001cd/.github/scripts/test_hardware.py#L1127) and [the one-start override](https://github.com/Lampsdad/kiln-local-llm/blob/4f2182b1449dec422819be90812bb3dcbf0001cd/.github/scripts/test_features.py#L138). See [slot selection](https://github.com/Lampsdad/kiln-local-llm/blob/4f2182b1449dec422819be90812bb3dcbf0001cd/kiln/core/hardware.py#L1578), [sizing](https://github.com/Lampsdad/kiln-local-llm/blob/4f2182b1449dec422819be90812bb3dcbf0001cd/kiln/core/plan.py#L45) and [pi configuration](https://github.com/Lampsdad/kiln-local-llm/blob/4f2182b1449dec422819be90812bb3dcbf0001cd/kiln/features/pi_agent.py#L192). This measures planned capacity. No concurrent requests or throughput were measured.
