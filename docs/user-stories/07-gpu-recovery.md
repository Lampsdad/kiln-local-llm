# 07 · Sharing the GPU with a renderer

**Pass** · Simulated NVIDIA GPU · Gemini Helium · `core@4f2182b` · [All stories](README.md)

As a 3D artist, I want my coding model to start while a render occupies GPU memory and regain its full context when the render finishes.

## What would count as success

Kiln should account for competing workloads, retry genuine allocation failures a limited number of times, reuse a working configuration under matching conditions and surface unrelated errors immediately.

## What happened

The launcher fixture started with a 131,072-token plan and two slots. The two scenarios below used separate test setups.

**A running renderer.** With 28,000 of 32,768 MiB in use, the launcher chose 61,440 tokens and one slot before the first attempt. It succeeded without a retry and recorded `busy`. On the next start with the competing workload gone, it restored 131,072 tokens and two slots, recorded `full` and exited 0.

**An unexpected allocation failure.** The first launch at 131,072 failed. The next succeeded at 98,304 tokens and one slot. A matching restart went directly to 98,304 and recorded `remembered`. With every attempt forced to fail, Kiln stopped after 131,072, 98,304 and 73,728 tokens. It saved no successful profile. An unrelated “unknown flag” error with an old out-of-memory log caused only one attempt.

## What the artist can rely on

The temporary reduction applied to the busy launch. The user can check saved windows with `kiln optimize`. The automatic increase was observed on a **new start** after the competing workload ended. No live resizing was demonstrated.

**Replay and limits.** All 16 tests in `python3 -B .github/scripts/test_optimize.py -v` passed. The [launcher fixture](https://github.com/Lampsdad/kiln-local-llm/blob/4f2182b1449dec422819be90812bb3dcbf0001cd/.github/scripts/test_optimize.py#L364) used a fake server and injected memory readings. The [planner](https://github.com/Lampsdad/kiln-local-llm/blob/4f2182b1449dec422819be90812bb3dcbf0001cd/kiln/features/optimize.py#L93) samples current usage on NVIDIA. The [retry logic](https://github.com/Lampsdad/kiln-local-llm/blob/4f2182b1449dec422819be90812bb3dcbf0001cd/kiln/features/optimize.py#L43) reads the final 64 KiB of the launch log. Real graphics workloads, drivers and non-NVIDIA behavior remain unverified.
