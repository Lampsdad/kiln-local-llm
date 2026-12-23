# 09 · Reviewing benchmark results before sharing

**Pass** · Synthetic benchmark records · Gemini Helium · `core@4f2182b` · [All stories](README.md)

As a community contributor, I want to inspect exactly what other people would see, understand whether my reports can be linked and decide whether to publish.

## What would count as success

Kiln should explain missing measurements, omit unrelated private data, let me review the report locally and leave publication under my control.

## What happened

1. With no benchmark, `kiln share` exited 1 and suggested pressing `b` in the terminal app. It created no report or identifier.
2. With a synthetic benchmark, `kiln share --json` exited 0 and printed a report. It created the local identifier in `.kiln/community.json` while leaving `kiln-community-report.json` absent.
3. Plain `kiln share` saved the report and printed an issue link. Decoding the link yielded the same report as the file. A forced short URL limit produced a form link without the report and instructions to paste it manually.
4. The synthetic RTX 5090 report included the platform, memory, versions, measurement dates, two successful 9B setups and a failed Gemma load. It omitted the planted paths, host name, key, tunnel address and raw error message. No issue was opened.

## Privacy decision

**Reports from this checkout can be linked.** Repeated runs reused a random 16-character hexadecimal ID so newer results can replace older ones. The summary mentions this. The JSON shows the value. A useful addition to `--help` would explain the first local write during a JSON preview.

Review the JSON locally before opening the prefilled link. The report is part of that URL, so opening it sends the contents to GitHub even if the user never submits an issue. Kiln itself only prepared the link.

**Replay and limits.** All 14 tests in `python3 -B .github/scripts/test_community.py Share Reports -v` passed. The [ID test](https://github.com/Lampsdad/kiln-local-llm/blob/4f2182b1449dec422819be90812bb3dcbf0001cd/.github/scripts/test_community.py#L361) emitted three unclosed-file warnings from its own reads. See [identifier storage](https://github.com/Lampsdad/kiln-local-llm/blob/4f2182b1449dec422819be90812bb3dcbf0001cd/kiln/features/community.py#L42) and [link construction](https://github.com/Lampsdad/kiln-local-llm/blob/4f2182b1449dec422819be90812bb3dcbf0001cd/kiln/features/community.py#L123). No GPU benchmark, browser, submission or remote processing was tested.
