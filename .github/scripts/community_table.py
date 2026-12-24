"""Add posted kiln share reports to the community table.

    python .github/scripts/community_table.py add FILE    (- reads stdin)
    python .github/scripts/community_table.py build

add takes a report, or the body of the issue it was posted in, checks it
with kiln/core/community.py and appends what that keeps to
.github/community/reports.jsonl. The same report twice is kept once.
build makes kiln/core/community.json, the table kiln ships, from every
report there. Nothing here reaches the network: a maintainer reads the
issue, copies its body, and runs add.
"""
import datetime
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from kiln.core import community  # noqa: E402

REPORTS = os.path.join(ROOT, ".github", "community", "reports.jsonl")
FENCE = re.compile(r"```(?:json)?\s*\n(.*?)\n\s*```", re.S)


def extract(text):
    """The report in an issue body (its json block) or a file."""
    if len(text) > community.MAX_TEXT:
        raise ValueError("more than %d bytes" % community.MAX_TEXT)
    for block in FENCE.findall(text) or [text]:
        start, end = block.find("{"), block.rfind("}")
        if start < 0 or end < start:
            continue
        try:
            return json.loads(block[start:end + 1])
        except (ValueError, RecursionError):
            continue
    raise ValueError("no JSON report in it")


def read_reports(path=REPORTS):
    out = []
    try:
        with open(path, encoding="utf-8") as fh:
            for n, line in enumerate(fh, 1):
                if line.strip():
                    try:
                        out.append(community.validate(json.loads(line)))
                    except ValueError as e:
                        raise SystemExit("%s line %d: %s" % (path, n, e))
    except FileNotFoundError:
        pass
    return out


def canonical(report):
    return json.dumps(report, sort_keys=True, separators=(",", ":"))


def add(text, path=REPORTS):
    report = community.validate(extract(text))
    # The latest date wins, so one from a wrong clock would keep that
    # machine's later reports out for good. A day: other time zones.
    if report["date"] > str(datetime.date.today() + datetime.timedelta(days=1)):
        raise ValueError("its date, %s, is in the future" % report["date"])
    known = {canonical(r) for r in read_reports(path)}
    line = canonical(report)
    if line in known:
        return report, False
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(line + "\n")
    return report, True


def build(path=REPORTS, out=community.PATH):
    table = community.aggregate(read_reports(path))
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(table, fh, indent=1, sort_keys=True)
        fh.write("\n")
    return table


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["add"] and len(argv) == 2:
        if argv[1] == "-":
            text = sys.stdin.read()
        else:
            with open(argv[1], encoding="utf-8") as fh:
                text = fh.read()
        try:
            report, new = add(text)
        except (ValueError, TypeError, OverflowError, RecursionError) as e:
            # Other people's input: whatever it trips over is a refusal.
            print("Refused: %s." % (e or type(e).__name__))
            return 1
        print("%s %s: %s, %d setup%s, %s." % (
            "Added" if new else "Already there", report["id"], report["gpu"],
            len(report["setups"]), "" if len(report["setups"]) == 1 else "s",
            report["date"]))
        if new:
            print("Run build to put it in kiln/core/community.json.")
        return 0
    if argv == ["build"]:
        table = build()
        print("kiln/core/community.json: %d rows from %d reports, %d machines."
              % (len(table["rows"]), table["reports"], table["machines"]))
        return 0
    print(__doc__.strip())
    return 2


if __name__ == "__main__":
    sys.exit(main())
