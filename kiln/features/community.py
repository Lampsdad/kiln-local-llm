"""kiln share: this machine's measured speeds, as a report for others.

It reads kiln-benchmark.json (what the benchmark measured: b in kiln
tui, or kiln/__main__.py bench), keeps what kiln/core/community.py says
a report holds, saves it as kiln-community-report.json and prints a
link that opens a GitHub issue with the report already in it. It sends
nothing: the user reads the report and posts the issue themselves, or
does not.

A report holds the GPU's name and memory, the platform, the kiln and
llama.cpp versions, and for each model and quant measured the speeds,
the window that loaded and the date. Never a file path, a host or user
name, a key, an address or an error message. Its id is a random number
kept in .kiln/community.json, so a machine's newer report replaces its
older one in the table instead of counting twice.
"""
import argparse
import json
import os
import re
import secrets
import sys
import time
import urllib.parse

from kiln.core import community, config, features, platform, util
from kiln.core.paths import ROOT, STATE_DIR

# selfupdate.REPO_URL's issues; a test holds the two together.
ISSUES = "https://github.com/Lampsdad/kiln-local-llm/issues/new"
TEMPLATE = "community_report.yml"
# The same file as bench.RESULTS_FILE (a test holds them together),
# read here so kiln share needs no other feature.
RESULTS_FILE = os.path.join(ROOT, "kiln-benchmark.json")
REPORT_FILE = os.path.join(ROOT, "kiln-community-report.json")
ID_FILE = os.path.join(STATE_DIR, "community.json")
# Browsers and GitHub take much longer links, but not every one.
MAX_URL = 7000
SETUP_NUMBERS = ("ctx", "gen_tps", "prefill_tps", "deep_gen_tps", "accept_pct")


def machine_id():
    """This machine's report id: random, made the first time. OSError
    when the file is there but cannot be opened, or cannot be written:
    a new id would count this machine twice."""
    try:
        with open(ID_FILE, encoding="utf-8-sig") as fh:
            doc = json.load(fh)
    except (FileNotFoundError, ValueError, RecursionError):
        doc = None
    rid = doc.get("id") if isinstance(doc, dict) else None
    if isinstance(rid, str) and community.ID.match(rid):
        return rid
    rid = secrets.token_hex(8)
    config.write({"id": rid}, ID_FILE)
    return rid


def measured(doc):
    """Each setup's latest clean speeds, then the setups of the latest
    run that failed to load, which have none. One that loaded (load_s)
    and failed later is neither. A file from before speeds were kept
    gives its one run."""
    speeds = doc.get("speeds")
    if not isinstance(speeds, dict):
        speeds = {r.get("id"): dict(r, when=doc.get("when"))
                  for r in doc.get("results") or ()
                  if isinstance(r, dict) and r.get("gen_tps") and not r.get("error")}
    out = [dict(s, ok=True) for s in speeds.values() if isinstance(s, dict)]
    worked = {(s.get("variant"), s.get("quant"), bool(s.get("mtp"))) for s in out}
    for r in doc.get("results") or ():
        if isinstance(r, dict) and r.get("error") and "load_s" not in r and \
                (r.get("variant"), r.get("quant"), bool(r.get("mtp"))) not in worked:
            out.append(dict(r, ok=False, when=doc.get("when")))
    return out


def setup_of(s):
    """A measured setup as a report holds it, or None for one kiln
    cannot share: a model this kiln does not list, a figure out of
    bounds."""
    raw = {"variant": s.get("variant"), "quant": s.get("quant"),
           "draft": bool(s.get("mtp")), "ok": s["ok"],
           "llama_build": s.get("llama_build")}
    if s["ok"]:
        raw.update((k, s[k]) for k in SETUP_NUMBERS if s.get(k) is not None)
    when = str(s.get("when") or "")[:10]
    if community.is_date(when):
        raw["measured"] = when
    try:
        return community.check_setup(raw)
    except ValueError:
        return None


def build(doc, rid, today=None):
    """(report, setups left out) from a benchmark file, or raise
    ValueError saying why there is nothing to report."""
    here = doc.get("machine") or {}
    if not community.gpu_name(here.get("gpu")) or not community.gb(here.get("vram_mib")):
        raise ValueError("it does not say which GPU it measured, or its memory")
    setups, left = [], 0
    for s in measured(doc):
        setup = setup_of(s)
        if setup:
            setups.append(setup)
        else:
            left += 1
    setups.sort(key=lambda s: (s["variant"], s["quant"], not s["draft"]))
    version = re.match(r"v\d+(?:\.\d+)+", str(here.get("kiln") or ""))
    report = {"kiln_report": community.SCHEMA, "id": rid,
              "date": today or time.strftime("%Y-%m-%d"),
              "gpu": community.gpu_name(here.get("gpu")),
              "vram_mib": here.get("vram_mib"),
              "platform": platform.environment(),
              "kiln": version.group(0) if version else "",
              "llama_build": here.get("llama_build"),
              "setups": setups}
    return community.validate(report), left


def issue_url(report):
    """The new-issue link with the report in its form, or the bare form
    when the report would make the link too long."""
    title = "Community report: %s" % report["gpu"]
    query = urllib.parse.urlencode({
        "template": TEMPLATE, "title": title,
        "report": json.dumps(report, separators=(",", ":"))})
    url = "%s?%s" % (ISSUES, query)
    if len(url) <= MAX_URL:
        return url, True
    return "%s?%s" % (ISSUES, urllib.parse.urlencode(
        {"template": TEMPLATE, "title": title})), False


def kctx(n):
    return community.kctx(n) if n else "-"


def setup_line(s):
    head = "%s %s, %s" % (s["variant"], s["quant"],
                          community.draft_label(s["variant"], s["draft"]))
    if not s["ok"]:
        return "%-40s did not load" % head
    parts = ["%5.0f t/s" % s["gen_tps"]]
    if s.get("prefill_tps"):
        parts.append("{:>7,.0f} prefill".format(s["prefill_tps"]))
    if s.get("ctx"):
        parts.append("%5s window" % kctx(s["ctx"]))
    if s.get("measured"):
        parts.append(s["measured"])
    return "%-40s %s" % (head, "  ".join(parts))


PLATFORMS = {"linux": "Linux", "wsl": "WSL", "windows": "Windows", "mac": "macOS"}


def show(report, left, url, whole):
    print()
    print(" What kiln share prepared. Nothing has been sent.")
    print()
    print("   GPU        %s, %d MiB, on %s" % (report["gpu"], report["vram_mib"],
                                            PLATFORMS[report["platform"]]))
    versions = [report["kiln"] and "kiln " + report["kiln"],
                report["llama_build"] and "llama.cpp b%d" % report["llama_build"]]
    if any(versions):
        print("   Versions   %s" % ", ".join(v for v in versions if v))
    print("   Setups")
    for s in report["setups"]:
        print("     " + setup_line(s))
    if left:
        print("   Left out   %d setup%s of models this kiln does not list"
              % (left, "" if left == 1 else "s"))
    print()
    print(" Saved as %s. Besides the above it holds the date and a random"
          % os.path.basename(REPORT_FILE))
    print(" ID that links reports from this checkout. No file paths, host or")
    print(" user names, keys or addresses.")
    print()
    if whole:
        print(" Opening this link sends the report to GitHub. Review it here first.")
        print(" To publish it, press Submit new issue on GitHub:")
    else:
        print(" To share it, open this link and paste the file's contents into")
        print(" the Report box (it is too long to put in the link):")
    print("   " + url)
    print()


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="kiln share",
        description="Prepare a report of the speeds kiln's benchmark measured on "
                    "this machine. Opening a prefilled link sends the report to "
                    "GitHub before you submit it. Even a JSON preview saves a random "
                    "ID in .kiln/community.json to link reports from this checkout.")
    p.add_argument("--json", action="store_true",
                   help="print only the report, as JSON")
    args = p.parse_args(argv)
    doc = util.read_json(RESULTS_FILE)
    if not doc:
        print("No measured speeds yet. The benchmark measures them: press b "
              "in kiln tui. Then kiln share prepares the report.")
        return 1
    try:
        rid = machine_id()
    except OSError as e:
        print("Could not use %s: %s" % (config.shown(ID_FILE), e.strerror or e))
        return 1
    try:
        report, left = build(doc, rid)
    except ValueError as e:
        print("kiln share cannot make a report from %s: %s."
              % (os.path.basename(RESULTS_FILE), e))
        print("Measure again with the benchmark (b in kiln tui), then try "
              "kiln share.")
        return 1
    if args.json:
        print(json.dumps(report, indent=2))
        return 0
    text = json.dumps(report, indent=2) + "\n"
    try:
        with open(REPORT_FILE, "w", encoding="utf-8") as fh:
            fh.write(text)
    except OSError as e:
        print("Could not save %s: %s" % (os.path.basename(REPORT_FILE), e))
        return 1
    url, whole = issue_url(report)
    show(report, left, url, whole)
    return 0


FEATURE = features.Feature(
    "community", "kiln share: post this machine's speeds for others; "
    "kiln hardware and kiln tui show what others measured",
    verbs=("share",))


if __name__ == "__main__":
    sys.exit(main())
