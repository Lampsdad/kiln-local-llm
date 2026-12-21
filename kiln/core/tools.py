#!/usr/bin/env python3
"""kiln clean, kiln rm, kiln default and kiln slots, for both platforms:

    tools.py clean unix|windows [DRIVE]
    tools.py rm unix|windows VARIANT [--yes]
    tools.py default unix|windows [VARIANT|none]
    tools.py slots unix|windows [N]

Run by cleanup .sh/.bat, which pause where they always did. kiln.sh and
kiln.bat run rm themselves. kiln bench and kiln quality, which used
these helpers too, are the bench feature's: kiln/features/sweep.py.
"""
import json
import os
import shutil
import subprocess
import sys

from kiln.core import links
from kiln.core.download import ask

RULE = "=" * 60
DASH = "-" * 60
# Superseded weight files, and why each is safe to drop.
CANDIDATES = (("models/Qwen_Qwen3.6-35B-A3B-Q6_K_L.gguf", "previous default server model"),
              ("models/Qwen3.6-27B-UD-Q4_K_XL.gguf", "direct predecessor being replaced"),
              ("models/Qwen3-Coder-Next-UD-Q3_K_M.gguf", "superseded coder model"),
              ("models/Qwen3-Coder-Next-UD-TQ3_25bpw.gguf", "superseded coder model"))


class Stop(Exception):
    """Ends the tool with this exit code, as set -e ended the Unix scripts."""


def say(*text):
    for line in text:
        print(line)


def name(path):
    return path.replace("\\", "/").rsplit("/", 1)[-1]


def call(cmd, **kw):
    sys.stdout.flush()
    try:
        return subprocess.call(cmd, **kw)
    except OSError as e:
        sys.stderr.write("%s: %s\n" % (cmd[0], e.strerror))
        return 127


def captured(cmd, **kw):
    try:
        return subprocess.run(cmd, stdout=subprocess.PIPE, **kw).stdout
    except OSError:
        return b""


def paths(win):
    """Path spelling, and the existence test each script used: Windows
    `if exist`, Unix `[ -f ]`."""
    if win:
        return (lambda p: p.replace("/", "\\")), os.path.exists
    return (lambda p: p), os.path.isfile


# ── clean ───────────────────────────────────────────────────
# Superseded GGUFs, deleted only when DELETE is typed. Every file can
# be downloaded again, but that is a multi-hour round trip.
def clean_unix():
    def free_gb(strict=False):
        # df -k: -k is POSIX; -BG and --output are GNU-only. The first
        # reading stops the clean when df fails, as set -e did.
        try:
            proc = subprocess.run(["df", "-k", "."], stdout=subprocess.PIPE,
                                  universal_newlines=True)
        except OSError:
            if strict:
                sys.exit(127)
            return ""
        if strict and proc.returncode:
            sys.exit(proc.returncode)
        out = proc.stdout.split("\n")
        if len(out) < 2 or not out[1]:
            return ""
        try:
            return "%.1f" % (float(out[1].split()[3]) / 1048576)
        except (IndexError, ValueError):
            return "0.0"

    def size_gb(path):
        try:
            # The link's own size, as stat without -L gave: deleting a
            # link frees nothing of its target.
            return "%.1f" % (os.lstat(path).st_size / 1073741824)
        except OSError:
            return "0.0"

    say(RULE, " Reclaim disk space", RULE, "")
    before = free_gb(strict=True)
    say(" Free space here: %s GB" % before, "", " Candidates for deletion (superseded by Qwen3.8-27B):", "")
    found = [(p, why) for p, why in CANDIDATES if os.path.isfile(p)]
    for i, (path, why) in enumerate(found, 1):
        print("    [%d] %s  --  %s GB  (%s)" % (i, name(path), size_gb(path), why))
    if not found:
        print(" Nothing to reclaim -- none of the listed files are present.")
        return 0
    if os.path.isfile("server.log"):
        say("", " Also reclaimable:", "    server.log  (%s GB, runaway verbose log)" % size_gb("server.log"))
    say("", DASH, " Type DELETE to permanently remove the files listed above.",
        " Anything else cancels.", DASH)
    sys.stdout.write("> ")
    sys.stdout.flush()
    line = sys.stdin.buffer.readline().decode(errors="replace")
    # `read` at the end of input failed, and set -e ended the script.
    if not line.endswith("\n"):
        return 1
    if line[:-1].strip(" \t") != "DELETE":
        say("", " Cancelled. Nothing was deleted.")
        return 0
    print()
    for path, _ in found:
        if call(["rm", "-f", path]) == 0 and not os.path.isfile(path):
            print(" [deleted] " + name(path))
        else:
            print(" [FAIL] %s is still present -- is the server running?" % name(path))
    # Truncated rather than deleted, so an open file handle keeps working.
    if os.path.isfile("server.log"):
        open("server.log", "w").close()
        print(" [truncated] server.log")
    say("", RULE, " Free space here: %s GB  (was %s GB)" % (free_gb(), before), "",
        " Next: ./kiln.sh get", RULE)
    return 0


def ps(command):
    """What a PowerShell one-liner prints, run as cleanup.bat ran it."""
    out = captured('powershell -NoProfile -Command "%s"' % command, universal_newlines=True)
    return [line for line in out.replace("\r", "").split("\n") if line]


def clean_windows(drive):
    say(RULE, " Reclaim disk space", RULE, "")
    free = (ps("[math]::Round((Get-Location).Drive.Free/1GB,1)") or [""])[-1]
    say(" Free space on %s : %s GB" % (drive, free), "",
        " Candidates for deletion (superseded by Qwen3.8-27B):", "")
    index = 0
    for path, why in CANDIDATES:
        path = path.replace("/", "\\")
        if os.path.exists(path):
            index += 1
            for size in ps('[math]::Round((Get-Item "%s").Length/1GB,1)' % path):
                print("   [%d] %s  --  %s GB  (%s)" % (index, name(path), size, why))
    if not index:
        say(" Nothing to reclaim -- none of the listed files are present.", "")
        return 0
    say("", " Also reclaimable:")
    if os.path.exists("server.log"):
        for size in ps("[math]::Round((Get-Item 'server.log').Length/1MB,1)"):
            print("   server.log  (%s MB, runaway verbose log)" % size)
    say("", DASH, " Type DELETE to permanently remove the files listed above.",
        " Anything else cancels.", DASH)
    # set /p leaves the variable as it was when nothing is typed.
    if (ask("> ") or os.environ.get("CONFIRM", "")).lower() != "delete":
        say("", " Cancelled. Nothing was deleted.")
        return 0
    print()
    for path, _ in CANDIDATES:
        path = path.replace("/", "\\")
        if os.path.exists(path):
            call('cmd /d /c del /F /Q "%s"' % path)
            print(" [FAIL] %s is still present -- is the server running?" % name(path)
                  if os.path.exists(path) else " [deleted] " + name(path))
    if os.path.exists("server.log"):
        call('cmd /d /c type nul > "server.log"')
        print(" [truncated] server.log")
    print()
    free2 = (ps("[math]::Round((Get-Location).Drive.Free/1GB,1)") or [""])[-1]
    say(RULE, " Free space on %s : %s GB  (was %s GB)" % (drive, free2, free), "",
        " Next: kiln get", RULE)
    return 0


# ── rm ──────────────────────────────────────────────────────
# One model's files, the way back from kiln get. hardware.removable
# says which: every quant of it, and its MTP head and projector unless
# another model on disk still uses them. kiln tui runs this with --yes,
# after its own dialog has asked.
def serving(fam, win):
    """Why fam's files must stay for now, or "". Asked of the server
    itself, not of a front end's last look at it: a server serving these
    files holds them open on Windows, and on Unix it would go on serving
    from files that no longer free any space until it stops."""
    from kiln.core import control
    from kiln.core import server
    plat = control.platform_id()
    srv = control.server_facts(plat, control.server_port(plat),
                               server.read_key())
    stop = "kiln stop" if win else "./kiln.sh stop"
    if srv["state"] == "ready" and srv["alias"] == fam["alias"]:
        return "%s is being served. Stop it first: %s" % (fam["label"], stop)
    if srv["state"] == "ready" and not srv["alias"]:
        return ("The server is up, and kiln cannot tell which model it "
                "serves. Stop it first: %s" % stop)
    if srv["state"] == "loading":
        return ("The server is loading a model. Wait for it to finish, or "
                "stop it (%s), then try again." % stop)
    return ""


def free_gb(path):
    try:
        return "%.1f" % (shutil.disk_usage(path).free / 1e9)
    except OSError:
        return "?"


def rm(win, args):
    from kiln.core import hardware
    kiln = "kiln" if win else "./kiln.sh"
    yes = "--yes" in args
    named = [a for a in args if a != "--yes"]
    if len(named) != 1:
        print("usage: %s rm VARIANT [--yes]" % kiln)
        held = [f for f in hardware.MODELS
                if hardware.removable(f, "models")[0]]
        if held:
            print(" On disk: " + ", ".join(held))
        return 1
    fam_id = hardware.VARIANT_ALIASES.get(named[0], named[0])
    if fam_id not in hardware.MODELS:
        print("kiln: unknown variant '%s' (use %s)"
              % (named[0], ", ".join(hardware.MODELS)))
        return 1
    fam = hardware.MODELS[fam_id]
    names, kept = hardware.removable(fam_id, "models")
    if not names:
        print(" %s has no files in models. Nothing to delete." % fam["label"])
        return 0
    why = serving(fam, win)
    if why:
        print(" " + why)
        return 1

    paths = [os.path.join("models", n) for n in names]
    sizes, linked = [], False
    for path in paths:
        try:
            st = os.lstat(path)
            sizes.append(st.st_size)
            linked = linked or st.st_nlink > 1
        except OSError:
            sizes.append(0)
    width = max(len(n) for n in names)
    say(RULE, " Delete " + fam["label"], RULE, "", " These files in models:", "")
    for n, size in zip(names, sizes):
        print("    %-*s  %5.1f GB" % (width, n, size / 1e9))
    print("    %.1f GB in %d file%s" % (sum(sizes) / 1e9, len(names),
                                        "" if len(names) == 1 else "s"))
    others = elsewhere(names, linked, yes)
    for n, other in kept:
        say("", " Kept: %s" % n,
            "   %s uses it too." % hardware.MODELS[other]["label"])
    before = free_gb("models")
    if not yes:
        sys.stdout.write("\n Delete them? [y/N] ")
        sys.stdout.flush()
        line = sys.stdin.buffer.readline().decode(errors="replace") \
            if sys.stdin else ""
        if not line.endswith("\n"):     # no one to answer
            say("", " Nothing was deleted.")
            return 1
        if line.strip().lower() not in ("y", "yes"):
            say("", " Cancelled. Nothing was deleted.")
            return 0
    print()
    # How many names each file has now, before any goes: each other
    # name must still be one of these files when it is deleted, and at
    # the end any name left (not found, not given, or that would not
    # go) is said, since its file still holds the space.
    count = {}                      # (dev, ino) -> [names left, size]
    for path in paths:
        ident = links.identity(path)
        if ident:
            count[ident] = [os.lstat(path).st_nlink,
                            os.lstat(path).st_size]

    def gone(ident):
        if ident in count:
            count[ident][0] -= 1

    failed = ""
    for n, path in zip(names, paths):
        ident = links.identity(path)
        try:
            os.remove(path)
            gone(ident)
        except FileNotFoundError:
            pass
        except OSError as e:
            # Stopped here: past a part 1 that would not go, deleting its
            # other parts would only break a model that still starts.
            failed = n
            print(" [FAIL] %s: %s" % (n, e.strerror or e))
            break
        print(" [deleted] " + n)
    if not failed:
        for path in others:
            ident = links.identity(path)
            if links.inside(path, "models"):
                print(" [kept] %s: in models, where another model may "
                      "use it" % path)
                continue
            if ident not in count:
                print(" [kept] %s: no longer one of these files" % path)
                continue
            try:
                os.remove(path)
            except OSError as e:
                print(" [FAIL] %s: %s" % (path, e.strerror or e))
                continue
            gone(ident)
            print(" [deleted] " + path)
        # Another model's file in models that is the same file is kept
        # on purpose, and said above.
        for n in os.listdir("models"):
            if n not in names:
                gone(links.identity(os.path.join("models", n)))
    say("", " Free space here: %s GB  (was %s GB)" % (free_gb("models"),
                                                    before))
    if failed:
        say(" Stopped at %s, and left the rest. Is something using it?"
            % failed)
        return 1
    still = sum(n for n, _ in count.values() if n > 0)
    if still:
        held = sum(size for n, size in count.values() if n > 0)
        say(" %d other name%s of these files %s still on disk, so %.1f GB "
            "stays in use." % (still, "" if still == 1 else "s",
                               "is" if still == 1 else "are", held / 1e9))
        return 1
    say(" To get it back: %s get %s" % (kiln, fam_id))
    return 0


def elsewhere(names, linked, yes):
    """The other names of these files of models that kiln rm deletes
    with them, so that their space is freed, after saying so.

    Asked at a terminal, it looks for them (links.plan) and lists them
    before the question. With --yes it deletes only the names the app
    looked for and listed in its own dialog, passed in KILN_RM_LINKS
    (one JSON list, kept off the command line, which cmd.exe would
    split), and any it was not given stay."""
    if not linked:
        return []
    if yes:
        raw = os.environ.get("KILN_RM_LINKS")
        if raw is None:
            say("", " Some are hard links: the same file has another name, "
                    "which keeps", " its space in use. Without --yes, "
                    "kiln rm finds those and deletes", " them too.")
            return []
        try:
            given = json.loads(raw)
        except ValueError:
            given = []
        if not isinstance(given, list):
            given = []
        return [p for p in given if isinstance(p, str)]
    say("", " Some are hard links: the same file has other names. Looking "
            "for them (%d s at most)..." % links.LOOK_S)
    found = links.plan(names, "models")
    if found["delete"]:
        say("", " Their other names, deleted with them so the space is "
                "freed:", "")
        for path in found["delete"]:
            print("    " + path)
    for path in found["kept"]:
        say("", " Kept: %s" % path,
            "   another name of the same file, in models.")
    if found["missing"]:
        n = found["missing"]
        say("", " %d other name%s %s not found, and keep%s %s space in use: "
                "this frees %.1f GB." % (
                    n, "" if n == 1 else "s", "was" if n == 1 else "were",
                    "s" if n == 1 else "", "its" if n == 1 else "their",
                    found["frees"] / 1e9))
    return found["delete"]


def default(win, args):
    """kiln default [VARIANT|none]: say, set or clear the model that
    `kiln start` runs when none is named (config.default_model)."""
    from kiln.core import config, hardware
    kiln = "kiln" if win else "./kiln.sh"

    def label(fam_id):
        return "%s (%s)" % (hardware.MODELS[fam_id]["label"], fam_id)

    def held(fam_id):
        return bool(hardware.on_disk(fam_id, "models"))

    def said(fam_id):
        say("", " Default model: " + label(fam_id))
        if held(fam_id):
            say(" %s start runs it when you name no model." % kiln)
            return
        say(" It is not downloaded. Get it with: %s get %s" % (kiln, fam_id))
        other = hardware.default_pick(held)
        if other:
            say(" Until then, %s start runs %s." % (kiln, label(other)))

    def own_order():
        first = hardware.default_pick(held)
        if first:
            say(" %s start runs the first model on disk in kiln's own "
                "order: %s." % (kiln, label(first)))

    if args == ["--kv"]:
        # For launch.bat's menu: the default, where one is saved.
        saved = config.default_model()
        if saved in hardware.MODELS:
            print("DEFAULT_MODEL=" + saved)
        return 0
    if len(args) > 1:
        print("usage: %s default [VARIANT|none]" % kiln)
        return 1
    if not args:
        saved = config.default_model()
        if saved in hardware.MODELS:
            said(saved)
            say(" Change it with: %s default VARIANT   (none: back to "
                "kiln's own order)" % kiln, "")
            return 0
        if saved:
            # Written by a newer kiln, or by hand.
            say("", " The saved default, '%s', is not a model this kiln "
                "knows, so it is not used." % saved)
        else:
            say("", " No default model is set.")
        own_order()
        say(" Set one with: %s default VARIANT" % kiln, "")
        return 0
    if args[0] == "none":
        config.set_default_model("")
        say("", " No default model now.")
        own_order()
        say("")
        return 0
    fam_id = hardware.VARIANT_ALIASES.get(args[0], args[0])
    if fam_id not in hardware.MODELS:
        print("kiln: unknown variant '%s' (use %s, or none)"
              % (args[0], ", ".join(hardware.MODELS)))
        return 1
    config.set_default_model(fam_id)
    said(fam_id)
    say("")
    return 0


def slots(win, args):
    """kiln slots [N]: say or set the most conversations the server
    runs at once (config.slots). The next start uses it, for as many as
    its model's window has room for."""
    from kiln.core import config, features, hardware, plan
    kiln = "kiln" if win else "./kiln.sh"

    def others(n):
        return "1 subagent" if n == 1 else "%d subagents" % n

    def said(n):
        if n == 1:
            say("", " Slots: 1. The server runs one conversation at a "
                "time: an agent",
                " and its subagents take turns.")
        else:
            say("", " Slots: %d. The server runs up to %d conversations "
                "at once, in" % (n, n),
                " one shared window: the main one and up to %s."
                % others(n - 1))
        floor = features.min_slots()
        if floor > n:
            # The judge's own Feature.min_slots (hardware.slots_wanted).
            say(" While the judge is on, kiln start opens %d where the "
                "window has room," % floor,
                " so a tool call need not wait behind a reply.")
            n = floor
        # The model a bare start runs, and the window it opens here
        # with one slot: what says how many there is room for.
        fam_id = hardware.default_pick(lambda f: bool(plan.on_disk(f)),
                                       config.default_model())
        files = plan.on_disk(fam_id) if fam_id else None
        vram = hardware.detect_gpu()[0]
        whole = plan.planned_ctx(fam_id, files, vram) if files else 0
        if not whole:
            return
        opens = "%s opens a %dK window here" % (
            hardware.MODELS[fam_id]["label"], whole // 1024)
        room = hardware.slots_for(whole)
        use = min(n, room)
        if n > room:
            # More than fit make llama.cpp stop a conversation and read
            # it again later (docs/NOTES.md, "Slots and the RAM cache").
            say(" %s, with room for %d, so it" % (opens, room),
                " starts with %d. A model with a larger window gets "
                "more." % room)
        elif n < room:
            say(" %s, with room for %d: the main" % (opens, room),
                " conversation and %s at once. Set it with: %s "
                "slots %d" % (others(room - 1), kiln, room))
        else:
            say(" %s; kiln suggests %d for that." % (opens, room))
        if use > 1:
            told = hardware.session_ctx(
                plan.planned_ctx(fam_id, files, vram, use), use)
            say(" A client is told %dK for one conversation, so that "
                "the others have" % (told // 1024),
                " room beside it.")

    if len(args) > 1:
        print("usage: %s slots [N]" % kiln)
        return 1
    if not args:
        said(config.slots())
        say(" Change it with: %s slots N   (1 to %d; the next start "
            "uses it)" % (kiln, config.SLOTS_MAX), "")
        return 0
    n = config.slot_count(args[0])
    if not n:
        print("kiln: slots takes a whole number from 1 to %d, not '%s'"
              % (config.SLOTS_MAX, args[0]))
        return 1
    config.set_slots(n)
    said(n)
    say(" The next start uses it: %s start" % kiln, "")
    return 0


def main(argv):
    sys.stdout.reconfigure(line_buffering=True)
    tool, win = argv[1], argv[2] == "windows"
    extra = argv[3] if len(argv) > 3 else ""
    try:
        if tool == "rm":
            return rm(win, argv[3:])
        if tool == "default":
            return default(win, argv[3:])
        if tool == "slots":
            return slots(win, argv[3:])
        if tool == "clean":
            return clean_windows(extra) if win else clean_unix()
        sys.stderr.write("usage: tools.py clean|rm|default|slots "
                         "unix|windows ...\n")
        return 2
    except Stop as stop:
        return stop.args[0]
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main(sys.argv))
