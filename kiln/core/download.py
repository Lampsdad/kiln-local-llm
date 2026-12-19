#!/usr/bin/env python3
"""Download a build's weights, MTP head and vision projector, sized to
the machine present. Run by download.sh and download.bat:

    download.py unix                VARIANT resolved and V_* exported by
                                    download.sh; QUANT= overrides
    download.py windows [VARIANT]   asks for the build and the quant

Exit 2 means the user chose to stop for lack of space.
"""
import os
import shutil
import subprocess
import sys
import traceback

from kiln.core.paths import ENTRY, ROOT

PY = sys.executable
RULE = "=" * 60
# Which head and projector, and from where, is per family in hardware.py.
# The two Qwen3.8-27B variants share theirs and fetch them once:
# huihui-ai ablates the language layers of unsloth's own UD quants and
# leaves those two untouched.
SIDE = ("REC_MTP_FILE", "REC_MTP_REPO", "REC_MTP_LOCAL",
        "REC_MMPROJ_FILE", "REC_MMPROJ_REPO", "REC_MMPROJ_LOCAL")


def lines(*args):
    """hardware.py's non-blank output lines. Its stderr is dropped, as the
    scripts always dropped it."""
    out = subprocess.run([PY, ENTRY, "hardware"] + list(args),
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                         universal_newlines=True).stdout
    return [line for line in out.replace("\r", "").split("\n") if line]


def kv(*args):
    return dict(line.partition("=")[::2] for line in lines(*args))


def can_import(name):
    return subprocess.call([PY, "-c", "import " + name], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL) == 0


def say(*text):
    for line in text:
        print(line)


# One file, in an interpreter of its own, since huggingface_hub may only
# just have been installed: python - REPO NAME LOCAL, on every platform.
#
# huggingface_hub draws its progress bar only when stderr is a terminal
# (tqdm's disable=None). kiln tui reads the output from a file, so a
# 30 GB download showed nothing at all, as if it had stalled. stderr is
# made to say it is a terminal, which every huggingface_hub since 0.22
# and every backend (plain HTTP, hf_transfer, Xet) honours, unlike the
# tqdm_class argument hf_hub_download only took after 1.0. The bar
# redraws its line with CRs, which the app shows as a terminal would.
# One redraw a second rather than ten, since each is kept in the job's
# log; TQDM_MININTERVAL is read when tqdm is imported (tqdm 4.66+).
#
# A file has one row to redraw and no rows under it. huggingface_hub
# 2.4 draws a Xet download as two bars, the bytes arriving and under
# them the file being put together, and tqdm reaches the second by a
# line feed and a cursor-up. Read from a file, each of those line
# feeds began a new line, so one download filled Activity with copies
# of its bar. one_row keeps tqdm to the one row: the topmost bar still
# running is drawn and those under it wait, each still leaving its
# closing line. It goes through tqdm's display, the method tqdm names
# for this, and not by picking cursor moves out of the bytes, which on
# Windows depend on colorama. A real terminal keeps both rows.
FETCH = '''import os, sys


class Terminal:
    def __init__(self, stream):
        self._stream = stream

    def isatty(self):
        return True

    def __getattr__(self, name):
        return getattr(self._stream, name)


def one_row():
    try:
        from tqdm.std import tqdm
        draw = tqdm.display
    except (ImportError, AttributeError):
        return

    def display(self, msg=None, pos=None):
        row = abs(self.pos) if pos is None else pos
        for bar in list(self._instances):
            if abs(getattr(bar, "pos", row)) < row:
                return False
        return draw(self, msg, 0)
    tqdm.display = display


if not sys.stderr.isatty():
    sys.stderr = Terminal(sys.stderr)
    os.environ.setdefault("TQDM_MININTERVAL", "1")
    one_row()
from huggingface_hub import hf_hub_download
repo, name, local = sys.argv[1], sys.argv[2], sys.argv[3]
if name == local:
    path = hf_hub_download(repo_id=repo, filename=name, local_dir="models")
else:
    got = hf_hub_download(repo_id=repo, filename=name,
                          local_dir=os.path.join("models", ".download"))
    path = os.path.join("models", local)
    os.replace(got, path)
print(f"    saved: {path} ({os.path.getsize(path)/1e9:.1f} GB)")
'''


# ── macOS and Linux ─────────────────────────────────────────


def update_command():
    """kiln update for this platform, by full path, so it runs from any
    directory: update.bat on Windows, kiln.sh update elsewhere (macOS,
    Linux, WSL)."""
    if os.name == "nt":
        # /s strips exactly the outer pair of quotes, keeping the inner
        # ones around a path with spaces or parentheses, as control.py
        # runs kiln.bat.
        return 'cmd.exe /d /s /c ""%s""' % os.path.join(ROOT, "scripts", "windows",
                                                        "update.bat")
    return ["bash", os.path.join(ROOT, "kiln.sh"), "update"]


def at_terminal():
    """Someone at a terminal can answer on stdin. On Windows NUL is a
    character device, so isatty says yes to it too, as when kiln tui
    runs this with stdin closed: there, only a console counts."""
    if not os.isatty(0):
        return False
    if os.name != "nt":
        return True
    try:
        import ctypes
        import msvcrt
        mode = ctypes.c_uint32()
        return bool(ctypes.windll.kernel32.GetConsoleMode(
            msvcrt.get_osfhandle(0), ctypes.byref(mode)))
    except (ImportError, AttributeError, OSError):
        return False


def build_too_old(vid):
    """True, having said why, when the llama.cpp in llama-bin/ is older
    than this model needs and kiln update could not bring it up to date.
    kiln start would refuse it, so the download would only be wasted
    disk. A build that is missing or cannot be read is let through:
    kiln start says the rest."""
    need = int(kv("--variant", vid).get("V_MIN_BUILD") or 0)
    exe = os.path.join(ROOT, "llama-bin",
                       "llama-server.exe" if os.name == "nt" else "llama-server")
    if not need or not os.path.isfile(exe):
        return False
    have = int(kv("--build", exe).get("BUILD") or 0)
    if not have or have >= need:
        return False
    say(" This model needs llama.cpp b%d or newer, and this one is b%d." % (need, have),
        " kiln update installs the newest build for every model, and keeps",
        " this one in llama-bin-b%d to go back to if one runs slower on it." % have, "")
    # Asked only at a terminal. kiln tui runs this with stdin closed,
    # once its download dialog has said the same.
    if at_terminal() and ask(" Upgrade llama.cpp now? [Y/n] ").strip().lower().startswith("n"):
        say("", " llama.cpp was left as it was, and nothing was downloaded.")
        return True
    # No stdin: update.bat ends on a pause, which would hold the
    # download up until a key was pressed.
    rc = subprocess.call(update_command(), stdin=subprocess.DEVNULL)
    if rc == 0:
        have = int(kv("--build", exe).get("BUILD") or 0)
        if not have or have >= need:
            say("", " llama.cpp is up to date. On to the download.", "")
            return False
        say("", " The newest llama.cpp is b%d, still older than b%d. Nothing was" % (have, need),
            " downloaded. Try again once llama.cpp has published a newer build.")
        return True
    say("", " llama.cpp could not be upgraded, so nothing was downloaded. Once",
        " what is said above is fixed, run kiln update, then download again.")
    return True


def fetch_unix(repo, name, local=""):
    """NAME from REPO into models/LOCAL, which defaults to NAME. A
    different LOCAL is how two publishers' files of the same name
    (unsloth's mmproj-F16.gguf, for Qwen and for Gemma) both fit in
    models/: it downloads aside, then moves into place."""
    local = local or name
    if os.path.isfile(os.path.join("models", local)):
        print("[OK] already present: %s" % local)
        return 0
    print("[*] Downloading %s from %s ..." % (name, repo))
    rc = subprocess.run([PY, "-", repo, name, local], input=FETCH,
                        universal_newlines=True).returncode
    # A fetch killed by a signal exits 128+N, as the shell reported it.
    return 128 - rc if rc < 0 else rc


def unix():
    env = os.environ
    vid, quants = env["V_ID"], env.get("V_QUANTS", "")
    plan = dict.fromkeys(SIDE + ("REC_QUANT", "REC_TOTAL_GB", "TIER_LABEL", "GPU_NAME"), "")
    plan.update(REC_CTX="0", REC_BELOW_MIN="0", REC_BELOW_QUALITY="0", VRAM_MIB="0", PROBED="0")
    # An explicit QUANT pins the plan to that file; otherwise the card
    # chooses. Either way the same call resolves which MTP head and
    # which mmproj precision fit alongside it.
    if build_too_old(vid):
        return 1
    quant = env.get("QUANT", "")
    # A quant this model does not have would fetch a file that is not
    # there. Since Qwen4 became the pick on 32 GB, QUANT= on its own
    # often means the 27B's quants, so say how to name that model.
    if quant and quants and quant not in quants.split():
        say(" %s has no %s quant; it has %s." % (env.get("V_LABEL") or vid, quant, quants))
        if vid != "base":
            say(" For the Qwen3.8 27B, name it too:  VARIANT=base QUANT=%s ./kiln.sh get" % quant)
        return 1
    got = kv("--recommend", "--family", vid, *(["--quant", quant] if quant else []))
    plan.update((k, v) for k, v in got.items() if k in plan)
    quant = quant or plan["REC_QUANT"]
    if not quant:
        # No GPU information, or nothing in this family loads on it. The
        # historical default, rather than refusing: the user may be
        # downloading on one machine to run on another. A family without
        # that quant (Inkling) takes its smallest.
        quant = "Q5_K_M" if vid in ("9b", "4b") else "UD-Q5_K_XL"
        if quants and " %s " % quant not in " %s " % quants:
            quant = quants.split(" ")[-1]
        say("NOTE: could not size this GPU; defaulting to %s." % quant,
            "      Set QUANT=... if that is not what you want.")

    file = "%s-%s%s.gguf" % (env["V_PREFIX"], quant, env.get("V_SPLIT", ""))
    # Every file of the quant, part 1 last: it is the one the start
    # scripts look for, so it must not exist before the rest do.
    files = lines("--files", vid, "--quant", quant) or [file]
    say(RULE, " Download: %s (%s)" % (env["V_LABEL"], quant), " Source: %s" % env["V_REPO"])
    if len(files) > 1:
        print(" Files  : %d parts, loaded as %s" % (len(files), file))
    if plan["PROBED"] == "1":
        print(" Detected: %s (%s MiB) -- %s" % (plan["GPU_NAME"], plan["VRAM_MIB"], plan["TIER_LABEL"]))
        if int(plan["REC_CTX"] or 0) > 0:
            print(" Context : %dK tokens on this GPU" % (int(plan["REC_CTX"]) // 1024))
    if env.get("V_THIRD_PARTY") == "1":
        say("", " NOTE: this is a third-party distillation, not a Qwen",
            "       release, and has no MTP head or vision tower.")
    if plan["REC_BELOW_MIN"] == "1":
        say("", " [WARN] this leaves less context than agentic coding really",
            "        wants. A smaller quant, or a smaller model, would",
            "        give you a much larger window.")
    if plan["REC_BELOW_QUALITY"] == "1":
        say("", " NOTE: a low-bit quant, below the quality floor; expect weaker output.")
    say(RULE, "")

    # Fedora and Debian refuse a plain pip install into the system
    # interpreter (PEP 668). Use huggingface_hub if it is already
    # importable. Otherwise try a normal install, then a user install
    # that is allowed to touch an externally managed environment. The
    # first one's error wall is not shown (a simulated first-time user
    # took it for the download failing); the retry's still is.
    pip = [PY, "-m", "pip", "install", "-q"]
    user = ["--user", "--break-system-packages"]
    if can_import("huggingface_hub"):
        print("[OK] huggingface_hub already available.")
    else:
        print("[*] Installing huggingface_hub...")
        if subprocess.call(pip + ["huggingface_hub>=0.22"], stderr=subprocess.DEVNULL):
            print("[*] System pip refused the install. Retrying for this user only.")
            rc = subprocess.call(pip + user + ["huggingface_hub>=0.22"])
            if rc:
                return rc
    # Optional. A missing module makes huggingface_hub abort the whole
    # download when this variable is set, so only turn it on when the
    # import works. Failure to install it is not fatal.
    if not can_import("hf_transfer"):
        subprocess.call(pip + user + ["hf_transfer"], stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL)
    if can_import("hf_transfer"):
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    else:
        print("[*] hf_transfer is not installed. The download still works, just slower.")

    os.makedirs("models", exist_ok=True)
    jobs = [(env["V_REPO"], f) for f in files]
    # Only for families that have them, and only when the card left
    # room for them -- hardware.py returns empty names otherwise.
    for kind in ("MMPROJ", "MTP"):
        if plan["REC_%s_FILE" % kind]:
            jobs.append(tuple(plan["REC_%s_%s" % (kind, k)] for k in ("REPO", "FILE", "LOCAL")))
    for job in jobs:
        rc = fetch_unix(*job)
        if rc:
            return rc
    say("", "Done. Launch with VARIANT=%s ./kiln.sh start" % vid)
    return 0


# ── Windows ─────────────────────────────────────────────────
# What lib_variants.bat accepted, in any case, when hardware.py did not.
ALIASES = {"base": "base", "stock": "base", "ablit": "ablit", "abliterated": "ablit"}
# Menu order, the same as launch.bat's: choice N is BUILDS[N-1].
BUILDS = ("qwen4-35b", "qwen4-35b-ablit", "base", "ablit", "9b", "4b",
          "gemma-31b", "gemma-26b", "gemma-12b", "gemma-e4b",
          "inkling-mini", "inkling-mini-ablit", "glimmer-30b")
# The first six are marked with the recommendation; these follow them.
BUILD_MENU = """\
    [7] Gemma 4 31B              Google, dense, 32 GB and up
    [8] Gemma 4 26B-A4B          Google, MoE, 3.8B active, fast
    [9] Gemma 4 12B              Google, dense, 12-16 GB
   [10] Gemma 4 E4B              Google, small, weak at tool calls
   [11] Inkling 2 Mini           Thinking Machines, MoE, 24 GB and up
   [12] Inkling 2 Mini abliterated  refusal behaviour removed
   [13] Muse Glimmer 1.5 30B     Meta, dense, 24 GB and up

     * = fits this machine best

  1 and 2 are Qwen4-35B-A3B, stock and abliterated: MTP head and
  vision, and they need llama.cpp b13005 or newer. The two share
  the MTP head and the vision projector.

  5 and 6 are Empero's distillations of Qwen3.8-2.4T-A95B into
  the smaller Qwen3.5 architectures. They are NOT Qwen releases
  and have no MTP head and no vision tower, but they beat a 27B
  crushed into 2 bits on a small card.

  7 to 10 are Gemma 4, which kiln never picks on its own. Each has
  an MTP head and vision, and needs llama.cpp b11059 or newer.

  11 and 12 are Inkling 2 Mini, stock and abliterated, also opt-in:
  vision, no MTP head, and they need llama.cpp b12942 or newer.
  The two share a vision projector.

  13 is Muse Glimmer 1.5, also opt-in: vision, a DFlash drafter in
  place of an MTP head, and it needs llama.cpp b13489 or newer.
"""


def ask(prompt):
    """cmd's set /p: the prompt, then one line. Read a byte at a time so
    the rest of the input is left for whatever reads it next."""
    sys.stdout.write(prompt)
    sys.stdout.flush()
    got = b""
    while not got.endswith(b"\n"):
        byte = os.read(0, 1)
        if not byte:
            break
        got += byte
    return got.decode(errors="replace").rstrip("\r\n")


def quant_menu(vid, draft="MTP"):
    """The quant rows from the registry, the default row's number and the
    choice made. Sizes and context estimates both come from hardware.py,
    so the number shown and the number the space check uses agree. draft
    is what the family's draft model is called (V_DRAFT_NAME)."""
    say(" Weight quant options:", "")
    rows, default = [], ""
    for line in lines("--quants", vid):
        # cmd's for /f: empty fields vanish and the rest move up.
        t = ([x for x in line.split("|") if x] + [""] * 7)[:7]
        rows.append(t)
        mark = " "
        if t[6] == "1":
            mark, default = "*", str(len(rows))
        note = ("does not fit this GPU" if t[5] == "0" else
                "%dK ctx, %s %s, vision %s" % (int(t[2]) // 1024, draft,
                                               t[3], t[4]))
        print("   %s [%d] %s   %s GB   %s" % (mark, len(rows), t[0], t[1], note))
    if not rows:
        return rows, default, ""
    say("", "     * = recommended for this machine", "")
    # Nothing is marked when no quant fits this card comfortably. The
    # last row is the smallest; row 1, the biggest download on offer,
    # is the wrong default for a small card.
    if not default:
        default = str(len(rows))
        say(" No quant is a comfortable fit for this GPU, so the default is the smallest.", "")
    return rows, default, ask("Enter choice [1-%d] (default=%s): " % (len(rows), default)) or default


def space_ok(total_gb):
    """Free space on the checkout's own drive, in GB of 10^9 bytes, the
    unit of the sizes shown, with 5 GB of working margin."""
    need = float(total_gb) + 5
    try:
        free = shutil.disk_usage(".").free / 1e9
    except Exception:
        # A free-space query that fails counts as not enough room, so
        # the user still gets the "Continue anyway?" choice.
        traceback.print_exc()
        return False
    print("  Free space on {} : {:.1f} GB".format(os.path.splitdrive(os.path.abspath("."))[0], free))
    print("  Recommended free  : {:.1f} GB  (includes 5 GB working margin)".format(need))
    return free >= need


def fetch_windows(repo, target, local=""):
    local = local or target
    if os.path.exists(os.path.join("models", local)):
        print(" [OK] already present: %s" % local)
        return True
    say("", " [*] Downloading %s from %s ..." % (target, repo))
    return subprocess.run([PY, "-", repo, target, local], input=FETCH,
                          universal_newlines=True).returncode == 0


def windows(want):
    # The recommendation comes first, so the menus can mark it.
    plan = dict(PROBED="0", VRAM_MIB="0", TIER_LABEL="", REC_FAMILY="", REC_QUANT="")
    plan.update(kv("--recommend"))
    print(RULE)
    if plan["PROBED"] == "1":
        say(" Detected: %s  (%s MiB)" % (plan.get("GPU_NAME", ""), plan["VRAM_MIB"]),
            " Tier    : %s" % plan["TIER_LABEL"])
    else:
        say(" No GPU detected (is nvidia-smi on PATH?).",
            " Sizes below are shown without a context estimate.")
    say(RULE, "")

    if not want:
        marks = ["*" if plan["REC_FAMILY"] == f else " " for f in BUILDS[:6]]
        say(" Which build?", "",
            "  %s [1] Qwen4-35B-A3B            Qwen's newest, MoE, 32 GB and up" % marks[0],
            "  %s [2] Qwen4-35B-A3B abliterated  refusal behaviour removed" % marks[1],
            "  %s [3] Qwen3.8-27B              stock Qwen release" % marks[2],
            "  %s [4] Qwen3.8-27B abliterated  refusal behaviour removed" % marks[3],
            "  %s [5] Qwen3.8-9B distill       third-party, text-only" % marks[4],
            "  %s [6] Qwen3.8-4B distill       third-party, text-only" % marks[5])
        sys.stdout.write(BUILD_MENU + "\n")
        choice = ask("Enter choice [1-13] (default=recommended): ")
        if not choice:
            want = plan["REC_FAMILY"] or "base"
        want = dict(zip(map(str, range(1, len(BUILDS) + 1)), BUILDS)).get(choice, want)

    v = kv("--variant", want)
    if not v.get("V_ID") and want.lower() in ALIASES:
        v = kv("--variant", ALIASES[want.lower()])
    if not v.get("V_ID"):
        print(' ERROR: unknown variant "%s" -- see kiln help for the list.' % want)
        return 1
    vid = v["V_ID"]
    say("", RULE, " Download: %s" % v["V_LABEL"], " Source: %s" % v["V_REPO"], RULE, "")
    if build_too_old(vid):
        return 1

    # The draft model's name, for a family whose one is no MTP head.
    draft = v.get("V_DRAFT_NAME") or "MTP"
    rows, default, choice = quant_menu(vid, draft)
    if not rows:
        print(" ERROR: could not read the quant list from hardware.py.")
        return 1
    # Validated before use: an out-of-range pick once downloaded "-.gguf".
    pick = dict((str(i), r) for i, r in enumerate(rows, 1)).get(choice)
    if not pick:
        print(" Invalid choice.")
        return 1
    quant, size = pick[0], pick[1]

    # The full plan for that exact quant: the MTP head and mmproj that fit
    # alongside it. On a 24 GB card that is the q4_0 head rather than
    # q8_0 -- 1.4 GB smaller, and the difference between keeping
    # speculative decoding and losing it.
    plan.update(dict.fromkeys(SIDE, ""), REC_CTX="0", REC_TOTAL_GB=size,
                REC_BELOW_MIN="0", REC_BELOW_QUALITY="0")
    plan.update(kv("--recommend", "--family", vid, "--quant", quant))
    file = "%s-%s%s.gguf" % (v["V_PREFIX"], quant, v.get("V_SPLIT", ""))
    say("", " Will download:", "   weights : %s  (~%s GB)" % (file, size))
    if v.get("V_SPLIT"):
        print("             and the parts after it, which llama.cpp loads with it")
    if plan.get("REC_MTP_FILE"):
        print("   %s: %s" % ("MTP head" if draft == "MTP" else "drafter ",
                             plan.get("REC_MTP_LOCAL", "")))
    if plan.get("REC_MMPROJ_FILE"):
        print("   vision  : %s" % plan.get("REC_MMPROJ_LOCAL", ""))
    if plan["PROBED"] == "1":
        say("", "   context : %dK tokens on this GPU" % (int(plan["REC_CTX"]) // 1024))
    if plan["REC_BELOW_MIN"] == "1":
        say("", " [WARN] this leaves less context than agentic coding really",
            "        wants. A smaller quant, or one of the distill builds,",
            "        would give you a much larger window.")
    if plan["REC_BELOW_QUALITY"] == "1":
        say("", " NOTE: a low-bit quant, below the quality floor; expect weaker output.")
    print()

    ok = space_ok(plan["REC_TOTAL_GB"])
    print()
    if not ok:
        say(" WARNING: not enough free space. Run: kiln clean", "")
        # set /p leaves the variable as it was when nothing is typed.
        if (ask("Continue anyway? [y/N]: ") or os.environ.get("GOON", "")).lower() != "y":
            return 2

    print(" Installing/upgrading huggingface_hub...")
    subprocess.call([PY, "-m", "pip", "install", "-q", "huggingface_hub>=0.22", "hf_transfer"])
    # hf_transfer gives a large speedup on multi-GB files over fast links.
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    if not os.path.exists("models"):
        os.mkdir("models")

    # Each file of the quant, part 1 last, stopping at the first failure.
    files = lines("--files", vid, "--quant", quant)
    ok = all(fetch_windows(v["V_REPO"], f) for f in files) if files else \
        fetch_windows(v["V_REPO"], file)
    for kind in ("MMPROJ", "MTP"):
        if ok and plan.get("REC_%s_FILE" % kind):
            ok = fetch_windows(*(plan.get("REC_%s_%s" % (kind, k), "") for k in ("REPO", "FILE", "LOCAL")))
    if not ok:
        say("", " ERROR: a download failed. Re-running this script resumes",
            " from where it stopped.")
        return 1
    say("", RULE, " Download complete: %s" % file, "", " Launch it with:",
        "     kiln start            (picks between installed builds)",
        " or  kiln start %s" % vid, "",
        " The start script finds the quant on its own and sizes the",
        " context to this GPU -- nothing to edit if you did not take",
        " the default.", RULE)
    return 0


def main(argv):
    sys.stdout.reconfigure(line_buffering=True)
    try:
        if argv[1:2] == ["windows"]:
            return windows(argv[2] if len(argv) > 2 else "")
        return unix()
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main(sys.argv))
