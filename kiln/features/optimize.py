"""Adapt a sized launch after the old server releases its memory.

The launchers call --plan once, --retry only after an early exit, and
--remember only after readiness. No pending state on disk: an interrupted
or failed load cannot replace a working window. Only numbers and a hex
key cross back into the shell.

--plan and --retry also write what they chose, and why, to LAST, which
kiln tui shows as its Window line. Nothing reads it to decide anything.
"""
import argparse
import hashlib
import json
import os
import re
import sys

from kiln.core import config, control, features, hardware, plan, platform, server, util
from kiln.core.paths import ROOT, STATE_DIR

PATH = os.path.join(STATE_DIR, "optimize.json")
# The last start's window: {"model", "planned", "window", "slots", "why",
# "used_mib", "vram_mib"}. why: "full" (the estimate), "busy" (other
# apps hold VRAM), "remembered" (a window that worked before under the
# same pressure) or "retry" (after running out of memory).
LAST = os.path.join(STATE_DIR, "optimize-last.json")
MAX_PROFILES = 32
MAX_RETRIES = 2
MIN_WINDOW = 8192
# Match allocation errors, never generic "failed to load model", an
# unsupported flag, a size estimate or a process exit code on its own.
OOM = re.compile(
    rb"out of (?:device |gpu |video |host )?memory|out of vram|"
    rb"VK_ERROR_OUT_OF_(?:DEVICE|HOST)_MEMORY|hipErrorOutOfMemory|"
    rb"CUDA_ERROR_OUT_OF_MEMORY|cudaErrorMemoryAllocation|"
    rb"(?:cuda|hip)Malloc\w* failed|"
    rb"(?:failed to allocate|could not allocate|cannot allocate) "
    rb"[^\r\n]{0,160}(?:buffer|memory|MiB|GiB|bytes|cache)|"
    rb"(?:ggml_\w+_alloc_buffer|ggml_backend_\w+_buffer_type_alloc_buffer)"
    rb"[^\r\n]{0,100}failed", re.I)


def memory_failure(log):
    try:
        with open(log, "rb") as fh:
            fh.seek(max(0, os.fstat(fh.fileno()).st_size - 65536))
            return bool(OOM.search(fh.read(65536)))
    except OSError:
        return False


def retry_window(log, ctx, retries):
    """Try successively smaller KV caches, stopping at a usable window."""
    if not 0 <= retries < MAX_RETRIES or ctx <= MIN_WINDOW or not memory_failure(log):
        return 0
    block = hardware.CTX_BLOCK
    return max(MIN_WINDOW, (ctx * 3 // 4 // block) * block)


def available(vram, sample):
    """The regular sizing function already leaves DRIVER_RESERVE free.
    Charge other applications only for usage beyond that allowance."""
    if not sample or sample.get("total_mib") != vram:
        return vram
    used = sample.get("used_mib", -1)
    if not isinstance(used, (float, int)) or not 0 <= used <= vram:
        return vram
    return min(vram, int(vram - used) + hardware.DRIVER_RESERVE)


def profiles():
    rows = config.read(PATH).get("profiles")
    if not isinstance(rows, list):
        return []
    return [r for r in rows if isinstance(r, dict)
            and isinstance(r.get("key"), str)
            and isinstance(r.get("model"), str)
            and isinstance(r.get("platform"), str)
            and all(type(r.get(k)) is int and 0 < r[k] < 2**31
                    for k in ("build", "limit", "ctx", "slots"))
            and r["ctx"] <= r["limit"]][:MAX_PROFILES]


def remember(key, model, build, limit, ctx, slots):
    if not build or not re.fullmatch("[0-9a-f]{64}", key):
        return
    row = dict(key=key, model=os.path.basename(model), platform=platform.environment(),
               build=build, limit=limit, ctx=ctx, slots=slots)
    rows = profiles()
    # A larger window that worked on this same card is not given up for
    # one opened after a passing shortage.
    if any(r["key"] == key and r["build"] == build and r["ctx"] > ctx for r in rows):
        return
    rows = [r for r in rows if r["key"] != key]
    config.write({"profiles": ([row] + rows)[:MAX_PROFILES]}, PATH)


def launch(files, ctx, slots, facts=None):
    """Return the ceiling for today's load, a known-good window under
    that ceiling, and the identity to remember after the server answers.
    facts, a dict, is given the card's memory, what was in use and the
    slots a window cut down for it was sized for."""
    gpu = hardware.detect_gpu()
    vram, _, vendor = gpu
    sample = hardware.gpu_now() if vendor == "nvidia" else None
    budget = available(vram, sample)
    if facts is not None:
        facts.update(vram_mib=vram, used_mib=int((sample or {}).get(
            "used_mib") or 0) if budget < vram else 0)
    limit = ctx
    if budget < vram:
        fam = hardware.family_of(os.path.basename(files[0])) or "base"
        whole = plan.planned_ctx(fam, files, budget)
        count = fitting_slots(whole, slots)
        sized = whole if count == 1 else plan.planned_ctx(fam, files, budget, count)
        # Leave the final decision to llama.cpp even on a busy card.
        limit = min(ctx, max(MIN_WINDOW, sized))
        if facts is not None:
            facts["slots"] = count
    build = hardware.llama_build(control.llama_binary())
    key = ""
    if build and vram:
        sizes = [(os.path.basename(p), hardware.weights_bytes(p) if i == 0
                  else os.path.getsize(p)) if p else None for i, p in enumerate(files)]
        # A model's maximum can cap both estimates. Keep a recovery
        # under pressure separate even when the ceilings are identical.
        identity = [platform.environment(), gpu, hardware.ON_CUDA, build,
                    sizes, ctx, slots, config.slots_forced(), hardware.MIN_CTX,
                    limit, budget < vram]
        key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
        for row in profiles():
            if (row["key"] == key and row["build"] == build and row["limit"] == limit
                    and MIN_WINDOW <= row["ctx"] < limit
                    and row["ctx"] % hardware.CTX_BLOCK == 0):
                return limit, row["ctx"], key, build
    return limit, limit, key, build


def under_new_pressure(doc):
    """Whether other apps hold clearly more VRAM than when --plan looked.
    doc is LAST. Asked once the failed server has gone."""
    vram, used = doc.get("vram_mib"), doc.get("used_mib")
    if type(vram) is not int or type(used) is not int:
        return False
    before = available(vram, {"total_mib": vram, "used_mib": used})
    # 256 MiB: a desktop's own use goes up and down by less.
    return available(vram, hardware.gpu_now()) < before - 256


def fitting_slots(ctx, slots):
    return slots if config.slots_forced() else min(slots, hardware.slots_for(ctx))


def note(doc):
    """Write LAST: what this start chose. Never fails the start."""
    try:
        config.write(doc, LAST)
    except (OSError, ValueError):
        pass


def last():
    """LAST as written, or {}: quietly, as kiln tui reads it."""
    return util.read_json(LAST)


def board_row(ctx):
    """For kiln tui's Window line: the last start's choice, and whether
    KILN_NO_OPTIMIZE leaves the optimizer out of starts made from here."""
    return {"last": last(), "env_off": bool(os.environ.get("KILN_NO_OPTIMIZE"))}


def emit_window(ctx, slots):
    print("OPT_CTX=%d" % ctx)
    print("OPT_SLOTS=%d" % slots)
    print("OPT_SESSION=%d" % hardware.session_ctx(ctx, slots))
    print("OPT_SUGGESTED=%d" % hardware.slots_for(ctx))


def restore():
    """An explicit, offline reversal of kiln update. Never overwrite a
    backup or stop a server. Only use numbered folders in this checkout."""
    plat = control.platform_id()
    port = control.server_port(plat)
    if control.processes(plat, port)[0] or server.listening(port):
        raise ValueError("Stop the server with kiln stop before restoring a build.")
    exe = control.llama_binary()
    current = hardware.llama_build(exe)
    live = os.path.dirname(exe)
    if not current or os.path.islink(live):
        raise ValueError("Cannot identify the installed llama.cpp build.")
    aside = os.path.join(ROOT, "llama-bin-b%d" % current)
    if os.path.lexists(aside):
        raise ValueError("%s already exists. No builds moved." % os.path.basename(aside))
    for row in profiles():
        build = row["build"]
        if row["platform"] != platform.environment() or build >= current:
            continue
        backup = os.path.join(ROOT, "llama-bin-b%d" % build)
        candidate = os.path.join(backup, os.path.basename(exe))
        if (not os.path.isfile(candidate) or os.path.islink(backup)
                or os.path.islink(candidate) or hardware.llama_build(candidate) != build):
            continue
        os.rename(live, aside)
        try:
            os.rename(backup, live)
        except BaseException:
            os.rename(aside, live)
            raise
        print("Restored llama.cpp b%d. Kept b%d in %s. Run kiln start."
              % (build, current, os.path.basename(aside)))
        return
    raise ValueError("No older working build with a matching local backup.")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="kiln optimize", allow_abbrev=False,
                                     description="Show successful launches, most recent first.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--reset", action="store_true", help="forget saved launch settings")
    group.add_argument("--restore", action="store_true",
                       help="restore the last working older llama.cpp backup while stopped")
    group.add_argument("--plan", nargs=5, help=argparse.SUPPRESS)
    group.add_argument("--retry", nargs=4, help=argparse.SUPPRESS)
    group.add_argument("--remember", nargs=6, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        if args.plan or args.retry or args.remember:
            if os.environ.get("KILN_NO_OPTIMIZE") or not features.is_on("optimize"):
                return 0
        if args.plan:
            model, draft, mm, ctx, slots = args.plan
            ctx, slots = int(ctx), int(slots)
            if ctx <= 0:
                return 0
            facts = {}
            limit, window, key, build = launch((model, draft, mm), ctx, slots, facts)
            # A window sized here was sized for a number of slots. Counted
            # again from the smaller result, it could come out one short.
            opened = (slots if window == ctx else facts["slots"] if window == limit
                      else fitting_slots(window, slots))
            note(dict(facts, model=os.path.basename(model), planned=ctx,
                      window=window, slots=opened,
                      why="remembered" if window < limit else
                      "busy" if limit < ctx else "full"))
            print("OPT_KEY=" + key)
            print("OPT_BUILD=%d" % build)
            print("OPT_LIMIT=%d" % limit)
            emit_window(window, opened)
        elif args.retry:
            log, ctx, slots, retries = args.retry
            window = retry_window(log, int(ctx), int(retries))
            if window:
                opened = fitting_slots(window, int(slots))
                doc = last()
                note(dict(doc, window=window, slots=opened, why="retry",
                          planned=doc.get("planned") or int(ctx)))
                emit_window(window, opened)
                if under_new_pressure(doc):
                    # The key is for the card as --plan saw it. Remembered
                    # there, the smaller window would outlast the app that
                    # took the memory. Without a key nothing is saved.
                    print("OPT_KEY=")
            elif memory_failure(log):
                print("Still out of memory. Close other GPU apps, try kiln start --no-mtp "
                      "or choose a smaller quant with kiln get.", file=sys.stderr)
        elif args.remember:
            key, model, build, limit, ctx, slots = args.remember
            remember(key, model, int(build), int(limit), int(ctx), int(slots))
        elif args.restore:
            restore()
        elif args.reset:
            config.write({"profiles": []}, PATH)
            print("Forgot saved launch settings. The next start will size afresh.")
        else:
            rows = profiles()
            if not rows:
                print("No working windows saved yet. Run kiln start.")
            for row in rows:
                print("%s  b%d  %s  %d tokens, %d slot(s)%s" % (
                    row["platform"], row["build"], row["model"], row["ctx"], row["slots"],
                    " (recovered from %d)" % row["limit"] if row["ctx"] < row["limit"] else ""))
        return 0
    except (ValueError, OSError) as e:
        print("kiln optimize: %s" % e, file=sys.stderr)
        return 1


FEATURE = features.Feature(
    "optimize", "Size for free VRAM and recover from memory errors at startup",
    verbs=("optimize",), board_rows=board_row)


if __name__ == "__main__":
    sys.exit(main())
