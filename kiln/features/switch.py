"""Change models on kiln's existing endpoint.

The regular launchers still own all model flags and memory recovery.
They call --handoff immediately before stopping the old server, then
return at readiness. Only a verified replacement runs the client hooks.

A switch is cancelled by removing its pending file: kiln stop (the stop
hook), kiln switch --cancel (c in kiln tui) and Ctrl+C all do. Before
the handoff nothing changes. After it, the load is stopped and nothing
serves, as with kiln stop.
"""
import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import os
import signal
import struct
import subprocess
import sys
import time

from kiln.backends import gguf
from kiln.core import config, control, features, hardware, inventory, plan, server, util
from kiln.core.paths import ROOT, STATE_DIR

HISTORY = os.path.join(STATE_DIR, "switch.json")
PENDING = os.path.join(STATE_DIR, "switch-pending.json")
LOCK = os.path.join(STATE_DIR, "switch.lock")
WAIT = 120
CANCELLED = -1   # launch(): the switch was cancelled, the launcher ended
POSIX = os.name != "nt"


@dataclass(frozen=True)
class Setup:
    variant: str
    quant: str
    no_mtp: bool = False

    @property
    def label(self):
        return "%s %s%s" % (self.variant, self.quant, " --no-mtp" if self.no_mtp else "")


def saved(which):
    row = config.read(HISTORY).get(which)
    if not isinstance(row, dict):
        return None
    v, q = row.get("variant"), row.get("quant")
    if (isinstance(v, str) and v in hardware.MODELS and isinstance(q, str)
            and q in dict(hardware.MODELS[v]["quants"])):
        return Setup(v, q, row.get("no_mtp") is True)
    return None


def remember(now, before):
    if not before or now == before:
        before = saved("previous")
    config.write({"current": asdict(now), "previous": asdict(before) if before else None},
                 HISTORY)


def on_ready(ctx):
    """A normal start knows whether --no-mtp was used. /props does not."""
    name = os.path.basename(os.environ.get("KILN_STARTED_MODEL", ""))
    variant = hardware.family_of(name) if name else None
    if variant and not os.environ.get("KILN_BENCHMARK"):
        quant = hardware.served_quant(hardware.MODELS[variant]["alias"], name)
        if quant:
            remember(Setup(variant, quant, os.environ.get("KILN_STARTED_NO_MTP") == "1"),
                     saved("current"))


def cancel(ctx=None):
    # An explicit kiln stop during a load must not bring the old model back.
    try:
        os.unlink(PENDING)
    except FileNotFoundError:
        pass


@contextmanager
def exclusive():
    """One switch per checkout. The OS releases the lock even on a crash."""
    os.makedirs(STATE_DIR, exist_ok=True)
    with open(LOCK, "a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise ValueError("Another model switch is in progress.") from None
        try:
            yield
        finally:
            cancel()


def current(srv):
    """Only a recognized, authenticated server on our port can be replaced."""
    if srv["shadowed"] or srv["state"] == "foreign":
        raise ValueError("Another service answers on kiln's port. Nothing changed.")
    if srv["state"] == "stopped":
        if server.listening(srv["port"]):
            raise ValueError("Kiln's port is occupied. Nothing changed.")
        return None
    if srv["state"] != "ready":
        raise ValueError("The server is still loading. Wait until it is ready.")
    if not srv["managed"] or not srv["auth"] or not server.read_key():
        raise ValueError("Could not verify kiln's server and key. Run kiln doctor.")
    variant = next((v for v, f in hardware.MODELS.items() if f["alias"] == srv["alias"]), "")
    if not variant:
        raise ValueError("The running model is unknown to kiln. Nothing changed.")
    known = saved("current")
    if known and known.variant == variant and srv["quant"] in ("", known.quant):
        return known
    if not srv["quant"]:
        raise ValueError("Cannot identify the running quant for recovery. Nothing changed.")
    return Setup(variant, srv["quant"])


def preflight(target):
    """Read every selected header while the running model is still usable."""
    v, q = target.variant, target.quant
    fam = hardware.MODELS[v]
    disk = inventory.scan(plan.MODELS_DIR)
    files = plan.on_disk(v, disk)
    if not files or q not in hardware.installed_quants(v, disk):
        # A plain get takes the quant for this card, not the one asked for.
        raise ValueError("Missing or incomplete weights for %s. Run %s." % (
            "%s %s" % (v, q) if q else v,
            "kiln get %s" % v if not q else
            "QUANT=%s kiln get %s" % (q, v) if POSIX else
            "kiln get %s and pick %s" % (v, q)))
    weights = os.path.join(plan.MODELS_DIR, hardware.weights_file(fam, q))
    head = "" if target.no_mtp else files[1]
    try:
        for path in hardware.parts_of(weights) + [head, files[2]]:
            if path:
                gguf.read(path)
    except (ValueError, OSError, OverflowError, struct.error) as exc:
        raise ValueError("Cannot read %s GGUF data. Check the files or run kiln get %s."
                         % (v, v)) from exc
    exe = control.llama_binary()
    if not os.path.isfile(exe) or not os.access(exe, os.X_OK):
        raise ValueError("llama-server is missing. Run kiln setup.")
    required = fam.get("min_build", 0)
    build = hardware.llama_build(exe) if required else 0
    if build and build < required:
        raise ValueError("%s needs llama.cpp b%d or newer. Run kiln update." % (v, required))
    vram = hardware.detect_gpu()[0]
    if vram and not plan.planned_slots(v, (weights, head, files[2]), vram)[0]:
        raise ValueError("%s leaves no room for context. Try a smaller quant." % target.label)


def wait_idle(srv, seconds, wanted=lambda: True):
    """Use only busy flags. Never print or persist the contents of a slot.
    wanted() turns false when the switch is cancelled while it waits."""
    end = time.monotonic() + seconds
    waiting = False
    while True:
        status, body = server.get(srv["local_url"][:-3] + "/slots", server.read_key())
        slots = server.parse_json(body)
        # llama-server answers /slots between two batches, and one batch of
        # a long prompt can take longer than the probe waits. No answer from
        # a server that still takes connections is a busy one.
        if status or not server.listening(srv["port"]):
            if (status != 200 or not isinstance(slots, list) or not slots
                    or not all(isinstance(s, dict) and isinstance(s.get("is_processing"), bool)
                               for s in slots)):
                raise ValueError("Cannot check active replies. Use --force only if it is safe "
                                 "to interrupt them.")
            if not any(s["is_processing"] for s in slots):
                return
        if not wanted():
            raise ValueError("Switch cancelled.")
        left = end - time.monotonic()
        if left <= 0:
            raise ValueError("The model is still busy. Nothing changed. Try --wait with "
                             "more seconds or --force to interrupt replies.")
        if not waiting:
            print("Waiting for active replies to finish...", flush=True)
            waiting = True
        time.sleep(min(0.5, left))


def handoff():
    """Called at the stop boundary, after both launchers' own preflight."""
    pending = config.read(PENDING)
    if not pending:
        raise ValueError("Switch cancelled.")
    srv = control.Control().server()
    live = current(srv)
    if (asdict(live) if live else None) != pending.get("from"):
        raise ValueError("The running model changed. Nothing stopped.")
    if live and not pending.get("force"):
        wait_idle(srv, pending["wait"], lambda: os.path.isfile(PENDING))
    if not os.path.isfile(PENDING):
        raise ValueError("Switch cancelled.")


def launch(ctl, target, before, keep, wait, force):
    args = ["start", target.variant] + (["--no-mtp"] if target.no_mtp else [])
    env = dict(os.environ, QUANT=target.quant, KILN_SWITCH_LOAD="1",
               KILN_SWITCH_KEEP="1" if keep else "", PYTHONUNBUFFERED="1")
    env.pop("KILN_NO_MTP", None)
    env.pop("KILN_STARTED_MODEL", None)
    config.write({"from": asdict(before) if before else None,
                  "wait": wait, "force": force}, PENDING)
    # The new server must outlive the CLI, its terminal and the TUI job.
    proc = subprocess.Popen(ctl.command(args), cwd=ROOT, env=env,
                            stdin=subprocess.DEVNULL, start_new_session=os.name != "nt",
                            **control.quiet())
    try:
        while True:
            try:
                return proc.wait(timeout=0.25)
            except subprocess.TimeoutExpired:
                pass
            if not os.path.isfile(PENDING):
                break
    except KeyboardInterrupt:
        ignore_signals()
        cancel()
    ignore_signals()
    # The launcher is in its own session, so neither a signal to this
    # process nor c in kiln tui reaches it. Left running, it would go on
    # to replace the model with nothing to check it or run the hooks.
    stop_launcher(proc)
    proc.wait()
    return CANCELLED


def stop_launcher(proc):
    """End the launcher and everything it started, a loading server too."""
    if proc.poll() is not None:
        return
    if os.name == "nt":
        control.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)])
    else:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except OSError:
            pass


def cancelled(ctl, old):
    """Say what serves after a cancel. Once the old model has stopped,
    leave nothing half started: no load, no tunnel to an empty port, no
    judge or Cursor pointed at it. That is what kiln stop does."""
    ignore_signals()
    serving = False
    for _ in range(40):
        srv = ctl.server()
        if srv["state"] == "stopped":
            break
        # Twice, a second apart: a killed server can answer for a moment
        # while it exits.
        before, serving = serving, bool(old and matches(srv, old))
        if before and serving:
            print("Switch cancelled. %s is still serving." % old.label)
            return 1
        time.sleep(1 if serving else 0.25)
    # Out of reach of the terminal's Ctrl+C, like this process by now.
    own = ({"creationflags": util.CREATE_NEW_PROCESS_GROUP} if not POSIX
           else {"start_new_session": True})
    subprocess.run(ctl.command(["stop"]), cwd=ROOT, stdin=subprocess.DEVNULL, **own)
    print("Switch cancelled. No model is serving now.")
    if old:
        print("To serve the previous one again: kiln switch %s --quant %s%s"
              % (old.variant, old.quant, " --no-mtp" if old.no_mtp else ""))
    return 1


def finish(srv, target, before):
    try:
        remember(target, before)
    except OSError as e:
        print("Could not save switch history: %s" % e, file=sys.stderr)
    features.run_hook("ready")
    if srv["tunnel"]:
        features.run_hook("ready", srv["tunnel"])
    else:
        features.run_hook("stop")
    print("Serving %s at %s" % (srv["alias"], srv["local_url"]))
    if srv["tunnel"]:
        print("Tunnel: " + srv["tunnel"])
    # Before a failure note on stderr, which a pipe would print first.
    sys.stdout.flush()


def change(ctl, target, old, keep, wait, force):
    if target == old:
        print("Already serving %s. Nothing restarted." % target.label)
        return 0
    print("Checking %s..." % target.label, flush=True)
    preflight(target)
    if old:
        # Refuse to discard the only loaded copy of a deleted model.
        if old.quant not in hardware.installed_quants(old.variant, plan.MODELS_DIR):
            raise ValueError("The running weights are missing from disk. Restore them "
                             "first or use kiln start to replace the model without recovery.")
    rc = launch(ctl, target, old, keep, wait, force)
    if rc == CANCELLED or not os.path.isfile(PENDING):
        return cancelled(ctl, old)
    if rc == 3:
        # The launcher refused before it stopped anything, and said why.
        return 1
    srv = ctl.server()
    if matches(srv, target) and rc == 0:
        finish(srv, target, old)
        return 0
    if old and srv["state"] == "stopped" and not srv["shadowed"]:
        print("Could not load %s. Restoring %s..." % (target.label, old.label), flush=True)
        rc = launch(ctl, old, None, keep, wait, False)
        if rc == CANCELLED or not os.path.isfile(PENDING):
            return cancelled(ctl, old)
        srv = ctl.server()
        if not rc and matches(srv, old):
            finish(srv, old, old)
            print("Switch failed. The previous model is serving again.", file=sys.stderr)
            return 1
    if srv["state"] == "stopped" and keep:
        # A public tunnel must not be left forwarding to an unclaimed port.
        subprocess.run(ctl.command(["stop"]), cwd=ROOT, stdin=subprocess.DEVNULL)
    raise ValueError("Could not verify the requested model. Check kiln status and server.log.")


def start(ctl, target):
    """With nothing to replace, a switch is a plain kiln start: the
    tunnel, the clients and the history as a start sets them up."""
    args = ["start", target.variant] + (["--no-mtp"] if target.no_mtp else [])
    env = dict(os.environ, QUANT=target.quant)
    env.pop("KILN_NO_MTP", None)
    command = ctl.command(args)
    if POSIX:
        # This process becomes the start, so Ctrl+C, a kill and a
        # closing terminal reach it as they reach kiln start.
        return become(command, env)
    proc = subprocess.Popen(command, cwd=ROOT, env=env)
    while True:
        try:
            return proc.wait()
        except KeyboardInterrupt:
            # The start had the same Ctrl+C and stops its own server.
            # Killed now, it would leave that server running.
            continue


def become(command, env):
    sys.stdout.flush()
    sys.stderr.flush()
    os.chdir(ROOT)
    os.execvpe(command[0], command, env)


def matches(srv, target):
    return (srv["state"] == "ready" and srv["auth"] and srv["managed"]
            and not srv["shadowed"] and srv["alias"] == hardware.MODELS[target.variant]["alias"]
            and srv["quant"] in ("", target.quant))


def show(ctl):
    srv = ctl.server()
    previous = saved("previous")
    found = False
    disk = inventory.scan(plan.MODELS_DIR)
    for v, fam in hardware.MODELS.items():
        quants = list(hardware.installed_quants(v, disk))
        if quants:
            found = True
            label = "  (serving)" if srv["alias"] == fam["alias"] else ""
            print("  %-20s %s%s" % (v, ", ".join(quants), label))
    if not found:
        print("No complete models installed. Run kiln get.")
    if previous:
        print("Previous: %s  (kiln switch --back)" % previous.label)


def interrupted(signum, frame):
    raise KeyboardInterrupt


SIGNALS = [getattr(signal, name) for name in ("SIGINT", "SIGTERM", "SIGHUP")
           if hasattr(signal, name)]


def ignore_signals():
    """A cancel is under way: a second one must not cut it short. Not
    SIG_IGN, which kiln stop would inherit."""
    for s in SIGNALS:
        signal.signal(s, lambda signum, frame: None)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="kiln switch", allow_abbrev=False,
                                     description="List installed models or switch on the same endpoint.")
    pick = parser.add_mutually_exclusive_group()
    pick.add_argument("variant", nargs="?", metavar="VARIANT")
    pick.add_argument("--back", action="store_true", help="return to the previous setup")
    pick.add_argument("--cancel", action="store_true",
                      help="stop a switch in progress; before the old model has "
                           "stopped, it keeps serving")
    parser.add_argument("--quant", metavar="NAME", help="select an installed quant")
    parser.add_argument("--no-mtp", action="store_true", help="leave the draft head off")
    timing = parser.add_mutually_exclusive_group()
    timing.add_argument("--wait", type=int, default=WAIT, metavar="SECONDS",
                        help="wait for active replies (default 120 seconds)")
    timing.add_argument("--force", action="store_true", help="skip waiting for active replies")
    parser.add_argument("--handoff", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        if args.handoff:
            handoff()
            return 0
        if args.cancel:
            if not os.path.isfile(PENDING):
                print("No model switch is in progress.")
                return 0
            cancel()
            print("Cancelling the model switch.")
            return 0
        if args.wait < 0:
            parser.error("--wait must be zero or more seconds")
        if not args.variant and (args.no_mtp or args.quant):
            parser.error("--quant and --no-mtp need a variant")
        ctl = control.Control()
        if not args.back and not args.variant:
            show(ctl)
            return 0
        if POSIX:
            # c in kiln tui, pressed twice, and a closing terminal end
            # this with a signal: cancel as Ctrl+C does.
            for s in SIGNALS[1:]:
                signal.signal(s, interrupted)
        with exclusive():
            srv = ctl.server()
            old = current(srv)
            if args.back:
                target = saved("previous")
                if not target:
                    raise ValueError("No previous model saved yet.")
            else:
                v = hardware.VARIANT_ALIASES.get(args.variant, args.variant)
                if v not in hardware.MODELS:
                    raise ValueError("Unknown variant. Run kiln switch to list installed models.")
                q = args.quant or os.environ.get("QUANT") or hardware.on_disk(v, plan.MODELS_DIR)
                target = Setup(v, q, args.no_mtp)
            if old:
                keep = bool(srv["tunnel"] and not os.environ.get("KILN_NO_TUNNEL")
                            and features.is_on("tunnel"))
                return change(ctl, target, old, keep, args.wait, args.force)
            print("No model is serving. Checking %s..." % target.label, flush=True)
            preflight(target)
        # Outside the lock: on macOS and Linux a start stays in the
        # foreground for as long as the server runs.
        return start(ctl, target)
    except (ValueError, OSError) as e:
        print("kiln switch: %s" % e, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


FEATURE = features.Feature(
    "switch", "Change the serving model and recover if the new one fails",
    verbs=("switch",), hooks=(("ready", 5, on_ready), ("stop", 5, cancel)),
    tui_actions={"switch": (["switch"], "Switch to %s")})


if __name__ == "__main__":
    sys.exit(main())
