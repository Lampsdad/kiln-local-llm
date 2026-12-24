#!/usr/bin/env python3
"""
Read kiln's state and run kiln verbs, for front ends that are not a
shell: the terminal UI (tui_app.py) and the benchmark (bench.py).

A FRONT DOOR, NOT A REWRITE
---------------------------
Every action runs a kiln verb -- kiln.bat on Windows, kiln.sh elsewhere
-- exactly as typing it would. The scripts stay the single source of
truth for installing, downloading and launching. This file only reads
state, through the same hardware.py the scripts use, and captures a
verb's output while it runs. What the features add -- the coding tools
on the Clients line, the tunnel, their actions -- comes through the
feature registry (features.py), so a feature that is off is not shown.

Verbs run with stdin closed. Every prompt in the scripts falls back to
its default on empty input: the recommended build and quant, and "no"
to going on past the free-space check. So nothing waits on a keypress
that cannot arrive.

Actions and their arguments are matched against a fixed table
(build_args). Nothing a user types reaches a command line.

THE SERVER OUTLIVES THE FRONT END
---------------------------------
Closing the TUI must not stop llama-server. Verbs run in a console of
their own on Windows and a session of their own elsewhere, so Ctrl+C in
the terminal reaches neither. `kiln stop` is the way to stop the
server, same as without a front end. Anything else still running when
the front end exits, a download say, is cancelled: nobody would be able
to see it any more, and hf_hub_download resumes where it left off.

Output goes to a temporary file rather than a pipe. On Windows,
start.bat launches llama-server with `start /B`, which hands it
start.bat's own stdout. A pipe would stay open for as long as the
server ran and the job would never be seen to finish. A file does not
care who else holds it.
"""

import codecs
import glob
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time

# Importing hardware.py would otherwise leave __pycache__ in the checkout.
sys.dont_write_bytecode = True
# hardware: the registry and the sizing arithmetic. plan: what is on
# disk. server: what answers on the port. features: what the features
# that are on add to the board.
from kiln.core import config  # noqa: E402
from kiln.core import features  # noqa: E402
from kiln.core import hardware  # noqa: E402
from kiln.core import inventory  # noqa: E402
from kiln.core import links  # noqa: E402
from kiln.core import plan  # noqa: E402
from kiln.core import server  # noqa: E402
from kiln.core.paths import ENTRY, ROOT  # noqa: E402

WINDOWS = os.name == "nt"
CREATE_NO_WINDOW = 0x08000000

# Hardware and binaries change only when someone installs something, so
# probing them costs a few seconds once rather than on every poll. A
# finished job drops the cache, since that is when they do change.
SLOW_TTL = 300

KEEP_JOBS = 20


# ---------------------------------------------------------------
#  Where we are
# ---------------------------------------------------------------

def platform_id():
    """What kiln.sh would call this machine, or "windows"."""
    if WINDOWS:
        return "windows"
    if sys.platform == "darwin":
        return "mac"
    try:
        with open("/etc/os-release") as fh:
            for line in fh:
                k, _, v = line.partition("=")
                if k in ("ID", "ID_LIKE") and re.search(
                        r"fedora|rhel|centos", v, re.I):
                    return "fedora"
    except OSError:
        pass
    return "linux"


def start_script(plat):
    if plat == "windows":
        return os.path.join(ROOT, "scripts", "windows", "start.bat")
    return os.path.join(ROOT, "scripts", "unix", "start.sh")


def server_port(plat):
    """The port this platform's start script serves on. Read from the
    script rather than restated here, so the two cannot drift apart.
    Every start script uses 8080."""
    try:
        with open(start_script(plat), encoding="utf-8",
                  errors="replace") as fh:
            for line in fh:
                m = re.match(r"\s*(?:set\s+)?PORT=(\d+)\s*$", line, re.I)
                if m:
                    return int(m.group(1))
    except OSError:
        pass
    return 8080


def llama_binary():
    name = "llama-server.exe" if WINDOWS else "llama-server"
    return os.path.join(ROOT, "llama-bin", name)


def quiet():
    """Popen arguments that stop a console window flashing up for each
    probe when the front end itself has none."""
    return {"creationflags": CREATE_NO_WINDOW} if WINDOWS else {}


def run(argv, timeout=20):
    try:
        return subprocess.run(argv, stdin=subprocess.DEVNULL,
                              capture_output=True, text=True,
                              errors="replace", timeout=timeout, **quiet())
    except (OSError, subprocess.SubprocessError):
        return None


def output(proc):
    return (proc.stdout or "") + (proc.stderr or "") if proc else ""


# ---------------------------------------------------------------
#  Reading state -- the same facts the status board prints
# ---------------------------------------------------------------

def kiln_facts():
    """The checkout's version, and the newer release if there is one.
    Run as its own process, as the board does, so its once-a-day cache
    and KILN_NO_UPDATE_CHECK behave exactly as they do there."""
    proc = run([sys.executable, ENTRY, "selfupdate", "--notice"],
               timeout=30)
    pairs = dict(line.split("=", 1) for line in output(proc).splitlines()
                 if "=" in line)
    return {"version": pairs.get("KILN_VERSION", ""),
            "update": pairs.get("KILN_UPDATE", "")}


def llama_facts():
    exe = llama_binary()
    if not os.path.isfile(exe) or not (WINDOWS or os.access(exe, os.X_OK)):
        return {"installed": False, "build": "", "mtp": False}
    build = hardware.llama_build(exe)
    # MTP speculative decoding merged in b9180. Probe for the flag, as
    # the scripts do, rather than comparing build numbers.
    mtp = "draft-mtp" in output(run([exe, "--help"]))
    return {"installed": True, "build": str(build or ""), "mtp": mtp}


def slow_facts(plat):
    vram, gpu, vendor = hardware.detect_gpu()
    _, tier = hardware.tier_for(vram)
    pick = hardware.recommend(vram) if vram else None
    rec = None
    if pick:
        fam = hardware.MODELS[pick["family"]]
        total = (pick["quant_bytes"]
                 + (fam["mtp_heads"][pick["mtp"]].bytes if pick["mtp"] else 0)
                 + (fam["mmproj"][pick["mmproj"]].bytes
                    if pick["mmproj"] else 0))
        rec = {"family": pick["family"], "label": fam["label"],
               "quant": pick["quant"], "ctx": pick["ctx"],
               "mtp": pick["mtp"] or "", "vision": pick["mmproj"] or "",
               "total_gb": round(total / 1e9, 1),
               "third_party": bool(fam.get("third_party")),
               "below_min": bool(pick.get("below_min"))}
    # What the features that are on read slowly: whether Cursor is on
    # this machine, whether cloudflared is installed.
    feats = features.slow_facts()
    return {
        "kiln": kiln_facts(),
        "llama": llama_facts(),
        "cloudflared": bool((feats.get("tunnel") or {}).get("installed")),
        "machine": {"gpu": gpu, "vendor": vendor, "vram_mib": vram,
                    "tier": tier if vram else "",
                    "cores": hardware.detect_cores(),
                    "ram_mib": hardware.detect_ram_mib()},
        "recommend": rec,
        "feature_facts": feats,
    }


def _exists(name, disk=None):
    if disk is None:
        return hardware.has_bytes(os.path.join(plan.MODELS_DIR, name))
    return bool(disk.size(name))


def removable(fam_id, disk=None):
    """What `kiln rm` would delete for this family, or None when it has
    nothing on disk: the file names, their size together, whether any
    has another name (a hard link), whose space stays in use until that
    name goes too (other_names finds them), and the shared files it
    would keep, as (name, family label)."""
    disk = disk or inventory.scan(plan.MODELS_DIR)
    names, kept = hardware.removable(fam_id, disk)
    if not names:
        return None
    size, linked = 0, False
    for name in names:
        st = disk.entry(name)
        size += st.st_size
        linked = linked or st.st_nlink > 1
    return {"files": names, "gb": round(size / 1e9, 1), "linked": linked,
            "kept": [(n, hardware.MODELS[f]["label"]) for n, f in kept]}


def other_names(fam_id):
    """The other names of the hard-linked files `kiln rm` would delete
    for this family, for D in kiln tui to list before it asks
    (links.plan). Slow: it may look through the disk for up to
    links.LOOK_S, so it is never part of status()."""
    names, _ = hardware.removable(fam_id, plan.MODELS_DIR)
    return links.plan(names, plan.MODELS_DIR)


def model_rows(vram, rec_family, wanted=None):
    """One row per family: what is on disk, the window it would open,
    and what `kiln get` would fetch for it on this card."""
    disk = inventory.scan(plan.MODELS_DIR)
    rows = []
    for fam_id, fam in hardware.MODELS.items():
        files = plan.on_disk(fam_id, disk)
        options = []
        if files:
            if wanted is None:
                wanted = hardware.slots_wanted()
            _, head, projector = files
            for quant in hardware.installed_quants(fam_id, disk):
                path = os.path.join(plan.MODELS_DIR, hardware.weights_file(fam, quant))
                # The window the next start opens, and the slots that
                # share it (kiln slots): each past the first costs a
                # little of the window. `room` is what kiln suggests.
                chosen = (path, head, projector)
                ctx, slots = plan.planned_slots(fam_id, chosen, vram, disk, wanted)
                room = hardware.slots_for(
                    plan.planned_ctx(fam_id, chosen, vram, disk=disk))
                no_mtp = (plan.planned_slots(fam_id, (path, "", projector),
                                             vram, disk, wanted)[0]
                          if head else 0)
                options.append({"quant": quant, "ctx": ctx, "ctx_no_mtp": no_mtp,
                                "slots": slots, "slots_suggested": room})
        primary = options[0] if options else {
            "quant": "", "ctx": 0, "ctx_no_mtp": 0, "slots": 1,
            "slots_suggested": 1}
        # What `kiln get <family>` would fetch: recommend() with the
        # family named, which falls back to a short window or a low-bit
        # quant (and flags it) before it gives up.
        pick = hardware.recommend(vram, family=fam_id) if vram else None
        get = None
        if pick:
            # The shared MTP head and projector are skipped when the
            # exact file is already there, as the download scripts do.
            extra = 0
            if pick["mtp"]:
                head = fam["mtp_heads"][pick["mtp"]]
                extra += 0 if _exists(head.local, disk) else head.bytes
            if pick["mmproj"]:
                proj = fam["mmproj"][pick["mmproj"]]
                extra += 0 if _exists(proj.local, disk) else proj.bytes
            get = {"quant": pick["quant"], "ctx": pick["ctx"],
                   "gb": round((pick["quant_bytes"] + extra) / 1e9, 1),
                   "below_min": bool(pick.get("below_min")),
                   "below_quality": bool(pick.get("below_quality"))}
        rows.append({
            "id": fam_id, "label": fam["label"], "alias": fam["alias"],
            "group": fam["group"],
            # For ranked(): how well this card runs it, and the score
            # it is ordered by (None for a family nobody has rated).
            "fits": fits(get, vram, primary["ctx"]),
            "progress_index": hardware.progress_index(fam_id),
            # The score a list shows where the model has one.
            "intelligence_index": hardware.intelligence_index(fam_id),
            "params": fam["params"], "uncensored": fam["uncensored"],
            "third_party": bool(fam.get("third_party")),
            "min_build": fam["min_build"],
            "mtp": fam["mtp"], "vision": fam["vision"],
            # What its draft model is called: "MTP" and "MTP head", or
            # for Muse Glimmer "DFlash" and "DFlash drafter".
            "draft": hardware.draft_name(fam),
            "draft_noun": hardware.draft_noun(fam),
            **primary, "quant_options": options,
            "has_mtp_head": bool(files and files[1]),
            "get": get, "recommended": fam_id == rec_family,
            # Also set for a download that stopped partway, which has
            # no quant to show but files to clear.
            "disk": removable(fam_id, disk),
        })
    return rows


def fits(get, vram, window=0):
    """How well this card runs a family: "yes"; "tight" when the best
    it can do is a short window or a low-bit quant; "no"; or "unknown"
    with no GPU read, when nothing can be said.

    get is the card's best plan for the family, so it answers for a
    quant on disk as well: no quant does better than it. window is the
    one a quant on disk would open, for the family that has no plan
    and still runs, which is tight at best."""
    if not vram:
        return "unknown"
    if not get:
        return "tight" if window else "no"
    return ("tight" if get.get("below_min") or get.get("below_quality")
            else "yes")


FIT_ORDER = {"yes": 0, "unknown": 0, "tight": 1, "no": 2}


def ranked(rows):
    """Model rows as a list shows them: what this card runs first, and
    of those the smartest at the top (hardware.PROGRESS_INDEX), so the
    first row is the most capable model the machine can run. Then the
    models it runs only with a short window or a low-bit quant, then
    the ones that do not fit, each smartest first. A model nobody has
    rated comes after the rated ones it sits among, and an abliterated
    build right under the model it was made from."""
    place = {r["id"]: i for i, r in enumerate(rows)}

    def key(r):
        score = r.get("progress_index")
        # Its base's place, so that two models with one score do not
        # part an abliterated build from the model above it.
        base = place.get(hardware.RATED_AS.get(r["id"]), place[r["id"]])
        return (FIT_ORDER[r.get("fits", "unknown")], score is None,
                -(score or 0), base, bool(r.get("uncensored")),
                place[r["id"]])
    return sorted(rows, key=key)


# kiln's own quick tunnel is the cloudflared forwarding to its port.
# Any other -- a named tunnel, T3 Code's remote access -- is not ours,
# and must not make a stale log's URL look live. The same rule as
# scripts/unix/lib_tunnel.sh and scripts/windows/kiln_tunnel.ps1.
TUNNEL_ARGS = r"tunnel .*--url http://(localhost|127\.0\.0\.1):%d( |$)"
# The same rule for llama-server: kiln's is the one serving kiln's port,
# as scripts/unix/lib_server.sh finds it.
SERVER_ARGS = r"llama-server.* --port %d( |$)"


def _running(pattern, program):
    """True when a process whose command line matches pattern is program.
    pgrep -f matches the command line, a script's interpreter's too; ps
    names the program (the full path on macOS)."""
    proc = run(["pgrep", "-f", pattern])
    if proc is None or proc.returncode != 0:
        return False
    for pid in proc.stdout.split():
        comm = output(run(["ps", "-o", "comm=", "-p", pid])).strip()
        if os.path.basename(comm) == program:
            return True
    return False


def processes(plat, port):
    """(llama-server running, kiln's tunnel running)."""
    if plat != "windows":
        return (_running(SERVER_ARGS % port, "llama-server"),
                _running(TUNNEL_ARGS % port, "cloudflared"))
    out = output(run(["tasklist", "/NH", "/FO", "CSV"])).lower()

    def ours(exe, script):
        # The command line needs PowerShell, so only ask when some
        # program of that name is running at all.
        if exe not in out:
            return False
        proc = run(["powershell", "-NoProfile", "-ExecutionPolicy",
                    "Bypass", "-File",
                    os.path.join(ROOT, "scripts", "windows", script),
                    "-Port", str(port)])
        return proc is not None and proc.returncode == 0
    return (ours('"llama-server.exe"', "kiln_server.ps1"),
            # winget can keep it as cloudflared-windows-amd64.exe.
            ours('"cloudflared', "kiln_tunnel.ps1"))


def roots(plat, port):
    """Where llama-server may be reached, best first.

    On Windows a WSL or Docker port forward binds 127.0.0.1:<port>, which
    outranks llama-server's 0.0.0.0:<port> -- a container publishing
    8080 is enough. 127.0.0.1 then reaches that program, not the model,
    while the machine's own name still reaches llama-server.
    server.choose_url falls back the same way."""
    out = ["http://127.0.0.1:%d" % port]
    if plat == "windows":
        out.append("http://%s:%d" % (socket.gethostname(), port))
    return out


# Addresses where llama-server has answered a keyless /health with its
# own 401. Builds that guard /health (b12608 does) log "unauthorized:
# Invalid API Key" for every keyless probe, which from the TUI's poll
# was one warning every 3 s in server.log. Once a server has identified
# itself this way, later probes send the key first. Any probe that finds
# nothing there, or another program, forgets the address, so whatever
# takes the port next is asked without the key again.
_KEYED = set()


def llama_health(root, key):
    """200 serving, 503 loading -- but only when it is llama-server that
    answers, judged by its replies rather than by the port being open.
    0 for nothing, or for some other program. The key is sent only when a
    llama-server asks for it, which is after it has identified itself."""
    sent = key if key and root in _KEYED else ""
    status, body, named = server.fetch(root + "/health", sent)
    doc = server.parse_json(body)
    refused = status == 401 and server.auth_error(doc)
    if named or refused:
        # server.probe then sends /v1/models the key first, rather than
        # asking /health again or drawing a logged 401 there.
        server.trust(root + "/v1")
    if refused:
        _KEYED.add(root)
        if not sent:
            status, body = server.get(root + "/health", key)
            doc = server.parse_json(body)
    if not isinstance(doc, dict):
        _KEYED.discard(root)
        server.forget(root + "/v1")
        return 0
    if status == 200 and doc.get("status") == "ok":
        return 200
    if status == 503 and isinstance(doc.get("error"), dict):
        return 503
    if not server.auth_error(doc):
        # Another program. A refusal of the key itself is still
        # llama-server, and asking it bare would draw a 401 every poll.
        _KEYED.discard(root)
        server.forget(root + "/v1")
    return 0


def _locate(plat, port, key):
    """locate's (root, status), and whether something other than
    llama-server answers on 127.0.0.1:<port>. Cursor pointed at localhost,
    and the Cloudflare tunnel, which forwards to localhost, would reach
    that program."""
    candidates = roots(plat, port)
    if not server.listening(port):
        # kiln's server binds 0.0.0.0, which includes 127.0.0.1, so it is
        # not running. Asking anyway took Windows 16 s: 2 s to refuse on
        # 127.0.0.1, and 2 s for each address the machine's name has.
        # Nothing answered anywhere, so every address forgets the key.
        for root in candidates:
            _KEYED.discard(root)
            server.forget(root + "/v1")
        return candidates[0], 0, False
    status = llama_health(candidates[0], key)
    if status:
        # llama-server holds 127.0.0.1, so nothing is in the way. Checking
        # anyway sent it a keyless /health every poll, which a guarded one
        # logs as an invalid key.
        return candidates[0], status, False
    in_the_way = server.get(candidates[0] + "/health", "")[0] != 0
    for root in candidates[1:]:
        status = llama_health(root, key)
        if status:
            return root, status, in_the_way
    return candidates[0], 0, in_the_way


def locate(plat, port, key):
    """(root, status): the first address llama-server answers on and its
    /health status, or (the loopback address, 0) when it answers nowhere."""
    return _locate(plat, port, key)[:2]


def server_facts(plat, port, key, settings=None):
    """stopped, loading, ready, or foreign -- something else answers.
    Ready, it also says the alias served, its quant ("" when its
    weights file does not say), its window and whether it sees images."""
    llama_up, cf_up = processes(plat, port)
    root, status, in_the_way = _locate(plat, port, key)
    info = (server.probe(root + "/v1", key, asked=True)
            if status == 200 else None)
    if status == 200:
        state = "ready" if info is not None else "foreign"
    else:
        state = "loading" if llama_up or status == 503 else "stopped"
    if in_the_way and not status:
        # Not up yet: show the URL that will get past the program in
        # the way once it is (by machine name, on Windows).
        root = roots(plat, port)[-1]
    out = {"state": state, "port": port, "local_url": root + "/v1",
           "alias": "", "quant": "", "ctx": 0, "vision": False,
           "slots": 1, "slots_suggested": 1, "auth": True, "tunnel": "",
           "shadowed": in_the_way, "managed": llama_up}
    if info:
        out.update(auth=info.get("auth", True),
                   alias=info.get("alias", ""), ctx=info.get("ctx", 0),
                   vision=info.get("vision", False),
                   # How many conversations it runs at once, in the one
                   # window (kiln slots).
                   slots=info.get("slots", 1))
        # What that window has room for, where one slot opened it.
        out["slots_suggested"] = hardware.slots_for(out["ctx"])
        # From the server's own weights file, so it is what serves now,
        # whatever kiln would start; "" when that cannot be told.
        out["quant"] = hardware.served_quant(out["alias"],
                                             info.get("model_file", ""))
    # The tunnel feature's address and why there is none, while it is on.
    rows = features.board_rows({"state": state, "running": cf_up},
                               clients=False, settings=settings)
    tunnel = rows.get("tunnel") or {}
    out["tunnel"] = tunnel.get("url", "")
    out["tunnel_error"] = tunnel.get("error", "")
    # The judge feature's row: None while it is off.
    out["judge"] = rows.get("judge")
    # The optimizer's last choice of window, and why: None while it is off.
    out["optimize"] = rows.get("optimize")
    return out


def too_old(llama, m):
    """True when llama.cpp is known to be older than family m needs,
    so kiln start would refuse it. An unreadable build is not."""
    build = int(llama.get("build") or 0)
    return bool(build and build < m.get("min_build", 0))


def first_on_disk(models, default=""):
    # What start.bat and lib_variants.sh run when no variant is named:
    # the user's default (kiln default) when it is on disk, else stock
    # before abliterated, big before small. hardware.default_pick is
    # the rule for all of them.
    have = {m["id"] for m in models if m["quant"]}
    return hardware.default_pick(have.__contains__, default)


def next_step(plat, llama, models, state, rec, clients=None,
              tunnel_error="", serving_alias="", tunnel=True, default=""):
    """The board's "Next:" line: the first unmet dependency, so following
    it repeatedly walks an empty checkout to a served model, and then to
    each coding tool on this machine wired up to it. clients is
    client_facts(), read once the server is ready. tunnel is False when
    the tunnel is turned off: a tool that can only be reached through
    one is then not offered. default is the user's default model
    (config.default_model): the one to start, when it is on disk."""
    if not llama["installed"]:
        return {"action": "setup", "label": "Install",
                "text": "Install llama.cpp"
                        + (" and cloudflared" if plat == "windows" else "")}
    if not llama["mtp"]:
        return {"action": "update", "label": "Upgrade",
                "text": "Upgrade llama.cpp for MTP speculative decoding"}
    old = [m for m in models if m["quant"] and too_old(llama, m)]
    if old:
        return {"action": "update", "label": "Upgrade",
                "text": "Upgrade llama.cpp: %s needs b%d or newer"
                        % (old[0]["label"], old[0]["min_build"])}
    if not first_on_disk(models):
        return {"action": "get", "variant": rec["family"] if rec else "",
                "label": "Download",
                "text": "Download the weights this GPU is sized for"}
    if state == "stopped":
        first = first_on_disk(models, default)
        selected = next(m for m in models if m["id"] == first)
        label = selected.get("label") or "a model"
        return {"action": "start", "variant": first,
                "label": "Start", "text": "Start %s" % label}
    if state != "ready":
        return None
    clients = clients or {}
    # A client set up halfway comes first: the user is in the middle of
    # it, and "nothing to do" would be wrong until it is finished.
    for c in clients.values():
        if (tunnel_error and c.get("needs_tunnel")
                and (c.get("here") or c.get("wired"))):
            # No tunnel verb: a start of the model being served asks again.
            serving = next((m["id"] for m in models
                            if m.get("alias")
                            and m.get("alias") == serving_alias),
                           first_on_disk(models, default))
            return {"action": "start", "variant": serving, "label": "Retry",
                    "text": "No tunnel for %s (Cloudflare refused one). "
                            "Restart the model to try again" % c["label"]}
    for cid, c in clients.items():
        if c.get("waiting"):
            return {"action": cid, "label": c["label"],
                    "text": "Finish connecting %s: quit it, then open it "
                            "again" % c["label"]}
    # The coding tools on this machine that kiln is not wired into yet,
    # in the order the registry lists them (features.TABLE), which is the
    # order a local-first user reaches for them. One at a time: each n
    # wires one, and the line moves on to the next.
    for cid, c in clients.items():
        if c["here"] and not c["wired"] and (
                tunnel or not c.get("needs_tunnel")):
            return {"action": cid, "label": c["label"],
                    "text": "Connect %s (found on this machine)"
                            % c["label"]}
    return None


def client_facts(slow=None, settings=None):
    """The coding tools kiln can wire up from here, from each client
    feature that is on, in the registry's order: whether each is on this
    machine, whether kiln is wired into it, the model it starts on, and
    its key in the TUI. A few small files and a PATH lookup each, so
    cheap enough for the status poll. slow is slow_facts()'s
    feature_facts: whether Cursor is here is one, since from WSL finding
    it runs cmd.exe."""
    return features.board_rows(slow=slow, clients=True, settings=settings)


# ---------------------------------------------------------------
#  Actions -- the only path from a front end to a command line
# ---------------------------------------------------------------

def build_args(req):
    """(kiln arguments, extra environment) for a request. Raises
    ValueError for anything not in the table. Every value that reaches
    the command line is a literal from this function or a registry key.

    Start options:
      no_mtp  serve without the MTP draft head: a larger window for
              roughly half the generation speed
      local   no Cloudflare tunnel, so no public URL (the LAN can
              still reach the port, as always)
    """
    if not isinstance(req, dict):
        raise ValueError("expected a dict")
    action = req.get("action")
    variant = req.get("variant") or ""
    no_mtp = req.get("no_mtp") is True
    local = req.get("local") is True

    if variant and variant not in hardware.MODELS:
        raise ValueError("unknown variant")
    if (no_mtp or local) and action not in ("start", "switch"):
        raise ValueError("no_mtp and local are start options")
    if action == "rm" and not variant:
        raise ValueError("rm needs a variant")

    table = actions()
    if action not in table:
        raise ValueError("unknown action")
    args = list(table[action][0])
    if action in ("start", "switch"):
        # Always named: with none, Windows opens an interactive picker.
        if not variant:
            raise ValueError("%s needs a variant" % action)
        args += [variant] + (["--no-mtp"] if no_mtp else [])
        env = {"KILN_NO_TUNNEL": "1"} if local else {}
        quant = req.get("quant")
        if quant:
            if quant not in dict(hardware.MODELS[variant]["quants"]):
                raise ValueError("unknown quant for " + variant)
            env["QUANT"] = quant
        return args, env
    if action == "rm":
        # The front end has asked already; the verb would wait for a
        # yes that a closed stdin cannot give. The other names it
        # listed go in the environment, never on the command line:
        # kiln rm deletes each only while it is still one of the
        # model's files.
        # An empty list says the front end looked and found none.
        if "links" not in req:
            return args + [variant, "--yes"], {}
        names = req["links"]
        if not (isinstance(names, list) and len(names) <= 256 and all(
                isinstance(p, str) and os.path.isabs(p) and "\0" not in p
                for p in names)):
            raise ValueError("links must be a list of full paths")
        return args + [variant, "--yes"], {"KILN_RM_LINKS": json.dumps(names)}
    if variant and action != "get":
        raise ValueError("%s takes no variant" % action)
    return args + ([variant] if variant else []), {}


# action: (kiln arguments, job title). Only get, start and rm take a
# variant, which the title names where it says %s. The core's own; each
# feature that is on adds its tui_actions (actions()).
ACTIONS = {
    "setup": (["setup"], "Install llama.cpp"),
    "update": (["update"], "Upgrade llama.cpp"),
    "get": (["get"], "Download %s"),
    "start": (["start"], "Start %s"),
    "rm": (["rm"], "Delete %s"),
    "stop": (["stop"], "Stop the server"),
    "key-rotate": (["key", "rotate"], "Rotate the API key"),
    # kiln tui's j and w. Core, not the features' own tui_actions: a
    # feature that is off has none, and these are how it comes on.
    "judge-on": (["enable", "judge"], "Turn the judge on"),
    "judge-off": (["disable", "judge"], "Turn the judge off"),
    "optimize-on": (["enable", "optimize"], "Turn the window optimizer on"),
    "optimize-off": (["disable", "optimize"],
                     "Turn the window optimizer off"),
}


# Jobs that go on when the front end quits: each leaves a server that
# should keep serving, and stopping one halfway would leave none.
OUTLIVE_THE_APP = ("start", "switch")


def actions():
    """Every action a front end may run now: the core's, and those of
    the features that are on."""
    out = dict(features.tui_actions())
    out.update(ACTIONS)
    return out


def title_for(req):
    action = req["action"]
    variant = req.get("variant") or ""
    label = (hardware.MODELS[variant]["label"] if variant
             else "the recommended build")
    if req.get("no_mtp"):
        label += " without MTP"
    title = actions()[action][1]
    return title % label if "%s" in title else title


# ---------------------------------------------------------------
#  Jobs
# ---------------------------------------------------------------

ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b[@-Z\\-_]")
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1a\x1c-\x1f\x7f]")

# Logs that could not be deleted when their job finished. On Windows a
# server the job started still holds the file open, so it is tried again
# when the next job finishes, and at shutdown.
_undeleted_logs = set()
_undeleted_lock = threading.Lock()


def remove_logs(paths=()):
    """Delete these job logs and any kept from before. Those that still
    cannot be deleted are kept for the next attempt."""
    with _undeleted_lock:
        pending = _undeleted_logs | set(paths)
        _undeleted_logs.clear()
        for path in pending:
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
            except OSError:
                _undeleted_logs.add(path)


def sweep_logs():
    """Delete the job logs that earlier runs left behind. A log that a
    running server or job still holds open is skipped, as it should be."""
    remove_logs(glob.glob(os.path.join(glob.escape(tempfile.gettempdir()),
                                       "kiln-job-*.log")))


# How often a quiet job's log is looked at for new output.
JOB_POLL = 0.25
# The longest a finished job's log is read on for what a process it left
# behind may still print. Unix can tell when none is left and stops
# there. Windows keeps the full grace period for inherited handles.
JOB_TAIL = 0.2


class Job:
    """One kiln verb, and everything it has printed so far."""

    MAX_TEXT = 512 * 1024

    def __init__(self, jid, action, title, args):
        self.id = jid
        self.action = action
        self.title = title
        self.args = args
        self.started = time.time()
        self.ended = None
        self.code = None
        self.cancelled = False
        self.proc = None
        self.log_path = ""
        self._text = ""
        self._base = 0      # characters dropped off the front
        self._carry = ""
        self._lock = threading.Lock()
        self._done = threading.Event()
        self._listeners = []

    @property
    def running(self):
        return self.code is None

    def start(self, command, on_finish, env=None):
        try:
            fd, self.log_path = tempfile.mkstemp(prefix="kiln-job-", suffix=".log")
        except OSError as e:
            # The temporary folder has gone. A job that never ended would
            # leave every later one refused as busy.
            self._append("could not run kiln: %s\n" % e, final=True)
            self._finish(127, on_finish)
            return
        full = dict(os.environ, NO_COLOR="1", TERM="dumb",
                    PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        full.update(env or {})
        own = ({"creationflags": CREATE_NO_WINDOW} if WINDOWS
               else {"start_new_session": True})
        self._append("$ %skiln %s\n\n" % (
            "".join("%s=%s " % kv for kv in sorted((env or {}).items())),
            " ".join(self.args)), final=True)
        with os.fdopen(fd, "wb") as out:
            try:
                self.proc = subprocess.Popen(
                    command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=out,
                    stderr=subprocess.STDOUT, env=full, **own)
            except OSError as e:
                self._append("could not run kiln: %s\n" % e, final=True)
                self._finish(127, on_finish)
                return
        threading.Thread(target=self._pump, args=(on_finish,),
                         daemon=True).start()

    def _pump(self, on_finish):
        dec = codecs.getincrementaldecoder("utf-8")("replace")
        with open(self.log_path, "rb") as fh:
            code = None
            while code is None:
                chunk = fh.read(65536)
                if chunk:
                    self._append(dec.decode(chunk))
                    code = self.proc.poll()
                    continue
                try:
                    code = self.proc.wait(JOB_POLL)
                except subprocess.TimeoutExpired:
                    pass
            # Whatever landed between the last read and exit, and what a
            # process the job left behind prints just after it.
            end = time.monotonic() + JOB_TAIL
            last = False
            while not last:
                # Asked before the read, so nothing falls between them.
                last = time.monotonic() >= end or not self._left_behind()
                # Only what is there now: a process that prints without
                # end must not keep the job from finishing.
                size = os.fstat(fh.fileno()).st_size - fh.tell()
                while size > 0:
                    chunk = fh.read(min(size, 65536))
                    if not chunk:
                        break
                    size -= len(chunk)
                    self._append(dec.decode(chunk))
                if not last:
                    time.sleep(0.01)
            self._append(dec.decode(b"", final=True), final=True)
        self._finish(code, on_finish)

    def _left_behind(self):
        """Whether a process this job started may still be running once
        the job itself has ended. Always yes on Windows, which keeps no
        group to ask."""
        if WINDOWS:
            return True
        try:
            os.killpg(self.proc.pid, 0)     # start_new_session's group
        except ProcessLookupError:
            return False
        except OSError:
            pass
        return True

    def _finish(self, code, on_finish):
        # Removed before the exit code is published, so whoever sees the
        # job finish also sees its log gone.
        remove_logs([self.log_path])
        with self._lock:
            self.code = code
            self.ended = time.time()
        self._done.set()
        on_finish()
        with self._lock:
            listeners, self._listeners = self._listeners, None
        for listener in listeners:
            listener()

    def when_finished(self, listener):
        """Call listener() once the job is over, after on_finish: on the
        job's own thread, or here and now if it already is."""
        with self._lock:
            if self._listeners is not None:
                self._listeners.append(listener)
                return
        listener()

    def _append(self, text, final=False):
        text = self._carry + text
        self._carry = ""
        if not final:
            # Hold back what may be half of something split across two
            # reads: an escape sequence, or a CR whose LF is yet to come.
            cut = len(text)
            esc = text.rfind("\x1b")
            if esc != -1 and len(text) - esc < 32 and not ANSI.match(text,
                                                                     esc):
                cut = esc
            if text[:cut].endswith("\r"):
                cut -= 1
            text, self._carry = text[:cut], text[cut:]
        # Lone CRs stay: they are progress bars redrawing a line, and
        # front ends render them that way.
        text = CONTROL.sub("", ANSI.sub("", text.replace("\r\n", "\n")))
        if not text:
            return
        with self._lock:
            self._text += text
            over = len(self._text) - self.MAX_TEXT
            if over > 0:
                self._text = self._text[over:]
                self._base += over

    def cancel(self):
        if self.proc is None or self.proc.poll() is not None:
            return
        self.cancelled = True
        if WINDOWS:
            # /T: cmd.exe is only the top of the tree.
            run(["taskkill", "/F", "/T", "/PID", str(self.proc.pid)])
        else:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
            except OSError:
                pass

    def wait(self, timeout=None, poll=0.1):
        # Retain poll for callers using the former polling interface.
        self._done.wait(timeout)
        return self.code

    def summary(self):
        return {"id": self.id, "action": self.action, "title": self.title,
                "command": "kiln " + " ".join(self.args),
                "running": self.running, "code": self.code,
                "cancelled": self.cancelled, "started": self.started,
                "ended": self.ended}

    def view(self, since):
        with self._lock:
            out = self.summary()
            out["text"] = self._text[max(since - self._base, 0):]
            out["offset"] = self._base + len(self._text)
            out["truncated"] = since < self._base
        return out


class Busy(Exception):
    def __init__(self, job):
        Exception.__init__(self, job.title)
        self.job = job


# ---------------------------------------------------------------
#  The controller a front end holds
# ---------------------------------------------------------------

class Control:
    def __init__(self):
        self.plat = platform_id()
        self.port = server_port(self.plat)
        self.entry = os.path.join(ROOT, "kiln.bat" if WINDOWS else "kiln.sh")
        self.jobs = {}
        self._next_id = 1
        self._lock = threading.Lock()
        self._slow = None
        self._slow_at = 0.0
        self._slow_gen = 0
        self._had_gpu = False
        # The server's state as status() last read it, for blocking():
        # None before the first read, "" once a job may have changed it.
        self._state = None
        self._state_gen = 0
        self._slow_lock = threading.Lock()
        # Not on Unix: a removal never fails there, so nothing is left
        # behind, and a sweep could take a log another kiln tui is writing.
        if WINDOWS:
            sweep_logs()

    # ---- state ------------------------------------------------

    def invalidate(self):
        self._slow_gen += 1
        self._slow_at = 0.0

    def slow(self):
        with self._slow_lock:
            if (self._slow is None or time.time() - self._slow_at > SLOW_TTL
                    or self._gpu_is_back()):
                gen = self._slow_gen
                self._slow = slow_facts(self.plat)
                self._had_gpu = self._had_gpu or self._sees_gpu()
                # Invalidated while this read ran -- a llama.cpp upgrade
                # finishing mid-read -- so what it read may predate the
                # change. Read again next time instead of keeping it for
                # SLOW_TTL; the TUI showed the old build after an upgrade.
                self._slow_at = time.time() if gen == self._slow_gen else 0.0
            return self._slow

    def _sees_gpu(self):
        return bool(self._slow.get("machine", {}).get("vram_mib"))

    def _gpu_is_back(self):
        """The read being kept found no GPU, on a machine that has one,
        and it answers now. nvidia-smi can fail once, as while a driver
        is being updated, and "no GPU" was then kept for SLOW_TTL. Only
        the GPU is asked for again, not all that slow_facts reads."""
        if self._sees_gpu() or not (self._had_gpu
                                    or shutil.which("nvidia-smi")):
            return False
        return bool(hardware.detect_gpu()[0])

    def server(self):
        return server_facts(self.plat, self.port, server.read_key())

    def status(self):
        slow = self.slow()
        rec = slow["recommend"]
        settings = config.snapshot()
        wanted = hardware.slots_wanted(settings)
        models = model_rows(slow["machine"]["vram_mib"],
                            rec["family"] if rec else "", wanted)
        default = settings["default_model"]
        key = server.read_key()
        gen = self._state_gen
        srv = server_facts(self.plat, self.port, key, settings)
        # Not when a job began meanwhile: this may be from before it.
        if gen == self._state_gen:
            self._state = srv["state"]
        busy = self.blocking(srv["state"])
        clients = client_facts(slow.get("feature_facts"), settings)
        out = dict(slow)
        out.update({
            "clients": clients,
            "platform": self.plat,
            # models/ can be a link to another disk.
            "disk_free_gb": round(hardware.detect_free_disk_mib(
                plan.MODELS_DIR if os.path.isdir(plan.MODELS_DIR) else ROOT) / 1024),
            "models": models,
            "server": srv,
            "key": {"present": bool(key),
                    "masked": "" if not key else
                    key[:6] + "\u2026" + key[-4:]
                    if len(key) >= server.SHORT_KEY else "********"},
            "next": next_step(self.plat, slow["llama"], models,
                              srv["state"], rec, clients,
                              srv.get("tunnel_error", ""),
                              srv.get("alias", ""),
                              features.is_on("tunnel", settings), default),
            # What a start with no model named runs, and the model the
            # user made their default ("" for none, or for one this
            # kiln does not know). They differ while the default is not
            # on disk.
            "start_default": first_on_disk(models, default),
            "default_model": default if default in hardware.MODELS else "",
            # The most slots a start opens: kiln slots, or two while
            # the judge runs. Each model row says how many its own
            # window has room for. slots_saved is kiln slots itself.
            "slots": wanted,
            "slots_saved": settings["slots"],
            "busy": busy.summary() if busy else None,
            # Which features are on (features.py): the TUI hides the
            # rows and keys of those that are off.
            "switches": features.state(settings),
            "hidden_keys": sorted(features.hidden_keys(settings)),
        })
        return out

    def set_default(self, variant):
        """Make variant the model a start with none named runs, or with
        "" go back to kiln's own order (`kiln default`). Written at
        once, with no job: it is one small file."""
        if variant and variant not in hardware.MODELS:
            raise ValueError("unknown variant %r" % variant)
        config.set_default_model(variant)

    def other_names(self, fam_id):
        return other_names(fam_id)

    def blocking(self, state=None):
        """The job that stops another from starting, or None. A start
        job stops counting once its server answers: on macOS and Linux
        the start script stays in the foreground for as long as the
        server runs, and that is not "busy". Without a state given, it
        is the one status() last read: asking the server takes seconds
        while it loads, and a key pressed in kiln tui waits for this."""
        for job in reversed(list(self.jobs.values())):
            if not job.running:
                continue
            if job.action == "start":
                if state is None:
                    state = self._state
                if state is None:
                    state = self.server()["state"]
                if state == "ready":
                    continue
            return job
        return None

    # ---- actions ----------------------------------------------

    def command(self, args):
        if WINDOWS:
            # /s strips exactly the outer pair of quotes and leaves the
            # inner ones around the path, which may hold spaces or
            # parentheses. args are literals from build_args.
            return 'cmd.exe /d /s /c ""%s" %s"' % (self.entry, " ".join(args))
        return ["bash", self.entry] + args

    def spawn(self, action, title, args, env=None):
        """Run kiln args now, without the busy check. For callers that
        already hold the machine, like the benchmark."""
        with self._lock:
            job = Job(str(self._next_id), action, title, args)
            self._next_id += 1
            self.jobs[job.id] = job
            for old in [j for j in self.jobs.values() if not j.running][
                    :-KEEP_JOBS]:
                del self.jobs[old.id]
            if action in ("start", "stop", "switch"):
                self._state_gen += 1
                if self._state is not None:
                    self._state = ""
        job.start(self.command(args), self.invalidate, env)
        return job

    def run(self, req):
        args, env = build_args(req)
        # Stop is always allowed: it is how a stuck start is undone.
        if req["action"] != "stop":
            busy = self.blocking()
            if busy:
                raise Busy(busy)
        return self.spawn(req["action"], title_for(req), args, env)

    def shutdown(self):
        """Cancel what nobody will be able to watch. The server stays.
        Returns the titles of what was cancelled."""
        gone = []
        for job in list(self.jobs.values()):
            if job.running and job.action not in OUTLIVE_THE_APP:
                job.cancel()
                gone.append(job.title)
        # Nothing reads a job's log once the front end has gone, and a
        # start job's log holds the key. On Unix a server still running
        # writes on into the deleted file; on Windows it holds the file
        # open, so the next kiln tui sweeps it up.
        remove_logs([job.log_path for job in self.jobs.values()
                     if job.log_path])
        return gone
