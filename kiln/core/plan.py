"""What kiln would serve from this checkout: the files on disk for each
family, the window `kiln start` would open for them, and the list of
models a client config should offer.

MODELS_DIR is read here at call time, by this module and by control, so
a test patches plan.MODELS_DIR.
"""
import os

# hardware: the registry and the sizing arithmetic. It never imports this.
from kiln.core import hardware, inventory
from kiln.core.paths import MODELS_DIR

# Used only when neither the GPU nor a running server can say what the
# window is. Too large is the failure that matters: OpenCode compacts
# against this number, and a prompt past the real window is a hard error
# from llama-server rather than a slow answer.
FALLBACK_CTX = 32768

# Qwen's published output budget for most tasks.
MAX_OUTPUT = 32768


def _first(disk, extras):
    for extra in extras.values():
        if disk.size(extra.local):
            return os.path.join(disk.directory, extra.local)
    return ""


def on_disk(fam_id, disk=None):
    """(weights, MTP head, vision projector) exactly as lib_select.sh and
    start.bat pick them, or None when the family is not downloaded."""
    fam = hardware.MODELS[fam_id]
    disk = disk or inventory.scan(MODELS_DIR)
    quant = hardware.on_disk(fam_id, disk)
    if not quant:
        return None
    weights = os.path.join(disk.directory, hardware.weights_file(fam, quant))
    mtp = _first(disk, fam["mtp_heads"])
    mm = _first(disk, fam["mmproj"])
    return weights, mtp, mm


def planned_ctx(fam_id, files, vram, slots=1, disk=None):
    """The window `kiln start` would open for these files on this card,
    with that many slots sharing it (kiln slots)."""
    if not vram:
        return 0
    fam = hardware.MODELS[fam_id]
    weights, mtp, mm = files
    try:
        on_gpu = hardware.gpu_mib(fam, hardware.quant_of(fam, weights),
                                  hardware.weights_bytes(weights, disk))
    except OSError:
        on_gpu = 0
    return hardware.window(fam, vram, (on_gpu, hardware.file_mib(mtp, disk),
                                       hardware.file_mib(mm, disk)), slots)


def planned_slots(fam_id, files, vram, disk=None, wanted=None):
    """(window, slots) `kiln start` would open for these files on this
    card: as many slots as kiln slots allows and the window, opened with
    one, has room for (hardware.slots_open)."""
    whole = planned_ctx(fam_id, files, vram, 1, disk)
    slots = hardware.slots_open(whole, wanted)
    if slots == 1:
        return whole, 1
    return planned_ctx(fam_id, files, vram, slots, disk), slots


def output_budget(ctx):
    """Tokens a reply may use: Qwen's budget, but never so much of the
    window that a long prompt has no room left."""
    return min(MAX_OUTPUT, ctx // 4)


def local_models(live, notes, exact=False):
    """What to list, for any client: dicts of alias, name, ctx and
    vision, one per downloaded build, plus whatever is serving. exact
    lists the served build at the window it opened, for a caller that
    writes it again on every start."""
    vram = hardware.detect_gpu()[0]
    models = []
    guessed = False

    disk = inventory.scan(MODELS_DIR)
    installed = {f: on_disk(f, disk) for f in hardware.MODELS}
    fams = [f for f in installed if installed[f]]
    wanted = hardware.slots_wanted() if fams else None
    live_alias = live.get("alias", "") if live else ""
    by_alias = {m["alias"]: f for f, m in hardware.MODELS.items()}
    if live_alias in by_alias and by_alias[live_alias] not in fams:
        fams.append(by_alias[live_alias])
    if not fams:
        rec = hardware.recommend(vram) if vram else None
        fams = [rec["family"] if rec else "base"]
        notes.append("No weights downloaded yet. Listed %s, which is what"
                     " `kiln get` would fetch for this GPU."
                     % hardware.MODELS[fams[0]]["label"])

    for fam_id in fams:
        fam = hardware.MODELS[fam_id]
        files = installed[fam_id]
        # What the next start opens. Slots share the window, so a client
        # is told less than all of it for one conversation.
        ctx, slots = (planned_slots(fam_id, files, vram, disk, wanted)
                      if files else (0, 1))
        ctx = hardware.session_ctx(ctx, slots)
        vision = bool(files and files[2])
        if live_alias == fam["alias"] and live.get("ctx"):
            # The running window can be larger than the planned one
            # (start --no-mtp), and the client keeps whichever is
            # written here across restarts -- so take the smaller,
            # unless the next start will write it again. The server
            # says how many slots share the window it opened: with
            # kiln's own flags /props gives the whole window and the
            # count (seen on b13494: n_ctx 983040, total_slots 4). It
            # does not say whether they share it, so a server someone
            # started with a plain --parallel N, whose n_ctx is already
            # one slot's part, is listed with less than it has.
            running = hardware.session_ctx(live["ctx"],
                                           live.get("slots") or 1)
            ctx = running if exact or not ctx else min(ctx, running)
            vision = vision or live.get("vision", False)
        if not ctx:
            ctx = FALLBACK_CTX
            guessed = True
        name = fam["label"] + " (local)"
        if fam.get("third_party"):
            name = fam["label"] + " (local, third-party)"
        # effort: the build takes reasoning_effort (Inkling, Muse
        # Glimmer), not Qwen's enable_thinking switch, so a client's
        # levels must be sent as that. effort_levels: the only values its
        # template takes, where the registry lists them.
        models.append({"alias": fam["alias"], "name": name, "ctx": ctx,
                       "vision": vision,
                       "effort": bool(fam.get("effort")
                                      or fam.get("effort_levels")),
                       "effort_levels": list(fam.get("effort_levels") or ())})

    # Someone serving an alias the registry does not know.
    if (live_alias and live.get("ctx")
            and live_alias not in [m["alias"] for m in models]):
        models.append({"alias": live_alias, "name": live_alias + " (local)",
                       "ctx": hardware.session_ctx(live["ctx"],
                                                   live.get("slots") or 1),
                       "vision": live.get("vision", False), "effort": False})

    if guessed:
        # With a GPU it is the model that is missing, or too large for it.
        notes.append("%s, so context is set to %dK. Start"
                     " the server and re-run this to use the real window."
                     % ("There is no window to size yet" if vram else
                        "Could not read the GPU", FALLBACK_CTX // 1024))
    return models


def served_alias(live):
    """The model a server that took the key is serving, or ""."""
    return live.get("alias", "") if live and live.get("auth") else ""
