"""kiln's features: the parts built on the core that can be turned off.

    kiln features               which are on, which are off, and what each does
    kiln enable NAME            turn one on
    kiln disable NAME           turn one off

Each feature module ends with FEATURE = Feature(...), which says what
the feature adds: its verbs, the steps it takes when a server becomes
ready or stops (hooks), its facts on the TUI board, its line in the
status board's Next hint, its TUI actions and keys, and the features
it needs. This file finds the modules through TABLE, a fixed list, and
is the one place the core imports a feature.

The switches live in .kiln/config.json (config.py). Every feature is on
until it is turned off there. A feature also counts as off while a
feature it requires is off, so code never runs without what it needs;
`kiln enable` and `kiln disable` refuse a change that would get there,
and name the command that fixes it.

FOR THE SHELL SCRIPTS
---------------------
kiln.sh, kiln.bat and the start scripts ask through the one entry,
kiln/__main__.py:

    features --kv          FEATURE_<NAME>=1 or 0 for every feature
    features --why NAME    nothing while NAME runs, else what is off, a
                           |, and the command that turns it on
    run sh|bat NAME ARGS   run feature NAME's command line, or say how to
                           turn it on when it is off (run_checked)
    next --kv sh|bat       the status board's Next hint for a running
                           server, from the first feature that has one:
                           NEXT_NOTE, NEXT_VERB, NEXT_TEXT (and NEXT_GAP,
                           the padding after the verb, for kiln.bat)
    hooks ready            the server answers: the ready hooks ordered
                           before the tunnel (OpenCode and pi follow it)
    hooks ready URL        the tunnel is up at URL: the ready hooks
                           ordered after it (Cursor follows it)
    hooks stop             the server or its public URL has gone

Without Python none of this can run, and every feature counts as on:
that is how kiln behaved before features could be turned off.

HOOK ORDER
----------
A hook has an order, and runs in that order among the hooks for its
event. The tunnel sits at TUNNEL_ORDER among the ready hooks. Until the
server launch moves into Python, the start scripts open the tunnel
themselves: they run `hooks ready` once the server answers, then the
tunnel, then `hooks ready URL` with its address, so a hook ordered
after the tunnel always has the public URL. A hook never fails the
start or the stop: what goes wrong is said on stderr, and the rest run.
"""
import argparse
import importlib
import os
import sys

from kiln.core import config

# Every feature, in the order hints and TUI rows are read: the order a
# local-first user reaches for the coding tools (OpenCode, pi, then
# Cursor), as the status board has always walked them.
TABLE = (
    ("client_config", "kiln.features.client_config"),
    ("opencode", "kiln.features.opencode"),
    ("pi", "kiln.features.pi_agent"),
    ("clients", "kiln.features.clients"),
    ("tunnel", "kiln.features.tunnel"),
    ("cursor", "kiln.features.cursor"),
    ("judge", "kiln.features.judge"),
    ("doctor", "kiln.features.doctor"),
    ("optimize", "kiln.features.optimize"),
    ("switch", "kiln.features.switch"),
    ("community", "kiln.features.community"),
    ("selfupdate", "kiln.features.selfupdate"),
    ("bench", "kiln.features.bench"),
    ("tui", "kiln.features.tui"),
)
MODULES = dict(TABLE)

EVENTS = ("ready", "stop")
# The tunnel's place among the ready hooks; see HOOK ORDER above.
TUNNEL_ORDER = 20

# What front a Next hint is worded for.
FRONTS = ("sh", "bat")
# kiln.bat lines its hint up as `kiln VERB` padded to this width.
BAT_VERB_WIDTH = 13


class Feature:
    """What a feature adds to kiln. Only name and summary are needed.

    verbs        the kiln verbs that are this feature's. Off, the shell
                 front doors answer them with how to turn it on.
    requires     the features this one imports or cannot work without.
    default_on   on when .kiln/config.json does not say.
    hooks        (event, order, function(ctx)) for each step the feature
                 takes; ctx["url"] is the public URL for a ready hook
                 ordered after the tunnel, "" otherwise.
    board_rows   function(ctx) -> dict: the facts the TUI board shows
                 for this feature, or None. ctx["slow"] is what its
                 slow_facts found.
    slow_facts   function() -> dict: facts too slow for every poll, read
                 with the TUI's slow facts (control.Control.slow).
    client       a coding tool kiln wires to the server. Its board_rows
                 are its place on the TUI's Clients line and in the
                 TUI's Next hint: label, key, here, wired, starts_on, and
                 waiting and needs_tunnel where they apply.
    next_hint    function(ctx) -> {"verb", "text", "note"} or None: the
                 status board's Next line once the server is up, worded
                 for ctx["front"] ("sh" or "bat").
    tui_actions  {action: (kiln arguments, job title)}: what the TUI may
                 run for this feature (control.ACTIONS).
    tui_keys     the TUI actions bound to keys that belong to it, hidden
                 while it is off.
    shared       code other features are built on, with nothing of its
                 own to turn off: `kiln features` leaves it out while it
                 is on.
    off          function(): what `kiln disable` undoes as it turns the
                 feature off, since its verbs cannot be run afterwards.
    on           function(): what `kiln enable` sets going once it has
                 turned the feature on, where that need not wait for
                 the next start.
    on_note      lines `kiln enable` adds once it has turned the feature
                 on: what it takes for the feature to do anything.
    diagnose     optional local check for kiln doctor. Receives the live
                 model alias and tunnel state in ctx. Returns (status,
                 detail, fix) or None. Only return shareable text.
    min_slots    the fewest slots a start opens while the feature runs,
                 where the window has room for them (hardware.slots_open).
    """

    def __init__(self, name, summary, verbs=(), requires=(), default_on=True,
                 hooks=(), board_rows=None, slow_facts=None, client=False,
                 next_hint=None, tui_actions=None, tui_keys=(), shared=False,
                 off=None, on_note=(), diagnose=None, on=None,
                 min_slots=1):
        if name not in MODULES:
            raise ValueError("%s is not in features.TABLE" % name)
        for event, order, fn in hooks:
            if event not in EVENTS or order == TUNNEL_ORDER:
                raise ValueError("bad hook for %s: %s %s" % (name, event,
                                                             order))
        self.name = name
        self.summary = summary
        self.verbs = tuple(verbs)
        self.requires = tuple(requires)
        self.default_on = default_on
        self.hooks = tuple(hooks)
        self.board_rows = board_rows
        self.slow_facts = slow_facts
        self.client = client
        self.next_hint = next_hint
        self.tui_actions = dict(tui_actions or {})
        self.tui_keys = tuple(tui_keys)
        self.shared = shared
        self.off = off
        self.on = on
        self.on_note = tuple(on_note)
        self.diagnose = diagnose
        self.min_slots = int(min_slots)

    def __repr__(self):
        return "Feature(%r)" % self.name


# name -> Feature, or None when its module would not import.
_loaded = {}
# name -> why its module would not import.
_broken = {}


def get(name):
    """The Feature called name, or None: unknown, or its module would not
    import (that reason is in broken())."""
    if name not in MODULES:
        return None
    if name not in _loaded:
        try:
            module = importlib.import_module(MODULES[name])
            feat = module.FEATURE
            if feat.name != name:
                raise ValueError("its FEATURE is called %s" % feat.name)
        except Exception as e:  # noqa: BLE001 -- one broken feature
            _broken[name] = "%s: %s" % (type(e).__name__, e)
            feat = None
        _loaded[name] = feat
    return _loaded[name]


def module(name):
    """The module that holds feature name, for a feature that uses another
    by name rather than by import (clients uses opencode and pi)."""
    return importlib.import_module(MODULES[name])


def broken():
    """{name: why} for each feature whose module would not import."""
    return dict(_broken)


def known():
    """Every feature that loads, in TABLE order."""
    return [f for f in (get(n) for n, _ in TABLE) if f is not None]


def configured(name, settings=None):
    """Whether name is switched on in .kiln/config.json, or its default."""
    feat = get(name)
    settings = settings if settings is not None else config.load()
    default = feat.default_on if feat else True
    return settings["features"].get(name, default)


def is_on(name, settings=None, _seen=()):
    """Whether feature name runs: switched on, and every feature it
    requires runs too. A feature that will not load is off."""
    feat = get(name)
    if feat is None or name in _seen:
        return False
    settings = settings if settings is not None else config.load()
    if not configured(name, settings):
        return False
    return all(is_on(r, settings, _seen + (name,)) for r in feat.requires)


def state(settings=None):
    """{name: on} for every feature that loads, in TABLE order."""
    settings = settings if settings is not None else config.load()
    return {f.name: is_on(f.name, settings) for f in known()}


def enabled(settings=None):
    """The features that run, in TABLE order."""
    on = state(settings)
    return [f for f in known() if on[f.name]]


def min_slots(settings=None):
    """The most slots any running feature asks a start to open (its
    min_slots), or 1."""
    return max([f.min_slots for f in enabled(settings)] + [1])


def users(name, settings=None):
    """The running features that require name."""
    return [f.name for f in enabled(settings) if name in f.requires]


def owner(verb):
    """The feature a kiln verb belongs to, or None for a core verb."""
    return next((f for f in known() if verb in f.verbs), None)


def tui_actions(settings=None):
    """{action: (args, title)} of every running feature."""
    out = {}
    for f in enabled(settings):
        out.update(f.tui_actions)
    return out


def hidden_keys(settings=None):
    """The TUI actions of every feature that is off."""
    on = state(settings)
    return {k for f in known() if not on[f.name] for k in f.tui_keys}


def slow_facts(settings=None):
    """{name: facts} from every running feature's slow_facts."""
    return {f.name: f.slow_facts() for f in enabled(settings) if f.slow_facts}


def board_rows(ctx=None, slow=None, clients=None, settings=None):
    """{name: facts} from every running feature that shows any, in TABLE
    order. slow is slow_facts(); clients True or False keeps only the
    clients or only the rest."""
    out = {}
    for f in enabled(settings):
        if not f.board_rows or (clients is not None and f.client != clients):
            continue
        facts = f.board_rows(dict(ctx or {},
                                  slow=(slow or {}).get(f.name) or {}))
        if facts is not None:
            out[f.name] = facts
    return out


def next_hint(front, settings=None):
    """The first Next hint a running feature gives for a server that is
    up, as {"verb", "text", "note"}, or None."""
    for f in enabled(settings):
        if f.next_hint:
            hint = f.next_hint({"front": front})
            if hint:
                return hint
    return None


def run_hook(event, url="", settings=None):
    """Run every running feature's hooks for event, in order. For ready,
    url says which side of the tunnel: none, the hooks before it; the
    public URL, the hooks after it. Never raises: a hook that fails is
    named on stderr and the rest still run."""
    steps = []
    for i, f in enumerate(enabled(settings)):
        for ev, order, fn in f.hooks:
            if ev != event:
                continue
            if event == "ready" and (order > TUNNEL_ORDER) != bool(url):
                continue
            steps.append((order, i, f.name, fn))
    for order, _, name, fn in sorted(steps, key=lambda s: s[:2]):
        try:
            fn({"url": url})
        except (Exception, SystemExit) as e:  # noqa: BLE001 -- never fatal
            sys.stdout.flush()
            sys.stderr.write("kiln: %s did not finish its %s step: %s\n"
                             % (name, event, e))
    return 0


# ---- changing a switch ---------------------------------------

def _and(names):
    """a, b and c."""
    names = list(names)
    return names[0] if len(names) == 1 else "%s and %s" % (
        ", ".join(names[:-1]), names[-1])


def set_on(name, on, settings=None):
    """(exit code, lines to print) for `kiln enable NAME` (on) or
    `kiln disable NAME`. Writes .kiln/config.json only when it changes
    something allowed."""
    feat = get(name)
    if feat is None:
        if name in _broken:
            return 1, ["kiln: %s cannot be loaded here (%s), so it cannot "
                       "be turned %s." % (name, _broken[name],
                                          "on" if on else "off")]
        return 1, ["kiln: there is no feature called '%s'." % name,
                   "Features: " + ", ".join(f.name for f in known())]
    settings = settings if settings is not None else config.load()
    if on:
        off = [r for r in feat.requires if not is_on(r, settings)]
        if off:
            return 1, ["kiln: %s needs %s, which %s off. Turn %s on first:"
                       % (name, _and(off), "is" if len(off) == 1 else "are",
                          "it" if len(off) == 1 else "them"),
                       "  " + "; ".join("kiln enable %s" % r for r in off)]
        if is_on(name, settings):
            return 0, ["%s is already on." % name]
    else:
        need = users(name, settings)
        if need:
            return 1, ["kiln: %s %s %s, so %s stays on. Turn %s off "
                       "first:" % (_and(need),
                                   "needs" if len(need) == 1 else "need",
                                   name, name,
                                   "that" if len(need) == 1 else "those"),
                       "  " + "; ".join("kiln disable %s" % u for u in need)]
        if not configured(name, settings):
            return 0, ["%s is already off." % name]
    try:
        config.set_enabled(name, on)
    except OSError as e:
        return 1, [config.not_saved(e)]
    if on:
        return 0, ["%s is on." % name] + list(feat.on_note)
    return 0, ["%s is off. kiln enable %s turns it back on." % (name, name)]


def turn_on(name):
    """`kiln enable NAME`: set_on, and then what the feature sets going
    at once (Feature.on), when this is what turned it on."""
    was_off = get(name) is not None and not is_on(name)
    code, lines = set_on(name, True)
    print("\n".join(lines), file=sys.stderr if code else sys.stdout)
    if code == 0 and was_off and get(name).on:
        sys.stdout.flush()
        try:
            get(name).on()
        except (Exception, SystemExit) as e:  # noqa: BLE001 -- it is on
            sys.stdout.flush()
            sys.stderr.write("kiln: %s is on, but did not start what it "
                             "runs: %s\n" % (name, e))
    return code


def turn_off(name):
    """`kiln disable NAME`: set_on, and then what the feature undoes as it
    goes (Feature.off), when this is what turned it off."""
    was_on = get(name) is not None and configured(name)
    code, lines = set_on(name, False)
    print("\n".join(lines), file=sys.stderr if code else sys.stdout)
    if code == 0 and was_on and get(name).off:
        try:
            get(name).off()
        except (Exception, SystemExit) as e:  # noqa: BLE001 -- it is off
            sys.stdout.flush()
            sys.stderr.write("kiln: %s is off, but did not finish undoing "
                             "what it had set up: %s\n" % (name, e))
    return code


def why_off(name, settings=None):
    """(what is off, the command that turns it on) for a verb of feature
    name, which is not running: its own switch, or that of a feature it
    needs."""
    feat = get(name)
    if feat is None:
        return "%s cannot be loaded here." % name, "kiln features says why."
    settings = settings if settings is not None else config.load()
    off = name
    if configured(name, settings):
        off = next((r for r in feat.requires if not is_on(r, settings)), name)
    what = ("%s is turned off here." % name if off == name else
            "%s needs %s, which is turned off here." % (name, off))
    return what, "Turn it on with: kiln enable %s" % off


def run_checked(argv):
    """`run FRONT NAME ARGS`: the main() of feature NAME with ARGS, in the
    process that checked it is on, so its modules are read once. Off, it
    says how to turn it on, worded for FRONT, and exits 1."""
    front, name = (argv + ["", ""])[:2]
    feature = get(name) if front in FRONTS else None
    if (front not in FRONTS or name not in MODULES
            or (feature is not None and not feature.verbs)):
        sys.stderr.write("usage: kiln/__main__.py run {%s} NAME [args]\n"
                         % ",".join(FRONTS))
        return 2
    settings = config.load()
    if not is_on(name, settings):
        what, fix = why_off(name, settings)
        if front == "bat":
            # The palette lib_ui.bat set, empty without colour.
            print(" %s%s%s %s" % (os.environ.get("C_ERR", ""), what,
                                  os.environ.get("C_0", ""), fix))
        else:
            sys.stderr.write("kiln: %s %s\n" % (what, fix))
        return 1
    mod = module(name)
    sys.argv = [mod.__file__] + argv[2:]
    return mod.main()


# ---- what the shell scripts read ------------------------------

def kv_name(name):
    return "FEATURE_" + name.upper()


def kv_lines(settings=None):
    """Every feature in TABLE, one that will not load as 0: the shell
    counts a feature it has no line for as on."""
    settings = settings if settings is not None else config.load()
    return ["%s=%d" % (kv_name(n), is_on(n, settings)) for n, _ in TABLE]


def bat_safe(text):
    """Nothing cmd would read as syntax, since kiln.bat splices these
    values into its lines."""
    return "".join(c for c in text if c not in '%!^&|<>"\r\n')


def next_lines(front, settings=None):
    hint = next_hint(front, settings)
    if not hint:
        return []
    out = []
    for key in ("note", "verb", "text"):
        value = (hint.get(key) or "").splitlines()
        value = value[0] if value else ""
        if front == "bat":
            value = bat_safe(value)
        if value:
            out.append("NEXT_%s=%s" % (key.upper(), value))
    if front == "bat" and hint.get("verb"):
        gap = BAT_VERB_WIDTH - len("kiln " + hint["verb"])
        out.append("NEXT_GAP=%d" % max(gap, 0))
    return out


def listing(settings=None):
    """`kiln features`: every feature, on or off, and what it does."""
    settings = settings if settings is not None else config.load()
    on = state(settings)
    # Shared code is listed only when it is what is off.
    shown = [f for f in known() if not (f.shared and on[f.name])]
    names = [f.name for f in shown]
    width = max([len(n) for n in names] + [8])
    lines = ["", " Features   kiln enable NAME turns one on, kiln disable "
             "NAME turns it off", ""]
    for f in shown:
        mark = "on " if on[f.name] else "off"
        note = ""
        needs = [r for r in f.requires if r in names]
        if not on[f.name] and configured(f.name, settings):
            off = [r for r in f.requires if not on.get(r)]
            note = "  (off until %s %s on)" % (
                _and(off), "is" if len(off) == 1 else "are")
        elif needs:
            note = "  (needs %s)" % _and(needs)
        lines.append("   %s  %-*s  %s%s" % (mark, width, f.name, f.summary,
                                            note))
    for name, why in sorted(_broken.items()):
        lines.append("   ?    %-*s  cannot be loaded: %s" % (width, name, why))
    lines += ["", " Settings: %s" % config.shown(config.PATH), ""]
    return lines


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    verb = argv.pop(0) if argv else ""
    if verb == "features":
        ap = argparse.ArgumentParser(prog="kiln features")
        ap.add_argument("--kv", action="store_true",
                        help="FEATURE_<NAME>=1|0 lines, for the shell")
        ap.add_argument("--why", metavar="NAME", choices=sorted(MODULES),
                        help=argparse.SUPPRESS)
        args = ap.parse_args(argv)
        if args.why:
            if not is_on(args.why):
                print("|".join(bat_safe(part) for part in why_off(args.why)))
            return 0
        lines = kv_lines() if args.kv else listing()
        print("\n".join(lines))
        return 0
    if verb in ("enable", "disable"):
        ap = argparse.ArgumentParser(prog="kiln " + verb)
        ap.add_argument("name", help="the feature, as kiln features lists it")
        args = ap.parse_args(argv)
        if verb == "disable":
            return turn_off(args.name)
        return turn_on(args.name)
    if verb == "hooks":
        ap = argparse.ArgumentParser(prog="kiln/__main__.py hooks")
        ap.add_argument("event", choices=EVENTS)
        ap.add_argument("url", nargs="?", default="")
        args = ap.parse_args(argv)
        return run_hook(args.event, args.url)
    if verb == "next":
        ap = argparse.ArgumentParser(prog="kiln/__main__.py next")
        ap.add_argument("--kv", action="store_true", required=True)
        ap.add_argument("front", choices=FRONTS)
        args = ap.parse_args(argv)
        lines = next_lines(args.front)
        if lines:
            print("\n".join(lines))
        return 0
    sys.stderr.write("usage: kiln/__main__.py {features,enable,disable,"
                     "hooks,next} ...\n")
    return 2


if __name__ == "__main__":
    # Run as kiln/__main__.py's __main__, this is a second copy of the
    # module. The features import the real one, so hand over to it.
    from kiln.core import features as _real
    sys.exit(_real.main())
