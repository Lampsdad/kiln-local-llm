#!/usr/bin/env python3
"""Tests that kiln's three layers only import in the allowed direction.

    kiln/core/       the protected core. It must not import kiln.features,
                     except the registry's loader in kiln/core/features.py,
                     which imports a feature module by name to read its
                     FEATURE.
    kiln/backends/   engine code. It imports kiln.core, the standard
                     library and itself, nothing else of kiln.
    kiln/features/   a module may import kiln.core, kiln.backends, itself,
                     the other modules of its own feature, and the modules
                     of the features its FEATURE lists in requires=.
    kiln/__main__.py is the entry and may import anything.

The shell scripts are the fourth layer: they reach a feature only through
the entry (kiln/__main__.py NAME, hooks, features), never by the path of
a feature module, so a feature can be switched off or moved without them.

The imports are read with ast, not by importing: `import x`, `from x import
y`, relative imports, imports inside functions and under if/try, and
string-literal arguments to importlib.import_module and __import__. A
dynamic import whose name is not a literal cannot be checked, so it counts
as a violation unless it is the registry loader named in LOADER_ALLOWED.
Because a walker that finds nothing would pass every rule, the last class
feeds it small sources that must be flagged.
"""
import hermetic  # noqa: F401  (first: moves this to a private copy)
import ast
import os
import re
import shutil
import subprocess
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True

# The one allowed way for the core to reach a feature: the registry's
# loader, which imports a feature module by a name read from TABLE. As
# (file, function that holds the call).
LOADER_ALLOWED = (
    ("kiln/core/features.py", "get"),
    ("kiln/core/features.py", "module"),
)

# Modules of kiln/features/ that are not a feature themselves (no FEATURE
# of their own) and the feature each belongs to. When a new module lands
# in kiln/features/ it either declares FEATURE = features.Feature(...) or
# is added here; test_every_feature_module_has_an_owner fails until it is.
OWNED_BY = {
    "tui_app": "tui",
    "tui_activity": "tui",
    "tui_bench": "tui",
    "tui_widgets": "tui",
    "sweep": "bench",
    "fidelity": "bench",
    "judge_core": "judge",
}

# The shell layer: the front doors and every script under scripts/unix
# and scripts/windows. They may name the entry and its verbs, never a
# feature module's path.
def shell_files():
    out = ["kiln.sh", "kiln.bat"]
    for top in ("scripts/unix", "scripts/windows"):
        out += sorted("%s/%s" % (top, f)
                      for f in os.listdir(os.path.join(ROOT, top))
                      if f.endswith((".sh", ".bat", ".ps1")))
    return tuple(out)


SHELL_FILES = shell_files()


def py_files(top):
    """Every .py under ROOT/top, as paths relative to ROOT with '/'."""
    out = []
    for folder, dirs, files in os.walk(os.path.join(ROOT, top)):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for f in sorted(files):
            if f.endswith(".py"):
                path = os.path.join(folder, f)
                out.append(os.path.relpath(path, ROOT).replace(os.sep, "/"))
    return out


def read(path):
    with open(os.path.join(ROOT, path), encoding="utf-8") as f:
        return f.read()


def module_exists(dotted):
    """Whether kiln's own module or package `dotted` exists on disk."""
    base = os.path.join(ROOT, *dotted.split("."))
    return (os.path.isfile(base + ".py")
            or os.path.isfile(os.path.join(base, "__init__.py")))


def package_of(path):
    """The package a relative import in `path` resolves against."""
    return ".".join(path[:-3].split("/")[:-1])


def resolve_relative(path, level, module):
    pkg = package_of(path).split(".")
    keep = len(pkg) - (level - 1)
    base = ".".join(pkg[:max(keep, 0)])
    return ".".join(p for p in (base, module) if p)


class Import:
    """One import found in a file."""

    def __init__(self, path, line, target, func, how):
        self.path = path        # file, relative to ROOT
        self.line = line
        self.target = target    # dotted kiln module, or None when dynamic
        self.func = func        # enclosing function name, or ""
        self.how = how          # statement, or the call that imported it

    def where(self):
        return "%s:%d" % (self.path, self.line)


class Walker(ast.NodeVisitor):
    def __init__(self, path):
        self.path = path
        self.found = []
        self.stack = []

    def add(self, node, target, how):
        self.found.append(Import(self.path, node.lineno, target,
                                 self.stack[-1] if self.stack else "", how))

    def visit_FunctionDef(self, node):
        self.stack.append(node.name)
        self.generic_visit(node)
        self.stack.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Import(self, node):
        for alias in node.names:
            self.add(node, alias.name, "import " + alias.name)

    def visit_ImportFrom(self, node):
        if node.level:
            base = resolve_relative(self.path, node.level, node.module or "")
        else:
            base = node.module or ""
        for alias in node.names:
            sub = base + "." + alias.name if base else alias.name
            # `from kiln.features import cursor` imports the module
            # kiln.features.cursor when there is one.
            target = sub if module_exists(sub) else base
            self.add(node, target, "from %s import %s" % (
                "." * node.level + (node.module or ""), alias.name))

    def visit_Call(self, node):
        fn = node.func
        name = fn.attr if isinstance(fn, ast.Attribute) else getattr(
            fn, "id", "")
        if name in ("import_module", "__import__") and node.args:
            arg = node.args[0]
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                self.add(node, arg.value, name + "(%r)" % arg.value)
            else:
                self.add(node, None, name + "(<not a literal>)")
        self.generic_visit(node)


def imports_in(path, source):
    walker = Walker(path)
    walker.visit(ast.parse(source, filename=path))
    return walker.found


# ---- the features, read from their source ----------------------------

def feature_call(tree):
    """The Call of the module-level `FEATURE = ...Feature(...)`, or None."""
    for node in tree.body:
        if (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
                and any(isinstance(t, ast.Name) and t.id == "FEATURE"
                        for t in node.targets)):
            return node.value
    return None


def literal_names(node):
    return tuple(e.value for e in getattr(node, "elts", ())
                 if isinstance(e, ast.Constant))


def read_features():
    """({module stem: feature name}, {feature name: requires}) from every
    kiln/features/*.py that declares a FEATURE."""
    stem_to_name, requires = {}, {}
    for path in py_files("kiln/features"):
        stem = os.path.basename(path)[:-3]
        call = feature_call(ast.parse(read(path), filename=path))
        if call is None:
            continue
        name = None
        if call.args and isinstance(call.args[0], ast.Constant):
            name = call.args[0].value
        req = ()
        for kw in call.keywords:
            if kw.arg == "name" and isinstance(kw.value, ast.Constant):
                name = kw.value.value
            if kw.arg == "requires":
                req = literal_names(kw.value)
        stem_to_name[stem] = name
        requires[name] = req
    return stem_to_name, requires


def feature_modules():
    """Names of the modules directly in kiln/features/ (not __init__)."""
    out = []
    for entry in sorted(os.listdir(os.path.join(ROOT, "kiln", "features"))):
        full = os.path.join(ROOT, "kiln", "features", entry)
        if entry.endswith(".py") and entry != "__init__.py":
            out.append(entry[:-3])
        elif os.path.isfile(os.path.join(full, "__init__.py")):
            out.append(entry)
    return out


STEM_TO_NAME, REQUIRES = read_features()


def owner_of(stem):
    return STEM_TO_NAME.get(stem) or OWNED_BY.get(stem)


# ---- the rules ----------------------------------------------------------

def under(target, package):
    return target == package or target.startswith(package + ".")


def check(path, source):
    """Every rule broken by one file, as readable lines."""
    problems = []
    for imp in imports_in(path, source):
        if path == "kiln/__main__.py":
            continue
        here = "%s: %s" % (imp.where(), imp.how)
        if imp.target is None:
            if (path, imp.func) not in LOADER_ALLOWED:
                problems.append(
                    "%s -- a dynamic import that is not a string literal "
                    "cannot be checked against the layer rules; only the "
                    "registry loader (%s) may do it"
                    % (here, ", ".join("%s %s()" % a
                                       for a in LOADER_ALLOWED)))
            continue
        if path.startswith("kiln/core/"):
            if under(imp.target, "kiln.features"):
                problems.append(
                    "%s imports %s -- rule 1: kiln/core must not import "
                    "kiln.features (only the registry loader in "
                    "kiln/core/features.py may)" % (here, imp.target))
        elif path.startswith("kiln/backends/"):
            if (imp.target.split(".")[0] == "kiln" and imp.target != "kiln"
                    and not under(imp.target, "kiln.core")
                    and not under(imp.target, "kiln.backends")):
                problems.append(
                    "%s imports %s -- rule 2: kiln/backends may import "
                    "kiln.core and itself only" % (here, imp.target))
        elif path.startswith("kiln/features/"):
            problems += check_feature(path, imp, here)
    return problems


def check_feature(path, imp, here):
    target = imp.target
    if not under(target, "kiln"):
        return []
    if not (under(target, "kiln.features") or under(target, "kiln.core")
            or under(target, "kiln.backends")) and target != "kiln":
        return ["%s imports %s -- rule 3: a feature may import kiln.core, "
                "kiln.backends and its own feature only" % (here, target)]
    if not under(target, "kiln.features") or target == "kiln.features":
        return []
    stem = path.split("/")[2]
    stem = stem[:-3] if stem.endswith(".py") else stem
    me = owner_of(stem)
    other = target.split(".")[2]
    theirs = owner_of(other)
    if me is None:
        return ["%s: %s is in no feature (see OWNED_BY) -- rule 3 cannot "
                "be checked" % (here, stem)]
    if theirs is None:
        return ["%s imports %s -- rule 3: %s is in no feature (see "
                "OWNED_BY)" % (here, target, other)]
    if theirs == me or theirs in REQUIRES.get(me, ()):
        return []
    return ["%s imports %s -- rule 3: feature '%s' does not require '%s' "
            "(requires=%s)" % (here, target, me, theirs,
                               tuple(REQUIRES.get(me, ())))]


# ---- the shell layer ------------------------------------------------------

COMMENT = re.compile(r"^\s*(#|::|rem\b|@rem\b)", re.I)


def shell_pattern():
    stems = "|".join(re.escape(s) for s in sorted(feature_modules()))
    return re.compile(
        r"kiln[/\\]features\b"                      # kiln/features/x.py
        r"|-m\s+kiln\.features\b"                   # python -m kiln.features
        r"|scripts[/\\](?:%s)\.py\b" % stems)       # the old scripts/x.py


def shell_problems(path, text, pattern=None):
    pattern = pattern or shell_pattern()
    out = []
    for n, line in enumerate(text.splitlines(), 1):
        if COMMENT.match(line):
            continue
        m = pattern.search(line)
        if m:
            out.append("%s:%d: names %r -- rule 4: the shell scripts reach "
                       "a feature through `kiln/__main__.py VERB`, hooks "
                       "or features, never by a feature module's path"
                       % (path, n, m.group(0)))
    return out


# ---- tests ----------------------------------------------------------------

class CoreImports(unittest.TestCase):
    def test_core_does_not_import_features(self):
        problems = []
        for path in py_files("kiln/core"):
            problems += check(path, read(path))
        self.assertEqual(problems, [], "\n" + "\n".join(problems))

    def test_loader_whitelist_is_still_used(self):
        """A whitelist entry nobody uses is a hole waiting for a use."""
        used = set()
        for imp in imports_in("kiln/core/features.py",
                              read("kiln/core/features.py")):
            if imp.target is None:
                used.add((imp.path, imp.func))
        self.assertEqual(used, set(LOADER_ALLOWED))


class BackendImports(unittest.TestCase):
    def test_backends_import_core_only(self):
        problems = []
        for path in py_files("kiln/backends"):
            problems += check(path, read(path))
        self.assertEqual(problems, [], "\n" + "\n".join(problems))


class FeatureImports(unittest.TestCase):
    def test_every_feature_module_has_an_owner(self):
        """A new module in kiln/features/ must declare FEATURE or be named
        in OWNED_BY, or rule 3 cannot say what it may import."""
        missing = [m for m in feature_modules() if owner_of(m) is None]
        self.assertEqual(missing, [],
                         "kiln/features/%s: no FEATURE and not in OWNED_BY "
                         "of test_layers.py" % missing)

    def test_owned_by_names_real_modules_and_features(self):
        for stem, name in OWNED_BY.items():
            self.assertIn(stem, feature_modules(), stem)
            self.assertNotIn(stem, STEM_TO_NAME, "%s has its own FEATURE"
                             % stem)
            self.assertIn(name, REQUIRES, "%s is not a feature" % name)

    def test_requires_name_features(self):
        for name, req in REQUIRES.items():
            for r in req:
                self.assertIn(r, REQUIRES, "%s requires unknown %s"
                              % (name, r))

    def test_features_found_match_the_registry_table(self):
        tree = ast.parse(read("kiln/core/features.py"))
        table = {}
        for node in tree.body:
            if (isinstance(node, ast.Assign) and any(
                    getattr(t, "id", "") == "TABLE" for t in node.targets)):
                for pair in node.value.elts:
                    name, mod = (e.value for e in pair.elts)
                    table[mod.split(".")[-1]] = name
        self.assertEqual(table, STEM_TO_NAME)

    def test_features_import_only_what_they_may(self):
        problems = []
        for path in py_files("kiln/features"):
            problems += check(path, read(path))
        self.assertEqual(problems, [], "\n" + "\n".join(problems))


class ShellLayer(unittest.TestCase):
    def test_shell_scripts_do_not_name_feature_modules(self):
        problems = []
        for path in SHELL_FILES:
            self.assertTrue(os.path.isfile(os.path.join(ROOT, path)), path)
            problems += shell_problems(path, read(path))
        self.assertEqual(problems, [], "\n" + "\n".join(problems))


class TestsRunInACopy(unittest.TestCase):
    def test_every_test_file_imports_hermetic_first(self):
        here = os.path.join(ROOT, ".github", "scripts")
        for name in sorted(os.listdir(here)):
            if name != "run_tests.py" and not re.match(r"test_.*\.py$", name):
                continue
            with self.subTest(name):
                tree = ast.parse(read(".github/scripts/" + name))
                first = next(n for n in tree.body
                             if isinstance(n, (ast.Import, ast.ImportFrom)))
                self.assertEqual([a.name for a in first.names], ["hermetic"])

    def test_the_real_nvidia_smi_is_out_of_reach(self):
        # Beside the copy (hermetic.hide_nvidia_smi), or none at all.
        found = shutil.which("nvidia-smi")
        if found:
            self.assertEqual(os.path.dirname(os.path.realpath(found)),
                             os.path.join(os.path.dirname(os.path.realpath(ROOT)), "bin"))
            self.assertEqual(subprocess.call([found]), 9)


class WalkerSeesViolations(unittest.TestCase):
    """The rules above pass on a clean tree, so prove the walker flags
    what it should when it is shown a violation."""

    def flagged(self, path, source, text):
        problems = check(path, source)
        self.assertTrue(any(text in p for p in problems),
                        "not flagged: %r -> %r" % (source, problems))
        for p in problems:
            self.assertIn(path + ":", p)

    def test_core_import_of_a_feature(self):
        self.flagged("kiln/core/server.py",
                     "import os\nfrom kiln.features import cursor\n",
                     "rule 1")
        self.flagged("kiln/core/server.py", "import kiln.features.cursor\n",
                     "kiln.features.cursor")
        self.flagged("kiln/core/server.py",
                     "from kiln.features.bench import kctx\n", "rule 1")

    def test_function_level_and_guarded_imports(self):
        self.flagged("kiln/core/tools.py",
                     "def f():\n    from kiln.features import tui\n", "rule 1")
        self.flagged("kiln/core/tools.py",
                     "try:\n    import kiln.features.tui\n"
                     "except ImportError:\n    pass\n", "rule 1")
        self.flagged("kiln/core/tools.py",
                     "if True:\n    from kiln.features import tui\n",
                     "rule 1")

    def test_dynamic_imports(self):
        self.flagged("kiln/core/server.py",
                     "import importlib\n"
                     "importlib.import_module('kiln.features.cursor')\n",
                     "rule 1")
        self.flagged("kiln/core/server.py",
                     "__import__('kiln.features.cursor')\n", "rule 1")
        self.flagged("kiln/core/server.py",
                     "import importlib\ndef f(n):\n"
                     "    return importlib.import_module(n)\n",
                     "not a string literal")
        # ... but the registry loader may.
        self.assertEqual(check(
            "kiln/core/features.py",
            "import importlib\ndef get(n):\n"
            "    return importlib.import_module(n)\n"), [])

    def test_relative_imports(self):
        self.flagged("kiln/core/server.py",
                     "from ..features import cursor\n", "rule 1")
        self.flagged("kiln/core/server.py",
                     "from ..features.cursor import main\n", "rule 1")
        self.flagged("kiln/backends/gguf.py",
                     "from ..features import cursor\n", "rule 2")

    def test_backends_may_not_reach_beyond_core(self):
        self.flagged("kiln/backends/gguf.py",
                     "from kiln.features import cursor\n", "rule 2")
        self.flagged("kiln/backends/llamacpp/serverlog.py",
                     "import kiln.__main__\n", "rule 2")
        self.assertEqual(check("kiln/backends/gguf.py",
                               "import os\nfrom kiln.core import usage\n"
                               "from . import llamacpp\n"), [])

    def test_feature_may_not_import_a_stranger(self):
        # cursor does not require bench; tunnel is not cursor.
        self.flagged("kiln/features/cursor.py",
                     "from kiln.features import bench\n", "rule 3")
        self.flagged("kiln/features/cursor.py",
                     "def f():\n    import kiln.features.tunnel\n", "rule 3")
        self.flagged("kiln/features/cursor.py",
                     "from ..features import tui\n", "rule 3")
        self.flagged("kiln/features/cursor.py",
                     "import importlib\n"
                     "importlib.import_module('kiln.features.tui')\n",
                     "rule 3")
        self.flagged("kiln/features/bench.py",
                     "from kiln.features import tui_app\n", "rule 3")

    def test_feature_may_import_what_it_requires_and_its_own(self):
        self.assertEqual(check(
            "kiln/features/tui_app.py",
            "from kiln.features import bench, fidelity, tui\n"
            "from kiln.core import control\n"), [])
        self.assertEqual(check(
            "kiln/features/opencode.py",
            "from kiln.features import client_config\n"), [])

    def test_entry_may_import_anything(self):
        self.assertEqual(check("kiln/__main__.py",
                               "from kiln.features import cursor\n"), [])

    def test_shell_check_sees_feature_paths(self):
        for line in ('"$KILN_PY" kiln/features/cursor.py "$@"',
                     'python3 scripts/cursor.py',
                     '%PY_EXE% "%~dp0..\\..\\kiln\\features\\tui.py"',
                     'python3 -m kiln.features.bench'):
            self.assertTrue(shell_problems("x.sh", line), line)
        for line in ('"$KILN_PY" kiln/__main__.py cursor "$@"',
                     '# see kiln/features/cursor.py',
                     ':: kiln\\features\\tui.py',
                     '"$KILN_PY" kiln/__main__.py hooks "$@"',
                     'python3 scripts/hardware.py'):
            self.assertEqual(shell_problems("x.sh", line), [], line)


if __name__ == "__main__":
    unittest.main(verbosity=2)
