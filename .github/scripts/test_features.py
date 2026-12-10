#!/usr/bin/env python3
"""Tests for kiln/core/features.py and kiln/core/config.py: the switches
in .kiln/config.json, what `kiln enable` and `kiln disable` refuse, the
hooks and their order, and what the shell scripts read from them.

Every test points config.PATH at a folder of its own, so none of them
reads or writes this checkout's settings.
"""
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True
from kiln.core import config, features  # noqa: E402

NAMES = [name for name, _ in features.TABLE]


class Temp(unittest.TestCase):
    """config.PATH in a temporary .kiln of its own."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = os.path.join(tmp.name, ".kiln")
        self.path = os.path.join(self.dir, "config.json")
        for p in (mock.patch.object(config, "PATH", self.path),
                  mock.patch.object(config, "_warned", set())):
            p.start()
            self.addCleanup(p.stop)

    def put(self, text):
        os.makedirs(self.dir, exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as fh:
            fh.write(text)

    def on_disk(self):
        with open(self.path, encoding="utf-8") as fh:
            return json.load(fh)

    @staticmethod
    def quiet(fn, *args, **kw):
        """fn's result, and what it wrote to stdout and stderr."""
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            got = fn(*args, **kw)
        return got, out.getvalue(), err.getvalue()


class Config(Temp):
    def test_round_trip(self):
        config.set_enabled("cursor", False)
        self.assertEqual(config.load(), {"features": {"cursor": False}})
        self.assertFalse(config.enabled("cursor"))
        self.assertTrue(config.enabled("tunnel"))
        config.set_enabled("tunnel", False)
        config.set_enabled("cursor", True)
        self.assertEqual(self.on_disk(),
                         {"features": {"cursor": True, "tunnel": False}})
        with open(self.path, encoding="utf-8") as fh:
            self.assertTrue(fh.read().endswith("}\n"))

    def test_missing_or_empty_is_every_default(self):
        for text in (None, "", "  \n"):
            with self.subTest(text=text):
                if text is not None:
                    self.put(text)
                got, _, err = self.quiet(config.load)
                self.assertEqual(got, {"features": {}})
                self.assertEqual(err, "")
        self.assertTrue(all(features.state(config.load()).values()))

    def test_a_corrupt_file_warns_once_and_runs_on_defaults(self):
        for text, why in (("{ not json", "not valid JSON"),
                          ("[1, 2]", "not a JSON object"),
                          ('"cursor"', "not a JSON object")):
            with self.subTest(text=text):
                config._warned.clear()
                self.put(text)
                got, _, err = self.quiet(config.load)
                self.assertEqual(got, {"features": {}})
                self.assertIn(why, err)
                self.assertIn("so kiln runs on its defaults", err)
                # Read again in the same process: no second warning.
                state, _, again = self.quiet(features.state)
                self.assertEqual(again, "")
                self.assertTrue(all(state.values()), state)

    def test_a_newer_kiln_s_keys_are_kept_and_odd_values_skipped(self):
        self.put(json.dumps({"features": {"cursor": "no", "tunnel": False,
                                          "holodeck": True},
                             "theme": {"dark": True}}))
        self.assertEqual(config.load(),
                         {"features": {"tunnel": False, "holodeck": True}})
        # "no" is not false: cursor stays on.
        self.assertTrue(features.is_on("cursor"))
        self.assertFalse(features.is_on("tunnel"))
        config.set_enabled("pi", False)
        doc = self.on_disk()
        self.assertEqual(doc["theme"], {"dark": True})
        self.assertEqual(doc["features"], {"cursor": "no", "tunnel": False,
                                           "holodeck": True, "pi": False})

    def test_a_features_value_that_is_not_an_object_is_replaced(self):
        self.put(json.dumps({"features": ["cursor"], "theme": 1}))
        self.assertEqual(config.load(), {"features": {}})
        config.set_enabled("cursor", False)
        self.assertEqual(self.on_disk(),
                         {"features": {"cursor": False}, "theme": 1})

    def test_the_write_is_atomic(self):
        config.set_enabled("cursor", False)
        before = self.on_disk()
        renames = []
        real = os.replace

        def replace(src, dst):
            renames.append((os.path.dirname(src), dst))
            real(src, dst)
        with mock.patch.object(config.os, "replace", replace):
            config.set_enabled("tunnel", False)
        # Written beside it, then renamed over it.
        self.assertEqual(renames, [(self.dir, self.path)])

        # A write that fails before the rename leaves the old file whole,
        # and no temporary file behind.
        def broken(src, dst):
            raise OSError(28, "No space left on device")
        with mock.patch.object(config.os, "replace", broken):
            with self.assertRaises(OSError):
                config.set_enabled("pi", False)
        self.assertEqual(self.on_disk(),
                         dict(before, features={"cursor": False,
                                                "tunnel": False}))
        self.assertEqual(os.listdir(self.dir), ["config.json"])

    def test_it_makes_the_folder(self):
        self.assertFalse(os.path.exists(self.dir))
        config.set_enabled("bench", True)
        self.assertEqual(self.on_disk(), {"features": {"bench": True}})


class Switches(Temp):
    def run_main(self, *argv):
        return self.quiet(features.main, list(argv))

    def test_an_unknown_name_is_refused_and_writes_nothing(self):
        for verb in ("enable", "disable"):
            with self.subTest(verb):
                code, out, err = self.run_main(verb, "holodeck")
                self.assertEqual(code, 1)
                self.assertIn("no feature called 'holodeck'", err)
                self.assertIn("cursor", err)       # the list of them
                self.assertFalse(os.path.exists(self.path))

    def test_disable_and_enable(self):
        code, out, _ = self.run_main("disable", "cursor")
        self.assertEqual((code, out), (0, "cursor is off. kiln enable "
                                          "cursor turns it back on.\n"))
        self.assertFalse(features.is_on("cursor"))
        code, out, _ = self.run_main("disable", "cursor")
        self.assertEqual((code, out), (0, "cursor is already off.\n"))
        code, out, _ = self.run_main("enable", "cursor")
        self.assertEqual((code, out), (0, "cursor is on.\n"))
        code, out, _ = self.run_main("enable", "cursor")
        self.assertEqual((code, out), (0, "cursor is already on.\n"))
        self.assertEqual(self.on_disk(), {"features": {"cursor": True}})

    def test_disable_refuses_while_another_feature_needs_it(self):
        code, _, err = self.run_main("disable", "client_config")
        self.assertEqual(code, 1)
        self.assertIn("kiln: opencode, pi and clients need client_config, "
                      "so client_config stays on. Turn those off first:", err)
        self.assertIn("kiln disable opencode; kiln disable pi; "
                      "kiln disable clients", err)
        self.assertFalse(os.path.exists(self.path))
        # Once nothing that is on needs it, it can go.
        for name in ("opencode", "pi", "clients"):
            self.assertEqual(self.run_main("disable", name)[0], 0)
        self.assertEqual(self.run_main("disable", "client_config")[0], 0)

    def test_enable_refuses_while_what_it_needs_is_off(self):
        self.assertEqual(self.run_main("disable", "bench")[0], 1)  # tui
        self.assertEqual(self.run_main("disable", "tui")[0], 0)
        self.assertEqual(self.run_main("disable", "bench")[0], 0)
        code, _, err = self.run_main("enable", "tui")
        self.assertEqual(code, 1)
        self.assertIn("tui needs bench, which is off", err)
        self.assertIn("  kiln enable bench", err)
        self.assertEqual(self.on_disk(),
                         {"features": {"tui": False, "bench": False}})

    def test_a_hand_edit_that_breaks_a_requirement_turns_the_user_off(self):
        # tui is on in the file, but what it needs is not.
        self.put(json.dumps({"features": {"bench": False}}))
        state = features.state()
        self.assertFalse(state["bench"])
        self.assertFalse(state["tui"])
        self.assertIn("FEATURE_TUI=0", features.kv_lines())
        self.assertIn("off until bench is on", "\n".join(features.listing()))
        self.assertIn("benchmark", features.hidden_keys())

    def test_kv_lines_name_every_feature(self):
        want = ["FEATURE_%s=1" % n.upper() for n in NAMES]
        self.assertEqual(features.kv_lines(), want)
        config.set_enabled("tunnel", False)
        self.assertIn("FEATURE_TUNNEL=0", features.kv_lines())
        code, out, _ = self.run_main("features", "--kv")
        self.assertEqual(code, 0)
        self.assertIn("FEATURE_TUNNEL=0\n", out)

    def test_off_hides_its_tui_actions_and_keys(self):
        self.assertIn("cursor", features.tui_actions())
        self.assertEqual(features.hidden_keys(), set())
        config.set_enabled("cursor", False)
        config.set_enabled("selfupdate", False)
        self.assertNotIn("cursor", features.tui_actions())
        self.assertNotIn("self-update", features.tui_actions())
        self.assertEqual(features.hidden_keys(),
                         {"simple:cursor", "simple:self-update"})

    def test_a_feature_that_will_not_import_is_off(self):
        with mock.patch.dict(features.MODULES,
                             {"tunnel": "kiln.features.no_such_module"}), \
                mock.patch.object(features, "_loaded", {}), \
                mock.patch.object(features, "_broken", {}):
            self.assertFalse(features.is_on("tunnel"))
            self.assertNotIn("tunnel", features.state())
            self.assertIn("tunnel", features.broken())
            code, _, err = self.run_main("enable", "tunnel")
            self.assertEqual(code, 1)
            self.assertIn("cannot be loaded", err)
            # Said as 0: the shell counts a feature it has no line for as on.
            self.assertIn("FEATURE_TUNNEL=0", features.kv_lines())
            self.assertIn("cannot be loaded", "\n".join(features.listing()))


class Registry(unittest.TestCase):
    def test_every_feature_loads_and_declares_itself(self):
        verbs = []
        for name in NAMES:
            with self.subTest(name):
                feat = features.get(name)
                self.assertIsNotNone(feat, features.broken().get(name))
                self.assertEqual(feat.name, name)
                for req in feat.requires:
                    self.assertIn(req, NAMES)
                verbs += feat.verbs
        self.assertEqual(features.broken(), {})
        self.assertEqual(len(verbs), len(set(verbs)), verbs)
        self.assertEqual(features.owner("quality").name, "bench")
        self.assertIsNone(features.owner("start"))

    def test_a_bad_declaration_is_caught_at_import(self):
        def fn(ctx):
            pass
        with self.assertRaises(ValueError):
            features.Feature("holodeck", "x")
        with self.assertRaises(ValueError):
            features.Feature("cursor", "x", hooks=(("boot", 30, fn),))
        # The tunnel's own place among the ready hooks.
        with self.assertRaises(ValueError):
            features.Feature("cursor", "x",
                             hooks=(("ready", features.TUNNEL_ORDER, fn),))


class Hooks(Temp):
    ON = {"features": {}}

    def setUp(self):
        Temp.setUp(self)
        self.ran = []

    def hook(self, label, fail=None):
        def fn(ctx):
            self.ran.append((label, ctx["url"]))
            if fail:
                raise fail
        return fn

    def patch_hooks(self, **hooks):
        for name, value in hooks.items():
            p = mock.patch.object(features.get(name), "hooks", value)
            p.start()
            self.addCleanup(p.stop)

    def test_the_tunnel_splits_the_ready_hooks(self):
        self.patch_hooks(
            clients=(("ready", 10, self.hook("clients")),),
            cursor=(("ready", 30, self.hook("cursor")),
                    ("stop", 30, self.hook("unfollow"))),
            bench=(("ready", 15, self.hook("bench")),),
            selfupdate=(("ready", 5, self.hook("selfupdate")),))
        features.run_hook("ready", settings=self.ON)
        # Before the tunnel, by order, whatever the table's order.
        self.assertEqual(self.ran, [("selfupdate", ""), ("clients", ""),
                                    ("bench", "")])
        self.ran.clear()
        features.run_hook("ready", "https://x.trycloudflare.com/v1",
                          settings=self.ON)
        self.assertEqual(self.ran,
                         [("cursor", "https://x.trycloudflare.com/v1")])
        self.ran.clear()
        features.run_hook("stop", settings=self.ON)
        self.assertEqual(self.ran, [("unfollow", "")])

    def test_a_feature_that_is_off_runs_no_hook(self):
        self.patch_hooks(clients=(("ready", 10, self.hook("clients")),))
        features.run_hook("ready", settings={"features": {"clients": False}})
        features.run_hook("ready", settings={"features":
                                             {"client_config": False}})
        self.assertEqual(self.ran, [])
        # Read from .kiln/config.json when not given.
        config.set_enabled("clients", False)
        features.run_hook("ready")
        self.assertEqual(self.ran, [])

    def test_a_hook_that_fails_never_fails_the_rest(self):
        self.patch_hooks(
            clients=(("ready", 10, self.hook("clients",
                                             RuntimeError("no disk"))),),
            bench=(("ready", 12, self.hook("bench", SystemExit(3))),),
            selfupdate=(("ready", 14, self.hook("selfupdate")),))
        code, _, err = self.quiet(features.run_hook, "ready",
                                  settings=self.ON)
        self.assertEqual(code, 0)
        self.assertEqual([r[0] for r in self.ran],
                         ["clients", "bench", "selfupdate"])
        self.assertIn("kiln: clients did not finish its ready step: no disk",
                      err)
        self.assertIn("kiln: bench did not finish its ready step: 3", err)

    def test_the_declared_hooks(self):
        def plan(name):
            return [(e, o) for e, o, _ in features.get(name).hooks]
        self.assertEqual(plan("clients"), [("ready", 10)])
        self.assertEqual(plan("cursor"), [("ready", 30), ("stop", 30)])


class Next(Temp):
    def hints(self, **by_name):
        """Each named feature's next_hint replaced; the rest give none."""
        for name in NAMES:
            feat = features.get(name)
            if feat.next_hint or name in by_name:
                hint = by_name.get(name)
                p = mock.patch.object(feat, "next_hint",
                                      lambda ctx, h=hint: h)
                p.start()
                self.addCleanup(p.stop)

    def test_the_first_feature_with_a_hint_wins(self):
        self.hints(pi={"verb": "pi", "text": "connect pi (installed here)"},
                   cursor={"verb": "cursor", "text": "connect Cursor"})
        self.assertEqual(features.next_lines("sh"),
                         ["NEXT_VERB=pi",
                          "NEXT_TEXT=connect pi (installed here)"])
        # kiln.bat pads "kiln pi" to the 13 columns of "kiln opencode".
        self.assertEqual(features.next_lines("bat")[-1], "NEXT_GAP=6")
        config.set_enabled("pi", False)
        self.assertEqual(features.next_lines("sh")[0], "NEXT_VERB=cursor")

    def test_nothing_to_say_is_nothing(self):
        self.hints()
        self.assertEqual(features.next_lines("sh"), [])
        code, out, _ = self.quiet(features.main, ["next", "--kv", "bat"])
        self.assertEqual((code, out), (0, ""))

    def test_kiln_bat_gets_nothing_cmd_would_parse(self):
        self.hints(opencode={"note": "a\nsecond line",
                             "verb": "opencode",
                             "text": 'use "100%" & <go> | ^now!'})
        lines = features.next_lines("bat")
        self.assertEqual(lines, ["NEXT_NOTE=a", "NEXT_VERB=opencode",
                                 "NEXT_TEXT=use 100  go  now",
                                 "NEXT_GAP=0"])

    def test_cursor_s_hints(self):
        from kiln.features import cursor
        tmp = os.path.dirname(self.path)
        os.makedirs(tmp)
        error = os.path.join(tmp, "tunnel-error")
        with mock.patch.object(cursor, "RECORD",
                               os.path.join(tmp, "cursor.json")), \
                mock.patch.object(cursor, "STATE", tmp):
            ctx = {"front": "sh"}
            self.assertEqual(cursor.next_hint(ctx)["verb"], "cursor")
            open(cursor.RECORD, "w").close()
            self.assertEqual(cursor.next_hint(ctx),
                             {"note": "Server is up. Cursor follows its "
                                      "tunnel."})
            with open(error, "w") as fh:
                fh.write("Cloudflare refused a new quick tunnel (HTTP 429)."
                         + "x" * 200 + "\nsecond\n")
            hint = cursor.next_hint(ctx)
            self.assertEqual(hint["verb"], "start")
            self.assertTrue(hint["note"].startswith(
                "Server is up, but there is no tunnel for Cursor: Cloudflare"))
            self.assertEqual(len(hint["note"]),
                             len("Server is up, but there is no tunnel for "
                                 "Cursor: ") + 120)
            # kiln.bat never said either.
            self.assertIsNone(cursor.next_hint({"front": "bat"}))


class SelfUpdateOff(Temp):
    """Turned off, selfupdate only hides the update notice: the board
    still gets the version, nothing asks GitHub, and kiln self-update is
    no feature verb, so the shells still run it when typed."""

    def notice(self):
        from kiln.features import selfupdate
        asked = []
        with mock.patch.object(selfupdate, "require_clone"), \
                mock.patch.object(selfupdate, "describe",
                                  return_value="v1.4.1"), \
                mock.patch.object(selfupdate, "require_main",
                                  side_effect=lambda root: asked.append(root)
                                  or 1 / 0), \
                mock.patch.dict(os.environ):
            os.environ.pop("KILN_NO_UPDATE_CHECK", None)
            _, out, _ = self.quiet(selfupdate.notice, "root")
        return out, asked

    def test_off_prints_the_version_and_asks_nothing(self):
        config.set_enabled("selfupdate", False)
        out, asked = self.notice()
        self.assertEqual(out, "KILN_VERSION=v1.4.1\n")
        self.assertEqual(asked, [])

    def test_on_goes_on_to_the_check(self):
        out, asked = self.notice()
        self.assertEqual(out, "KILN_VERSION=v1.4.1\n")
        self.assertEqual(asked, ["root"])

    def test_self_update_is_never_a_feature_verb(self):
        self.assertIsNone(features.owner("self-update"))
        self.assertEqual(features.get("selfupdate").verbs, ())


class Entry(unittest.TestCase):
    """The verbs through kiln/__main__.py, in a copy of kiln/ with a
    .kiln/ of its own."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        shutil.copytree(os.path.join(ROOT, "kiln"),
                        os.path.join(self.root, "kiln"),
                        ignore=shutil.ignore_patterns("__pycache__"))

    def run_entry(self, *args):
        env = dict(os.environ, KILN_NO_UPDATE_CHECK="1")
        env.pop("PYTHONDONTWRITEBYTECODE", None)
        return subprocess.run(
            [sys.executable, os.path.join(self.root, "kiln", "__main__.py")]
            + list(args), cwd=self.root, capture_output=True, text=True,
            env=env, timeout=120)

    def test_the_verbs(self):
        r = self.run_entry("features", "--kv")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.split(),
                         ["FEATURE_%s=1" % n.upper() for n in NAMES])
        r = self.run_entry("disable", "tunnel")
        self.assertEqual((r.returncode, r.stdout),
                         (0, "tunnel is off. kiln enable tunnel turns it "
                             "back on.\n"))
        with open(os.path.join(self.root, ".kiln", "config.json")) as fh:
            self.assertEqual(json.load(fh), {"features": {"tunnel": False}})
        r = self.run_entry("features")
        self.assertIn("off  tunnel", r.stdout)
        self.assertIn("Settings: .kiln/config.json".replace("/", os.sep),
                      r.stdout)
        r = self.run_entry("enable", "holodeck")
        self.assertEqual(r.returncode, 1)
        self.assertIn("no feature called 'holodeck'", r.stderr)
        r = self.run_entry("hooks", "boot")
        self.assertEqual(r.returncode, 2)
        # Nothing left behind but the settings.
        self.assertEqual(sorted(os.listdir(os.path.join(self.root, ".kiln"))),
                         ["config.json"])
        left = [d for d, _, _ in os.walk(os.path.join(self.root, "kiln"))
                if os.path.basename(d) == "__pycache__"]
        self.assertEqual(left, [])

    def test_a_corrupt_file_is_named_once_and_kiln_still_runs(self):
        os.makedirs(os.path.join(self.root, ".kiln"))
        with open(os.path.join(self.root, ".kiln", "config.json"), "w") as fh:
            fh.write("{ cursor: off }")
        r = self.run_entry("features", "--kv")
        self.assertEqual(r.returncode, 0)
        self.assertTrue(all(line.endswith("=1")
                            for line in r.stdout.split()), r.stdout)
        self.assertEqual(r.stderr.count("cannot be used"), 1, r.stderr)


if __name__ == "__main__":
    unittest.main()
