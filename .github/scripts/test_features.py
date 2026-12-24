#!/usr/bin/env python3
"""Tests for kiln/core/features.py and kiln/core/config.py: the switches
in .kiln/config.json, what `kiln enable` and `kiln disable` refuse, the
hooks and their order, and what the shell scripts read from them.

Every test points config.PATH at a folder of its own, so none of them
reads or writes this checkout's settings.
"""
import hermetic  # noqa: F401  (first: moves this to a private copy)
import contextlib
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True
from kiln.core import config, control, features  # noqa: E402

NAMES = [name for name, _ in features.TABLE]
# A feature that starts off, until kiln enable NAME.
OPT_IN = ["judge"]
# What the shells read with nothing switched: FEATURE_NAME=1, or =0.
DEFAULT_KV = ["FEATURE_%s=%d" % (n.upper(), n not in OPT_IN) for n in NAMES]


def defaults(state):
    """Whether state is every feature at its own default."""
    return state == dict((n, n not in OPT_IN) for n in NAMES)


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


class Community(unittest.TestCase):
    def test_a_number_no_float_holds_is_refused_not_a_crash(self):
        # json reads 1e999 as infinity and a long run of digits whole.
        from kiln.core import community
        for n in (float("inf"), float("nan"), 10 ** 400, True, "8"):
            with self.subTest(n=str(n)[:9]):
                with self.assertRaises(ValueError):
                    community._number(n, int, 1, 10 ** 6)
                self.assertEqual(community.gb(n), 0)
        self.assertEqual(community.gb(-(10 ** 400)), 0)
        self.assertEqual((community.gb(32607), community.gb(-5)), (32, 0))


class Config(Temp):
    def test_round_trip(self):
        config.set_enabled("cursor", False)
        self.assertEqual(config.load(), {"features": {"cursor": False}})
        config.set_enabled("tunnel", False)
        config.set_enabled("cursor", True)
        self.assertEqual(self.on_disk(),
                         {"features": {"cursor": True, "tunnel": False}})
        with open(self.path, encoding="utf-8") as fh:
            self.assertTrue(fh.read().endswith("}\n"))

    def test_the_default_model_is_kept_beside_the_features(self):
        self.assertEqual(config.default_model(), "")
        config.set_enabled("tunnel", False)
        config.set_default_model("qwen4-35b")
        self.assertEqual(config.default_model(), "qwen4-35b")
        self.assertEqual(self.on_disk(), {"features": {"tunnel": False},
                                          "default_model": "qwen4-35b"})
        # What the feature switches read has not changed shape.
        self.assertEqual(config.load(), {"features": {"tunnel": False}})
        config.set_enabled("pi", False)
        self.assertEqual(config.default_model(), "qwen4-35b")
        config.set_default_model("")
        self.assertEqual(self.on_disk(),
                         {"features": {"pi": False, "tunnel": False}})
        self.assertEqual(config.default_model(), "")

    def test_taking_out_a_default_that_was_never_set_writes_nothing(self):
        config.set_default_model("")
        self.assertFalse(os.path.exists(self.path))

    def test_a_default_that_is_not_a_name_is_none(self):
        for text in ('{"default_model": 7}', '{"default_model": ["base"]}',
                     '{"default_model": null}', '["base"]'):
            with self.subTest(text=text):
                self.put(text)
                self.assertEqual(self.quiet(config.default_model)[0], "")

    def test_slots_are_kept_beside_the_rest_and_one_is_not_kept(self):
        self.assertEqual(config.slots(), 1)
        config.set_slots(1)
        self.assertFalse(os.path.exists(self.path))
        config.set_enabled("tunnel", False)
        config.set_slots(4)
        self.assertEqual(config.slots(), 4)
        self.assertEqual(self.on_disk(),
                         {"features": {"tunnel": False}, "slots": 4})
        config.set_default_model("9b")
        self.assertEqual(config.slots(), 4)
        config.set_slots(1)
        self.assertEqual(self.on_disk(), {"features": {"tunnel": False},
                                          "default_model": "9b"})
        self.assertEqual(config.slots(), 1)

    def test_slots_that_are_not_a_count_are_one(self):
        for text in ('{"slots": 0}', '{"slots": 9}', '{"slots": -2}',
                     '{"slots": 2.5}', '{"slots": 4.0}', '{"slots": true}',
                     '{"slots": 1e999}', '{"slots": -1e999}',
                     '{"slots": "many"}', '{"slots": [4]}',
                     '{"slots": null}', "[4]"):
            with self.subTest(text=text):
                self.put(text)
                self.assertEqual(self.quiet(config.slots)[0], 1)
        self.put('{"slots": "3"}')
        self.assertEqual(config.slots(), 3)
        self.assertEqual(config.SLOTS_MAX, 8)
        self.put('{"slots": 8}')
        self.assertEqual(config.slots(), 8)

    def test_kiln_slots_in_the_environment_is_for_one_start(self):
        # It is not the saved setting, and changes none.
        config.set_slots(2)
        with mock.patch.dict(os.environ, {"KILN_SLOTS": "4"}):
            self.assertEqual((config.slots_forced(), config.slots()), (4, 2))
        for bad in ("", "0", "four", "99", "2.0"):
            with self.subTest(bad=bad), \
                    mock.patch.dict(os.environ, {"KILN_SLOTS": bad}):
                self.assertEqual(config.slots_forced(), 0)
        with mock.patch.dict(os.environ):
            os.environ.pop("KILN_SLOTS", None)
            self.assertEqual(config.slots_forced(), 0)
        self.assertEqual(self.on_disk(), {"slots": 2})

    def test_missing_or_empty_is_every_default(self):
        for text in (None, "", "  \n"):
            with self.subTest(text=text):
                if text is not None:
                    self.put(text)
                got, _, err = self.quiet(config.load)
                self.assertEqual(got, {"features": {}})
                self.assertEqual(err, "")
        self.assertTrue(defaults(features.state(config.load())))
        self.assertEqual(
            [f.name for f in features.known() if not f.default_on],
            OPT_IN)

    def test_a_corrupt_file_warns_once_and_runs_on_defaults(self):
        for text, why in (("{ not json", "not valid JSON"),
                          ("[1, 2]", "not a JSON object"),
                          ('"cursor"', "not a JSON object"),
                          ("[" * 200000, "not valid JSON")):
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
                self.assertTrue(defaults(state), state)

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
    def setUp(self):
        super().setUp()
        # What a feature undoes as it goes off is real work on real files.
        for feat in features.known():
            if feat.off:
                p = mock.patch.object(feat, "off", lambda: None)
                p.start()
                self.addCleanup(p.stop)

    def run_main(self, *argv):
        return self.quiet(features.main, list(argv))

    def test_a_file_saved_with_a_byte_order_mark_still_counts(self):
        # Notepad and Windows PowerShell both write one. Read as broken,
        # the file turned every feature back on, the tunnel included.
        os.makedirs(self.dir)
        with open(self.path, "w", encoding="utf-8-sig") as fh:
            json.dump({"features": {"tunnel": False}}, fh)
        (on, _, err) = self.quiet(features.is_on, "tunnel")
        self.assertEqual((on, err), (False, ""))

    def test_disable_undoes_what_the_feature_set_up_once(self):
        calls = []
        with mock.patch.object(features.get("cursor"), "off",
                               lambda: calls.append("off")):
            code, out, _ = self.run_main("disable", "cursor")
            self.assertEqual((code, calls), (0, ["off"]))
            # Already off: nothing left to undo.
            self.run_main("disable", "cursor")
            self.assertEqual(calls, ["off"])
            self.run_main("enable", "cursor")
            # Refused, so still on, and nothing is undone.
            code, _, _ = self.run_main("disable", "client_config")
            self.assertEqual((code, calls), (1, ["off"]))

    def test_a_feature_that_cannot_undo_is_still_off(self):
        def fails():
            raise OSError("state.vscdb is locked")
        with mock.patch.object(features.get("cursor"), "off", fails):
            code, out, err = self.run_main("disable", "cursor")
        self.assertEqual(code, 0)
        self.assertIn("cursor is off.", out)
        self.assertIn("did not finish undoing", err)
        self.assertIn("state.vscdb is locked", err)
        self.assertFalse(features.is_on("cursor"))

    def test_why_a_verb_is_off_names_the_switch_to_turn(self):
        self.put(json.dumps({"features": {"cursor": False, "bench": False}}))
        self.assertEqual(features.why_off("cursor"),
                         ("cursor is turned off here.",
                          "Turn it on with: kiln enable cursor"))
        # kiln enable tui would be refused: bench is what is off.
        self.assertEqual(features.why_off("tui"),
                         ("tui needs bench, which is turned off here.",
                          "Turn it on with: kiln enable bench"))
        code, out, _ = self.run_main("features", "--why", "tui")
        self.assertEqual((code, out), (0, "tui needs bench, which is turned "
                                          "off here.|Turn it on with: kiln "
                                          "enable bench\n"))
        # A feature that runs has nothing to say.
        code, out, _ = self.run_main("features", "--why", "switch")
        self.assertEqual((code, out), (0, ""))
        with mock.patch.dict(features._loaded, {"pi": None}), \
                mock.patch.dict(features._broken, {"pi": "ImportError: x"}):
            self.assertEqual(features.why_off("pi"),
                             ("pi cannot be loaded here.",
                              "kiln features says why."))

    def test_shared_code_is_listed_only_when_it_is_what_is_off(self):
        text = "\n".join(features.listing())
        self.assertNotIn("client_config", text)
        self.assertIn("on   opencode ", text)
        self.assertIn("(needs bench)", text)
        self.put(json.dumps({"features": {"client_config": False}}))
        text = "\n".join(features.listing())
        self.assertIn("off  client_config", text)
        self.assertIn("(off until client_config is on)", text)
        # Still a feature to the shell, and to kiln enable.
        self.assertIn("FEATURE_CLIENT_CONFIG=0", features.kv_lines())
        code, out, _ = self.run_main("enable", "client_config")
        self.assertEqual((code, out), (0, "client_config is on.\n"))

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

    def test_a_switch_that_cannot_be_saved_says_so(self):
        with mock.patch.object(config.tempfile, "mkstemp",
                               side_effect=PermissionError(13, "Permission denied")):
            code, out, err = self.run_main("disable", "cursor")
        self.assertEqual((code, out), (1, ""))
        self.assertRegex(err, r"\Akiln: could not save .*config\.json: Permission denied\n\Z")
        self.assertTrue(features.is_on("cursor"))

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
        self.assertEqual(features.kv_lines(), DEFAULT_KV)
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
                mock.patch.object(cursor, "PENDING",
                                  os.path.join(tmp, "pending.json")), \
                mock.patch.object(cursor, "ROOT", tmp), \
                mock.patch.object(cursor, "STATE", tmp), \
                mock.patch.object(control, "processes",
                                  lambda *a: (True, bool(up))):
            up = [1]
            ctx = {"front": "sh"}
            self.assertEqual(cursor.next_hint(ctx)["verb"], "cursor")
            url = "https://a-b-c.trycloudflare.com/v1"
            with open(os.path.join(tmp, "cloudflared.url"), "w") as fh:
                fh.write(url + "\n")
            follows = {"note": "Server is up. Cursor follows its tunnel."}
            config.write({"url": url}, cursor.RECORD)
            self.assertEqual(cursor.next_hint(ctx), follows)
            # On another address, unless it moves once Cursor closes.
            config.write({"url": ""}, cursor.RECORD)
            self.assertEqual(cursor.next_hint(ctx)["verb"], "cursor")
            config.write({"op": "connect", "url": url}, cursor.PENDING)
            self.assertEqual(cursor.next_hint(ctx), follows)
            os.remove(cursor.PENDING)
            # cloudflared has gone, and left its address behind.
            config.write({"url": url}, cursor.RECORD)
            del up[:]
            hint = cursor.next_hint(ctx)
            self.assertEqual(hint["verb"], "start")
            self.assertIn("there is no tunnel for Cursor", hint["note"])
            # An address of your own needs no tunnel of kiln's.
            config.write({"pinned": "https://llm.example.com/v1"},
                         cursor.RECORD)
            self.assertEqual(cursor.next_hint(ctx), {
                "note": "Server is up. Cursor stays on llm.example.com."})
            config.write({"url": url}, cursor.RECORD)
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
            # With the tunnel turned off there is none for Cursor to
            # follow, and none to connect it to.
            config.set_enabled("tunnel", False)
            self.assertIsNone(cursor.next_hint(ctx))
            os.remove(cursor.RECORD)
            self.assertIsNone(cursor.next_hint(ctx))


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
        self.assertEqual(r.stdout.split(), DEFAULT_KV)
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

    def settings(self, text):
        os.makedirs(os.path.join(self.root, ".kiln"), exist_ok=True)
        with open(os.path.join(self.root, ".kiln", "config.json"), "w") as fh:
            fh.write(text)

    def replace(self, name, text):
        with open(os.path.join(self.root, "kiln", "features", name), "w") as fh:
            fh.write(text)

    def test_run_checks_the_feature_and_runs_it_in_the_same_process(self):
        # Imported once, its arguments as typed, its exit code kept.
        self.replace("switch.py",
                     "import json, os, sys\n"
                     "from kiln.core import features\n"
                     "print('imported as', __name__)\n"
                     "FEATURE = features.Feature('switch', 'x', verbs=('switch',))\n"
                     "def main(argv=None):\n"
                     "    print(json.dumps([os.path.basename(sys.argv[0])] + sys.argv[1:]))\n"
                     "    return 7\n")
        for front in ("sh", "bat"):
            r = self.run_entry("run", front, "switch", "two words", "", "--x")
            self.assertEqual((r.returncode, r.stdout, r.stderr),
                             (7, "imported as kiln.features.switch\n"
                                 '["switch.py", "two words", "", "--x"]\n', ""))

    def test_run_prints_what_the_unchecked_name_does(self):
        # judge is off until it is turned on.
        self.settings('{"features": {"judge": true}}')
        for name in ("switch", "community", "optimize", "doctor", "judge"):
            for tail in (["--help"], ["--no-such-flag"]):
                with self.subTest(name=name, tail=tail):
                    a = self.run_entry(name, *tail)
                    b = self.run_entry("run", "sh", name, *tail)
                    self.assertEqual((a.returncode, a.stdout, a.stderr),
                                     (b.returncode, b.stdout, b.stderr))
                    self.assertEqual(b.returncode, 0 if tail == ["--help"] else 2)

    def test_run_says_how_to_turn_on_what_is_off(self):
        self.settings('{"features": {"switch": false, "bench": false}}')
        for name, what, fix in (
                ("switch", "switch is turned off here.", "switch"),
                ("judge", "judge is turned off here.", "judge"),
                ("tui", "tui needs bench, which is turned off here.", "bench")):
            said = "%s Turn it on with: kiln enable %s\n" % (what, fix)
            r = self.run_entry("run", "sh", name, "--help")
            self.assertEqual((r.returncode, r.stdout, r.stderr),
                             (1, "", "kiln: " + said))
            with mock.patch.dict(os.environ, C_ERR="", C_0=""):
                r = self.run_entry("run", "bat", name, "--help")
            self.assertEqual((r.returncode, r.stdout, r.stderr),
                             (1, " " + said, ""))
        with mock.patch.dict(os.environ, C_ERR="<", C_0=">"):
            r = self.run_entry("run", "bat", "switch")
        self.assertEqual(r.stdout, " <switch is turned off here.> Turn it on "
                                   "with: kiln enable switch\n")
        # The bare name is kiln's own way in, and stays unchecked.
        self.assertEqual(self.run_entry("switch", "--help").returncode, 0)

    def test_run_with_a_broken_feature(self):
        self.replace("switch.py", "import no_such_module\n")
        r = self.run_entry("run", "sh", "switch", "--help")
        self.assertEqual((r.returncode, r.stdout, r.stderr),
                         (1, "", "kiln: switch cannot be loaded here. "
                                 "kiln features says why.\n"))
        # No other feature is touched by it.
        r = self.run_entry("run", "sh", "doctor", "--help")
        self.assertEqual((r.returncode, r.stderr), (0, ""))

    def test_run_refuses_a_name_it_does_not_know(self):
        for args in ([], ["sh"], ["zsh", "switch"], ["sh", "hardware"],
                     ["sh", "tunnel"], ["bat", "client_config"]):
            r = self.run_entry("run", *args)
            self.assertEqual((r.returncode, r.stdout), (2, ""))
            self.assertIn("usage: kiln/__main__.py run {sh,bat} NAME", r.stderr)

    def test_a_corrupt_file_is_named_once_and_kiln_still_runs(self):
        os.makedirs(os.path.join(self.root, ".kiln"))
        with open(os.path.join(self.root, ".kiln", "config.json"), "w") as fh:
            fh.write("{ cursor: off }")
        r = self.run_entry("features", "--kv")
        self.assertEqual(r.returncode, 0)
        self.assertEqual(r.stdout.split(), DEFAULT_KV, r.stdout)
        self.assertEqual(r.stderr.count("cannot be used"), 1, r.stderr)


@unittest.skipIf(os.name == "nt", "kiln.sh is the Unix front door")
class FrontDoor(unittest.TestCase):
    """kiln.sh and cursor_tunnel.sh in a copy of the checkout, with a
    lib_tunnel.sh and a cloudflared that only write down what they were
    asked: nothing here can reach a real tunnel."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = os.path.join(tmp.name, "kiln")
        os.makedirs(self.root)
        shutil.copy(os.path.join(ROOT, "kiln.sh"), self.root)
        for name in ("scripts", "kiln"):
            shutil.copytree(os.path.join(ROOT, name),
                            os.path.join(self.root, name),
                            ignore=shutil.ignore_patterns("__pycache__"))
        self.events = os.path.join(self.root, "events")
        self.up = os.path.join(self.root, "tunnel-up")
        with open(os.path.join(self.root, "scripts", "unix",
                               "lib_tunnel.sh"), "w") as fh:
            fh.write('kiln_stop_tunnel() { echo "stop $1" >> "%s"; '
                     '[ -f "%s" ]; }\n' % (self.events, self.up))
        self.bin = os.path.join(tmp.name, "bin")
        os.makedirs(self.bin)
        fake = os.path.join(self.bin, "cloudflared")
        with open(fake, "w") as fh:
            fh.write('#!/bin/sh\necho "cloudflared $*" >> "%s"\n'
                     'echo "INF https://kiln-test.trycloudflare.com"\n'
                     'exec sleep 2\n' % self.events)
        os.chmod(fake, 0o755)
        self.env = dict(os.environ, HOME=tmp.name, XDG_RUNTIME_DIR=tmp.name,
                        KILN_NO_UPDATE_CHECK="1",
                        PATH=self.bin + os.pathsep + os.environ["PATH"])

    def run_sh(self, script, *args):
        return subprocess.run(
            ["bash", os.path.join(self.root, script)] + list(args),
            cwd=self.root, env=self.env, capture_output=True, text=True,
            stdin=subprocess.DEVNULL, timeout=120)

    def kiln(self, *args):
        return self.run_sh("kiln.sh", *args)

    def seen(self):
        try:
            with open(self.events) as fh:
                return fh.read().split("\n")[:-1]
        except FileNotFoundError:
            return []

    def test_kiln_default_is_what_a_start_with_no_name_picks(self):
        # start.sh asks hardware --pick-on-disk, as here.
        from kiln.core import hardware
        models = os.path.join(self.root, "models")
        os.makedirs(models)
        for fid, quant in (("base", "UD-Q5_K_XL"), ("9b", "Q8_0")):
            for name in hardware.weights_files(hardware.MODELS[fid], quant):
                with open(os.path.join(models, name), "wb") as fh:
                    fh.write(b"x")

        def pick():
            r = subprocess.run(
                [sys.executable, "-B", os.path.join(self.root, "kiln",
                                                    "__main__.py"),
                 "hardware", "--pick-on-disk"], cwd=self.root, env=self.env,
                capture_output=True, text=True, timeout=120)
            return r.stdout.strip()

        self.assertEqual(pick(), "VARIANT=base")
        r = self.kiln("default")
        self.assertEqual((r.returncode, r.stderr), (0, ""))
        self.assertIn("No default model is set.", r.stdout)
        self.assertFalse(os.path.exists(os.path.join(self.root, ".kiln",
                                                     "config.json")))
        r = self.kiln("default", "9b")
        self.assertEqual((r.returncode, r.stderr), (0, ""), r.stdout)
        self.assertIn("Default model: Qwen3.8-9B distill (9b)", r.stdout)
        self.assertIn("./kiln.sh start runs it when you name no model.",
                      r.stdout)
        self.assertEqual(pick(), "VARIANT=9b")
        r = self.kiln("default", "nosuchmodel")
        self.assertEqual(r.returncode, 1)
        self.assertIn("unknown variant 'nosuchmodel'", r.stdout)
        self.assertEqual(pick(), "VARIANT=9b")
        r = self.kiln("default", "none")
        self.assertEqual((r.returncode, r.stderr), (0, ""), r.stdout)
        self.assertEqual(pick(), "VARIANT=base")
        self.assertIn("default [VARIANT|none]", self.kiln("help").stdout)

    def test_a_verb_of_a_feature_that_is_off_names_the_switch(self):
        # By hand: kiln disable bench is refused while kiln tui needs it.
        os.makedirs(os.path.join(self.root, ".kiln"))
        with open(os.path.join(self.root, ".kiln", "config.json"), "w") as fh:
            json.dump({"features": {"cursor": False, "bench": False}}, fh)
        r = self.kiln("cursor", "--status")
        self.assertEqual((r.returncode, r.stdout, r.stderr),
                         (1, "", "kiln: cursor is turned off here. Turn it on "
                                 "with: kiln enable cursor\n"))
        r = self.kiln("tui")
        self.assertEqual((r.returncode, r.stderr),
                         (1, "kiln: tui needs bench, which is turned off "
                             "here. Turn it on with: kiln enable bench\n"))
        self.assertEqual(self.seen(), [])

    def test_a_feature_verb_is_checked_by_the_python_that_runs_it(self):
        # A python3 first on PATH that writes down each run of the entry.
        log = os.path.join(self.root, "pythons")
        fake = os.path.join(self.bin, "python3")
        with open(fake, "w") as fh:
            fh.write('#!/bin/sh\ncase "$1" in *__main__.py) shift; '
                     'echo "$*" >> "%s"; set -- "%s" "$@" ;; esac\n'
                     'exec "%s" "$@"\n'
                     % (log, os.path.join(self.root, "kiln", "__main__.py"),
                        sys.executable))
        os.chmod(fake, 0o755)

        def ran(*args):
            open(log, "w").close()
            r = self.kiln(*args)
            with open(log) as fh:
                return r, fh.read().splitlines()

        # Names a shell variable cannot turn off: only config.json does.
        self.env["FEATURE_SWITCH"] = "0"
        for verb, name in (("switch", "switch"), ("share", "community"),
                           ("optimize", "optimize"), ("doctor", "doctor")):
            r, runs = ran(verb, "--help")
            self.assertEqual((r.returncode, r.stderr), (0, ""))
            self.assertIn("usage: kiln " + verb, r.stdout)
            self.assertEqual(runs, ["run sh %s --help" % name])
        r, runs = ran("judge")
        self.assertEqual((r.returncode, r.stdout, r.stderr),
                         (1, "", "kiln: judge is turned off here. Turn it on "
                                 "with: kiln enable judge\n"))
        self.assertEqual(runs, ["run sh judge"])
        # pi makes the API key before Python runs it, so it asks first,
        # and makes none while pi is off.
        self.assertEqual(self.kiln("disable", "pi").returncode, 0)
        r, runs = ran("pi", "--print")
        self.assertEqual((r.returncode, r.stdout, r.stderr),
                         (1, "", "kiln: pi is turned off here. Turn it on "
                                 "with: kiln enable pi\n"))
        self.assertEqual(runs, ["features --why pi"])
        self.assertFalse(os.path.exists(os.path.join(self.root, "api_key.txt")))
        # Bare kiln with the TUI off is the board, and does not say why.
        self.assertEqual(self.kiln("disable", "tui").returncode, 0)
        r, runs = ran()
        self.assertEqual((r.returncode, r.stderr), (0, ""))
        self.assertEqual([x.split()[:2] for x in runs],
                         [["features", "--why"], ["board", "unix"]])

    def test_a_broken_feature_is_off_and_says_so(self):
        for name in ("switch", "cursor"):
            with open(os.path.join(self.root, "kiln", "features",
                                   name + ".py"), "w") as fh:
                fh.write("import no_such_module\n")
            r = self.kiln(name, "--help")
            self.assertEqual((r.returncode, r.stdout, r.stderr),
                             (1, "", "kiln: %s cannot be loaded here. kiln "
                                     "features says why.\n" % name))

    def test_optimize_front_door(self):
        self.assertIn("optimize [--reset | --restore]", self.kiln("help").stdout)
        r = self.kiln("optimize", "--help")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("usage: kiln optimize", r.stdout)
        self.assertEqual(self.kiln("disable", "optimize").returncode, 0)
        r = self.kiln("optimize")
        self.assertEqual(r.returncode, 1)
        self.assertIn("kiln enable optimize", r.stderr)
        self.assertFalse(os.path.exists(os.path.join(self.root, "api_key.txt")))

    def test_doctor_front_door(self):
        self.assertIn("doctor [--no-inference] [--json]", self.kiln("help").stdout)
        r = self.kiln("doctor", "--help")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("usage: kiln doctor", r.stdout)
        self.assertEqual(self.kiln("disable", "doctor").returncode, 0)
        r = self.kiln("doctor")
        self.assertEqual(r.returncode, 1)
        self.assertIn("kiln enable doctor", r.stderr)
        self.assertFalse(os.path.exists(os.path.join(self.root, "api_key.txt")))

    def test_get_help_is_help_and_a_bad_option_says_so(self):
        # Story 01: get --help once fell through to "unknown variant".
        for arg in ("--help", "-h"):
            r = self.kiln("get", arg)
            self.assertEqual((r.returncode, r.stderr), (0, ""), r.stdout)
            self.assertIn("Usage:  kiln get [VARIANT|both] [--dry-run] [--yes]", r.stdout)
            self.assertIn("--dry-run", r.stdout)
        self.assertIn("get [VARIANT|both] [--dry-run] [--yes]", self.kiln("help").stdout)
        r = self.kiln("get", "9b", "--preview-please")
        self.assertEqual(r.returncode, 1)
        self.assertIn("unknown get option '--preview-please'", r.stderr)
        r = self.kiln("get", "nosuchmodel")
        self.assertEqual(r.returncode, 1)
        self.assertIn("unknown variant 'nosuchmodel'", r.stderr)
        self.assertFalse(os.path.exists(os.path.join(self.root, "models")))

    def test_get_dry_run_lists_the_files_and_fetches_nothing(self):
        # download.sh passes the flag through to download.py. With no GPU
        # this is also the "could not size this GPU" path.
        r = self.kiln("get", "9b", "--dry-run")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn(" Files:", r.stdout)
        self.assertIn(" To download: ~", r.stdout)
        self.assertIn("A preview: nothing was downloaded", r.stdout)
        self.assertNotIn("huggingface_hub", r.stdout)
        self.assertFalse(os.path.exists(os.path.join(self.root, "models")))

    def test_preview_both_variants_stops_before_installing(self):
        r = self.kiln("get", "both", "--dry-run")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(r.stdout.count("A preview: nothing was downloaded"), 2)
        self.assertFalse(os.path.exists(os.path.join(self.root, "models")))

    def test_status_sends_an_empty_weights_file_to_doctor(self):
        # Story 01: a zero-byte file with the expected name was a model
        # ready to start on the board, though doctor saw it was not.
        llama = os.path.join(self.root, "llama-bin")
        os.makedirs(llama)
        exe = os.path.join(llama, "llama-server")
        with open(exe, "w") as fh:
            fh.write('#!/bin/sh\ncase "$1" in\n'
                     '  --version) echo "version: 13500 (abc)" >&2 ;;\n'
                     '  *) echo "--spec-type draft-mtp" ;;\nesac\n')
        os.chmod(exe, 0o755)
        # A port nothing serves on, so a server the user has up on 8080
        # is neither found nor asked anything.
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        start = os.path.join(self.root, "scripts", "unix", "start.sh")
        with open(start) as fh:
            text = fh.read()
        self.assertIn("\nPORT=8080\n", text)
        with open(start, "w") as fh:
            fh.write(text.replace("\nPORT=8080\n", "\nPORT=%d\n" % port))
        models = os.path.join(self.root, "models")
        os.makedirs(models)
        open(os.path.join(models, "Qwen3.8-9B-Q5_K_M.gguf"), "wb").close()
        r = self.kiln("status")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("empty file", r.stdout)
        self.assertIn("Qwen3.8-9B-Q5_K_M.gguf  0 bytes, cannot load", r.stdout)
        self.assertIn(" Next:  ./kiln.sh doctor --no-inference   "
                      "models/Qwen3.8-9B-Q5_K_M.gguf is empty", r.stdout)
        self.assertNotIn("./kiln.sh start", r.stdout)
        with open(os.path.join(models, "Qwen3.8-9B-Q5_K_M.gguf"), "wb") as fh:
            fh.write(b"GGUF")
        r = self.kiln("status")
        self.assertNotIn("empty file", r.stdout)
        self.assertIn(" Next:  ./kiln.sh start", r.stdout)

    def test_disable_tunnel_closes_the_one_that_is_up(self):
        open(self.up, "w").close()
        r = self.kiln("disable", "tunnel")
        self.assertEqual((r.returncode, r.stderr), (0, ""))
        self.assertEqual(r.stdout, "tunnel is off. kiln enable tunnel turns "
                                   "it back on.\n stopped cloudflared: the "
                                   "tunnel that was up is closed\n")
        self.assertEqual(self.seen(), ["stop 8080"])

    def test_disable_tunnel_help_closes_nothing(self):
        open(self.up, "w").close()
        for args in (("tunnel", "--help"), ("tunnel", "-h"), ("--help", "tunnel")):
            r = self.kiln("disable", *args)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("usage: kiln disable", r.stdout)
        self.assertEqual(self.seen(), [])

    def test_disable_tunnel_with_none_up_says_only_that_it_is_off(self):
        r = self.kiln("disable", "tunnel")
        self.assertEqual((r.returncode, r.stdout),
                         (0, "tunnel is off. kiln enable tunnel turns it "
                             "back on.\n"))
        # Asked again, it still looks for one left over.
        r = self.kiln("disable", "tunnel")
        self.assertEqual((r.returncode, r.stdout),
                         (0, "tunnel is already off.\n"))
        self.assertEqual(self.seen(), ["stop 8080", "stop 8080"])

    def test_no_other_switch_touches_the_tunnel(self):
        open(self.up, "w").close()
        for args in (("disable", "cursor"), ("enable", "cursor"),
                     ("enable", "tunnel"), ("disable", "holodeck"),
                     ("features",)):
            self.kiln(*args)
        self.assertEqual(self.seen(), [])

    def test_help_names_the_switches(self):
        out = self.kiln("help").stdout
        for line in ("   features          which features are on",
                     "   enable NAME       turn a feature on",
                     "   disable NAME      turn one off"):
            self.assertIn(line, out)

    def test_the_tunnel_service_opens_none_with_the_tunnel_off(self):
        self.kiln("disable", "tunnel")
        os.remove(self.events)
        r = self.run_sh("scripts/unix/cursor_tunnel.sh")
        # 0, so that systemd's Restart=on-failure leaves it stopped.
        self.assertEqual((r.returncode, r.stdout), (0, ""))
        self.assertIn("the tunnel is turned off here", r.stderr)
        self.assertEqual(self.seen(), [])

    def test_the_tunnel_service_leaves_cursor_alone_when_it_is_off(self):
        asked = "Run `kiln cursor` once"
        r = self.run_sh("scripts/unix/cursor_tunnel.sh")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("Cursor base URL: https://kiln-test.trycloudflare.com"
                      "/v1", r.stdout)
        self.assertIn(asked, r.stderr)
        self.kiln("disable", "cursor")
        r = self.run_sh("scripts/unix/cursor_tunnel.sh")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn(asked, r.stderr)
        self.assertEqual(len(self.seen()), 2)


if __name__ == "__main__":
    unittest.main()
