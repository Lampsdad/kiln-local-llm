#!/usr/bin/env python3
"""Tests for kiln/features/cursor.py, behind `kiln cursor`, which points
Cursor at kiln's tunnel and keeps it there as the tunnel changes.

What is worth pinning down is what it gives back. Your own base URL and
"Use OpenAI API Key" toggle come back after any number of tunnels, a URL
you set yourself is never touched, and nothing changes while Cursor is
open -- it would write its own copy back over the change when it quits.

Hermetic: each test writes its own state.vscdb and its own .kiln folder
in a temp directory. The real Cursor database, clipboard and processes
are never touched.
"""
import hermetic  # noqa: F401  (first: moves this to a private copy)
import contextlib
import io
import json
import os
import sqlite3
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True
from kiln.core import features, platform, server  # noqa: E402
from kiln.features import cursor  # noqa: E402

TUNNEL = "https://first-quick-tunnel.trycloudflare.com/v1"
NEXT = "https://second-quick-tunnel.trycloudflare.com/v1"
MODELS = ["qwen3.8-27b", "qwen3.8-9b"]
MINE = {"useOpenAIKey": True, "openAIBaseUrl": "https://openrouter.ai/api/v1",
        "aiSettings": {"userAddedModels": ["my-own-model"],
                       "modelOverrideEnabled": ["my-own-model"],
                       "modelOverrideDisabled": ["qwen3.8-27b"]},
        "somethingElse": {"left": "alone"}}


class Sandbox(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name
        state = os.path.join(self.tmp, "kiln-state")
        for name, path in (("STATE", state),
                           ("RECORD", os.path.join(state, "cursor.json")),
                           ("PENDING", os.path.join(state, "pending.json")),
                           ("HEARTBEAT", os.path.join(state, "alive")),
                           ("BACKUP", os.path.join(state, "backup.json"))):
            p = mock.patch.object(cursor, name, path)
            p.start()
            self.addCleanup(p.stop)
        self.db = os.path.join(self.tmp, "state.vscdb")
        self.open = False
        self.copied = []
        self.key = "k" * 48
        self.spawned = []
        # What the server answers with: kiln start asks, to pick the model.
        self.info = {"auth": True, "alias": MODELS[0], "ctx": 0,
                     "vision": False}
        for target, value in (
                ("cursor_running", lambda db: self.open),
                ("to_clipboard", lambda text: self.copied.append(text) or True),
                ("live_server", lambda: (TUNNEL, self.info or {})),
                ("served", lambda: self.info),
                ("model_names", lambda facts=None: list(MODELS))):
            p = mock.patch.object(cursor, target, value)
            p.start()
            self.addCleanup(p.stop)
        p = mock.patch.object(server, "read_key", lambda: self.key)
        p.start()
        self.addCleanup(p.stop)
        p = mock.patch.object(cursor.subprocess, "Popen",
                              lambda argv, **kw: self.spawned.append(argv))
        p.start()
        self.addCleanup(p.stop)
        self.write(json.loads(json.dumps(MINE)))

    def write(self, data):
        con = sqlite3.connect(self.db)
        con.execute("CREATE TABLE IF NOT EXISTS ItemTable "
                    "(key TEXT UNIQUE ON CONFLICT REPLACE, value BLOB)")
        con.execute("INSERT INTO ItemTable VALUES (?, ?)",
                    (cursor.KEY, json.dumps(data)))
        con.commit()
        con.close()

    def read(self):
        return cursor.read_settings(self.db)

    def run_cli(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(out):
            code = cursor.main(list(argv))
        return code, out.getvalue()

    def kiln_cursor(self, *argv):
        return self.run_cli("--db", self.db, *argv)


class Connecting(Sandbox):
    def test_points_cursor_at_the_tunnel_and_lists_the_models(self):
        code, out = self.kiln_cursor()
        self.assertEqual(code, 0, out)
        data = self.read()
        self.assertEqual(data["openAIBaseUrl"], TUNNEL)
        self.assertTrue(data["useOpenAIKey"])
        ai = data["aiSettings"]
        for m in MODELS:
            self.assertIn(m, ai["userAddedModels"])
            self.assertIn(m, ai["modelOverrideEnabled"])
            self.assertNotIn(m, ai["modelOverrideDisabled"])
        self.assertEqual(data["somethingElse"], {"left": "alone"})

    def test_off_gives_back_your_own_settings_and_models(self):
        self.kiln_cursor()
        code, out = self.kiln_cursor("--off")
        self.assertEqual(code, 0, out)
        data = self.read()
        self.assertEqual(data["openAIBaseUrl"], MINE["openAIBaseUrl"])
        self.assertTrue(data["useOpenAIKey"])
        self.assertEqual(data["aiSettings"]["userAddedModels"],
                         ["my-own-model"])
        self.assertEqual(data["aiSettings"]["modelOverrideEnabled"],
                         ["my-own-model"])
        self.assertFalse(os.path.exists(cursor.RECORD))

    def test_turning_the_feature_off_gives_them_back_too(self):
        # kiln disable cursor: kiln cursor --off is refused afterwards,
        # so this is the last chance to put Cursor's settings back.
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            cursor.on_disable()
            # Never set up here: nothing to undo, and nothing to say.
            self.assertEqual(out.getvalue(), "")
            self.kiln_cursor()
            self.assertEqual(self.read()["openAIBaseUrl"], TUNNEL)
            # Its own record says which Cursor: no search for one.
            with mock.patch.object(cursor, "find_db",
                                   side_effect=AssertionError("searched")):
                cursor.on_disable()
        self.assertIn("Cursor has its own settings back", out.getvalue())
        self.assertEqual(self.read()["openAIBaseUrl"], MINE["openAIBaseUrl"])
        self.assertFalse(os.path.exists(cursor.RECORD))
        self.assertIs(features.get("cursor").off, cursor.on_disable)

    def test_a_fresh_profile_goes_back_to_off(self):
        self.write({})
        self.kiln_cursor()
        self.kiln_cursor("--off")
        data = self.read()
        self.assertFalse(data["useOpenAIKey"])
        self.assertEqual(data["openAIBaseUrl"], "")

    def test_a_new_tunnel_keeps_your_settings_on_record(self):
        # The second tunnel finds kiln's URL there. Recording that would
        # lose the originals for good.
        self.kiln_cursor()
        self.run_cli("--follow", NEXT)
        self.assertEqual(self.read()["openAIBaseUrl"], NEXT)
        self.kiln_cursor("--off")
        self.assertEqual(self.read()["openAIBaseUrl"], MINE["openAIBaseUrl"])

    def test_a_model_you_listed_yourself_stays_when_kiln_leaves(self):
        data = json.loads(json.dumps(MINE))
        data["aiSettings"]["userAddedModels"].append("qwen3.8-27b")
        self.write(data)
        self.kiln_cursor()
        self.kiln_cursor("--off")
        self.assertIn("qwen3.8-27b", self.read()["aiSettings"]["userAddedModels"])

    def test_the_old_alias_is_taken_out(self):
        data = json.loads(json.dumps(MINE))
        data["aiSettings"]["userAddedModels"].append(cursor.STALE_MODEL)
        self.write(data)
        self.kiln_cursor()
        self.assertNotIn(cursor.STALE_MODEL,
                         self.read()["aiSettings"]["userAddedModels"])

    def test_print_changes_nothing(self):
        before = self.read()
        code, out = self.kiln_cursor("--print")
        self.assertEqual(code, 0, out)
        self.assertEqual(self.read(), before)
        self.assertFalse(os.path.exists(cursor.RECORD))
        self.assertIn(TUNNEL, out)

    def test_with_no_tunnel_cursor_waits_for_the_next_start(self):
        with mock.patch.object(cursor, "live_server", lambda: ("", {})):
            code, out = self.kiln_cursor()
        self.assertEqual(code, 0, out)
        self.assertEqual(self.read()["openAIBaseUrl"], MINE["openAIBaseUrl"])
        self.assertIn("kiln start", out)
        self.run_cli("--follow", TUNNEL)
        self.assertEqual(self.read()["openAIBaseUrl"], TUNNEL)

    def test_a_named_tunnel_of_your_own(self):
        self.kiln_cursor("--url", "https://llm.example.com")
        self.assertEqual(self.read()["openAIBaseUrl"],
                         "https://llm.example.com/v1")

    def test_your_own_address_outlives_stops_starts_and_quick_tunnels(self):
        named = "https://llm.example.com/v1"
        _, out = self.kiln_cursor("--url", named)
        self.assertIn("stays on this address", out)
        for argv in (("--unfollow",), ("--follow", NEXT), ("--unfollow",)):
            code, out = self.run_cli(*argv)
            self.assertEqual(code, 0, out)
            self.assertEqual(self.read()["openAIBaseUrl"], named, argv)
            self.assertNotIn("this tunnel", out)
        self.assertIn("stays on llm.example.com",
                      self.kiln_cursor("--status")[1])
        # kiln cursor without --url follows the tunnel again.
        self.kiln_cursor()
        self.run_cli("--follow", NEXT)
        self.assertEqual(self.read()["openAIBaseUrl"], NEXT)
        self.kiln_cursor("--url", named)
        self.kiln_cursor("--off")
        self.assertEqual(self.read(), MINE)

    def test_a_quick_tunnels_address_is_not_one_to_stay_on(self):
        self.kiln_cursor("--url", TUNNEL)
        self.run_cli("--follow", NEXT)
        self.assertEqual(self.read()["openAIBaseUrl"], NEXT)

    def test_off_says_when_another_checkout_had_cursor_first(self):
        self.kiln_cursor()
        os.rename(cursor.RECORD, cursor.RECORD + ".other")
        self.kiln_cursor()
        _, out = self.kiln_cursor("--off")
        self.assertNotIn("has its own settings back", out)
        self.assertIn("not known here", " ".join(out.split()))
        self.assertIn(cursor.BACKUP, out)
        os.rename(cursor.RECORD + ".other", cursor.RECORD)
        _, out = self.kiln_cursor("--off")
        self.assertNotIn("has its own settings back", out)
        self.assertIn(cursor.BACKUP, out)

    def test_a_stop_does_not_make_another_checkouts_url_known(self):
        for between in (["--unfollow"], ["--unfollow", "--follow"]):
            with self.subTest(between):
                self.write(MINE)
                self.kiln_cursor()
                os.remove(cursor.RECORD)
                self.kiln_cursor()
                for step in between:
                    self.run_cli(*([step, NEXT] if step == "--follow" else [step]))
                _, out = self.kiln_cursor("--off")
                self.assertNotIn("has its own settings back", out)
                self.assertIn("not known here", " ".join(out.split()))

    def test_only_a_public_https_address_is_taken(self):
        before = self.read()
        for url in ("http://127.0.0.1:8080/v1", "localhost:8080",
                    "https://host.example.com/v1/chat",
                    "https://user:pw@host.example.com"):
            with self.subTest(url):
                code, _ = self.kiln_cursor("--url", url)
                self.assertEqual(code, 1)
        self.assertEqual(self.read(), before)
        self.assertEqual(cursor.normalize("https://h.trycloudflare.com/"),
                         "https://h.trycloudflare.com/v1")

    def test_cursor_that_never_ran_is_refused(self):
        os.remove(self.db)
        code, out = self.kiln_cursor()
        self.assertEqual(code, 1)
        self.assertIn("not changed", out)

    @unittest.skipIf(os.name == "nt", "file modes are a Unix idea")
    def test_the_record_and_the_backup_are_private(self):
        self.kiln_cursor()
        for path in (cursor.RECORD, cursor.BACKUP):
            self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600)

    def test_the_backup_is_the_settings_from_before_kiln(self):
        self.kiln_cursor()
        self.run_cli("--follow", NEXT)
        with open(cursor.BACKUP) as fh:
            self.assertEqual(json.load(fh)["openAIBaseUrl"],
                             MINE["openAIBaseUrl"])


class TheSwitches(Sandbox):
    """Each model in Cursor's picker has an on/off switch. kiln turns on
    the ones it serves, and `kiln cursor --off` gives back the ones it
    flipped, unless you have flipped them since."""

    def switches(self, model):
        ai = self.read()["aiSettings"]
        return (model in ai.get("userAddedModels", []),
                model in ai.get("modelOverrideEnabled", []),
                model in ai.get("modelOverrideDisabled", []))

    def test_off_gives_back_everything_as_it_was(self):
        # The whole settings, so a field nobody thought to compare is
        # compared too: the switch kiln turned on went unchecked once.
        self.kiln_cursor()
        self.assertEqual(self.switches("qwen3.8-27b"), (True, True, False))
        self.kiln_cursor("--off")
        self.assertEqual(self.read(), MINE)

    def test_a_model_you_listed_and_switched_off_is_off_again(self):
        data = json.loads(json.dumps(MINE))
        data["aiSettings"]["userAddedModels"].append("qwen3.8-27b")
        self.write(data)
        self.kiln_cursor()
        self.assertEqual(self.switches("qwen3.8-27b"), (True, True, False))
        self.kiln_cursor("--off")
        self.assertEqual(self.read(), data)

    def test_a_model_you_had_on_stays_on(self):
        data = json.loads(json.dumps(MINE))
        data["aiSettings"]["userAddedModels"].append("qwen3.8-9b")
        data["aiSettings"]["modelOverrideEnabled"].append("qwen3.8-9b")
        self.write(data)
        self.kiln_cursor()
        self.kiln_cursor("--off")
        self.assertEqual(self.read(), data)

    def test_new_tunnels_and_stops_keep_your_switches_on_record(self):
        # Each later connect finds kiln's switches there. Recording
        # those would lose yours.
        for steps in ((("--follow", NEXT),),
                      (("--unfollow",), ("--follow", NEXT)),
                      (("--unfollow",), ("--follow", NEXT),
                       ("--follow", TUNNEL), ("--unfollow",))):
            with self.subTest(steps=steps):
                self.write(json.loads(json.dumps(MINE)))
                self.kiln_cursor()
                for argv in steps:
                    self.run_cli(*argv)
                self.kiln_cursor("--off")
                self.assertEqual(self.read(), MINE)
                self.assertFalse(os.path.exists(cursor.RECORD))

    def test_twice_over(self):
        for _ in range(2):
            self.kiln_cursor()
            self.kiln_cursor("--off")
            self.assertEqual(self.read(), MINE)

    def test_a_switch_you_flip_meanwhile_is_left_alone(self):
        self.kiln_cursor()
        data = self.read()
        ai = data["aiSettings"]
        # You turn off the 9B kiln turned on, and keep the 27B on.
        ai["modelOverrideEnabled"].remove("qwen3.8-9b")
        ai["modelOverrideDisabled"].append("qwen3.8-9b")
        self.write(data)
        self.run_cli("--follow", NEXT)
        self.assertEqual(self.switches("qwen3.8-9b"), (True, False, True))
        self.kiln_cursor("--off")
        ai = self.read()["aiSettings"]
        self.assertEqual(ai["modelOverrideDisabled"].count("qwen3.8-9b"), 1)
        self.assertNotIn("qwen3.8-9b", ai["modelOverrideEnabled"])
        # The 27B was still as kiln left it, so it goes back off.
        self.assertEqual(ai["modelOverrideDisabled"].count("qwen3.8-27b"), 1)
        self.assertNotIn("qwen3.8-27b", ai["modelOverrideEnabled"])

    def test_a_switch_you_turn_back_off_is_not_doubled(self):
        self.kiln_cursor()
        data = self.read()
        data["aiSettings"]["modelOverrideEnabled"].remove("qwen3.8-27b")
        data["aiSettings"]["modelOverrideDisabled"].append("qwen3.8-27b")
        self.write(data)
        self.kiln_cursor("--off")
        self.assertEqual(self.read(), MINE)

    def test_off_while_cursor_is_open_gives_them_back_once_it_closes(self):
        self.kiln_cursor()
        self.open = True
        self.kiln_cursor("--off", "--no-wait")
        self.assertEqual(self.switches("qwen3.8-27b"), (True, True, False))
        self.open = False
        cursor.apply_pending()
        self.assertEqual(self.read(), MINE)

    def test_a_model_gone_from_the_list_is_added_again(self):
        # Cursor's settings were reset, or the model deleted from the list.
        self.kiln_cursor()
        self.write(json.loads(json.dumps(MINE)))
        self.write({"aiSettings": {}})
        self.kiln_cursor()
        for model in MODELS:
            self.assertEqual(self.switches(model), (True, True, False))
        self.kiln_cursor("--off")
        self.assertEqual([self.switches(m) for m in MODELS],
                         [(False, False, False)] * 2)
        # Switched off and off the list: the switch still counts.
        self.kiln_cursor()
        data = self.read()
        ai = data["aiSettings"]
        ai["userAddedModels"].remove("qwen3.8-9b")
        ai["modelOverrideEnabled"].remove("qwen3.8-9b")
        ai["modelOverrideDisabled"].append("qwen3.8-9b")
        self.write(data)
        self.kiln_cursor()
        self.assertEqual(self.switches("qwen3.8-9b"), (False, False, True))

    def test_a_record_from_before_the_switches_were_kept(self):
        # kiln 1.4.1 wrote no switches: what it added still goes.
        self.kiln_cursor()
        with open(cursor.RECORD) as fh:
            rec = json.load(fh)
        del rec["toggles"]
        cursor.save_record(rec)
        self.kiln_cursor("--off")
        ai = self.read()["aiSettings"]
        self.assertEqual(ai["userAddedModels"], ["my-own-model"])
        self.assertEqual(ai["modelOverrideEnabled"], ["my-own-model"])

    def test_a_stop_leaves_the_switches_on(self):
        # Only --off gives them back; a stop keeps the models ready for
        # the next start.
        self.kiln_cursor()
        self.run_cli("--unfollow")
        self.assertEqual(self.switches("qwen3.8-27b"), (True, True, False))


class Following(Sandbox):
    def test_start_and_stop_do_nothing_until_kiln_cursor_has_run(self):
        before = self.read()
        self.assertEqual(self.run_cli("--follow", TUNNEL)[0], 0)
        self.assertEqual(self.run_cli("--unfollow")[0], 0)
        self.assertEqual(self.read(), before)
        self.assertFalse(os.path.exists(cursor.RECORD))

    def test_stop_turns_the_override_off_and_start_back_on(self):
        self.kiln_cursor()
        self.run_cli("--unfollow")
        data = self.read()
        self.assertEqual(data["openAIBaseUrl"], MINE["openAIBaseUrl"])
        self.assertTrue(os.path.exists(cursor.RECORD))
        self.run_cli("--follow", NEXT)
        self.assertEqual(self.read()["openAIBaseUrl"], NEXT)
        self.assertTrue(self.read()["useOpenAIKey"])

    def test_a_url_you_set_since_is_left_alone(self):
        self.kiln_cursor()
        data = self.read()
        data["openAIBaseUrl"] = "https://api.openai.com/v1"
        self.write(data)
        self.run_cli("--unfollow")
        self.assertEqual(self.read()["openAIBaseUrl"],
                         "https://api.openai.com/v1")

    def key_off(self):
        self.write(dict(self.read(), useOpenAIKey=False))

    def test_the_key_you_switch_off_stays_off(self):
        self.kiln_cursor()
        self.key_off()
        for argv in (("--follow", NEXT), ("--unfollow",),
                     ("--follow", TUNNEL)):
            _, out = self.run_cli(*argv)
            self.assertFalse(self.read()["useOpenAIKey"], argv)
            self.assertEqual("kiln left it off" in " ".join(out.split()),
                             argv[0] == "--follow")
        # Asked for by name, it goes on; --off then gives back your off.
        self.kiln_cursor()
        self.assertTrue(self.read()["useOpenAIKey"])
        self.kiln_cursor("--off")
        self.assertEqual(self.read(), dict(MINE, useOpenAIKey=False))

    def test_the_key_you_switch_off_and_on_again_is_on(self):
        self.kiln_cursor()
        self.key_off()
        self.run_cli("--unfollow")
        self.write(dict(self.read(), useOpenAIKey=True))
        self.run_cli("--follow", NEXT)
        self.assertTrue(self.read()["useOpenAIKey"])
        self.kiln_cursor("--off")
        self.assertEqual(self.read(), MINE)

    def test_the_key_back_on_after_a_start_survives_the_stop(self):
        self.kiln_cursor()
        self.key_off()
        self.run_cli("--follow", NEXT)
        self.assertFalse(self.read()["useOpenAIKey"])
        self.write(dict(self.read(), useOpenAIKey=True))
        self.run_cli("--unfollow")
        self.assertEqual(self.read()["useOpenAIKey"], MINE["useOpenAIKey"])
        self.run_cli("--follow", NEXT)
        self.assertTrue(self.read()["useOpenAIKey"])
        self.kiln_cursor("--off")
        self.assertEqual(self.read(), MINE)

    def test_a_queued_kiln_cursor_turns_the_key_on_through_a_start(self):
        self.kiln_cursor()
        self.key_off()
        self.run_cli("--follow", NEXT)
        self.open = True
        self.kiln_cursor("--no-wait")
        self.run_cli("--follow", NEXT)
        self.open = False
        cursor.apply_pending()
        self.assertTrue(self.read()["useOpenAIKey"])

    def test_kiln_cursor_takes_back_a_queued_off(self):
        self.kiln_cursor()
        self.open = True
        self.kiln_cursor("--off", "--no-wait")
        with mock.patch.object(cursor, "live_server", lambda: ("", {})):
            self.kiln_cursor("--no-wait")
        self.run_cli("--follow", NEXT)
        self.open = False
        cursor.apply_pending()
        self.assertEqual(self.read()["openAIBaseUrl"], NEXT)
        self.assertTrue(os.path.exists(cursor.RECORD))

    def test_a_bad_follow_never_fails_the_start(self):
        self.kiln_cursor()
        code, _ = self.run_cli("--follow", "not a url")
        self.assertEqual(code, 1)
        self.assertEqual(self.read()["openAIBaseUrl"], TUNNEL)


# Cursor's chat as someone left it: another model, with Max mode and a
# parameter a custom model has no use for.
CHAT = {"modelName": "grok-4.7", "maxMode": True,
        "selectedModels": [{"modelId": "grok-4.7", "parameters": [
            {"id": "reasoning_effort", "value": "high"}]}]}


class TheChat(Sandbox):
    """kiln start puts Cursor's chat on the model it serves, and kiln stop
    gives the chat back the model it had."""

    def setUp(self):
        super().setUp()
        data = json.loads(json.dumps(MINE))
        data["aiSettings"]["modelConfig"] = {
            "composer": json.loads(json.dumps(CHAT)),
            "cmd-k": {"modelName": "default"}}
        self.write(data)

    def chat(self):
        return self.read()["aiSettings"]["modelConfig"].get("composer")

    def test_the_chat_starts_on_the_model_being_served(self):
        code, out = self.kiln_cursor()
        self.assertEqual(code, 0, out)
        self.assertEqual(self.chat(), {
            "modelName": MODELS[0], "maxMode": False,
            "selectedModels": [{"modelId": MODELS[0], "parameters": []}]})
        self.assertEqual(self.read()["aiSettings"]["modelConfig"]["cmd-k"],
                         {"modelName": "default"})
        self.assertIn("chat starts on %s" % MODELS[0], out)

    def test_stop_gives_it_back_and_start_takes_it_again(self):
        self.kiln_cursor()
        self.run_cli("--unfollow")
        self.assertEqual(self.chat(), CHAT)
        self.run_cli("--follow", NEXT)
        self.assertEqual(self.chat()["modelName"], MODELS[0])
        self.kiln_cursor("--off")
        self.assertEqual(self.chat(), CHAT)

    def test_a_new_start_keeps_your_model_on_record(self):
        # The second start finds kiln's pick there. Recording that would
        # lose yours for good.
        self.kiln_cursor()
        self.info["alias"] = MODELS[1]
        self.run_cli("--follow", NEXT)
        self.assertEqual(self.chat()["modelName"], MODELS[1])
        self.run_cli("--unfollow")
        self.assertEqual(self.chat(), CHAT)

    def test_a_model_you_pick_meanwhile_is_left_alone(self):
        self.kiln_cursor()
        data = self.read()
        data["aiSettings"]["modelConfig"]["composer"] = {"modelName": "mine"}
        self.write(data)
        self.run_cli("--unfollow")
        self.assertEqual(self.chat(), {"modelName": "mine"})

    def test_no_model_served_means_no_pick(self):
        self.info = None
        self.kiln_cursor("--url", "https://llm.example.com")
        self.assertEqual(self.chat(), CHAT)

    def test_a_chat_kiln_made_goes_when_kiln_does(self):
        data = self.read()
        del data["aiSettings"]["modelConfig"]["composer"]
        self.write(data)
        self.kiln_cursor()
        self.assertEqual(self.chat()["modelName"], MODELS[0])
        self.kiln_cursor("--off")
        self.assertIsNone(self.chat())

    def test_a_cursor_that_never_set_its_chat_up_is_left_so(self):
        self.write(json.loads(json.dumps(MINE)))
        _, out = self.kiln_cursor()
        self.assertNotIn("modelConfig", self.read()["aiSettings"])
        self.assertNotIn("chat starts on", out)
        self.assertIn("pick %s in its model menu" % MODELS[0], out)

    def test_a_served_model_you_switched_off_is_said_to_be(self):
        self.kiln_cursor()
        self.run_cli("--unfollow")
        data = self.read()
        ai = data["aiSettings"]
        ai["modelOverrideEnabled"].remove(MODELS[0])
        ai["modelOverrideDisabled"].append(MODELS[0])
        self.write(data)
        # Cursor closed, then open: the same words before and after.
        for self.open in (False, True):
            for argv in (("--follow", NEXT),
                         ("--db", self.db, "--no-wait")):
                code, out = self.run_cli(*argv)
                flat = " ".join(out.split())
                self.assertEqual(code, 0, out)
                self.assertIn("%s is switched off" % MODELS[0], flat)
                self.assertNotIn("chat starts on", flat)
                self.assertNotIn("tunnel and " + MODELS[0], flat)
        self.assertEqual(self.chat(), CHAT)

    def test_status_names_the_chat_model(self):
        self.kiln_cursor()
        code, out = self.kiln_cursor("--status")
        self.assertEqual(code, 0, out)
        self.assertIn("%s  (kiln's pick)" % MODELS[0], out)

    def test_an_open_cursor_gets_the_pick_once_it_closes(self):
        self.kiln_cursor()
        self.run_cli("--unfollow")
        self.open = True
        self.run_cli("--follow", NEXT)
        self.assertEqual(self.chat(), CHAT)
        self.open = False
        cursor.apply_pending()
        self.assertEqual(self.chat()["modelName"], MODELS[0])


class ACommitThatFails(Sandbox):
    """Another program holds state.vscdb, or the disk is full: Cursor's
    settings stay, and so must the record of what they were."""

    def failing(self, *argv):
        real = cursor._open

        class Locked:
            def __init__(self, con):
                self.con = con

            def execute(self, sql, *args):
                if sql == "COMMIT":
                    raise sqlite3.OperationalError("database is locked")
                return self.con.execute(sql, *args)

            def close(self):
                self.con.close()
        with mock.patch.object(cursor, "_open", lambda db: Locked(real(db))):
            code, _ = self.run_cli(*argv)
        self.assertEqual(code, 1)

    def test_a_stop_that_fails_loses_nothing(self):
        mine = json.loads(json.dumps(MINE))
        mine["aiSettings"]["modelConfig"] = {"composer": CHAT}
        for how in ((), ("--url", "https://llm.example.com/v1")):
            with self.subTest(how):
                self.write(mine)
                self.kiln_cursor(*how)
                self.failing("--db", self.db, "--off")
                self.assertTrue(self.read()["openAIBaseUrl"].endswith("/v1"))
                if not how:
                    self.failing("--unfollow")
                self.kiln_cursor("--off")
                self.assertEqual(self.read(), mine)

    def test_a_connect_that_fails_can_be_made_again(self):
        self.failing("--db", self.db)
        _, out = self.kiln_cursor()
        self.assertNotIn("switched off", out)
        self.assertIn(MODELS[0],
                      self.read()["aiSettings"]["modelOverrideEnabled"])


class WhileCursorIsOpen(Sandbox):
    def test_nothing_changes_until_it_closes(self):
        self.kiln_cursor()
        self.open = True
        self.run_cli("--follow", NEXT)
        self.assertEqual(self.read()["openAIBaseUrl"], TUNNEL)
        self.assertEqual(len(self.spawned), 1)
        self.assertIn("--apply-pending", self.spawned[0])
        self.open = False
        self.assertEqual(cursor.apply_pending(), 0)
        self.assertEqual(self.read()["openAIBaseUrl"], NEXT)
        self.assertFalse(os.path.exists(cursor.PENDING))
        self.assertFalse(os.path.exists(cursor.HEARTBEAT))

    def test_a_stop_or_a_start_does_not_cancel_an_off_that_waits(self):
        for argv in (("--unfollow",), ("--follow", NEXT)):
            with self.subTest(argv):
                self.write(json.loads(json.dumps(MINE)))
                self.kiln_cursor()
                self.open = True
                self.kiln_cursor("--off", "--no-wait")
                self.run_cli(*argv)
                self.open = False
                cursor.apply_pending()
                self.assertEqual(self.read(), MINE)
                self.assertFalse(os.path.exists(cursor.RECORD))

    def test_a_start_makes_an_off_whose_waiter_is_gone(self):
        # The PC shut down with Cursor open.
        self.kiln_cursor()
        self.open = True
        self.kiln_cursor("--off", "--no-wait")
        self.open = False
        self.run_cli("--follow", NEXT)
        self.assertEqual(self.read(), MINE)
        self.assertFalse(os.path.exists(cursor.PENDING))

    def test_the_newest_change_wins_and_one_waiter_runs(self):
        self.kiln_cursor()
        self.open = True
        self.run_cli("--follow", NEXT)
        self.run_cli("--unfollow")
        self.assertEqual(len(self.spawned), 1)
        self.open = False
        cursor.apply_pending()
        self.assertEqual(self.read()["openAIBaseUrl"], MINE["openAIBaseUrl"])

    def test_a_change_made_at_once_replaces_the_one_waiting(self):
        self.kiln_cursor()
        self.open = True
        self.run_cli("--follow", NEXT)
        # Its waiter died, or has yet to look: Cursor closes, then stop.
        self.open = False
        self.run_cli("--unfollow")
        self.assertFalse(os.path.exists(cursor.PENDING))
        self.assertFalse(cursor.waiting())
        cursor.apply_pending()
        self.assertEqual(self.read()["openAIBaseUrl"], MINE["openAIBaseUrl"])

    def test_a_waiter_that_already_read_its_change_drops_it(self):
        self.kiln_cursor()
        self.open = True
        self.run_cli("--follow", NEXT)
        self.open = False
        real, stopped = cursor.edit, []

        def stop_first(db, fn):
            if not stopped:
                stopped.append(1)
                self.run_cli("--unfollow")
            return real(db, fn)
        with mock.patch.object(cursor, "edit", stop_first):
            cursor.apply_pending()
        self.assertEqual(self.read()["openAIBaseUrl"], MINE["openAIBaseUrl"])

    def test_an_off_that_waited_too_long_does_not_undo_a_connect(self):
        self.kiln_cursor()
        self.open = True
        self.kiln_cursor("--off", "--no-wait")
        queued = cursor.util.read_json(cursor.PENDING)
        self.open = False
        self.kiln_cursor()
        self.assertIsNone(cursor.perform(queued, queued=True))
        self.assertTrue(cursor.load_record())
        self.assertEqual(self.read()["openAIBaseUrl"], TUNNEL)

    def test_kiln_cursor_waits_for_you_to_quit_it(self):
        states = iter([True, True, True, False])
        with mock.patch.object(cursor, "cursor_running",
                               lambda db: next(states)), \
                mock.patch.object(cursor.time, "sleep", lambda s: None):
            code, out = self.kiln_cursor()
        self.assertEqual(code, 0, out)
        self.assertIn("Quit Cursor", out)
        self.assertEqual(self.read()["openAIBaseUrl"], TUNNEL)
        self.assertEqual(self.spawned, [])

    def test_no_wait_hands_it_to_the_background(self):
        self.open = True
        code, out = self.kiln_cursor("--no-wait")
        self.assertEqual(code, 0, out)
        self.assertEqual(self.read()["openAIBaseUrl"], MINE["openAIBaseUrl"])
        self.assertEqual(len(self.spawned), 1)
        self.open = False
        cursor.apply_pending()
        self.assertEqual(self.read()["openAIBaseUrl"], TUNNEL)

    def test_turning_the_feature_off_waits_too(self):
        self.kiln_cursor()
        self.open = True
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cursor.on_disable()
        self.assertIn("the moment it closes", out.getvalue())
        self.assertEqual(self.read()["openAIBaseUrl"], TUNNEL)
        self.open = False
        # What the waiter runs, which is no feature verb: it still works.
        cursor.apply_pending()
        self.assertEqual(self.read()["openAIBaseUrl"], MINE["openAIBaseUrl"])
        self.assertFalse(os.path.exists(cursor.RECORD))

    def test_off_while_open_waits_too(self):
        self.kiln_cursor()
        self.open = True
        self.kiln_cursor("--off", "--no-wait")
        self.assertEqual(self.read()["openAIBaseUrl"], TUNNEL)
        self.open = False
        cursor.apply_pending()
        self.assertEqual(self.read()["openAIBaseUrl"], MINE["openAIBaseUrl"])
        self.assertFalse(os.path.exists(cursor.RECORD))


class TheKey(Sandbox):
    def test_it_is_put_on_the_clipboard_once_per_key(self):
        _, out = self.kiln_cursor()
        self.assertEqual(self.copied, [self.key])
        self.assertIn("OpenAI API Key", out)
        self.kiln_cursor()
        self.run_cli("--follow", NEXT)
        self.assertEqual(self.copied, [self.key])

    def test_a_rotated_key_is_asked_for_again(self):
        self.kiln_cursor()
        self.key = "n" * 48
        _, out = self.run_cli("--follow", NEXT)
        self.assertEqual(self.copied[-1], self.key)
        self.assertIn("OpenAI API Key", out)

    def test_the_record_holds_no_key(self):
        self.kiln_cursor()
        with open(cursor.RECORD) as fh:
            self.assertNotIn(self.key, fh.read())

    def test_an_open_cursor_gets_numbered_steps_key_first(self):
        # A simulated first-timer missed "quit Cursor" in a paragraph.
        self.open = True
        _, out = self.kiln_cursor("--no-wait")
        flat = " ".join(out.split())
        self.assertIn("To finish:", out)
        self.assertLess(flat.index("1. Paste the API key"),
                        flat.index("2. Quit Cursor"))
        self.assertIn("3. Open Cursor again", flat)
        # The second time the key is not a step, and kiln does not claim
        # to know Cursor holds it.
        _, out = self.kiln_cursor("--no-wait")
        flat = " ".join(out.split())
        self.assertIn("1. Quit Cursor", flat)
        self.assertNotIn("already has", flat)
        self.assertIn("asked you to paste this API key", flat)


class FindingCursor(unittest.TestCase):
    def test_from_wsl_it_is_the_windows_cursor(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = cursor._db_under(tmp)
            os.makedirs(os.path.dirname(db))
            open(db, "w").close()
            with mock.patch.object(platform, "environment", lambda: "wsl"), \
                    mock.patch.object(cursor, "windows_appdata", lambda: tmp):
                self.assertEqual(cursor.find_db(), db)

    def test_a_windows_user_name_outside_ascii(self):
        # cmd.exe's plain output is in the console's code page, where
        # the accented e of this name is a byte UTF-8 cannot read; the
        # environment platform reads as UTF-16 keeps it.
        asked = []

        def wslpath(flag, path):
            asked.append((flag, path))
            return "/mnt/c/Users/Jos\u00e9/AppData/Roaming"

        def no_shell(*a, **kw):
            raise AssertionError("ran %r itself" % (a,))

        win = "C:\\Users\\Jos\u00e9\\AppData\\Roaming"
        with mock.patch.object(platform, "windows_environ",
                               lambda: {"APPDATA": win}), \
                mock.patch.object(platform, "wslpath", wslpath), \
                mock.patch.object(cursor.subprocess, "run", no_shell):
            self.assertEqual(cursor.windows_appdata(),
                             "/mnt/c/Users/Jos\u00e9/AppData/Roaming")
        self.assertEqual(asked, [("-u", win)])

    def test_no_appdata_from_windows_means_none(self):
        for env, converted in (({}, "/mnt/c/x"),
                               ({"APPDATA": "C:\\x"}, "")):
            with self.subTest(env=env), \
                    mock.patch.object(platform, "windows_environ",
                                      lambda env=env: env), \
                    mock.patch.object(platform, "wslpath",
                                      lambda flag, p, c=converted: c):
                self.assertEqual(cursor.windows_appdata(), "")

    def test_a_database_under_mnt_belongs_to_windows(self):
        self.assertTrue(cursor.on_windows(
            "/mnt/c/Users/me/AppData/Roaming/Cursor/User/globalStorage/state.vscdb"))
        if os.name != "nt":
            self.assertFalse(cursor.on_windows(
                os.path.expanduser("~/.config/Cursor/User/globalStorage/state.vscdb")))

    def test_mac_and_linux_folders(self):
        with tempfile.TemporaryDirectory() as home:
            for env, folder in (("mac", os.path.join(home, "Library",
                                                     "Application Support")),
                                ("linux", os.path.join(home, ".config"))):
                db = cursor._db_under(folder)
                os.makedirs(os.path.dirname(db), exist_ok=True)
                open(db, "w").close()
                with self.subTest(env), \
                        mock.patch.object(platform, "environment",
                                          lambda env=env: env), \
                        mock.patch.object(cursor.os.path, "expanduser",
                                          lambda p: p.replace("~", home, 1)), \
                        mock.patch.dict(os.environ, {}, clear=False):
                    os.environ.pop("XDG_CONFIG_HOME", None)
                    self.assertEqual(cursor.find_db(), db)

    def test_a_shared_checkout_reads_the_other_sides_path(self):
        with mock.patch.object(cursor.os, "name", "nt"):
            self.assertEqual(cursor.local_path("/mnt/c/Users/me/x.vscdb"),
                             "C:\\Users\\me\\x.vscdb")
        if os.name != "nt":
            with mock.patch.object(platform, "environment", lambda: "wsl"):
                self.assertEqual(cursor.local_path("C:\\Users\\me\\x.vscdb"),
                                 "/mnt/c/Users/me/x.vscdb")
                self.assertEqual(cursor.local_path("/home/me/x.vscdb"),
                                 "/home/me/x.vscdb")


class ReadingTasklist(unittest.TestCase):
    """tasklist writes in the console's code page, so a Windows in
    another language can print bytes such as 0x81 (u-umlaut in code
    page 850), which neither UTF-8 (WSL) nor cp1252 (Windows' Python)
    can decode. The lines below are made up to carry such bytes."""
    NONE = (b"INFO: Es werden keine Tasks mit den angegebenen Kriterien "
            b"ausgef\x81hrt.\r\n")
    # 0xFF: a no-break space in code page 850, invalid in UTF-8.
    ONE = b'"Cursor.exe","4242","Console","1","212\xff345 K"\r\n'

    def says(self, raw):
        real = subprocess.run

        def tasklist(argv, **kw):
            code = "import sys; sys.stdout.buffer.write(%r)" % raw
            return real([sys.executable, "-c", code], **kw)
        return mock.patch.object(cursor.subprocess, "run", tasklist)

    def test_undecodable_bytes_are_read_not_raised(self):
        with self.says(self.NONE):
            out = cursor._output(["tasklist"])
        self.assertIsNotNone(out)
        self.assertIn("Kriterien ausgef", out.stdout)
        self.assertIn("hrt.", out.stdout)

    def test_whether_cursor_is_open_in_another_language(self):
        db = "/mnt/c/Users/me/AppData/Roaming/Cursor/User/state.vscdb"
        with self.says(self.NONE):
            self.assertFalse(cursor.cursor_running(db))
        with self.says(self.ONE):
            self.assertTrue(cursor.cursor_running(db))


class Wiring(unittest.TestCase):
    """kiln start follows, kiln stop unfollows, on every platform."""

    def read(self, *parts):
        with open(os.path.join(ROOT, *parts), encoding="utf-8") as fh:
            return fh.read()

    # Through the hooks (kiln/core/features.py): ready with the tunnel's
    # URL follows, stop unfollows.
    def test_unix_start_and_stop(self):
        text = self.read("scripts", "unix", "start.sh")
        self.assertIn('kiln_hooks ready "$TUNNEL_URL/v1"', text)
        self.assertIn('kiln_hooks ready "$(cat ./cloudflared.url)"', text)
        self.assertIn("kiln_hooks stop", text)
        self.assertIn("kiln_hooks stop", self.read("kiln.sh"))
        self.assertIn("kiln_hooks stop",
                      self.read("scripts", "unix", "lib_server.sh"))
        self.assertIn('kiln/__main__.py" cursor "$@"', self.read("kiln.sh"))

    def test_windows_start_and_stop(self):
        start = self.read("scripts", "windows", "start.bat")
        self.assertIn('call :hooks ready "%TUNNEL_URL%/v1"', start)
        self.assertIn("call :hooks stop", start)
        kiln = self.read("scripts", "windows", "kiln.bat")
        self.assertIn('goto :cmd_cursor', kiln)
        self.assertIn('kiln\\__main__.py" hooks stop', kiln)

    def test_the_hooks_are_follow_and_unfollow(self):
        calls = []
        # Only Cursor's: the others start and stop real processes.
        alone = {"features": {n: n == "cursor" for n in features.MODULES}}
        with mock.patch.object(cursor, "main", calls.append):
            features.run_hook("ready", "https://x/v1", settings=alone)
            features.run_hook("stop", settings=alone)
            # Turned off, kiln leaves Cursor alone.
            alone["features"]["cursor"] = False
            features.run_hook("stop", settings=alone)
        self.assertEqual(calls, [["--follow", "https://x/v1"], ["--unfollow"]])

    def test_the_tunnel_service_goes_through_the_hooks(self):
        # The hooks are where a switch is honoured: with Cursor turned
        # off they leave it alone, as they do for kiln start.
        text = self.read("scripts", "unix", "cursor_tunnel.sh")
        self.assertIn('kiln_hooks ready "${url}/v1"', text)
        self.assertIn("kiln_hooks stop", text)
        self.assertNotIn("--follow", text)

    def test_follow_does_nothing_without_kiln_cursor(self):
        # The hooks run on every start and stop; until kiln cursor has
        # been run here there is no record, and Cursor is not touched.
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(cursor, "RECORD",
                                  os.path.join(tmp, "cursor.json")), \
                mock.patch.object(cursor, "apply",
                                  side_effect=AssertionError("applied")):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(cursor.main(["--follow", "https://x/v1"]), 0)
                self.assertEqual(cursor.main(["--unfollow"]), 0)
            self.assertEqual(out.getvalue(), "")


if __name__ == "__main__":
    unittest.main(verbosity=2)
