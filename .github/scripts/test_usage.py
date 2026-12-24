#!/usr/bin/env python3
"""Tests for kiln/core/usage.py: the dashboard's session and its
all-time totals in .kiln/usage.json.

What is pinned: usage.json is read with .kiln/config.json's rules (no
file is a fresh start, one that cannot be read is named once and
replaced, keys kiln does not know are kept) and written whole, then
renamed; and all time counts each request once, however many times
and by however many kiln tuis the log is read, and counts what was
served while none was open.

Hermetic: every file is in a temporary folder, and the clock is a fake.
"""
import hermetic  # noqa: F401  (first: moves this to a private copy)
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True
from kiln.core import config  # noqa: E402
from kiln.core import usage  # noqa: E402


def reply(at, prompt=100, gen=50, **kw):
    e = dict(task=str(at), prompt_tokens=prompt, prompt_ms=200.0,
             gen_tokens=gen, gen_ms=500.0, prompt_tps=None, gen_tps=None,
             draft_accepted=None, draft_generated=None, draft_len=None,
             ctx_used=at)
    e.update(kw)
    return usage.event("reply", at, **e)


def error(at):
    return usage.event("error", at, task=str(at), too_long=None)


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class Session(unittest.TestCase):
    def test_only_sustained_slowdown_under_memory_pressure_warns(self):
        s = usage.Session()
        full = dict(total_mib=10000, used_mib=9800)
        for speed in (50, 48, 45, 49, 51, 9, 8):
            s.add(reply(1, gen_tps=speed))
        s.add(reply(2, gen=2, gen_tps=1))
        s.add(reply(3, gen_tps=1, cut_short=True))
        self.assertFalse(usage.memory_slowdown(s.view(), full))
        s.add(reply(4, gen_tps=10))
        self.assertTrue(usage.memory_slowdown(s.view(), full))
        for gpu in (None, {}, dict(total_mib=10000, used_mib=9000)):
            self.assertFalse(usage.memory_slowdown(s.view(), gpu))
        for task in ("1", "2"):
            s.add(usage.event("start", 5, task=task))
        self.assertFalse(usage.memory_slowdown(s.view(), full))
        s.add(usage.event("run", 6))
        self.assertEqual(s.view()["speeds"], [])

    def test_replies_errors_and_a_new_run(self):
        s = usage.Session()
        s.add(usage.event("context", 1, ctx=131072))
        s.add(usage.event("start", 2, task="1"))
        self.assertEqual(s.view()["live"]["phase"], "prompt")
        s.add(usage.event("progress", 3, task="1", phase="gen", tokens=40,
                          tps=150.0))
        self.assertEqual(s.view()["live"]["tps"], 150.0)
        s.add(reply(4, draft_accepted=60, draft_generated=100, draft_len=2.4,
                    gen_tps=101.5))
        s.add(usage.event("done", 4, task="1", ctx_used=9000))
        s.add(error(5))
        s.add(reply(6, gen=0))      # wrote nothing: nothing to plot
        v = s.view()
        self.assertEqual((v["requests"], v["errors"], v["prompt_tokens"],
                          v["gen_tokens"]), (3, 1, 200, 50))
        self.assertIsNone(v["live"])
        self.assertEqual((v["ctx_used"], v["ctx_max"]), (9000, 131072))
        self.assertEqual(v["recent"], [101.5])     # the engine's own figure
        self.assertEqual(v["draft"], {"accepted": 0.6, "mean_len": 2.4})
        # The last reply wrote nothing; its prompt still took 0.2 s.
        self.assertEqual(v["last"]["first_token_s"], 0.2)
        self.assertEqual(v["last"]["prompt_tps"], 500.0)
        s.add(usage.event("run", 7))
        v = s.view()
        self.assertEqual((v["requests"], v["recent"], v["last"], v["draft"],
                          v["ctx_max"]), (0, [], None, None, 0))

    def test_one_request_finishing_leaves_the_other_showing(self):
        # kiln slots: the other conversation is still being written.
        s = usage.Session()
        s.add(usage.event("start", 1, task="1"))
        s.add(usage.event("start", 2, task="2"))
        s.add(usage.event("progress", 3, task="1", phase="gen", tokens=9,
                          tps=80.0))
        self.assertEqual(s.view()["live"]["task"], "1")
        s.add(usage.event("done", 4, task="2", ctx_used=10))
        self.assertEqual((s.view()["live"]["task"], s.view()["live"]["tps"]),
                         ("1", 80.0))
        s.add(usage.event("done", 5, task="1", ctx_used=20))
        self.assertIsNone(s.view()["live"])

    def test_the_sparkline_keeps_the_recent_replies(self):
        s = usage.Session()
        for i in range(usage.RECENT + 5):
            s.add(reply(i + 1, gen_tps=float(i + 1)))
        self.assertEqual(s.view()["recent"],
                         [float(i + 1) for i in range(5, usage.RECENT + 5)])

    def test_an_event_kind_must_be_known(self):
        with self.assertRaises(ValueError):
            usage.event("prompt-text", 0, text="no")


class Nested(unittest.TestCase):
    def test_a_file_of_brackets_is_no_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "usage.json")
            with open(path, "w") as fh:
                fh.write("[" * 100000)
            doc, why = usage.read(path)
        self.assertEqual(doc, {})
        self.assertIn("not valid JSON", why)


class AllTime(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, ".kiln", "usage.json")
        self.clock = Clock()

    def tearDown(self):
        self.tmp.cleanup()

    def store(self):
        return usage.AllTime(self.path, clock=self.clock)

    def on_disk(self):
        with open(self.path, encoding="utf-8") as fh:
            return json.load(fh)

    def put(self, text):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as fh:
            fh.write(text)

    def test_no_file_is_a_fresh_start(self):
        a = self.store()
        self.assertEqual(a.totals, dict.fromkeys(usage.COUNTED, 0))
        self.assertEqual(a.warning, "")
        self.assertTrue(a.save())          # nothing to write
        self.assertFalse(os.path.exists(self.path))

    def test_what_is_added_is_saved_with_where_it_was_counted_to(self):
        a = self.store()
        self.assertTrue(a.add("log-1", reply(900)))
        self.assertTrue(a.add("log-1", error(1200)))
        self.assertFalse(a.add("log-1", usage.event("done", 1300, task="1",
                                                    ctx_used=5)))
        self.assertTrue(a.save())
        doc = self.on_disk()
        self.assertEqual(doc["totals"], {"requests": 2, "errors": 1,
                                         "prompt_tokens": 100,
                                         "gen_tokens": 50})
        self.assertEqual(doc["log"], {"source": "log-1", "at": 1200})
        self.assertEqual(doc["logs"], [doc["log"]])
        self.assertRegex(doc["since"], r"^\d{4}-\d\d-\d\d$")
        # Written whole and renamed: no temporary file is left beside it.
        self.assertEqual(os.listdir(os.path.dirname(self.path)), ["usage.json"])

    def test_a_save_that_fails_halfway_leaves_the_old_file(self):
        a = self.store()
        a.add("log-1", reply(900))
        a.save()
        before = self.on_disk()
        a.add("log-1", reply(1900))
        with mock.patch.object(config.json, "dump",
                               side_effect=OSError(28, "No space left")):
            self.assertFalse(a.save())
        self.assertEqual(self.on_disk(), before)
        self.assertIn("could not save", a.write_error)
        self.assertEqual(os.listdir(os.path.dirname(self.path)), ["usage.json"])
        # Kept, and written by the next save that can.
        self.assertTrue(a.save())
        self.assertEqual(self.on_disk()["totals"]["requests"], 2)
        self.assertEqual(a.write_error, "")

    def test_the_same_log_read_again_counts_nothing_twice(self):
        a = self.store()
        for at in (100, 200, 300):
            a.add("log-1", reply(at))
        a.save()
        # kiln tui opened again: it reads the log from its start.
        b = self.store()
        for at in (100, 200, 300, 400):
            b.add("log-1", reply(at))
        b.save()
        self.assertEqual(self.on_disk()["totals"]["requests"], 4)
        self.assertEqual(b.totals["requests"], 4)

    def test_two_kiln_tuis_reading_one_log_count_each_request_once(self):
        a, b = self.store(), self.store()
        for at in (100, 200):
            a.add("log-1", reply(at))
        for at in (100, 200, 300):
            b.add("log-1", reply(at))
        a.save()
        b.save()
        a.add("log-1", reply(300))
        a.save()
        doc = self.on_disk()
        self.assertEqual(doc["totals"]["requests"], 3)
        self.assertEqual(doc["log"], {"source": "log-1", "at": 300})

    def test_a_new_log_is_counted_from_its_start(self):
        a = self.store()
        a.add("log-1", reply(5000))
        a.save()
        b = self.store()
        self.assertTrue(b.add("log-2", reply(100)))
        self.assertFalse(b.add(None, reply(200)))
        b.save()
        self.assertEqual(self.on_disk()["totals"]["requests"], 2)
        self.assertEqual(self.on_disk()["log"]["source"], "log-2")

    def test_a_kiln_tui_behind_a_restart_counts_nothing_twice(self):
        # Two kiln tuis open across a server restart. One has read the new
        # log and saved; the other then saves what it read in the old one.
        # The file used to remember one log only, so the second save could
        # not tell those requests were counted, added them again, and put
        # the place back in the old log: the new log's were added again by
        # the next kiln tui to open.
        a, b = self.store(), self.store()
        for tui in (a, b):
            tui.add("log-1", reply(100))
        a.add("log-2", reply(200))
        a.save()
        b.save()
        doc = self.on_disk()
        self.assertEqual(doc["totals"]["requests"], 2)
        self.assertEqual(doc["log"], {"source": "log-2", "at": 200})
        self.assertEqual(doc["logs"], [{"source": "log-1", "at": 100},
                                       {"source": "log-2", "at": 200}])
        c = self.store()
        self.assertFalse(c.add("log-2", reply(200)))
        self.assertFalse(c.add("log-1", reply(100)))
        c.save()
        self.assertEqual(self.on_disk()["totals"]["requests"], 2)

    def test_what_only_the_one_behind_read_is_still_counted(self):
        a, b = self.store(), self.store()
        a.add("log-1", reply(100))
        a.add("log-2", reply(200))
        a.save()
        for at in (100, 150):
            b.add("log-1", reply(at))
        b.save()
        doc = self.on_disk()
        self.assertEqual(doc["totals"]["requests"], 3)
        # The newest log stays the newest.
        self.assertEqual(doc["log"], {"source": "log-2", "at": 200})
        self.assertEqual(doc["logs"][0], {"source": "log-1", "at": 150})

    def test_a_file_from_before_it_kept_more_than_one_log(self):
        self.put(json.dumps({"totals": {"requests": 3, "errors": 0,
                                        "prompt_tokens": 30, "gen_tokens": 3},
                             "log": {"source": "log-1", "at": 300}}))
        a = self.store()
        self.assertFalse(a.add("log-1", reply(300)))
        self.assertTrue(a.add("log-1", reply(400)))
        a.save()
        self.assertEqual(self.on_disk()["logs"], [{"source": "log-1", "at": 400}])

    def test_only_the_last_few_logs_are_remembered(self):
        a = self.store()
        for n in range(usage.LOGS + 3):
            a.add("log-%d" % n, reply(100))
        a.save()
        doc = self.on_disk()
        self.assertEqual([log["source"] for log in doc["logs"]],
                         ["log-%d" % n for n in range(3, usage.LOGS + 3)])
        self.assertEqual(doc["log"], doc["logs"][-1])
        self.assertEqual(doc["totals"]["requests"], usage.LOGS + 3)

    def test_logs_that_are_not_logs_are_left_out(self):
        self.put(json.dumps({"logs": [{"source": "log-1", "at": 100}, "x", 7,
                                      {"source": 3, "at": 1},
                                      {"source": "log-0", "at": -1},
                                      {"source": "log-9", "at": True}],
                             "log": "nor this"}))
        a = self.store()
        self.assertEqual(a.warning, "")
        self.assertEqual(a.log, {"source": "log-1", "at": 100})
        self.assertFalse(a.add("log-1", reply(100)))
        self.put(json.dumps({"logs": {"source": "log-1", "at": 100}}))
        self.assertIsNone(self.store().log)

    def test_a_log_with_no_identity_yet_is_not_counted(self):
        a = self.store()
        self.assertFalse(a.add(None, reply(100)))
        self.assertEqual(a.pending, [])

    def test_a_corrupt_file_is_named_once_and_replaced(self):
        self.put('{"totals": {"requests": 4')
        a = self.store()
        self.assertIn("usage.json", a.warning)
        self.assertIn("not valid JSON", a.warning)
        self.assertIn("start again from zero", a.warning)
        self.assertEqual(a.totals["requests"], 0)
        a.add("log-1", reply(100))
        a.save()
        self.assertEqual(self.on_disk()["totals"]["requests"], 1)
        self.assertEqual(self.store().warning, "")

    def test_a_file_that_cannot_be_opened_is_not_started_again(self):
        # Another program holding it, say, as a save comes round. Read as
        # an empty file, it used to be written back with only what was
        # just counted: every total it held was gone.
        whole = {"totals": {"requests": 1000, "errors": 2,
                            "prompt_tokens": 9000000, "gen_tokens": 400000,
                            "cached_tokens": 5},
                 "log": {"source": "log-1", "at": 500},
                 "since": "2026-01-02", "mine": [1]}
        self.put(json.dumps(whole))
        a = self.store()
        a.add("log-1", reply(600))
        real_open = open

        def held(path, *args, **kw):
            if os.path.abspath(path) == os.path.abspath(self.path):
                raise PermissionError(13, "Permission denied")
            return real_open(path, *args, **kw)

        with mock.patch("builtins.open", held):
            self.assertFalse(a.save())
            self.assertIn("cannot be read", a.write_error)
            # Opened while it is held: named, and still not replaced.
            b = self.store()
            self.assertIn("cannot be read", b.warning)
            b.add("log-1", reply(600))
            self.assertFalse(b.save())
        self.assertEqual(self.on_disk(), whole)
        # Kept, and merged in by the next save that can read it.
        for tui in (a, b):
            self.assertTrue(tui.save())
            self.assertEqual(tui.write_error, "")
        doc = self.on_disk()
        self.assertEqual(doc["totals"]["requests"], 1001)
        self.assertEqual(doc["totals"]["cached_tokens"], 5)
        self.assertEqual((doc["since"], doc["mine"]), ("2026-01-02", [1]))
        self.assertEqual(b.totals["requests"], 1001)

    def test_a_file_saved_with_a_byte_order_mark_is_read(self):
        # What Windows PowerShell's Set-Content -Encoding UTF8 writes.
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w", encoding="utf-8-sig") as fh:
            json.dump({"totals": {"requests": 7}}, fh)
        a = self.store()
        self.assertEqual((a.warning, a.totals["requests"]), ("", 7))

    def test_a_file_that_is_not_an_object_is_named(self):
        self.put("[1, 2]")
        self.assertIn("not a JSON object", self.store().warning)

    def test_an_empty_file_is_a_fresh_start(self):
        self.put("  \n")
        a = self.store()
        self.assertEqual((a.warning, a.totals["requests"]), ("", 0))

    def test_keys_kiln_does_not_know_are_kept(self):
        self.put(json.dumps({
            "totals": {"requests": 7, "errors": 0, "prompt_tokens": 70,
                       "gen_tokens": 7, "cached_tokens": 123},
            "log": {"source": "log-1", "at": 100},
            "since": "2026-01-02", "from_a_newer_kiln": {"x": [1, 2]}}))
        a = self.store()
        self.assertEqual(a.totals["requests"], 7)
        a.add("log-1", reply(200))
        a.save()
        doc = self.on_disk()
        self.assertEqual(doc["from_a_newer_kiln"], {"x": [1, 2]})
        self.assertEqual(doc["totals"]["cached_tokens"], 123)
        self.assertEqual(doc["totals"]["requests"], 8)
        self.assertEqual(doc["since"], "2026-01-02")

    def test_counts_that_are_not_counts_start_from_zero(self):
        self.put(json.dumps({"totals": {"requests": "12", "errors": -1,
                                        "prompt_tokens": True,
                                        "gen_tokens": 5.5},
                             "log": {"source": 3, "at": "x"}}))
        a = self.store()
        self.assertEqual(a.totals, dict.fromkeys(usage.COUNTED, 0))
        self.assertIsNone(a.log)
        self.assertEqual(a.warning, "")

    def test_saves_wait_for_a_quiet_moment(self):
        a = self.store()
        self.assertFalse(a.due())
        a.add("log-1", reply(100))
        self.assertFalse(a.due())
        self.clock.now += usage.SAVE_EVERY
        self.assertTrue(a.due())
        a.save()
        self.assertFalse(a.due())

    def test_the_file_sits_with_kilns_other_state(self):
        self.assertEqual(os.path.normcase(usage.PATH), os.path.normcase(
            os.path.join(ROOT, ".kiln", "usage.json")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
