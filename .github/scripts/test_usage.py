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

    def test_the_sparkline_keeps_the_recent_replies(self):
        s = usage.Session()
        for i in range(usage.RECENT + 5):
            s.add(reply(i + 1, gen_tps=float(i + 1)))
        self.assertEqual(s.view()["recent"],
                         [float(i + 1) for i in range(5, usage.RECENT + 5)])

    def test_an_event_kind_must_be_known(self):
        with self.assertRaises(ValueError):
            usage.event("prompt-text", 0, text="no")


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
