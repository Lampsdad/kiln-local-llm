#!/usr/bin/env python3
"""Tests for kiln/backends/llamacpp/serverlog.py: llama-server's log read
as it is written, for kiln tui's Activity dashboard.

The lines are copied from real llama.cpp b13019 logs (a 5090 serving
Qwen4-35B-A3B with its MTP head): slot and timing lines only, which
carry no prompt or reply text, and no paths. Task 460045 is the request
the dashboard's approved mockup was drawn from. No real log has a
request without the MTP head, so MTP_OFF is a real request with its
draft acceptance line taken out: what llama.cpp prints without a draft
model (it prints that line only when something was drafted). Confirm
it against a server started with --no-mtp.

What is pinned: each request becomes the same usage events and readable
lines whatever the line endings or how the file is cut into reads; a
line still being written is read once, whole; a log replaced or
truncated is read again from its start, and only a new server run
starts a new session; the readable lines echo nothing but numbers.
"""
import os
import re
import sys
import tempfile
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True
from kiln.backends.llamacpp import serverlog  # noqa: E402
from kiln.core import usage  # noqa: E402

STARTUP = """\
0.00.273.851 I srv  llama_server: initializing ...
0.00.273.881 I cmn  common_param: common_params_print_info: verbosity = 3 (adjust with the `-lv N` CLI arg)
0.06.436.552 I srv    load_model: initializing, n_slots = 1, n_ctx_slot = 212992, kv_unified = 'false'
0.06.494.253 W srv          init: chat template supports preserving reasoning, it is enabled by default (may use more tokens, disable via --no-reasoning-preserve)
0.06.494.300 I srv  server_run_i: model loaded
0.06.494.611 I srv  server_on_li: listening on http://127.0.0.1:18090
"""

# How b11669 starts: no "llama_server: initializing" first line, and
# "model loaded" logged from another function.
OLD_STARTUP = """\
0.00.081.751 I cmn  common_param: common_params_print_info: verbosity = 3 (adjust with the `-lv N` CLI arg)
0.00.104.313 I srv    load_model: loading model 'models\\Qwen3.8-27B-UD-Q5_K_XL.gguf'
0.15.375.163 I srv    load_model: initializing, n_slots = 1, n_ctx_slot = 114688, kv_unified = 'false'
0.15.492.980 I srv  llama_server: model loaded
0.15.493.136 I srv  llama_server: listening on http://127.0.0.1:8080
"""

# Task 460045, with the MTP head: two live lines, then its timings.
MTP_ON = """\
311.43.817.912 I slot       select: id  0 | task -1 | selected slot by LCP similarity, f_sim_best = 0.574 (> 0.100 thold), f_keep = 0.409
311.43.817.965 I slot launch_slot_: id  0 | task 460045 | processing task, is_child = 0
311.47.760.570 I slot print_timing: id  0 | task 460045 | n_gen =    448, tg = 147.76 t/s, tg_3s = 148.09 t/s
311.50.766.515 I slot print_timing: id  0 | task 460045 | n_gen =    935, tg = 154.86 t/s, tg_3s = 162.01 t/s
311.52.969.988 I slot print_timing: id  0 | task 460045 | prompt eval time =     917.36 ms /  1046 tokens (    0.88 ms per token,  1140.23 tokens per second)
311.52.970.010 I slot print_timing: id  0 | task 460045 |        eval time =    8234.58 ms /  1256 tokens (    6.56 ms per token,   152.41 tokens per second)
311.52.970.011 I slot print_timing: id  0 | task 460045 |       total time =    9151.94 ms /  2302 tokens
311.52.970.012 I slot print_timing: id  0 | task 460045 |    graphs reused =     445167
311.52.970.012 I slot print_timing: id  0 | task 460045 |   graph reallocs =          0    /     0        (same size) / (changed size)
311.52.970.015 I slot print_timing: id  0 | task 460045 | draft acceptance = 0.40839 (  691 accepted /  1692 generated), mean len =  2.23
311.52.971.297 I slot      release: id  0 | task 460045 | stop processing: n_tokens = 61154, truncated = 0
"""

# Task 110, its draft acceptance line taken out (see the docstring).
MTP_OFF = """\
0.25.713.925 I slot launch_slot_: id  0 | task 110 | processing task, is_child = 0
0.29.862.601 I slot print_timing: id  0 | task 110 | n_gen =    760, tg = 252.63 t/s, tg_3s = 252.96 t/s
0.31.034.104 I slot print_timing: id  0 | task 110 | prompt eval time =    1144.24 ms /  3233 tokens (    0.35 ms per token,  2825.46 tokens per second)
0.31.034.124 I slot print_timing: id  0 | task 110 |        eval time =    4175.92 ms /  1042 tokens (    4.01 ms per token,   249.29 tokens per second)
0.31.034.125 I slot print_timing: id  0 | task 110 |       total time =    5320.16 ms /  4275 tokens
0.31.034.125 I slot print_timing: id  0 | task 110 |    graphs reused =        486
0.31.034.125 I slot print_timing: id  0 | task 110 |   graph reallocs =          0    /     0        (same size) / (changed size)
0.31.034.373 I slot      release: id  0 | task 110 | stop processing: n_tokens = 8896, truncated = 0
"""

# A request longer than the window: no timings, an error, a cancel.
TOO_LONG = """\
78.28.774.207 I slot launch_slot_: id  0 | task 125043 | processing task, is_child = 0
78.28.775.426 E srv    send_error: task id = 125043, error: request (457963 tokens) exceeds the available context size (233472 tokens), try increasing it
78.28.775.472 I slot      release: id  0 | task 125043 | stop processing: n_tokens = 3395, truncated = 0
78.28.775.580 W srv          stop: cancel task, id_task = 125043
"""

# Given up on by the client while it wrote: live lines, a cancel, and
# the slot released with no timings (llama.cpp's cancel only releases).
CANCELLED = """\
4.10.100.000 I slot launch_slot_: id  0 | task 300 | processing task, is_child = 0
4.14.200.000 I slot print_timing: id  0 | task 300 | prompt processing, n_tokens =   8192, progress = 0.50, t =   4.10 s / 1998.05 tokens per second
4.21.300.000 I slot print_timing: id  0 | task 300 | n_gen =    450, tg = 150.00 t/s, tg_3s = 149.00 t/s
4.24.300.000 I slot print_timing: id  0 | task 300 | n_gen =    900, tg = 150.00 t/s, tg_3s = 151.00 t/s
4.25.000.000 W srv          stop: cancel task, id_task = 300
4.25.000.100 I slot      release: id  0 | task 300 | stop processing: n_tokens = 17300, truncated = 0
"""

NOISE = """\
5.49.313.023 W srv         alloc:  - making room for prompt cache entry, removing oldest entry (size = 3457.923 MiB)
1.13.462.189 I slot       select: id  0 | task -1 | selected slot by LRU, n_tokens = 0, t_last = -1
"""

PROMPT_LIVE = ("1.16.534.798 I slot print_timing: id  0 | task 0 | prompt "
               "processing, n_tokens =  10789, progress = 0.06, t =   3.04 s "
               "/ 3547.34 tokens per second\n")
REFUSED = "0.06.779.669 W srv    operator(): unauthorized: Invalid API Key\n"
STOPPING = ("312.13.219.904 I srv    operator(): operator(): cleaning up "
            "before exit...\n")

CLEAN_STARTUP = ["server starting", "context window 212,992 tokens",
                 "model loaded", "listening on http://127.0.0.1:18090"]
# A request that went well has no line in the readable log: what it
# cost is in its events, which the dashboard's numbers are made from.
CLEAN_MTP_ON = []


# Muse Glimmer's start and one request, lines as a real log has them
# (b13489, kiln start glimmer-30b; the lines between are left out). Its
# draft model is a DFlash drafter, which the reader names by its file.
DFLASH_RUN = """\
0.00.146.963 I srv  llama_server: initializing ...
0.00.152.236 I srv    load_model: loading model './models/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf'
0.07.022.189 I common_speculative_init_result: loading draft model './models/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf'
0.08.420.966 I srv    load_model: initializing, n_slots = 1, n_ctx_slot = 983040, kv_unified = 'false'
0.08.421.048 I common_speculative_impl_draft_dflash: adding speculative implementation 'draft-dflash2'
0.08.611.038 I srv  server_run_i: model loaded
0.08.611.482 I srv  server_on_li: listening on http://0.0.0.0:18140
0.12.348.476 I slot launch_slot_: id  0 | task 0 | processing task, is_child = 0
10.21.611.097 I slot print_timing: id  0 | task 0 | prompt eval time =  608514.40 ms / 921133 tokens (    0.66 ms per token,  1513.74 tokens per second)
10.21.611.121 I slot print_timing: id  0 | task 0 |        eval time =     747.99 ms /    50 tokens (   15.27 ms per token,    65.51 tokens per second)
10.21.611.122 I slot print_timing: id  0 | task 0 |       total time =  609262.40 ms / 921183 tokens
10.21.611.135 I slot print_timing: id  0 | task 0 | draft acceptance = 0.23030 (   38 accepted /   165 generated), mean len =  4.45
10.21.621.933 I slot      release: id  0 | task 0 | stop processing: n_tokens = 921182, truncated = 0
"""


def feed(text):
    """(events, readable lines) for text, one line at a time."""
    p = serverlog.Parser()
    events, clean = [], []
    for line in text.splitlines():
        e, c = p.feed(line, 0)
        events += e
        if c is not None:
            clean.append(c)
    return events, clean


def kinds(events):
    return [e["kind"] for e in events]


def later(text, minutes=400):
    """text with every line's clock moved on, as a server that went on
    running would have written it."""
    return re.sub(r"^(\d+)\.", lambda m: "%d." % (int(m.group(1)) + minutes),
                  text, flags=re.M)


def drain(reader):
    """Read until caught up: (events, readable lines, batches). A reader
    that says "more" without moving on fails here instead of hanging."""
    events, clean = [], []
    for n in range(1, 10001):
        b = reader.read()
        events += b.events
        clean += [c for _, c in b.lines if c is not None]
        if not b.more:
            return events, clean, n
    raise AssertionError("the reader never caught up")


class Lines(unittest.TestCase):
    def test_a_request_with_the_mtp_head(self):
        events, clean = feed(STARTUP + MTP_ON)
        self.assertEqual(kinds(events), ["run", "context", "start", "progress",
                                         "progress", "reply", "done"])
        self.assertEqual(events[1]["ctx"], 212992)
        self.assertEqual([(e["phase"], e["tokens"], e["tps"]) for e in events[3:5]],
                         [("gen", 448, 148.09), ("gen", 935, 162.01)])
        reply = events[5]
        self.assertEqual((reply["task"], reply["prompt_tokens"], reply["prompt_ms"],
                          reply["gen_tokens"], reply["gen_ms"]),
                         ("460045", 1046, 917.36, 1256, 8234.58))
        # llama.cpp's own speeds, as the raw log shows them.
        self.assertEqual((reply["prompt_tps"], reply["gen_tps"]), (1140.23, 152.41))
        self.assertEqual((reply["draft_accepted"], reply["draft_generated"],
                          reply["draft_len"], reply["ctx_used"]),
                         (691, 1692, 2.23, 61154))
        self.assertEqual(clean, CLEAN_STARTUP + CLEAN_MTP_ON)

    def test_the_readable_log_does_not_repeat_the_numbers(self):
        # The dashboard draws the log beside the numbers. A user saw
        # five lines a request there, each a figure the other pane had.
        events, clean = feed(MTP_ON + MTP_OFF)
        self.assertEqual(kinds(events).count("reply"), 2)
        self.assertEqual(clean, [])
        for text in feed(STARTUP + MTP_ON + MTP_OFF + DFLASH_RUN)[1]:
            self.assertNotRegex(text, r"t/s|accepted|tok\b")

    def test_a_dflash_drafter_is_called_that(self):
        # Muse Glimmer's draft model is no MTP head: the line that loads
        # it says DFlash. The next run, with an MTP head, does not.
        events, clean = feed(DFLASH_RUN)
        self.assertEqual(kinds(events), ["run", "context", "start", "reply",
                                         "done"])
        self.assertEqual(clean, [
            "server starting", "loading the model",
            "loading the DFlash drafter", "context window 983,040 tokens",
            "model loaded", "listening on http://0.0.0.0:18140"])
        reply = [e for e in events if e["kind"] == "reply"][0]
        self.assertEqual((reply["draft_accepted"], reply["draft_generated"],
                          reply["draft_len"]), (38, 165, 4.45))
        self.assertEqual(feed(DFLASH_RUN + STARTUP + MTP_ON)[1][len(clean):],
                         CLEAN_STARTUP + CLEAN_MTP_ON)

    def test_a_request_without_a_draft_model(self):
        events, clean = feed(MTP_OFF)
        reply = [e for e in events if e["kind"] == "reply"][0]
        self.assertEqual((reply["prompt_tokens"], reply["gen_tokens"],
                          reply["ctx_used"]), (3233, 1042, 8896))
        self.assertIsNone(reply["draft_accepted"])
        self.assertIsNone(reply["draft_generated"])
        self.assertIsNone(reply["draft_len"])
        self.assertEqual(clean, [])
        s = usage.Session()
        for e in events:
            s.add(e)
        self.assertIsNone(s.view()["draft"])
        self.assertEqual(s.view()["requests"], 1)

    def test_a_request_too_long_for_the_window_is_an_error_not_a_reply(self):
        events, clean = feed(TOO_LONG)
        self.assertEqual(kinds(events), ["start", "error", "done"])
        self.assertEqual(events[1]["too_long"], 457963)
        self.assertEqual(clean, [      # once: its cancel is not repeated
            "request 125043 failed: the prompt is 457,963 tokens, "
            "the window 233,472"])
        s = usage.Session()
        for e in events:
            s.add(e)
        v = s.view()
        # Counted, with no speed to plot and no reply to show.
        self.assertEqual((v["requests"], v["errors"], v["recent"], v["last"]),
                         (1, 1, [], None))
        self.assertEqual(v["ctx_used"], 3395)

    def test_a_request_the_client_gave_up_on_is_counted_as_far_as_it_got(self):
        # It has no timings. It used to be counted nowhere: not as a
        # request, and not the 900 tokens it had written.
        events, clean = feed(CANCELLED)
        self.assertEqual(kinds(events), ["start", "progress", "progress",
                                         "progress", "reply", "done"])
        r = events[4]
        self.assertEqual((r["prompt_tokens"], r["gen_tokens"], r["gen_tps"],
                          r["ctx_used"], r["cut_short"]),
                         (8192, 900, 150.0, 17300, True))
        self.assertAlmostEqual(r["prompt_ms"], 4100.0)
        self.assertAlmostEqual(r["gen_ms"], 6000.0)
        self.assertEqual(clean, ["request 300 cancelled"])
        s = usage.Session()
        for e in feed(MTP_ON)[0] + events:
            s.add(e)
        view = s.view()
        self.assertEqual((view["requests"], view["gen_tokens"]), (2, 2156))
        # Not the last reply: it has no first-token time of its own.
        self.assertAlmostEqual(view["last"]["gen_tps"], 152.39, places=1)
        self.assertEqual(len(view["recent"]), 1)
        # One that had not got as far as a live line stays uncounted, and
        # a finished one is not cut short.
        quick = "".join(l + "\n" for l in CANCELLED.splitlines()
                        if "print_timing" not in l)
        self.assertEqual(kinds(feed(quick)[0]), ["start", "done"])
        self.assertFalse(feed(MTP_ON)[0][-2]["cut_short"])

    def test_a_line_is_read_only_for_what_its_level_can_say(self):
        # An error or a warning can quote what the client sent, and a line
        # with no clock is the rest of another. Text in one that looks like
        # the server's own lines is not shown as one.
        for line in ("9.10.000.001 E srv  operator(): parse error near "
                     "'listening on http://what-the-prompt-said'",
                     "9.10.000.002 W srv  operator(): n_ctx_slot = 4096 "
                     "launch_slot_: id  0 | task 7 | processing task",
                     "listening on http://what-the-prompt-said",
                     "load_model: loading model 'x'  n_ctx_slot = 99"):
            with self.subTest(line):
                events, clean = feed(line)
                self.assertEqual(events, [])
                self.assertNotIn("what-the-prompt-said", " ".join(clean))
                self.assertNotIn("context window", " ".join(clean))

    def test_a_rate_llama_cpp_could_not_work_out(self):
        # No time or no token to divide by: it prints inf, or nan. The
        # line used not to match at all, and its tokens were lost.
        text = MTP_OFF.replace("249.29 tokens per second", "inf tokens per second")
        text = text.replace("2825.46 tokens per second", "-nan tokens per second")
        events, clean = feed(text)
        r = [e for e in events if e["kind"] == "reply"][0]
        self.assertEqual((r["prompt_tokens"], r["gen_tokens"]), (3233, 1042))
        self.assertEqual((r["prompt_tps"], r["gen_tps"]), (None, None))
        self.assertAlmostEqual(usage.gen_tps(r), 1042 / 4.17592, places=1)
        self.assertEqual(clean, [])
        # Windows spells it -nan(ind).
        events, _ = feed(text.replace("-nan tokens", "-nan(ind) tokens"))
        r = [e for e in events if e["kind"] == "reply"][0]
        self.assertEqual((r["prompt_tokens"], r["prompt_tps"]), (3233, None))

    def test_the_verbose_lines_are_skipped(self):
        events, clean = feed(NOISE)
        self.assertEqual((events, clean), ([], []))

    def test_other_errors_are_not_echoed(self):
        # An error message can quote what was sent: the readable log
        # names it and leaves the words to the raw one.
        line = ("9.00.000.001 E srv    send_error: task id = 7, error: "
                "Failed to parse input: {\"secret prompt\"}")
        events, clean = feed(line)
        self.assertEqual(kinds(events), ["error"])
        self.assertEqual(clean, ["request 7 failed: v shows the raw log"])
        events, clean = feed("9.00.000.002 E srv  something: secret prompt")
        self.assertEqual(clean, ["an error: v shows the raw log"])
        self.assertNotIn("secret", "".join(clean))

    def test_a_long_prompt_reports_its_progress(self):
        events, clean = feed(PROMPT_LIVE)
        self.assertEqual(clean, [])
        e, = events
        self.assertEqual((e["kind"], e["phase"], e["tokens"], e["done"], e["tps"]),
                         ("progress", "prompt", 10789, 0.06, 3547.34))

    def test_refusals_and_the_server_stopping_are_said(self):
        events, clean = feed(REFUSED + STOPPING)
        self.assertEqual(events, [])
        self.assertEqual(clean, ["refused a request: wrong or missing API key",
                                 "server stopping"])

    def test_the_clock_is_read_from_each_line(self):
        p = serverlog.Parser()
        p.feed(MTP_ON.splitlines()[-1], 0)
        self.assertAlmostEqual(p.elapsed, 311 * 60 + 52.971297, places=5)


class Files(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "server.log")

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, text, mode="w", newline="\n"):
        with open(self.path, mode, encoding="utf-8", newline=newline) as fh:
            fh.write(text)

    def test_a_line_still_being_written_is_read_once_whole(self):
        self.write(STARTUP + MTP_ON[:-60])      # cut inside the release line
        r = serverlog.Reader(self.path)
        events, clean, _ = drain(r)
        self.assertNotIn("reply", kinds(events))
        self.assertEqual(r.tail.offset, len((STARTUP + MTP_ON).encode()) -
                         len(MTP_ON.splitlines(True)[-1]))
        self.write(MTP_ON[-60:], "a")
        events, clean, _ = drain(r)
        self.assertEqual(kinds(events), ["reply", "done"])
        self.assertEqual(clean, [])
        events, clean, _ = drain(r)
        self.assertEqual((events, clean), ([], []))

    def test_windows_line_endings_read_the_same(self):
        self.write(STARTUP + MTP_ON + MTP_OFF, newline="\r\n")
        events, clean, _ = drain(serverlog.Reader(self.path))
        want_events, want_clean = feed(STARTUP + MTP_ON + MTP_OFF)
        self.assertEqual(clean, want_clean)
        self.assertEqual([{k: v for k, v in e.items() if k != "at"} for e in events],
                         [{k: v for k, v in e.items() if k != "at"}
                          for e in want_events])

    def test_a_long_log_is_read_in_pieces_to_the_same_result(self):
        text = STARTUP + (MTP_ON + MTP_OFF + TOO_LONG) * 20
        self.write(text)
        whole = drain(serverlog.Reader(self.path))
        pieces = drain(serverlog.Reader(self.path, chunk=300))
        self.assertEqual(whole[0], pieces[0])
        self.assertEqual(whole[1], pieces[1])
        self.assertEqual(whole[2], 1)
        self.assertGreater(pieces[2], 20)
        # "at" is where each event's line ends: the last event is the
        # release before the closing cancel line, which has none.
        self.assertEqual(whole[0][-1]["at"], len(text.encode())
                         - len(TOO_LONG.splitlines(True)[-1]))

    def test_a_line_longer_than_a_read_is_skipped(self):
        self.write(STARTUP + "0.10.000.000 I srv  " + "x" * 1000 + "\n" + MTP_OFF)
        events, clean, _ = drain(serverlog.Reader(self.path, chunk=300))
        self.assertEqual(kinds(events).count("reply"), 1)
        self.assertEqual(clean, CLEAN_STARTUP)

    def test_a_restart_truncates_the_log_and_starts_a_new_session(self):
        self.write(STARTUP + MTP_ON)
        r = serverlog.Reader(self.path)
        s = usage.Session()
        for e in drain(r)[0]:
            s.add(e)
        first = r.tail.source()
        self.assertEqual(s.view()["requests"], 1)
        # llama.cpp opens its log with "w": the same file, from nothing.
        self.write(STARTUP.replace("0.00.273.851", "0.00.301.112") + MTP_OFF)
        b = r.read()
        self.assertTrue(b.fresh)
        for e in b.events:
            s.add(e)
        self.assertEqual(kinds(b.events)[0], "run")
        self.assertEqual(kinds(b.events).count("run"), 1)
        self.assertEqual(s.view()["requests"], 1)
        self.assertEqual(s.view()["gen_tokens"], 1042)
        self.assertNotEqual(r.tail.source(), first)

    def test_a_build_that_does_not_say_it_is_starting_starts_a_new_session(self):
        # kiln update changes the build, and b11669's log has no
        # "initializing" first line. The session used to carry the last
        # run's requests into this one.
        self.write(STARTUP + MTP_ON)
        r = serverlog.Reader(self.path)
        s = usage.Session()
        for e in drain(r)[0]:
            s.add(e)
        self.write(OLD_STARTUP + MTP_OFF)
        events, clean, _ = drain(r)
        for e in events:
            s.add(e)
        self.assertEqual(kinds(events)[0], "run")
        self.assertEqual(kinds(events).count("run"), 1)
        self.assertEqual(s.view()["requests"], 1)
        self.assertEqual(s.view()["ctx_max"], 114688)
        self.assertEqual(clean[:5], ["server starting", "loading the model",
                                     "context window 114,688 tokens",
                                     "model loaded",
                                     "listening on http://127.0.0.1:8080"])

    def test_the_first_log_read_starts_no_run_of_its_own(self):
        # Nothing was read before it, so there is no session to end; and a
        # log opened midway (kiln clean, then kiln tui) is not a start.
        self.write(later(MTP_OFF))
        events, clean, _ = drain(serverlog.Reader(self.path))
        self.assertNotIn("run", kinds(events))
        self.assertNotIn("server starting", clean)

    def test_a_log_deleted_and_made_again_is_read_from_its_start(self):
        # start.bat deletes server.log before llama-server makes a new one.
        self.write(STARTUP + MTP_ON)
        r = serverlog.Reader(self.path)
        drain(r)
        os.remove(self.path)
        b = r.read()
        self.assertTrue(b.fresh)
        self.assertEqual(b.lines, [])
        self.write(STARTUP.replace("0.00.273.851", "0.00.199.004") + MTP_OFF)
        events, clean, _ = drain(r)
        self.assertEqual(kinds(events).count("reply"), 1)
        self.assertEqual(clean[0], "server starting")

    def test_kiln_clean_under_a_running_server_keeps_the_session(self):
        # kiln clean truncates the log; the server goes on writing where
        # it was, so the file starts with NULs where the old text was.
        self.write(STARTUP + MTP_ON)
        r = serverlog.Reader(self.path)
        s = usage.Session()
        for e in drain(r)[0]:
            s.add(e)
        size = os.path.getsize(self.path)
        self.empty_and_write(size, later(MTP_OFF))
        events, clean, _ = drain(r)
        for e in events:
            s.add(e)
        self.assertNotIn("run", kinds(events))
        self.assertEqual(kinds(events).count("reply"), 1)
        self.assertEqual(clean, [])
        self.assertEqual(s.view()["requests"], 2)

    def empty_and_write(self, at, text):
        with open(self.path, "r+b") as fh:
            fh.truncate(0)
            fh.seek(at)
            fh.write(text.encode())

    def test_lines_a_little_out_of_order_are_not_another_run(self):
        # The timing lines of one moment can be written out of order, so
        # a log emptied between two of them starts a hair behind.
        self.write(STARTUP + MTP_ON)
        r = serverlog.Reader(self.path)
        drain(r)
        self.empty_and_write(os.path.getsize(self.path),
                             later(MTP_OFF, 311).replace("311.25.713.925",
                                                         "311.52.400.000"))
        self.assertNotIn("run", kinds(drain(r)[0]))

    def test_a_log_emptied_twice_is_two_logs(self):
        # Both start with the same NULs. Told apart by where their text
        # starts, or all time would take the second one's requests for
        # the first one's, counted already.
        self.write(STARTUP + MTP_ON)
        r = serverlog.Reader(self.path)
        drain(r)
        whole = r.tail.source()
        size = os.path.getsize(self.path)
        self.empty_and_write(size, later(MTP_OFF))
        events, _, _ = drain(r)
        once = r.tail.source()
        self.assertEqual(kinds(events).count("reply"), 1)
        self.assertNotIn(once, (None, whole))
        # Read by another kiln tui, a little at a time: the same log.
        other = serverlog.Reader(self.path, chunk=400)
        self.assertEqual(kinds(drain(other)[0]).count("reply"), 1)
        self.assertEqual(other.tail.source(), once)
        # Emptied again before the first reader looks: its size is not
        # below where that reader had got to, and it is still a new log.
        size = os.path.getsize(self.path)
        self.empty_and_write(size, later(MTP_ON, 800))
        events, _, _ = drain(r)
        self.assertEqual(kinds(events).count("reply"), 1)
        self.assertNotIn("run", kinds(events))
        self.assertNotIn(r.tail.source(), (None, whole, once))
        again = serverlog.Reader(self.path, chunk=400)
        drain(again)
        self.assertEqual(again.tail.source(), r.tail.source())

    def test_an_emptied_log_has_no_identity_until_its_text_is_there(self):
        self.write(STARTUP + MTP_ON)
        r = serverlog.Reader(self.path)
        drain(r)
        self.empty_and_write(os.path.getsize(self.path), "x" * 40)
        r.read()
        self.assertIsNone(r.tail.source())

    def test_a_log_that_is_not_there_yet(self):
        r = serverlog.Reader(self.path)
        b = r.read()
        self.assertEqual((b.fresh, b.lines, b.events, b.more, b.source),
                         (False, [], [], False, None))
        self.write(STARTUP + MTP_OFF)
        self.assertEqual(kinds(drain(r)[0]).count("reply"), 1)

    def test_a_log_has_an_identity_once_its_head_is_written(self):
        self.write(STARTUP[:100])
        r = serverlog.Reader(self.path)
        r.read()
        self.assertIsNone(r.tail.source())
        self.write(STARTUP[100:] + MTP_ON, "a")
        drain(r)
        source = r.tail.source()
        self.assertIsNotNone(source)
        self.write(MTP_OFF, "a")
        events, _, _ = drain(r)
        self.assertEqual(kinds(events).count("reply"), 1)    # not read again
        self.assertEqual(r.tail.source(), source)

    def test_when_the_server_started_is_worked_out_from_the_clock(self):
        self.write(STARTUP + MTP_ON)
        written = time.time() - 30
        os.utime(self.path, (written, written))
        r = serverlog.Reader(self.path)
        drain(r)
        self.assertAlmostEqual(r.started, written - (311 * 60 + 52.971297),
                               places=2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
