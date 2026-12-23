"""The community table: kiln share's report, the checks a posted report
goes through, the table built from reports, and where kiln hardware and
kiln tui show it. Nothing here reaches the network, a GPU or a server.
"""
import hermetic  # noqa: F401  (first: moves this to a private copy)
import argparse
import contextlib
import datetime
import io
import json
import os
import sys
import tempfile
import unittest
import urllib.parse
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
from kiln.core import community, config, hardware  # noqa: E402
from kiln.features import bench, selfupdate  # noqa: E402
from kiln.features import community as share  # noqa: E402
import community_table  # noqa: E402

try:
    import textual  # noqa: F401
    HAVE_TEXTUAL = True
except ImportError:
    HAVE_TEXTUAL = False

GPU = "NVIDIA GeForce RTX 5090"
# Planted in a benchmark file wherever kiln could leak them: none may
# reach the report, its file, the link or what kiln share prints.
SECRETS = ("/home/alice", "C:\\Users\\alice", "alice-pc", "sk-planted-key",
           "trycloudflare.com", "2feea16", "commits", "out of memory")


def setup(variant="9b", quant="Q8_0", draft=True, ok=True, gen=100.0, **kw):
    s = {"variant": variant, "quant": quant, "draft": draft, "ok": ok}
    if ok:
        s.update(gen_tps=gen, prefill_tps=3000.0, ctx=131072)
    s.update(kw)
    return s


def report(rid="00112233aabbccdd", date="2026-12-01", gpu="RTX 5090", setups=None, **kw):
    r = {"kiln_report": 1, "id": rid, "date": date, "gpu": gpu,
         "vram_mib": 32607, "platform": "linux", "kiln": "v1.4.1",
         "llama_build": 13494, "setups": [setup()] if setups is None else setups}
    r.update(kw)
    return r


def bench_doc():
    """A benchmark file as the benchmark writes one, with a planted secret
    in every field kiln share should drop or trim."""
    return {
        "version": 1, "when": "2026-12-19 01:33", "depth": "quick",
        "machine": {"gpu": GPU, "vram_mib": 32607, "llama_build": "13494",
                    "kiln": "v1.4.1 + 27 commits, 2feea16",
                    "host": "alice-pc", "home": "/home/alice"},
        "results": [
            {"id": "9b", "variant": "9b", "quant": "Q8_0", "mtp": True,
             "no_mtp": False, "ctx": 131072, "gen_tps": 150.0,
             "path": "/home/alice/models/x.gguf", "error": None},
            {"id": "gemma-31b", "variant": "gemma-31b", "quant": "Q8_0",
             "mtp": False, "no_mtp": True, "ctx": 0,
             "error": "out of memory at C:\\Users\\alice key=sk-planted-key"},
        ],
        "speeds": {
            "9b": {"variant": "9b", "quant": "Q8_0", "mtp": True, "no_mtp": False,
                   "ctx": 131072, "gen_tps": 150.04, "prefill_tps": 6000.0,
                   "deep_gen_tps": None, "accept_pct": 61.2,
                   "url": "https://x.trycloudflare.com/v1",
                   "when": "2026-12-19 01:33", "llama_build": "13494"},
            "9b-nomtp": {"variant": "9b", "quant": "Q8_0", "mtp": False,
                         "no_mtp": True, "ctx": 262144, "gen_tps": 90.0,
                         "when": "2026-12-18 22:00", "llama_build": "13490"},
            # A model from a kiln that listed it, gone from this one.
            "old": {"variant": "qwen3-30b", "quant": "Q8_0", "mtp": False,
                    "gen_tps": 80.0, "when": "2026-09-01 10:00"},
        },
    }


class Sandbox(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="kiln community ")
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        self.results = os.path.join(self.dir, "kiln-benchmark.json")
        self.saved = os.path.join(self.dir, "kiln-community-report.json")
        self.ids = os.path.join(self.dir, ".kiln", "community.json")
        self.table = os.path.join(self.dir, "community.json")
        self.patch(share, "RESULTS_FILE", self.results)
        self.patch(share, "REPORT_FILE", self.saved)
        self.patch(share, "ID_FILE", self.ids)
        self.patch(community, "PATH", self.table)
        self.patch(config, "PATH", os.path.join(self.dir, ".kiln", "config.json"))
        self.patch(share.platform, "environment", lambda: "wsl")

    def patch(self, module, name, value):
        p = mock.patch.object(module, name, value)
        self.addCleanup(p.stop)
        return p.start()

    def write(self, path, doc):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(doc if isinstance(doc, str) else json.dumps(doc))

    def share(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = share.main(list(args))
        return code, out.getvalue()

    def switch(self, on):
        self.write(config.PATH, {"features": {"community": on}})


class Reports(unittest.TestCase):
    def test_a_gpu_is_named_as_people_know_it(self):
        self.assertEqual(community.gpu_name(GPU), "RTX 5090")
        self.assertEqual(community.gpu_name("  NVIDIA  RTX 6000 Ada "), "RTX 6000 Ada")
        self.assertEqual(community.gpu_name("AMD Radeon RX 7900 XTX"),
                         "AMD Radeon RX 7900 XTX")
        self.assertEqual(community.gpu_name("RTX <b>5090</b>\n`x`"), "RTX b5090b x")
        self.assertEqual(len(community.gpu_name("X" * 200)), 40)
        self.assertEqual(community.gpu_name(None), "")

    def test_only_what_kiln_reads_is_kept(self):
        raw = report(host="alice-pc", setups=[setup(path="/home/alice/x.gguf",
                                                    error="sk-planted-key")])
        kept = community.validate(raw)
        text = json.dumps(kept)
        self.assertNotIn("alice", text)
        self.assertNotIn("sk-planted", text)
        self.assertEqual(set(kept), {"kiln_report", "id", "date", "gpu", "vram_mib",
                                     "platform", "kiln", "llama_build", "setups"})
        self.assertEqual(set(kept["setups"][0]),
                         {"variant", "quant", "draft", "ok", "gen_tps",
                          "prefill_tps", "ctx"})

    def test_a_report_kiln_cannot_trust_is_refused(self):
        bad = {
            "not a report": [1, 2],
            "another version": report(kiln_report=2),
            "a bad id": report(rid="../../etc"),
            "a bad date": report(date="yesterday"),
            "a day that does not exist": report(date="9999-99-99"),
            "a measured day that does not exist": report(
                setups=[setup(measured="2026-02-30")]),
            "no gpu": report(gpu="<>"),
            "an unknown platform": report(platform="amiga"),
            "a kiln version with more in it": report(kiln="v1.4.1 + 2 commits"),
            "a build that is no number": report(llama_build="b13494; rm -rf"),
            "no setups": report(setups=[]),
            "too many setups": report(setups=[setup()] * 65),
            "an unknown model": report(setups=[setup(variant="gpt-9")]),
            "an unknown quant": report(setups=[setup(quant="Q1_X")]),
            "a speed that is text": report(setups=[setup(gen="fast")]),
            "a speed that is true": report(setups=[setup(gen=True)]),
            "a speed out of range": report(setups=[setup(gen=1e9)]),
            "a speed that is NaN": json.loads(json.dumps(report(
                setups=[setup(gen=float("nan"))]))),
            "a window that is no whole number": report(setups=[setup(ctx=150000.5)]),
            "a setup that worked with no speed": report(
                setups=[{"variant": "9b", "quant": "Q8_0", "draft": True, "ok": True}]),
            "draft as text": report(setups=[setup(draft="yes")]),
            "a bad measured date": report(setups=[setup(measured="soon")]),
            "a measured date that is a number": report(setups=[setup(measured=20261201)]),
            "a model that is a list": report(setups=[setup(variant=["9b"])]),
            "a quant that is an object": report(setups=[setup(quant={"Q8_0": 1})]),
            "a gpu that is an object": report(gpu={"name": "RTX 5090"}),
            "a platform that is a list": report(platform=["linux"]),
            "an infinite window": json.loads(json.dumps(report(
                setups=[setup(ctx=float("inf"))]))),
            "infinite memory": json.loads('{"vram_mib": 1e999}', object_hook=lambda d:
                                          dict(report(), **d)),
            "an infinite build": report(llama_build=float("inf")),
        }
        for why, raw in bad.items():
            with self.subTest(why):
                with self.assertRaises(ValueError):
                    community.validate(raw)

    def test_it_reads_the_file_kiln_bench_writes(self):
        self.assertEqual(share.RESULTS_FILE, bench.RESULTS_FILE)

    def test_both_front_doors_run_it_only_while_it_is_on(self):
        with open(os.path.join(ROOT, "scripts", "windows", "kiln.bat"), "rb") as fh:
            bat = fh.read().decode("ascii")
        self.assertNotIn("\n", bat.replace("\r\n", ""), "kiln.bat keeps CRLF")
        self.assertRegex(bat, r'if /I "%CMD%"=="share"\s+goto :cmd_share')
        body = bat.split("\r\n:cmd_share\r\n", 1)[1].split("\r\n:cmd_", 1)[0]
        self.assertIn("call :need_feature COMMUNITY community", body)
        self.assertIn('main__.py" community %2 %3', body)
        self.assertIn("%C_AC%share%C_0%", bat)
        with open(os.path.join(ROOT, "kiln.sh"), encoding="utf-8") as fh:
            sh = fh.read()
        case = sh.split("\n    share)\n", 1)[1].split(";;", 1)[0]
        self.assertIn("need_feature community", case)
        self.assertIn('__main__.py" community "$@"', case)
        self.assertIn("   share [--json]", sh)

    def test_a_setup_that_failed_carries_no_figures(self):
        kept = community.validate(report(setups=[setup(ok=False, gen_tps=5.0)]))
        self.assertEqual(kept["setups"], [{"variant": "9b", "quant": "Q8_0",
                                           "draft": True, "ok": False}])


class Table(unittest.TestCase):
    def rows(self, *reports):
        return community.aggregate([community.validate(r) for r in reports])["rows"]

    def test_machines_are_counted_once_each_by_their_latest_report(self):
        rows = self.rows(report(rid="aaaaaaaa", date="2026-11-01", setups=[setup(gen=50.0)]),
                         report(rid="aaaaaaaa", date="2026-12-01", setups=[setup(gen=100.0)]),
                         report(rid="bbbbbbbb", setups=[setup(gen=120.0, ctx=65536)]),
                         report(rid="cccccccc", setups=[setup(ok=False)]))
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual((row["machines"], row["worked"]), (3, 2))
        self.assertEqual(row["gen_tps"], [100.0, 110.0, 120.0])
        self.assertEqual(row["ctx"], [65536, 131072])
        self.assertEqual(row["updated"], "2026-12-01")
        self.assertEqual(community.describe(row),
                         "110 t/s (100-120), 2 machines, 64K-128K, failed on 1 more")

    def test_one_machine_never_shows_a_range(self):
        row = self.rows(report())[0]
        self.assertEqual(community.describe(row), "100 t/s, 1 machine, 128K")
        row = self.rows(report(setups=[setup(ok=False)]))[0]
        self.assertEqual(community.describe(row), "did not load (1 machine)")

    def test_rows_are_per_gpu_model_quant_and_draft(self):
        rows = self.rows(report(setups=[setup(), setup(draft=False), setup(quant="Q4_K_M")]),
                         report(rid="bbbbbbbb", gpu="RTX 4090"))
        self.assertEqual([(r["gpu"], r["gb"], r["quant"], r["draft"]) for r in rows],
                         [("RTX 4090", 32, "Q8_0", True), ("RTX 5090", 32, "Q4_K_M", True),
                          ("RTX 5090", 32, "Q8_0", False), ("RTX 5090", 32, "Q8_0", True)])

    def test_a_card_sold_with_two_memory_sizes_is_two_cards(self):
        table = community.aggregate([community.validate(r) for r in (
            report(rid="aaaaaaaa", gpu="RTX 4060 Ti", vram_mib=8188,
                   setups=[setup(gen=40.0, ctx=32768)]),
            report(rid="bbbbbbbb", gpu="RTX 4060 Ti", vram_mib=16380,
                   setups=[setup(gen=45.0, ctx=131072)]))])
        small = community.rows_for(table, "NVIDIA GeForce RTX 4060 Ti", 8188)
        self.assertEqual([(r["gb"], r["ctx"]) for r in small], [(8, [32768, 32768])])
        self.assertEqual(community.speed_line("NVIDIA GeForce RTX 4060 Ti", 16380,
                                              "9b", "Q8_0", table=table),
                         "Reported for the RTX 4060 Ti 16 GB: 45 t/s MTP on (1 machine)")
        self.assertEqual(community.rows_for(table, "NVIDIA GeForce RTX 4060 Ti", 12288), [])

    def test_the_table_is_the_same_whatever_order_the_reports_come_in(self):
        rs = [community.validate(report(rid=c * 8, date="2026-12-0%d" % n,
                                        setups=[setup(gen=10.0 * n)]))
              for n, c in enumerate("abcd", 1)]
        self.assertEqual(community.aggregate(rs), community.aggregate(rs[::-1]))
        self.assertEqual(community.aggregate([]),
                         {"kiln_community": 1, "updated": None, "reports": 0,
                          "machines": 0, "rows": []})


class Shipped(Sandbox):
    def test_missing_or_broken_tables_read_as_empty(self):
        self.assertEqual(community.load(), community.empty())
        for text in ("{not json", "[]", json.dumps({"kiln_community": 2, "rows": []}),
                     json.dumps({"kiln_community": 1, "rows": "x"})):
            with self.subTest(text):
                self.write(self.table, text)
                os.utime(self.table, ns=(1, hash(text) & 0xFFFFFFFF))
                self.assertEqual(community.load(), community.empty())

    def test_it_is_read_again_only_when_it_changes(self):
        table = community.aggregate([community.validate(report())])
        self.write(self.table, table)
        os.utime(self.table, ns=(1, 10 ** 9))
        self.assertEqual(community.load(), table)
        with mock.patch("builtins.open", side_effect=AssertionError("read again")):
            self.assertEqual(community.load(), table)
        self.write(self.table, community.empty())
        os.utime(self.table, ns=(1, 2 * 10 ** 9))
        self.assertEqual(community.load(), community.empty())

    def test_a_row_it_cannot_read_is_passed_over(self):
        good = community.aggregate([community.validate(report())])["rows"][0]
        table = {"rows": [good, dict(good, gen_tps="fast"), dict(good, machines=0),
                          dict(good, ctx=[1]), dict(good, worked=5),
                          dict(good, variant="gpt-9"), dict(good, gb=24),
                          {"gpu": "RTX 5090"}, "row"]}
        self.assertEqual(community.rows_for(table, GPU, 32607), [good])
        self.assertEqual(community.rows_for(table, GPU, 0), [])

    def test_kiln_ships_the_table_its_reports_make(self):
        reports = community_table.read_reports()
        with open(os.path.join(ROOT, "kiln", "core", "community.json"),
                  encoding="utf-8") as fh:
            shipped = json.load(fh)
        self.assertEqual(shipped, community.aggregate(reports),
                         "run .github/scripts/community_table.py build")


class Share(Sandbox):
    def test_it_reports_what_kiln_bench_measured_and_nothing_private(self):
        self.write(self.results, bench_doc())
        code, out = self.share()
        self.assertEqual(code, 0, out)
        with open(self.saved, encoding="utf-8") as fh:
            saved = fh.read()
        url = [w for w in out.split() if w.startswith("https://")][0]
        for where, text in (("report", saved), ("output", out),
                            ("link", urllib.parse.unquote_plus(url))):
            for secret in SECRETS:
                with self.subTest(where=where, secret=secret):
                    self.assertNotIn(secret, text)
        doc = json.loads(saved)
        self.assertEqual(doc, community.validate(doc))
        self.assertEqual((doc["gpu"], doc["kiln"], doc["llama_build"], doc["platform"]),
                         ("RTX 5090", "v1.4.1", 13494, "wsl"))
        self.assertEqual(doc["setups"], [
            {"variant": "9b", "quant": "Q8_0", "draft": True, "ok": True,
             "ctx": 131072, "gen_tps": 150.0, "prefill_tps": 6000.0,
             "accept_pct": 61.2, "measured": "2026-12-19", "llama_build": 13494},
            {"variant": "9b", "quant": "Q8_0", "draft": False, "ok": True,
             "ctx": 262144, "gen_tps": 90.0, "measured": "2026-12-18",
             "llama_build": 13490},
            {"variant": "gemma-31b", "quant": "Q8_0", "draft": False, "ok": False,
             "measured": "2026-12-19"},
        ])
        self.assertIn("Nothing has been sent", out)
        self.assertIn("gemma-31b Q8_0, MTP off", out)
        self.assertIn("did not load", out)
        self.assertIn("Left out   1 setup of models this kiln does not list", out)

    def test_the_link_opens_the_form_with_the_report_in_it(self):
        self.write(self.results, bench_doc())
        code, out = self.share()
        url = [w for w in out.split() if w.startswith("https://")][0]
        self.assertIn("Opening this link sends the report to GitHub", out)
        base, query = url.split("?", 1)
        self.assertEqual(base, selfupdate.REPO_URL + "/issues/new")
        q = urllib.parse.parse_qs(query)
        self.assertEqual(q["template"], [share.TEMPLATE])
        self.assertEqual(q["title"], ["Community report: RTX 5090"])
        with open(self.saved, encoding="utf-8") as fh:
            self.assertEqual(json.loads(q["report"][0]), json.load(fh))
        form = os.path.join(ROOT, ".github", "ISSUE_TEMPLATE", share.TEMPLATE)
        with open(form, encoding="utf-8") as fh:
            self.assertIn("id: report", fh.read())

    def test_a_report_too_long_for_a_link_is_pasted(self):
        self.write(self.results, bench_doc())
        self.patch(share, "MAX_URL", 300)
        code, out = self.share()
        self.assertEqual(code, 0)
        url = [w for w in out.split() if w.startswith("https://")][0]
        self.assertNotIn("Opening this link sends", out)
        self.assertNotIn("report=", url)
        self.assertIn("template=" + share.TEMPLATE, url)
        self.assertIn("paste the file's contents", out)

    def test_the_machine_keeps_one_random_id(self):
        self.write(self.results, bench_doc())
        self.share()
        def saved_id():
            with open(self.saved, encoding="utf-8") as fh:
                return json.load(fh)["id"]

        first = saved_id()
        self.assertRegex(first, "^[0-9a-f]{16}$")
        self.share()
        self.assertEqual(saved_id(), first)
        self.write(self.ids, {"id": "../not-an-id"})
        self.share()
        again = saved_id()
        self.assertRegex(again, "^[0-9a-f]{16}$")
        self.assertNotEqual(again, first)

    def test_an_id_it_cannot_use_is_said_and_not_replaced(self):
        self.write(self.results, bench_doc())
        real = open

        def refused(path, *a, **kw):
            if path == self.ids:
                raise PermissionError(13, "Permission denied", path)
            return real(path, *a, **kw)

        # There but not to be opened just now: a new one would count
        # this machine twice.
        self.write(self.ids, {"id": "0011223344556677"})
        with mock.patch("builtins.open", refused):
            code, out = self.share()
        self.assertEqual(code, 1)
        self.assertIn("Permission denied", out)
        with open(self.ids, encoding="utf-8") as fh:
            self.assertEqual(json.load(fh), {"id": "0011223344556677"})
        # None yet, and nowhere to write it.
        os.remove(self.ids)
        with mock.patch.object(config, "write", side_effect=PermissionError(
                13, "Permission denied", self.ids)):
            code, out = self.share()
        self.assertEqual(code, 1)
        self.assertIn("Permission denied", out)
        self.assertFalse(os.path.exists(self.saved))

    def test_a_setup_that_loaded_and_failed_later_is_not_shared(self):
        doc = bench_doc()
        doc["results"][1].update(load_s=20.0, error="completion answered 500")
        self.write(self.results, doc)
        code, out = self.share("--json")
        self.assertEqual(code, 0, out)
        self.assertEqual({s["variant"] for s in json.loads(out)["setups"]}, {"9b"})

    def test_help_explains_the_preview_and_prefilled_link(self):
        with contextlib.redirect_stdout(io.StringIO()) as out, self.assertRaises(SystemExit):
            share.main(["--help"])
        help_text = " ".join(out.getvalue().split())
        self.assertIn(".kiln/community.json", help_text)
        self.assertIn("before you submit", help_text)
        self.assertFalse(os.path.exists(self.ids))

    def test_json_saves_only_the_id(self):
        self.write(self.results, bench_doc())
        code, out = self.share("--json")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), community.validate(json.loads(out)))
        self.assertFalse(os.path.exists(self.saved))
        self.assertTrue(os.path.exists(self.ids))

    def test_a_file_from_before_speeds_were_kept_gives_its_run(self):
        doc = bench_doc()
        del doc["speeds"]
        self.write(self.results, doc)
        code, out = self.share("--json")
        self.assertEqual(code, 0, out)
        self.assertEqual([(s["variant"], s["ok"], s.get("gen_tps"))
                          for s in json.loads(out)["setups"]],
                         [("9b", True, 150.0), ("gemma-31b", False, None)])

    def test_a_file_that_does_not_name_its_gpu_makes_no_report(self):
        doc = bench_doc()
        doc["machine"].update(gpu="", vram_mib=0)
        self.write(self.results, doc)
        code, out = self.share()
        self.assertEqual(code, 1)
        self.assertIn("does not say which GPU it measured", out)
        self.assertFalse(os.path.exists(self.saved))

    def test_with_nothing_measured_it_says_how_to_measure(self):
        code, out = self.share()
        self.assertEqual(code, 1)
        self.assertIn("press b in kiln tui", out)
        doc = bench_doc()
        doc["speeds"], doc["results"] = {"old": doc["speeds"]["old"]}, []
        self.write(self.results, doc)
        code, out = self.share()
        self.assertEqual(code, 1)
        self.assertIn("cannot make a report", out)
        self.assertFalse(os.path.exists(self.saved))

class Maintainer(Sandbox):
    BODY = ("### Report\n\n```json\n%s\n```\n\n### Anything else\n\n"
            "_No response_\n")

    def test_add_takes_the_report_from_an_issue_once(self):
        store = os.path.join(self.dir, "reports.jsonl")
        body = self.BODY % json.dumps(report(host="alice-pc"), indent=2)
        kept, new = community_table.add(body, store)
        self.assertTrue(new)
        self.assertNotIn("alice", json.dumps(kept))
        self.assertFalse(community_table.add(body, store)[1])
        self.assertEqual(len(community_table.read_reports(store)), 1)
        self.assertTrue(community_table.add(json.dumps(report(rid="bbbbbbbb")), store)[1])
        out = os.path.join(self.dir, "table.json")
        table = community_table.build(store, out)
        with open(out, encoding="utf-8") as fh:
            self.assertEqual(json.load(fh), table)
        self.assertEqual(table["machines"], 2)

    def test_add_refuses_what_is_not_a_good_report(self):
        store = os.path.join(self.dir, "reports.jsonl")
        for text in ("no json here", self.BODY % "{broken",
                     self.BODY % json.dumps(report(setups=[setup(variant="x")])),
                     "{" + " " * community.MAX_TEXT + "}"):
            with self.subTest(text[:30]):
                with self.assertRaises(ValueError):
                    community_table.add(text, store)
        self.assertFalse(os.path.exists(store))

    def test_a_date_still_to_come_is_refused(self):
        # The latest date wins, so it would keep its machine's later
        # reports out of the table for good.
        store = os.path.join(self.dir, "reports.jsonl")
        today = datetime.date.today()
        for days, ok in ((0, True), (1, True), (3, False), (30000, False)):
            text = json.dumps(report(date=str(today + datetime.timedelta(days=days))))
            with self.subTest(days):
                if ok:      # tomorrow, in another time zone
                    self.assertTrue(community_table.add(text, store)[1])
                else:
                    with self.assertRaisesRegex(ValueError, "in the future"):
                        community_table.add(text, store)

    def test_the_script_refuses_without_a_traceback(self):
        store = os.path.join(self.dir, "reports.jsonl")
        self.patch(community_table, "REPORTS", store)
        for text in ("[" * 50000 + "]" * 50000,
                     json.dumps(report(setups=[setup(variant=["9b"])])),
                     '{"kiln_report": 1, "vram_mib": 1e999}'):
            path = os.path.join(self.dir, "issue.txt")
            self.write(path, text)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = community_table.main(["add", path])
            self.assertEqual(code, 1, out.getvalue())
            self.assertIn("Refused", out.getvalue())
        self.assertFalse(os.path.exists(store))


class Shown(Sandbox):
    def make_table(self, *reports):
        return community.aggregate([community.validate(r) for r in reports])

    def hardware_out(self):
        self.patch(hardware, "detect_gpu", lambda: (32607, GPU, "nvidia"))
        args = argparse.Namespace(report="unix", color=False, vram=0,
                                  family=None, quant=None)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            hardware.cmd_report(args)
        return out.getvalue()

    def test_kiln_hardware_shows_what_others_measured_on_this_gpu(self):
        rec = hardware.recommend(32607)["family"]
        quant = hardware.MODELS[rec]["quants"][0][0]
        self.write(self.table_path(), self.make_table(
            report(setups=[setup(), setup(variant=rec, quant=quant)]),
            report(rid="bbbbbbbb", gpu="RTX 4090")))
        out = self.hardware_out()
        self.assertIn("Reported for the RTX 5090 32 GB (kiln share)", out)
        section = out.split("Reported for the RTX 5090")[1]
        # The model it recommends first.
        self.assertLess(section.index(rec + " "), section.index("9b Q8_0"))
        self.assertNotIn("RTX 4090", out)

    def table_path(self):
        return community.PATH

    def test_kiln_hardware_says_when_nobody_has_reported_yet(self):
        out = self.hardware_out()
        self.assertIn("No reports for the RTX 5090 32 GB yet. ./kiln.sh share prepares yours.",
                      out)

    def test_kiln_hardware_says_nothing_of_it_with_the_feature_off(self):
        self.switch(False)
        self.write(self.table_path(), self.make_table(report()))
        out = self.hardware_out()
        self.assertNotIn("(kiln share)", out)
        self.assertNotIn("kiln.sh share", out)

    def test_no_gpu_name_no_section(self):
        self.assertIsNone(community.hardware_section("", 32607))
        self.assertIsNone(community.hardware_section(GPU, 0))

    @unittest.skipUnless(HAVE_TEXTUAL, "needs Textual")
    def test_the_estimated_speed_panel_shows_others_until_it_measures_here(self):
        import test_tui
        from kiln.features import tui_app
        self.write(self.table_path(), self.make_table(
            report(gpu="Test GPU", setups=[setup(), setup(draft=False, gen=60.0)]),
            report(rid="bbbbbbbb", gpu="Test GPU", setups=[setup(gen=120.0)])))
        s = test_tui.canned_status()
        s["switches"] = {"community": True}
        nine = [m for m in s["models"] if m["id"] == "9b"][0]
        line = ("Reported for the Test GPU 32 GB: 110 t/s MTP on (2 machines); "
                "60 t/s MTP off (1 machine)")
        self.assertIn(line, tui_app.speed_view(nine, s)[1])
        self.assertIn("Not downloaded", tui_app.speed_view(nine, s)[1])
        # Downloaded, not yet measured here.
        here = dict(nine, quant="Q8_0")
        with mock.patch.object(tui_app.bench, "setups", lambda s: []):
            self.assertIn(line, tui_app.speed_view(here, s)[1])
        # Measured here: this machine's own figures, not others'.
        s["benchmark"] = {"speeds": {"9b": {"variant": "9b", "quant": "Q8_0",
                                            "mtp": True, "gen_tps": 140.0}}}
        self.assertNotIn("Reported for", tui_app.speed_view(here, s)[1])
        del s["benchmark"]
        s["switches"] = {"community": False}
        self.assertNotIn("Reported for", tui_app.speed_view(nine, s)[1])
        # Another quant than any report: nothing.
        s["switches"] = {"community": True}
        nine["get"] = dict(nine["get"], quant="Q4_K_M")
        self.assertNotIn("Reported for", tui_app.speed_view(nine, s)[1])


if __name__ == "__main__":
    unittest.main()
