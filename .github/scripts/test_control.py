#!/usr/bin/env python3
"""Tests for kiln/core/control.py, which kiln tui and the benchmark use to
read state and run kiln verbs.

What is worth pinning down is what it will run: nothing outside the
action table reaches a command line, and the start options turn into
exactly the flag and environment the scripts read. Job output handling
is covered too, because a lost line or a stray escape is what the user
would actually see go wrong.

Hermetic: jobs run a Python one-liner rather than kiln.
"""
import hermetic  # noqa: F401  (first: moves this to a private copy)
import http.server
import json
import os
import socket
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from http_fixture import start_server

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True
# hardware.py sizes Inkling by backend, picked at import from nvidia-smi
# on PATH. Pin it, as test_hardware.py does.
os.environ["KILN_BACKEND"] = "cuda"
# One slot, whatever `kiln slots` saved in this checkout: the windows
# these tests expect are a whole one (config.slots).
os.environ["KILN_SLOTS"] = "1"
from kiln.core import control, features  # noqa: E402
from kiln.features import cursor  # noqa: E402

# The client features, in the registry's order (kiln/core/features.py).
CLIENTS = ("opencode", "pi", "cursor")
# slow_facts()'s feature_facts with Cursor found on this machine.
CURSOR_HERE = {"cursor": {"here": True}}

KEY = "0123456789abcdef0123456789abcdef"


class BuildArgs(unittest.TestCase):
    def ok(self, req, args, env=None):
        self.assertEqual(control.build_args(req), (args, env or {}))

    def bad(self, req):
        with self.assertRaises(ValueError):
            control.build_args(req)

    def test_table(self):
        self.ok({"action": "setup"}, ["setup"])
        self.ok({"action": "update"}, ["update"])
        self.ok({"action": "stop"}, ["stop"])
        self.ok({"action": "key-rotate"}, ["key", "rotate"])
        self.ok({"action": "opencode"}, ["opencode"])
        self.ok({"action": "pi"}, ["pi"])
        self.ok({"action": "self-update"}, ["self-update"])
        self.ok({"action": "self-update-check"}, ["self-update", "--check"])
        self.ok({"action": "get"}, ["get"])
        self.ok({"action": "get", "variant": "9b"}, ["get", "9b"])
        self.ok({"action": "start", "variant": "ablit"}, ["start", "ablit"])
        # The TUI has asked already, and the verb's own prompt would
        # wait on a closed stdin.
        self.ok({"action": "rm", "variant": "gemma-12b"},
                ["rm", "gemma-12b", "--yes"])
        self.assertEqual(control.title_for({"action": "rm",
                                            "variant": "base"}),
                         "Delete Qwen3.8-27B")

    def test_the_other_names_to_delete_stay_off_the_command_line(self):
        # cmd.exe would split a path with a space or an &; kiln rm
        # reads them from its environment and checks each itself.
        names = [os.path.abspath(os.path.join("scratch", "a b&c.gguf")),
                 os.path.abspath("copy (1).gguf")]
        self.ok({"action": "rm", "variant": "base", "links": names},
                ["rm", "base", "--yes"], {"KILN_RM_LINKS": json.dumps(names)})
        # Looked, and found none: kiln rm then only says what is left.
        self.ok({"action": "rm", "variant": "base", "links": []},
                ["rm", "base", "--yes"], {"KILN_RM_LINKS": "[]"})
        for bad in ("/a/b", ["relative/a.gguf"], [1], ["/a\0b"],
                    ["/a"] * 257):
            self.bad({"action": "rm", "variant": "base", "links": bad})

    def test_start_options(self):
        self.ok({"action": "switch", "variant": "base", "no_mtp": True,
                 "quant": "UD-Q5_K_XL", "local": True},
                ["switch", "base", "--no-mtp"],
                {"QUANT": "UD-Q5_K_XL", "KILN_NO_TUNNEL": "1"})
        self.bad({"action": "switch", "variant": "9b", "quant": "missing"})
        self.bad({"action": "switch"})
        self.ok({"action": "start", "variant": "base", "no_mtp": True},
                ["start", "base", "--no-mtp"])
        # Local means the scripts' own switch, not a different command.
        self.ok({"action": "start", "variant": "base", "local": True},
                ["start", "base"], {"KILN_NO_TUNNEL": "1"})
        # True, not truthy.
        self.ok({"action": "start", "variant": "base", "no_mtp": "yes",
                 "local": 1}, ["start", "base"])

    def test_nothing_free_text_reaches_the_command_line(self):
        self.bad({"action": "get", "variant": "base & calc"})
        self.bad({"action": "get", "variant": "../../x"})
        self.bad({"action": "start", "variant": "base\" & del *"})
        self.bad({"action": "bench"})
        self.bad({"action": "key", "variant": "set"})
        self.bad({"action": "stop", "variant": "base"})
        self.bad({"action": "get", "no_mtp": True})
        self.bad({"action": "stop", "local": True})
        self.bad({"action": "start"})          # Windows would open a picker
        self.bad({"action": "rm"})             # never "whatever is there"
        self.bad({"action": "rm", "variant": "base", "no_mtp": True})
        self.bad({"action": "rm", "variant": "../models"})
        self.bad({})
        self.bad([1, 2])
        self.bad("setup")

    def test_update_is_a_verb_of_both_front_doors(self):
        # The app runs kiln update on every platform, so neither front
        # door may answer it with "unknown command".
        with open(os.path.join(ROOT, "kiln.sh"), encoding="utf-8") as fh:
            self.assertRegex(fh.read(),
                             r'\n    update\)\s+exec "\$UNIX/update\.sh" "\$PLATFORM" ;;')
        with open(os.path.join(ROOT, "scripts", "windows", "kiln.bat"),
                  encoding="utf-8") as fh:
            self.assertRegex(fh.read(),
                             r'if /I "%CMD%"=="update"\s+goto :cmd_update')


class Ports(unittest.TestCase):
    def test_read_from_each_start_script(self):
        # Read from the scripts, so this pins what they say today; if
        # one changes, the TUI follows without an edit here.
        self.assertEqual(control.server_port("windows"), 8080)
        self.assertEqual(control.server_port("mac"), 8080)
        self.assertEqual(control.server_port("fedora"), 8080)
        self.assertEqual(control.server_port("linux"), 8080)

    def test_clients_are_configured_for_the_port_servers_use(self):
        # kiln opencode and kiln pi write this port into their configs.
        # start_linux.sh once served on 8081 and every WSL and Linux
        # client config pointed at nothing.
        from kiln.core import server
        for plat in ("windows", "mac", "fedora", "linux"):
            with self.subTest(plat):
                self.assertEqual(control.server_port(plat), server.PORT)

    def test_missing_script_falls_back(self):
        self.assertEqual(control.server_port("plan9"), 8080)


class Stub(http.server.BaseHTTPRequestHandler):
    """/health the way llama-server, or some other program, answers. With
    guarded, it wants the key, as an older llama-server does. When a test
    sets seen to a list, each request's Authorization header is added;
    heard gets (path, header)."""
    reply = (200, '{"status": "ok"}')
    ctype = "application/json"
    guarded = False
    seen = None
    heard = None

    def do_GET(self):
        auth = self.headers.get("Authorization")
        if self.seen is not None:
            self.seen.append(auth)
        if self.heard is not None:
            self.heard.append((self.path, auth))
        code, body = self.reply
        if self.guarded and auth != "Bearer " + KEY:
            code, body = 401, ('{"error": {"code": 401, "message": '
                               '"Invalid API Key", '
                               '"type": "authentication_error"}}')
        self.send_response(code)
        self.send_header("Content-Type", self.ctype)
        self.end_headers()
        self.wfile.write(body.encode())

    def log_message(self, *a):
        pass


class FindingTheServer(unittest.TestCase):
    def setUp(self):
        # A port a closed test server used comes round again, and must not
        # inherit the trust it earned.
        control._KEYED.clear()
        control.server._AUTHED.clear()

    def serve(self, reply, **attrs):
        handler = type("H", (Stub,), dict(attrs, reply=reply))
        httpd = start_server(handler)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        return httpd.server_address[1]

    def test_llama_server_is_known_by_its_replies(self):
        ok = self.serve((200, '{"status": "ok"}'))
        loading = self.serve((503, '{"error": {"code": 503, "message": '
                                   '"Loading model"}}'))
        other = self.serve((200, "<html>OpenTDF</html>"))
        other_json = self.serve((404, '{"detail": "Not Found"}'))
        url = "http://127.0.0.1:%d"
        self.assertEqual(control.llama_health(url % ok, ""), 200)
        self.assertEqual(control.llama_health(url % loading, ""), 503)
        self.assertEqual(control.llama_health(url % other, ""), 0)
        self.assertEqual(control.llama_health(url % other_json, ""), 0)
        # Something other than llama-server holding the port is called
        # out; llama-server itself, or nothing at all, is not.
        self.assertTrue(control._locate("linux", other, "")[2])
        self.assertFalse(control._locate("linux", ok, "")[2])
        self.assertFalse(control._locate("linux", _free_port(), "")[2])

    def test_windows_also_looks_by_machine_name(self):
        self.assertEqual(control.roots("linux", 8081),
                         ["http://127.0.0.1:8081"])
        win = control.roots("windows", 8080)
        self.assertEqual(win[0], "http://127.0.0.1:8080")
        self.assertEqual(win[1], "http://%s:8080" % socket.gethostname())

    def test_a_stopped_server_behind_another_program_gets_a_way_past(self):
        saved = control.processes
        self.addCleanup(setattr, control, "processes", saved)
        control.processes = lambda plat, port: (False, False)
        port = self.serve((200, "<html>OpenTDF</html>"))
        # Keep the loopback request real. The simulated Windows host
        # has no server by name, irrespective of the runner's DNS.
        by_name = control.roots("windows", port)[1]
        real = control.llama_health
        with mock.patch.object(control, "llama_health", side_effect=lambda
                               root, key: 0 if root == by_name
                               else real(root, key)):
            facts = control.server_facts("windows", port, "")
        self.assertEqual((facts["state"], facts["shadowed"]),
                         ("stopped", True))
        # Not 127.0.0.1, which is what reaches the other program.
        self.assertEqual(facts["local_url"], "http://%s:%d/v1"
                         % (socket.gethostname(), port))

    def test_past_another_program_the_machine_name_is_asked(self):
        port = self.serve((200, "<html>OpenTDF</html>"))
        loopback, by_name = control.roots("windows", port)
        real = control.llama_health
        # Standing in for llama-server on 0.0.0.0: a test server must not
        # listen beyond 127.0.0.1.
        with mock.patch.object(control, "llama_health", side_effect=lambda
                               root, key: 200 if root == by_name
                               else real(root, key)):
            self.assertEqual(control._locate("windows", port, ""),
                             (by_name, 200, True))

    def test_nothing_on_the_port_is_asked_nothing_and_forgets_the_key(self):
        # kiln's server binds 0.0.0.0, so a free 127.0.0.1 means it is not
        # running, and Windows took 16 s to say so by asking anyway. The
        # addresses skipped forget the key all the same, or whatever takes
        # the port next would be sent it.
        port = _free_port()
        both = set(control.roots("windows", port))
        control._KEYED.update(both)
        control.server._AUTHED.update(r + "/v1" for r in both)
        with mock.patch.object(control, "processes",
                               return_value=(False, False)), \
                mock.patch.object(control.server, "get",
                                  return_value=(0, b"")) as get:
            facts = control.server_facts("windows", port, KEY)
        self.assertEqual((facts["state"], facts["shadowed"]),
                         ("stopped", False))
        self.assertEqual(get.call_count, 0)
        self.assertFalse(control._KEYED & both)
        self.assertFalse(control.server._AUTHED
                         & {r + "/v1" for r in both})

    def test_llama_server_on_the_port_is_asked_bare_only_once(self):
        # Checking for a program in the way sent llama-server itself a
        # keyless /health every poll, which a guarded one logs as an
        # invalid key: one line every 3 s with kiln tui open.
        heard = []
        port = self.serve((200, '{"status": "ok"}'), guarded=True,
                          heard=heard)
        with mock.patch.object(control, "processes",
                               return_value=(True, False)):
            for _ in range(3):
                facts = control.server_facts("windows", port, KEY)
                self.assertFalse(facts["shadowed"])
        health = [auth is not None for path, auth in heard
                  if path == "/health"]
        self.assertEqual(health, [False, True, True, True])

    def test_the_quant_that_serves_is_read_from_its_weights_file(self):
        # kiln tui's dashboard title: "Qwen4-35B-A3B Q4_K". The quant is
        # the server's own file's, by its name; "" when it does not say.
        port = self.serve((200, '{"status": "ok"}'))
        alias = control.hardware.MODELS["qwen4-35b"]["alias"]
        for model_file, quant in (
                ("Qwen4-35B-A3B-Q4_K-00001-of-00003.gguf", "Q4_K"),
                ("", ""), ("my-own.gguf", "")):
            info = {"auth": True, "alias": alias, "ctx": 65536,
                    "vision": False, "model_file": model_file}
            with self.subTest(model_file=model_file), \
                    mock.patch.object(control, "processes",
                                      return_value=(True, False)), \
                    mock.patch.object(control.server, "probe",
                                      return_value=info):
                facts = control.server_facts("linux", port, "")
                self.assertEqual((facts["state"], facts["alias"],
                                  facts["quant"]), ("ready", alias, quant))
        # Not serving: no quant either.
        with mock.patch.object(control, "processes",
                               return_value=(False, False)):
            facts = control.server_facts("linux", _free_port(), "")
        self.assertEqual((facts["state"], facts["quant"]), ("stopped", ""))

    def test_locate_reports_where_it_answered(self):
        port = self.serve((200, '{"status": "ok"}'))
        self.assertEqual(control.locate("linux", port, ""),
                         ("http://127.0.0.1:%d" % port, 200))
        self.assertEqual(control.locate("linux", _free_port(), "")[1], 0)

    def test_the_key_stays_home_from_other_programs(self):
        replies = [((200, '{"hello": 1}'), "application/json"),
                   ((404, "<html>nope</html>"), "text/html")]
        for reply, ctype in replies:
            with self.subTest(status=reply[0]):
                seen = []
                port = self.serve(reply, ctype=ctype, seen=seen)
                root = "http://127.0.0.1:%d" % port
                self.assertEqual(control.llama_health(root, KEY), 0)
                self.assertTrue(control._locate("linux", port, KEY)[2])
                self.assertTrue(seen)
                self.assertFalse(any(seen), "the key went out")

    def test_a_public_llama_server_is_never_sent_the_key(self):
        seen = []
        port = self.serve((200, '{"status": "ok"}'), seen=seen)
        root = "http://127.0.0.1:%d" % port
        self.assertEqual(control.llama_health(root, KEY), 200)
        self.assertFalse(control._locate("linux", port, KEY)[2])
        self.assertTrue(seen)
        self.assertFalse(any(seen), "the key went out")

    def test_an_older_llama_server_is_sent_the_key_only_when_it_asks(self):
        seen = []
        port = self.serve((200, '{"status": "ok"}'), guarded=True, seen=seen)
        root = "http://127.0.0.1:%d" % port
        self.assertEqual(control.llama_health(root, KEY), 200)
        # Bare first, then the same request with the key once it has
        # answered with its own kind of 401.
        self.assertEqual([a is not None for a in seen], [False, True])

    def test_a_guarded_server_is_asked_with_the_key_from_then_on(self):
        # b12608 guards /health and logs every keyless probe as an
        # invalid key, and kiln tui probes every 3 s.
        seen = []
        port = self.serve((200, '{"status": "ok"}'), guarded=True, seen=seen)
        root = "http://127.0.0.1:%d" % port
        for _ in range(3):
            self.assertEqual(control.llama_health(root, KEY), 200)
        self.assertEqual([a is not None for a in seen],
                         [False, True, True, True])

    def test_a_port_with_nothing_on_it_is_asked_bare_again(self):
        root = "http://127.0.0.1:%d" % _free_port()
        control._KEYED.add(root)
        self.assertEqual(control.llama_health(root, KEY), 0)
        self.assertNotIn(root, control._KEYED)


class Llama(http.server.BaseHTTPRequestHandler):
    """llama-server b13494 as kiln tui's poll meets it: /health answers
    without the key, the rest want it, and with named every reply says
    "Server: llama.cpp". As a stranger, it is some other program on the
    port. heard gets each request's (path, whether it carried a key).
    more_props is JSON to add to what /props says."""
    named = True
    guarded = ("/v1/models", "/props")
    stranger = False
    heard = None
    more_props = ""

    def version_string(self):
        # send_response's own Server header: a second one would go unread.
        if self.named and not self.stranger:
            return "llama.cpp"
        return super().version_string()

    def do_GET(self):
        auth = self.headers.get("Authorization")
        self.heard.append((self.path, auth is not None))
        code, body = 404, "{}"
        if self.stranger:
            code, body = 200, '{"hello": 1}'
        elif self.path in self.guarded and auth != "Bearer " + KEY:
            code, body = 401, ('{"error": {"code": 401, "message": '
                               '"Invalid API Key", '
                               '"type": "authentication_error"}}')
        elif self.path == "/health":
            code, body = 200, '{"status": "ok"}'
        elif self.path == "/v1/models":
            code, body = 200, ('{"data": [{"id": "qwen4-35b", '
                               '"owned_by": "llamacpp"}]}')
        elif self.path == "/props":
            code, body = 200, ('{"default_generation_settings": '
                               '{"n_ctx": 4096}%s}' % self.more_props)
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body.encode())

    def log_message(self, *a):
        pass


class Proxied(http.server.BaseHTTPRequestHandler):
    """A proxy, which http_proxy names. It must never be asked."""
    seen = []

    def do_GET(self):
        self.seen.append((self.path, self.headers.get("Authorization")))
        self.send_response(503)
        self.send_header("Content-Length", "0")
        self.end_headers()
    do_POST = do_GET

    def log_message(self, *a):
        pass


class Proxy(unittest.TestCase):
    def test_an_https_address_keeps_the_proxy(self):
        # `kiln opencode --url https://...` may only be reachable by one.
        from kiln.core import server
        req = server.urllib.request.Request("https://llm.example.com/v1")
        with mock.patch.object(server.urllib.request, "urlopen") as usual, \
                mock.patch.object(server, "_DIRECT") as direct:
            server.urlopen(req, timeout=1)
        usual.assert_called_once_with(req, timeout=1)
        direct.assert_not_called()

    def test_a_proxy_is_never_asked_for_this_machine(self):
        # urllib sends 127.0.0.1 to http_proxy as well: kiln could not
        # see its own server, and the proxy got the key.
        from kiln.core import server
        from kiln.features import bench
        # Closing the socket with unread request data can reset a Windows
        # connection before the client receives the HTTP response.
        received = []

        class Local(Stub):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                received.append(self.path)
                self.send_error(501)

        urls = []
        for handler in (Proxied, Local):
            httpd = start_server(handler)
            self.addCleanup(httpd.server_close)
            self.addCleanup(httpd.shutdown)
            urls.append("http://127.0.0.1:%d" % httpd.server_address[1])
        proxy, real = urls
        env = {"http_proxy": proxy, "HTTP_PROXY": proxy}
        with mock.patch.dict(os.environ, env):
            for name in ("no_proxy", "NO_PROXY"):
                os.environ.pop(name, None)
            self.assertEqual(server.get(real + "/health", KEY)[0], 200)
            with self.assertRaises(bench.Failed) as caught:
                bench._post(real + "/completion", {}, KEY)
        self.assertIn("501", str(caught.exception))
        self.assertEqual(received, ["/completion"])
        self.assertEqual(Proxied.seen, [])


class NoRefusals(unittest.TestCase):
    """Every refused request is a line in llama-server's log, "unauthorized:
    Invalid API Key", which kiln tui showed after each start as if a client
    had the wrong key. The key still goes only where llama-server has said
    it is there."""
    POLL = [("/health", False), ("/v1/models", True), ("/props", True)]

    def setUp(self):
        control._KEYED.clear()
        control.server._AUTHED.clear()
        p = mock.patch.object(control, "processes",
                              return_value=(True, False))
        p.start()
        self.addCleanup(p.stop)

    def serve(self, **attrs):
        handler = type("H", (Llama,), dict(attrs, heard=[]))
        httpd = start_server(handler)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        return handler, httpd.server_address[1]

    def poll(self, port, times=1):
        return [control.server_facts("linux", port, KEY)["state"]
                for _ in range(times)]

    def test_a_server_that_names_itself_is_never_refused(self):
        h, port = self.serve()
        self.assertEqual(self.poll(port, 3), ["ready"] * 3)
        self.assertEqual(h.heard, self.POLL * 3)

    def test_the_server_says_how_many_slots_share_its_window(self):
        # kiln slots: /props counts them, and one is what a server that
        # does not say, or says nonsense, has.
        for more, want in (("", 1), (', "total_slots": 4', 4),
                           (', "total_slots": 1', 1),
                           (', "total_slots": 0', 1),
                           (', "total_slots": "many"', 1),
                           (', "total_slots": null', 1)):
            with self.subTest(more=more):
                control._KEYED.clear()
                control.server._AUTHED.clear()
                h, port = self.serve(more_props=more)
                facts = control.server_facts("linux", port, KEY)
                self.assertEqual((facts["state"], facts["ctx"],
                                  facts["slots"]), ("ready", 4096, want))

    def test_without_its_name_the_key_waits_for_its_refusal(self):
        h, port = self.serve(named=False)
        self.assertEqual(self.poll(port, 3), ["ready"] * 3)
        self.assertEqual(h.heard, [("/health", False), ("/v1/models", False),
                                   ("/v1/models", True), ("/props", True)]
                         + self.POLL * 2)

    def test_a_guarded_health_check_costs_one_refusal(self):
        keyed = [("/health", True), ("/v1/models", True), ("/props", True)]
        for named in (True, False):
            with self.subTest(named=named):
                control._KEYED.clear()
                control.server._AUTHED.clear()
                h, port = self.serve(
                    named=named, guarded=("/health", "/v1/models", "/props"))
                self.assertEqual(self.poll(port, 3), ["ready"] * 3)
                self.assertEqual(h.heard, [("/health", False)] + keyed * 3)

    def test_whatever_takes_the_port_next_is_not_sent_the_key(self):
        for gap in (True, False):
            with self.subTest(gap=gap):
                control._KEYED.clear()
                control.server._AUTHED.clear()
                h, port = self.serve()
                self.assertEqual(self.poll(port), ["ready"])
                if gap:
                    # Stopped, and seen to be by a poll, before the
                    # other program started.
                    with mock.patch.object(control.server, "listening",
                                           return_value=False):
                        self.assertEqual(self.poll(port), ["loading"])
                h.stranger = True
                del h.heard[:]
                self.poll(port, 2)
                self.assertTrue(h.heard)
                self.assertFalse(any(k for p, k in h.heard),
                                 "the key went out")
                self.assertFalse(control.server._AUTHED)
                # Nor to a later probe of it, from the client configs.
                self.assertIsNone(control.server.probe(
                    "http://127.0.0.1:%d/v1" % port, KEY))
                self.assertFalse(any(k for p, k in h.heard),
                                 "the key went out")


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class Processes(unittest.TestCase):
    """What processes() asks the system, with the system faked: the
    Windows half is also run for real by test_windows_server.py."""

    def world(self, answers):
        calls = []

        def run(argv, timeout=20):
            calls.append(argv)
            out = answers(argv)
            return None if out is None else mock.Mock(
                returncode=0 if out else 1, stdout=out, stderr="")
        mock.patch.object(control, "run", run).start()
        self.addCleanup(mock.patch.stopall)
        return calls

    def test_unix_counts_only_the_program_itself(self):
        comm = {"1": "/usr/bin/llama-server\n", "2": "bash\n",
                "3": "/opt/homebrew/bin/cloudflared\n"}

        def answers(argv):
            if argv[0] == "ps":
                return comm[argv[-1]]
            if "8080" not in argv[-1]:
                return ""
            return "1 2\n" if "llama-server" in argv[-1] else "2 3\n"
        self.world(answers)
        self.assertEqual(control.processes("linux", 8080), (True, True))
        comm["1"] = comm["3"] = "python3\n"
        self.assertEqual(control.processes("mac", 8080), (False, False))
        self.assertEqual(control.processes("linux", 8081), (False, False))

    def test_windows_asks_powershell_only_about_a_listed_exe(self):
        # The name winget can leave it with.
        listed = '"System","4"\n"cloudflared-windows-amd64.exe","9"\n'
        calls = self.world(lambda argv: listed if argv[0] == "tasklist"
                           else "yes")
        self.assertEqual(control.processes("windows", 8080), (False, True))
        self.assertEqual([c[0] for c in calls], ["tasklist", "powershell"])
        self.assertEqual(os.path.basename(calls[1][5]), "kiln_tunnel.ps1")
        self.assertEqual(calls[1][-2:], ["-Port", "8080"])
        listed = '"llama-server.exe","8"\n'
        self.assertEqual(control.processes("windows", 8080), (True, False))
        self.assertEqual(os.path.basename(calls[-1][5]), "kiln_server.ps1")


class JobLogs(unittest.TestCase):
    """A job's log is deleted when the job ends. On Windows a server the
    job started can still hold the file open, so a log that will not go is
    kept and tried again later, rather than left behind for good."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        saved_tmp = tempfile.tempdir
        tempfile.tempdir = self.tmp.name
        self.addCleanup(setattr, tempfile, "tempdir", saved_tmp)
        saved_windows = control.WINDOWS
        self.addCleanup(setattr, control, "WINDOWS", saved_windows)
        control._undeleted_logs.clear()
        self.addCleanup(control._undeleted_logs.clear)
        # Stands in for a file that a server holds open.
        self.refusing = False
        self.locked = set()
        real_remove = os.remove

        def remove(path):
            if self.refusing or path in self.locked:
                raise PermissionError(13, "The file is in use", path)
            real_remove(path)

        os.remove = remove
        self.addCleanup(setattr, os, "remove", real_remove)

    def touch(self, name):
        path = os.path.join(self.tmp.name, name)
        open(path, "w").close()
        return path

    def finished(self, jid):
        job = control.Job(jid, "get", "t", ["get"])
        job.start([sys.executable, "-c", "print('hi')"], lambda: None)
        self.assertEqual(job.wait(20), 0)
        return job

    def test_a_log_that_will_not_delete_is_tried_again(self):
        self.refusing = True
        first = self.finished("1")
        self.assertTrue(os.path.exists(first.log_path))
        self.assertEqual(control._undeleted_logs, {first.log_path})
        self.refusing = False
        second = self.finished("2")
        self.assertFalse(os.path.exists(first.log_path))
        self.assertFalse(os.path.exists(second.log_path))
        self.assertEqual(control._undeleted_logs, set())

    def test_shutdown_tries_the_kept_logs_again(self):
        self.refusing = True
        job = self.finished("1")
        self.refusing = False
        control.Control().shutdown()
        self.assertFalse(os.path.exists(job.log_path))

    def test_windows_sweeps_logs_that_earlier_runs_left(self):
        old = self.touch("kiln-job-old.log")
        held = self.touch("kiln-job-held.log")
        other = self.touch("notes.log")
        self.locked.add(held)
        control.WINDOWS = True
        control.Control()
        self.assertFalse(os.path.exists(old))
        # Still held by something: skipped, and kept for a later try.
        self.assertTrue(os.path.exists(held))
        self.assertTrue(os.path.exists(other))
        self.assertEqual(control._undeleted_logs, {held})

    def test_unix_does_not_sweep_at_startup(self):
        # Another kiln tui may be writing its log right now.
        stale = self.touch("kiln-job-stale.log")
        control.WINDOWS = False
        control.Control()
        self.assertTrue(os.path.exists(stale))


class NextStep(unittest.TestCase):
    LLAMA = {"installed": True, "build": "1", "mtp": True}
    HAVE = [{"id": "base", "quant": "UD-Q5_K_XL"}]
    NONE = [{"id": "base", "quant": ""}]

    def step(self, plat="linux", llama=None, models=None, state="stopped"):
        n = control.next_step(plat, llama or self.LLAMA,
                              models or self.HAVE, state, {"family": "base"})
        return n and n["action"]

    def test_first_unmet_dependency_wins(self):
        self.assertEqual(self.step(llama={"installed": False, "mtp": False},
                                   models=self.NONE), "setup")
        for plat in ("windows", "linux", "fedora", "mac"):
            with self.subTest(plat=plat):
                self.assertEqual(self.step(plat, llama={"installed": True,
                                                        "mtp": False}),
                                 "update")
        self.assertEqual(self.step(models=self.NONE), "get")
        self.assertEqual(self.step(), "start")

    BOTH = [{"id": "base", "quant": "UD-Q5_K_XL", "label": "Qwen3.8-27B"},
            {"id": "9b", "quant": "Q8_0", "label": "Qwen3.8-9B distill"},
            {"id": "gemma-12b", "quant": "", "label": "Gemma 4 12B"}]

    def test_empty_weights_are_downloaded_again_and_not_started(self):
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(control.plan, "MODELS_DIR", folder):
            path = os.path.join(folder, "Qwen3.8-9B-Q5_K_M.gguf")
            open(path, "wb").close()
            rows = control.model_rows(12288, "9b")
            self.assertEqual(self.step(models=rows), "get")
            # No quant, and files to clear: a download that stopped
            # partway, which kiln tui offers to finish or delete.
            row = next(r for r in rows if r["id"] == "9b")
            self.assertEqual((row["quant"], row["disk"]["files"]),
                             ("", ["Qwen3.8-9B-Q5_K_M.gguf"]))
            with open(path, "wb") as fh:
                fh.write(b"GGUF")
            self.assertEqual(self.step(models=control.model_rows(12288, "9b")), "start")

    def test_an_empty_head_is_not_a_head(self):
        fam = control.hardware.MODELS["base"]
        heads = [h.local for h in fam["mtp_heads"].values()]
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(control.plan, "MODELS_DIR", folder):
            for name, data in (("Qwen3.8-27B-UD-Q5_K_XL.gguf", b"x"),
                               (heads[0], b""), (heads[1], b"x")):
                with open(os.path.join(folder, name), "wb") as fh:
                    fh.write(data)
            self.assertEqual(os.path.basename(control.plan.on_disk("base")[1]),
                             heads[1])
            self.assertFalse(control._exists(heads[0]))

    def test_the_users_default_is_the_model_to_start(self):
        def start(default):
            n = control.next_step("linux", self.LLAMA, self.BOTH, "stopped",
                                  {"family": "base"}, default=default)
            return n["variant"], n["text"]
        self.assertEqual(start(""), ("base", "Start Qwen3.8-27B"))
        self.assertEqual(start("9b"), ("9b", "Start Qwen3.8-9B distill"))
        # Not downloaded, or not a model this kiln knows: as with none.
        self.assertEqual(start("gemma-12b")[0], "base")
        self.assertEqual(start("some-future-model")[0], "base")

    def test_first_on_disk_follows_the_default_only_onto_the_disk(self):
        self.assertEqual(control.first_on_disk(self.BOTH), "base")
        self.assertEqual(control.first_on_disk(self.BOTH, "9b"), "9b")
        self.assertEqual(control.first_on_disk(self.BOTH, "gemma-12b"),
                         "base")
        self.assertEqual(control.first_on_disk(self.NONE, "base"), "")

    def test_the_default_is_saved_through_control_and_not_any_name(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
                control.config, "PATH", os.path.join(tmp, "config.json")):
            ctl = control.Control()
            ctl.set_default("9b")
            self.assertEqual(control.config.default_model(), "9b")
            with self.assertRaises(ValueError):
                ctl.set_default("nosuchmodel")
            self.assertEqual(control.config.default_model(), "9b")
            ctl.set_default("")
            self.assertEqual(control.config.default_model(), "")

    def test_a_model_on_disk_too_new_for_llama_cpp_suggests_update(self):
        old = [{"id": "qwen4-35b", "quant": "Q4_K", "min_build": 13005,
                "label": "Qwen4-35B-A3B"}]
        for plat in ("windows", "linux", "fedora", "mac"):
            with self.subTest(plat=plat):
                n = control.next_step(plat, {"installed": True, "build": "11355",
                                             "mtp": True}, old, "stopped", None)
                self.assertEqual(n["action"], "update")
                self.assertIn("Qwen4-35B-A3B needs b13005", n["text"])

    def test_a_ready_server_suggests_cursor_until_it_is_set_up(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        record = os.path.join(tmp.name, "cursor.json")
        # Only Cursor is here, as client_facts() reads it.
        env = {"XDG_CONFIG_HOME": tmp.name,
               "PI_CODING_AGENT_DIR": os.path.join(tmp.name, "pi")}

        def step():
            n = control.next_step("linux", self.LLAMA, self.HAVE, "ready",
                                  None, control.client_facts(CURSOR_HERE))
            return n and n["action"]
        with mock.patch.dict(os.environ, env), \
                mock.patch("shutil.which", lambda name: None), \
                mock.patch.object(cursor, "PENDING",
                                  os.path.join(tmp.name, "pending.json")), \
                mock.patch.object(cursor, "RECORD", record):
            self.assertEqual(step(), "cursor")
            open(record, "w").close()
            self.assertIsNone(step())

    def test_start_names_a_variant_on_disk(self):
        n = control.next_step("windows", self.LLAMA,
                              [{"id": "base", "quant": ""},
                               {"id": "9b", "quant": "Q8_0"}], "stopped", None)
        self.assertEqual(n["variant"], "9b")

    def test_start_names_the_model_not_a_client(self):
        n = control.next_step("linux", self.LLAMA,
                              [{"id": "base", "quant": "UD-Q5_K_XL",
                                "label": "Qwen3.8-27B"}], "stopped", None)
        self.assertEqual(n["text"], "Start Qwen3.8-27B")

    @staticmethod
    def clients(**wired):
        return {cid: {"label": cid, "key": cid[0], "here": True,
                      "wired": wired.get(cid, False), "starts_on": "",
                      "needs_tunnel": cid == "cursor"}
                for cid in CLIENTS}

    def test_a_ready_server_walks_the_tools_found_here(self):
        def step(clients):
            n = control.next_step("linux", self.LLAMA, self.HAVE, "ready",
                                  None, clients)
            return n and n["action"]
        self.assertEqual(step(self.clients()), "opencode")
        self.assertEqual(step(self.clients(opencode=True)), "pi")
        self.assertEqual(step(self.clients(opencode=True, pi=True)), "cursor")
        self.assertIsNone(step(self.clients(opencode=True, pi=True,
                                            cursor=True)))
        # A tool that is not on this machine is never suggested.
        only_cursor = self.clients()
        only_cursor["opencode"]["here"] = only_cursor["pi"]["here"] = False
        self.assertEqual(step(only_cursor), "cursor")
        # With the tunnel turned off there is nothing to connect it to.
        self.assertIsNone(control.next_step(
            "linux", self.LLAMA, self.HAVE, "ready", None, only_cursor,
            tunnel=False))
        nothing = {cid: dict(c, here=False)
                   for cid, c in self.clients().items()}
        self.assertIsNone(step(nothing))
        # A Cursor connect queued behind an open Cursor is unfinished
        # business, ahead of anything else.
        waiting = self.clients(cursor=True)
        waiting["cursor"]["waiting"] = True
        n = control.next_step("linux", self.LLAMA, self.HAVE, "ready",
                              None, waiting)
        self.assertEqual(n["action"], "cursor")
        self.assertIn("quit it", n["text"])

    def test_a_refused_tunnel_offers_a_restart_if_cursor_is_around(self):
        models = [{"id": "base", "quant": "UD-Q5_K_XL",
                   "alias": "qwen3.8-27b", "label": "Qwen3.8-27B"},
                  {"id": "ablit", "quant": "UD-Q5_K_XL",
                   "alias": "qwen3.8-27b-abliterated", "label": "Q abl"}]
        why = "Cloudflare refused a new quick tunnel (HTTP 429)."
        c = self.clients(opencode=True, pi=True, cursor=True)
        n = control.next_step("linux", self.LLAMA, models, "ready", None, c,
                              why, "qwen3.8-27b-abliterated")
        self.assertEqual((n["action"], n["variant"]), ("start", "ablit"))
        self.assertIn("tunnel", n["text"])
        # No Cursor here: the tunnel is nobody's business.
        c["cursor"]["here"] = c["cursor"]["wired"] = False
        self.assertIsNone(control.next_step("linux", self.LLAMA, models,
                                            "ready", None, c, why,
                                            "qwen3.8-27b-abliterated"))

    def test_cursor_waiting_reads_the_queued_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            pending = os.path.join(tmp, "cursor-pending.json")
            with mock.patch.object(cursor, "PENDING", pending):
                self.assertFalse(cursor.waiting())
                for op, want in (("connect", True), ("disconnect", False)):
                    with open(pending, "w") as fh:
                        fh.write('{"op": "%s"}' % op)
                    self.assertEqual(cursor.waiting(), want, op)


class SlowFacts(unittest.TestCase):
    def test_a_read_invalidated_midway_is_read_again(self):
        # A llama.cpp upgrade finishing while the board read the build
        # left the old build cached for SLOW_TTL.
        ctl = control.Control()
        reads = []

        def slow_facts(plat):
            reads.append(plat)
            if len(reads) == 1:
                ctl.invalidate()        # the upgrade ends mid-read
            return {"read": len(reads), "machine": {"vram_mib": 1}}
        with mock.patch.object(control, "slow_facts", slow_facts):
            self.assertEqual(ctl.slow()["read"], 1)
            self.assertEqual(ctl.slow()["read"], 2)
            self.assertEqual(ctl.slow()["read"], 2)     # cached now

    def test_a_gpu_that_did_not_answer_once_is_not_no_gpu_for_minutes(self):
        ctl = control.Control()
        cards = [0, 32607]
        asked = []

        def slow_facts(plat):
            return {"machine": {"vram_mib": cards.pop(0)}}

        def detect():
            asked.append(1)
            return (0 if len(asked) == 1 else 32607), "a card", "nvidia"
        with mock.patch.object(control, "slow_facts", slow_facts), \
                mock.patch.object(control.hardware, "detect_gpu", detect), \
                mock.patch("shutil.which", lambda name: "/x/" + name):
            self.assertEqual(ctl.slow()["machine"]["vram_mib"], 0)
            # Still no answer: only the GPU was asked, nothing re-read.
            self.assertEqual(ctl.slow()["machine"]["vram_mib"], 0)
            self.assertEqual(len(cards), 1)
            self.assertEqual(ctl.slow()["machine"]["vram_mib"], 32607)
            self.assertEqual(ctl.slow()["machine"]["vram_mib"], 32607)
            self.assertEqual(len(asked), 2)

    def test_a_machine_with_no_gpu_is_read_once(self):
        ctl = control.Control()
        with mock.patch.object(control, "slow_facts",
                               lambda plat: {"machine": {"vram_mib": 0}}), \
                mock.patch.object(control.hardware, "detect_gpu", self.fail), \
                mock.patch("shutil.which", lambda name: None):
            for _ in range(2):
                self.assertEqual(ctl.slow()["machine"]["vram_mib"], 0)


class Clients(unittest.TestCase):
    def setUp(self):
        # status() asks the real port, 8080, where the user's own server
        # may be running: a test must not send it requests or read its
        # state. Nothing listens, as on a machine that is not serving.
        p = mock.patch.object(control.server, "listening",
                              return_value=False)
        p.start()
        self.addCleanup(p.stop)

    def test_status_reads_end_to_end(self):
        # Every helper status() calls, run for real once: a shadowed or
        # renamed helper fails here, not as a TUI that never gets past
        # "Reading this machine...".
        with mock.patch.dict(os.environ, {"KILN_NO_UPDATE_CHECK": "1"}):
            s = control.Control().status()
        for k in ("clients", "next", "server", "models", "llama",
                  "switches", "hidden_keys"):
            self.assertIn(k, s)
        # No .kiln/config.json in a checkout: every feature is as it
        # starts, which is on for all but the judge.
        self.assertEqual(list(s["clients"]), list(CLIENTS))
        self.assertEqual(
            s["switches"],
            dict((f.name, f.default_on) for f in features.known()))
        self.assertIs(s["switches"]["judge"], False)
        self.assertEqual(s["hidden_keys"], [])

    def test_status_says_the_users_default_model(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(control.config, "PATH",
                                  os.path.join(tmp, "config.json")), \
                mock.patch.dict(os.environ, {"KILN_NO_UPDATE_CHECK": "1"}):
            ctl = control.Control()
            self.assertEqual(ctl.status()["default_model"], "")
            ctl.set_default("gemma-12b")
            self.assertEqual(ctl.status()["default_model"], "gemma-12b")
            # A name from a newer kiln is not offered as a row to mark.
            control.config.set_default_model("some-future-model")
            self.assertEqual(ctl.status()["default_model"], "")

    def test_status_says_the_slots_the_next_start_opens(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(control.config, "PATH",
                                  os.path.join(tmp, "config.json")), \
                mock.patch.dict(os.environ, {"KILN_NO_UPDATE_CHECK": "1"}):
            ctl = control.Control()
            self.assertEqual(ctl.status()["slots"], 1)
            # The pin at the top of this file is one start's; without
            # it, what kiln slots saved.
            control.config.set_slots(4)
            self.assertEqual(ctl.status()["slots"], 1)
            del os.environ["KILN_SLOTS"]
            self.assertEqual(ctl.status()["slots"], 4)

    def test_each_tool_is_read_from_its_own_config(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            pi_dir = os.path.join(tmp, "pi")
            env = {"XDG_CONFIG_HOME": tmp, "PI_CODING_AGENT_DIR": pi_dir}
            with mock.patch.dict(os.environ, env), \
                    mock.patch("shutil.which", lambda name: None), \
                    mock.patch.object(cursor, "RECORD",
                                      os.path.join(tmp, "cursor.json")):
                c = control.client_facts(CURSOR_HERE)
                self.assertEqual({k: (v["here"], v["wired"])
                                  for k, v in c.items()},
                                 {"opencode": (False, False),
                                  "pi": (False, False),
                                  "cursor": (True, False)})
                os.makedirs(os.path.join(tmp, "opencode"))
                with open(os.path.join(tmp, "opencode", "opencode.json"),
                          "w") as fh:
                    json.dump({"model": "kiln/qwen3.8-27b",
                               "provider": {"kiln": {}}}, fh)
                os.makedirs(pi_dir)
                with open(os.path.join(pi_dir, "models.json"), "w") as fh:
                    json.dump({"providers": {"kiln": {}}}, fh)
                with open(os.path.join(pi_dir, "settings.json"), "w") as fh:
                    json.dump({"defaultProvider": "kiln",
                               "defaultModel": "inkling-2-mini"}, fh)
                open(cursor.RECORD, "w").close()
                c = control.client_facts(CURSOR_HERE)
                self.assertEqual(c["opencode"]["starts_on"],
                                 "kiln/qwen3.8-27b")
                self.assertEqual(c["pi"]["starts_on"], "kiln/inkling-2-mini")
                self.assertTrue(all(v["here"] and v["wired"]
                                    for v in c.values()))

    def test_a_broken_config_reads_as_not_connected(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "opencode"))
            with open(os.path.join(tmp, "opencode", "opencode.json"),
                      "w") as fh:
                fh.write("{ not json")
            with mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": tmp}):
                c = control.client_facts()
            self.assertTrue(c["opencode"]["here"])
            self.assertFalse(c["opencode"]["wired"])


class Output(unittest.TestCase):
    def job(self):
        return control.Job("1", "get", "t", ["get"])

    def test_crlf_ansi_and_control_bytes(self):
        j = self.job()
        j._append("\x1b[92mok\x1b[0m\r\nnext\x07 line\r\n", final=True)
        self.assertEqual(j.view(0)["text"], "ok\nnext line\n")

    def test_pieces_split_across_reads(self):
        j = self.job()
        j._append("one\r")          # the LF may still be coming
        j._append("\ntwo \x1b[9")   # half an escape
        j._append("2mgreen\x1b[0m\n")
        self.assertEqual(j.view(0)["text"], "one\ntwo green\n")

    def test_progress_bars_keep_their_carriage_returns(self):
        j = self.job()
        j._append(" 10%\r 20%\r", final=True)
        self.assertEqual(j.view(0)["text"], " 10%\r 20%\r")

    def test_offsets_survive_trimming(self):
        j = self.job()
        j.MAX_TEXT = 10
        j._append("0123456789", final=True)
        first = j.view(0)
        self.assertEqual(first["offset"], 10)
        j._append("abcde", final=True)
        later = j.view(first["offset"])
        self.assertEqual(later["text"], "abcde")
        self.assertFalse(later["truncated"])
        # A reader that fell behind the trim is told so.
        stale = j.view(0)
        self.assertTrue(stale["truncated"])
        self.assertEqual(stale["text"], "56789abcde")


class Unlucky(unittest.TestCase):
    def test_a_job_that_cannot_open_its_log_ends(self):
        ctl = control.Control()
        with mock.patch.object(control.tempfile, "mkstemp",
                               side_effect=FileNotFoundError(2, "No such folder")):
            job = ctl.spawn("get", "t", ["get"])
        self.assertEqual(job.code, 127)
        self.assertIn("could not run kiln", job._text)
        self.assertIsNone(ctl.blocking("stopped"))

    def test_nested_brackets_are_not_json(self):
        self.assertIsNone(control.server.parse_json(b"[" * 100000))

    def test_a_short_key_is_not_shown_and_the_disk_is_the_models_one(self):
        slow = {"machine": {"vram_mib": 0}, "recommend": None,
                "llama": {"installed": False}}
        asked = []
        with tempfile.TemporaryDirectory() as models, \
                mock.patch.object(control.Control, "slow", lambda self: slow), \
                mock.patch.object(control, "server_facts", lambda *a: {"state": "stopped"}), \
                mock.patch.object(control, "client_facts", lambda *a: {}), \
                mock.patch.object(control, "next_step", lambda *a: ""), \
                mock.patch.object(control.plan, "MODELS_DIR", models), \
                mock.patch.object(control.hardware, "detect_free_disk_mib",
                                  lambda path: asked.append(path) or 2048):
            ctl = control.Control()
            shown = {}
            for key in ("", "abcdefghij", "k" * 15, "abcdefghijklmnop"):
                with mock.patch.object(control.server, "read_key", lambda: key):
                    out = ctl.status()
                shown[key] = out["key"]["masked"]
                self.assertEqual(out["disk_free_gb"], 2)
        self.assertEqual(shown, {"": "", "abcdefghij": "********", "k" * 15: "********",
                                 "abcdefghijklmnop": "abcdef\u2026mnop"})
        self.assertEqual(set(asked), {models})


class Jobs(unittest.TestCase):
    def test_output_exit_code_and_environment(self):
        done = threading.Event()
        job = control.Job("1", "start", "t", ["start", "base"])
        job.start([sys.executable, "-c",
                   "import os, sys; print('hello');"
                   " print(os.environ.get('KILN_NO_TUNNEL'),"
                   " os.environ['NO_COLOR']);"
                   " print('err', file=sys.stderr); sys.exit(3)"],
                  done.set, {"KILN_NO_TUNNEL": "1"})
        self.assertEqual(job.wait(20), 3)
        # wait returns once the exit code is in, which can be just before
        # the callback has run.
        self.assertTrue(done.wait(20))
        text = job.view(0)["text"]
        # The command line shown says what the scripts were given.
        self.assertIn("$ KILN_NO_TUNNEL=1 kiln start base", text)
        self.assertIn("hello\n", text)
        self.assertIn("1 1\n", text)
        self.assertIn("err\n", text)
        self.assertFalse(os.path.exists(job.log_path))

    def test_cancel(self):
        job = control.Job("1", "get", "t", ["get"])
        job.start([sys.executable, "-c", "import time; time.sleep(60)"],
                  lambda: None)
        time.sleep(0.5)
        job.cancel()
        self.assertIsNotNone(job.wait(20))
        self.assertTrue(job.cancelled)
        self.assertNotEqual(job.code, 0)

    def finish(self, script, poll=control.JOB_POLL, tail=control.JOB_TAIL):
        """A finished job that ran this Python."""
        job = control.Job("1", "get", "t", ["get"])
        with mock.patch.multiple(control, JOB_POLL=poll, JOB_TAIL=tail):
            job.start([sys.executable, "-c", script], lambda: None)
            self.assertIsNotNone(job.wait(20))
        return job

    def test_the_exit_ends_the_wait_for_output(self):
        # A quiet job is waited on, not slept through: with an hour
        # between looks at its log, its end is still seen at once.
        job = self.finish("import time; time.sleep(0.5); print('last')",
                          poll=3600)
        self.assertEqual(job.code, 0)
        self.assertTrue(job.view(0)["text"].endswith("last\n"))

    def test_the_last_output_is_whole(self):
        # More than one read, then a last line with no newline, a
        # progress bar, and an escape sequence that never ended.
        job = self.finish(
            "import sys, time; w = sys.stdout.buffer; time.sleep(0.3);"
            " w.write(b'x' * 200000 + b'\\n 10%\\r 20%\\r\\x1b[9');"
            " w.flush(); time.sleep(0.4);"
            " w.write(b'2mgreen\\x1b[0m \\xc3\\xa9nd\\x1b[3'); w.flush()")
        text = job.view(0)["text"]
        self.assertIn("x" * 200000 + "\n 10%\r 20%\rgreen \u00e9nd", text)
        self.assertNotIn("\x1b[9", text)

    CHILD = ("import subprocess, sys; subprocess.Popen([sys.executable, '-c',"
             " %r]); print('parent', flush=True)")

    @unittest.skipIf(control.WINDOWS, "Windows has no process group to ask")
    def test_what_a_child_prints_just_after_the_exit_is_kept(self):
        # The parent goes first. Its child holds the group until it has
        # printed, however slowly this machine starts it.
        job = self.finish(self.CHILD % "import time; time.sleep(0.3);"
                          " print('late')", tail=20)
        self.assertIn("late\n", job.view(0)["text"])

    def test_a_child_that_lives_on_does_not_hold_the_job(self):
        # As the server a start leaves: it has the job's output open.
        # It ends by itself, so nothing outlives the test for long.
        began = time.monotonic()
        job = self.finish(self.CHILD % "import time; time.sleep(8)")
        self.assertEqual(job.code, 0)
        self.assertLess(time.monotonic() - began, 7)
        self.assertIn("parent\n", job.view(0)["text"])
        # On Windows the child holds the log open until it goes.
        end = time.monotonic() + 30
        while os.path.exists(job.log_path) and time.monotonic() < end:
            time.sleep(0.2)
            control.remove_logs()
        self.assertFalse(os.path.exists(job.log_path))

    def test_listeners_hear_the_end_once_after_on_finish(self):
        heard, done = [], threading.Event()
        job = control.Job("1", "get", "t", ["get"])
        job.when_finished(lambda: (heard.append(job.code), done.set()))
        job.start([sys.executable, "-c", "raise SystemExit(4)"],
                  lambda: heard.append("on_finish"))
        self.assertTrue(done.wait(20))
        self.assertEqual(heard, ["on_finish", 4])
        # Over already: told at once.
        job.when_finished(lambda: heard.append("late"))
        self.assertEqual(heard, ["on_finish", 4, "late"])


class Serialising(unittest.TestCase):
    def setUp(self):
        self.ctl = control.Control()
        self.ctl.command = lambda args: [sys.executable, "-c",
                                         "import time; print('ready'); time.sleep(30)"]

    def wait_for_log(self, job):
        # Shutdown unlinks the log on Unix. Wait until the reader has
        # opened it, or the reader thread can die before it starts.
        end = time.monotonic() + 10
        while "ready" not in job.view(0)["text"]:
            if time.monotonic() > end:
                self.fail("job did not publish its first line")
            time.sleep(0.01)

    def tearDown(self):
        # Waited for, so each job finishes and deletes its log here rather
        # than after the test process has gone. One that outlives its
        # cancel would hold the log open past the run: fail it here, by
        # name, not as a locked file at the end.
        for job in list(self.ctl.jobs.values()):
            job.cancel()
            self.assertIsNotNone(job.wait(20),
                                 "%s still runs after cancel" % job.title)

    def test_one_job_at_a_time_but_stop_always_runs(self):
        first = self.ctl.run({"action": "opencode"})
        with self.assertRaises(control.Busy) as caught:
            self.ctl.run({"action": "setup"})
        self.assertIs(caught.exception.job, first)
        self.ctl.run({"action": "stop"})

    def test_a_key_is_not_kept_waiting_for_the_server(self):
        # Asking a loading server takes up to 2 s, on kiln tui's own
        # thread. The state the last status() read is used instead.
        def state(name):
            with mock.patch.object(self.ctl, "slow", lambda: {
                    "recommend": None, "machine": {"vram_mib": 0},
                    "llama": {"installed": True, "build": "", "mtp": True}}), \
                    mock.patch.object(control, "client_facts",
                                      lambda slow=None, settings=None: {}), \
                    mock.patch.object(control, "server_facts",
                                      lambda *a: {"state": name}):
                return self.ctl.status()
        state("stopped")
        with mock.patch.object(self.ctl, "server", self.fail):
            start = self.ctl.run({"action": "start", "variant": "base"})
            with self.assertRaises(control.Busy) as caught:
                self.ctl.run({"action": "opencode"})
            self.assertIs(caught.exception.job, start)
            self.assertTrue(state("loading")["busy"])
            self.assertIsNone(state("ready")["busy"])
            self.ctl.run({"action": "opencode"})
            # What was read before a stop does not outlive it.
            self.ctl.run({"action": "stop"})
            self.assertNotEqual(self.ctl._state, "ready")

    def test_a_read_from_before_the_start_does_not_say_ready(self):
        def server_facts(*a):
            self.ctl.spawn("start", "s", ["start", "base"])
            return {"state": "ready"}
        with mock.patch.object(self.ctl, "slow", lambda: {
                "recommend": None, "machine": {"vram_mib": 0},
                "llama": {"installed": True, "build": "", "mtp": True}}), \
                mock.patch.object(control, "client_facts",
                                  lambda slow=None, settings=None: {}), \
                mock.patch.object(control, "server_facts", server_facts):
            self.ctl.status()
        with mock.patch.object(self.ctl, "server",
                               lambda: {"state": "loading"}):
            self.assertIsNotNone(self.ctl.blocking())

    def test_update_runs_on_every_platform(self):
        for plat in ("linux", "fedora", "mac", "windows"):
            with self.subTest(plat=plat):
                self.ctl.plat = plat
                job = self.ctl.run({"action": "update"})
                self.assertEqual(job.args, ["update"])
                self.assertEqual(job.title, "Upgrade llama.cpp")
                job.cancel()
                self.assertIsNotNone(job.wait(20))

    def test_shutdown_cancels_all_but_a_start(self):
        other = self.ctl.run({"action": "opencode"})
        start = self.ctl.spawn("start", "s", ["start", "base"])
        # A switch stopped halfway would leave no model serving.
        switch = self.ctl.spawn("switch", "w", ["switch", "9b"])
        for job in (start, other, switch):
            self.wait_for_log(job)
        gone = self.ctl.shutdown()
        self.assertEqual(len(gone), 1)
        self.assertFalse(start.cancelled)
        self.assertFalse(switch.cancelled)

    def test_shutdown_takes_every_log_with_it(self):
        # A start job keeps running, and its log holds the API key.
        start = self.ctl.spawn("start", "s", ["start", "base"])
        other = self.ctl.spawn("opencode", "o", ["opencode"])
        self.wait_for_log(start)
        self.wait_for_log(other)
        self.ctl.shutdown()
        self.assertTrue(start.running)
        if not control.WINDOWS:
            self.assertFalse(os.path.exists(start.log_path))
        other.wait(20)
        self.assertFalse(os.path.exists(other.log_path))



class ModelRows(unittest.TestCase):
    """The TUI's per-model row says what `kiln get <family>` would fetch."""

    def rows(self, vram):
        with mock.patch.object(control.plan, "on_disk", return_value=None), \
                mock.patch.object(control, "_exists", return_value=False):
            return {r["id"]: r for r in control.model_rows(vram, "base")}

    def test_a_short_window_is_offered_and_flagged(self):
        # 24 GB off CUDA: kiln get inkling-mini fetches IQ4_NL for about
        # 48K, under the bar. The row must say so, not "does not fit".
        self.addCleanup(control.hardware.set_backend, True)
        control.hardware.set_backend(False)
        get = self.rows(24564)["inkling-mini"]["get"]
        self.assertEqual(get["quant"], "IQ4_NL")
        self.assertLess(get["ctx"], 98304)
        self.assertTrue(get["below_min"])

    def test_a_row_names_its_draft_model(self):
        # Muse Glimmer's is a DFlash drafter, in the slot for an MTP head.
        rows = self.rows(32607)
        self.assertEqual((rows["glimmer-30b"]["draft"],
                          rows["glimmer-30b"]["draft_noun"]),
                         ("DFlash", "DFlash drafter"))
        self.assertTrue(rows["glimmer-30b"]["mtp"])
        get = rows["glimmer-30b"]["get"]
        self.assertEqual((get["quant"], get["ctx"], get["gb"]),
                         ("Q4_K", 983040, 19.2))
        for fid, row in rows.items():
            if fid != "glimmer-30b":
                self.assertEqual((row["draft"], row["draft_noun"]),
                                 ("MTP", "MTP head"), fid)

    def test_a_comfortable_fit_is_not_flagged(self):
        for vram, ctx in ((24564, 106496), (32607, 262144)):
            get = self.rows(vram)["inkling-mini"]["get"]
            self.assertEqual((get["quant"], get["ctx"]), ("IQ4_NL", ctx))
            self.assertFalse(get["below_min"])
            self.assertFalse(get["below_quality"])

    def test_nothing_that_loads_stays_none(self):
        self.assertIsNone(self.rows(12288)["inkling-mini"]["get"])

    def test_qwen4_row_offers_32_gb_and_flags_24(self):
        get = self.rows(32607)["qwen4-35b"]["get"]
        self.assertEqual((get["quant"], get["ctx"]), ("Q4_K", 233472))
        self.assertFalse(get["below_min"])
        get = self.rows(24564)["qwen4-35b"]["get"]
        self.assertEqual((get["quant"], get["ctx"]), ("Q4_K", 24576))
        self.assertTrue(get["below_min"])
        self.assertIsNone(self.rows(16384)["qwen4-35b"]["get"])

    def order(self, vram):
        with mock.patch.object(control.plan, "on_disk", return_value=None), \
                mock.patch.object(control, "_exists", return_value=False):
            rows = control.model_rows(vram, "base")
        return [(r["id"], r["fits"]) for r in control.ranked(rows)]

    SMARTEST_FIRST = [
        "glimmer-30b", "qwen4-35b", "qwen4-35b-ablit", "inkling-mini",
        "inkling-mini-ablit", "base", "ablit", "gemma-31b", "gemma-26b",
        "gemma-12b", "gemma-e4b", "9b", "4b"]

    def test_a_card_that_runs_them_all_lists_the_smartest_first(self):
        # 32 GB. An abliterated build under its model, and the two
        # distills nobody has rated after the rated ones.
        self.assertEqual(self.order(32607),
                         [(fid, "yes") for fid in self.SMARTEST_FIRST])

    def test_what_a_card_runs_well_comes_before_what_it_scores(self):
        # 24 GB: Qwen4 outscores all but one, and has a 24K window
        # here. It goes under everything the card runs properly.
        self.assertEqual(self.order(24564), [
            ("glimmer-30b", "yes"), ("inkling-mini", "yes"),
            ("inkling-mini-ablit", "yes"), ("base", "yes"), ("ablit", "yes"),
            ("gemma-26b", "yes"), ("gemma-12b", "yes"), ("gemma-e4b", "yes"),
            ("9b", "yes"), ("4b", "yes"),
            ("qwen4-35b", "tight"), ("gemma-31b", "tight"),
            ("qwen4-35b-ablit", "no")])

    def test_a_small_card_starts_with_what_it_runs(self):
        order = self.order(8192)
        self.assertEqual(order[:3], [("gemma-e4b", "yes"),
                                     ("gemma-12b", "tight"), ("4b", "tight")])
        self.assertEqual({how for _, how in order[3:]}, {"no"})
        self.assertEqual(order[3][0], "glimmer-30b")

    def test_with_no_gpu_read_the_order_is_the_scores_alone(self):
        self.assertEqual(self.order(0),
                         [(fid, "unknown") for fid in self.SMARTEST_FIRST])

    def test_the_fit_is_the_cards_best_plan_for_the_family(self):
        ok = {"below_min": False, "below_quality": False}
        self.assertEqual(control.fits(ok, 32607), "yes")
        self.assertEqual(control.fits(dict(ok, below_min=True), 24564),
                         "tight")
        self.assertEqual(control.fits(dict(ok, below_quality=True), 16384),
                         "tight")
        self.assertEqual(control.fits(None, 16384), "no")
        # No plan, and a quant on disk that opens a window all the same.
        self.assertEqual(control.fits(None, 16384, 8192), "tight")
        self.assertEqual(control.fits(None, 0), "unknown")
        self.assertEqual(control.fits(ok, 0), "unknown")

    def test_ranking_keeps_every_row_and_leaves_the_list_it_was_given(self):
        rows = [{"id": "ablit", "uncensored": True, "progress_index": 298,
                 "fits": "yes"},
                {"id": "other", "progress_index": 298, "fits": "yes"},
                {"id": "base", "progress_index": 298, "fits": "yes"},
                {"id": "new"}]
        before = [r["id"] for r in rows]
        # Two models with one score: the abliterated build stays under
        # its own. A row with nothing said about it is kept, last.
        self.assertEqual([r["id"] for r in control.ranked(rows)],
                         ["other", "base", "ablit", "new"])
        self.assertEqual([r["id"] for r in rows], before)

    def test_benchmark_lists_complete_quants_and_starts_the_requested_one(self):
        fam = control.hardware.MODELS["qwen4-35b"]
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(control.plan, "MODELS_DIR", tmp):
            for quant in ("Q4_K", "Q8_0"):
                for name in control.hardware.weights_files(fam, quant):
                    with open(os.path.join(tmp, name), "wb") as fh:
                        fh.write(b"x")
            row = next(m for m in control.model_rows(32607, "base")
                       if m["id"] == "qwen4-35b")
            self.assertEqual([q["quant"] for q in row["quant_options"]], ["Q8_0", "Q4_K"])
            req = {"action": "start", "variant": row["id"], "quant": "Q4_K"}
            self.assertEqual(control.build_args(req)[1], {"QUANT": "Q4_K"})
            with self.assertRaises(ValueError):
                control.build_args(dict(req, quant="unlisted"))

    def test_each_model_says_the_slots_its_window_has_room_for(self):
        # kiln slots: a row has the slots the next start opens for it,
        # and what kiln suggests for its window.
        fam = control.hardware.MODELS["qwen4-35b"]
        nbytes = dict(fam["quants"])["Q4_K"]
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(control.plan, "MODELS_DIR", tmp), \
                mock.patch.object(control.config, "PATH",
                                  os.path.join(tmp, "config.json")), \
                mock.patch.object(control.hardware, "weights_bytes",
                                  lambda path, disk=None: nbytes), \
                mock.patch.dict(os.environ):
            del os.environ["KILN_SLOTS"]
            for name in control.hardware.weights_files(fam, "Q4_K"):
                with open(os.path.join(tmp, name), "wb") as fh:
                    fh.write(b"x")

            def rows():
                got = dict((m["id"], m) for m in control.model_rows(32607, "base"))
                return got["qwen4-35b"], got["gemma-12b"]
            row, absent = rows()
            whole = row["ctx"]
            self.assertEqual((row["slots"], row["slots_suggested"]), (1, 4))
            self.assertEqual((absent["slots"], absent["slots_suggested"]), (1, 1))
            control.config.set_slots(2)
            row, _ = rows()
            self.assertEqual((row["slots"], row["slots_suggested"]), (2, 4))
            self.assertLess(row["ctx"], whole)
            self.assertEqual(row["quant_options"][0]["slots"], 2)
            control.config.set_slots(8)
            row, absent = rows()
            self.assertEqual((row["slots"], row["slots_suggested"]), (4, 4))
            self.assertEqual(absent["slots"], 1)

    def test_what_delete_would_remove_is_listed_with_its_size(self):
        base = "Qwen3.8-27B-UD-Q5_K_XL.gguf"
        ablit = "Huihui-Qwen3.8-27B-abliterated-UD-Q5_K_XL.gguf"
        head = "mtp-Qwen3.8-27B-Q8_0.gguf"
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(control.plan, "MODELS_DIR", tmp):
            for name, size in ((base, 1500000000), (ablit, 1), (head, 1)):
                with open(os.path.join(tmp, name), "wb") as fh:
                    fh.truncate(size)
            self.assertEqual(control.removable("base"), {
                "files": [base], "gb": 1.5, "linked": False,
                "kept": [(head, "Qwen3.8-27B abliterated")]})
            self.assertIsNone(control.removable("gemma-12b"))
            # A hard link frees nothing while its other name remains.
            os.link(os.path.join(tmp, base), os.path.join(tmp, "elsewhere"))
            self.assertTrue(control.removable("base")["linked"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
