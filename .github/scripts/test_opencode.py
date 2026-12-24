#!/usr/bin/env python3
"""Tests for kiln/features/opencode.py, the `kiln opencode` backend, and
the shared code it runs on: kiln/core/{server,plan,platform}.py and
kiln/features/client_config.py.

It edits a config file other tools depend on, so the failure modes are
the part worth pinning: never overwrite a file it cannot parse, never
write a reference to a key file that does not exist, never mistake
another service on the port for llama-server.

Hermetic: every path it touches is under a temporary directory, the GPU
probe is stubbed, and the port it probes is one nothing listens on.
"""
import hermetic  # noqa: F401  (first: moves this to a private copy)
import contextlib
import io
import json
import ntpath
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler
from unittest import mock

from http_fixture import start_server

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True
# One slot, whatever `kiln slots` saved in this checkout: the windows
# these tests expect are a whole one (config.slots).
os.environ["KILN_SLOTS"] = "1"
from kiln.core import plan, platform, server, util  # noqa: E402
from kiln.features import client_config  # noqa: E402
from kiln.features import opencode  # noqa: E402

KEY = "0123456789abcdef0123456789abcdef"


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@contextlib.contextmanager
def serve(handler):
    srv = start_server(handler)
    try:
        yield "http://127.0.0.1:%d/v1" % srv.server_address[1]
    finally:
        srv.shutdown()
        srv.server_close()


class FakeLlama(BaseHTTPRequestHandler):
    """llama-server started with --api-key-file: /health and /v1/models
    answer without a key, and /props wants one. When a test sets seen to a
    list, every request's (path, Authorization) is appended to it."""
    alias = "qwen3.8-27b"
    n_ctx = 212992
    guarded = ("/props",)
    seen = None
    model_path = None       # /props has no model_path unless a test sets it
    named = False           # True: says "Server: llama.cpp", as b13494 does

    def log_message(self, *a):
        pass

    def version_string(self):
        # send_response's own Server header: a second one would go unread.
        return "llama.cpp" if self.named else super().version_string()

    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        auth = self.headers.get("Authorization")
        if self.seen is not None:
            self.seen.append((self.path, auth))
        if self.path in self.guarded and auth != "Bearer " + KEY:
            return self._send(401, {"error": {
                "code": 401, "message": "Invalid API Key",
                "type": "authentication_error"}})
        if self.path == "/health":
            return self._send(200, {"status": "ok"})
        if self.path == "/v1/models":
            return self._send(200, {"object": "list", "data": [
                {"id": self.alias, "object": "model", "owned_by": "llamacpp"}]})
        if self.path == "/props":
            props = {"default_generation_settings": {"n_ctx": self.n_ctx},
                     "modalities": {"vision": True}}
            if self.model_path is not None:
                props["model_path"] = self.model_path
            return self._send(200, props)
        self._send(404, {})


class OldLlama(FakeLlama):
    """An older build, which guards its health check and model list too."""
    guarded = ("/health", "/v1/models", "/props")


class NewLlama(FakeLlama):
    """b13494: only /health answers without a key, and every reply says
    "Server: llama.cpp"."""
    guarded = ("/v1/models", "/props")
    named = True


class Recorder(BaseHTTPRequestHandler):
    """Whatever else holds the port: answers every GET with reply, and
    keeps each request's Authorization header in seen."""
    reply = (200, "application/json", b"{}")
    seen = None

    def log_message(self, *a):
        pass

    def do_GET(self):
        self.seen.append(self.headers.get("Authorization"))
        code, ctype, body = self.reply
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class OtherService(BaseHTTPRequestHandler):
    """Shaped like the docker container that shadowed port 8080."""

    def log_message(self, *a):
        pass

    def do_GET(self):
        body = b"missing authorization header\n"
        self.send_response(401)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class NotHttp(threading.Thread):
    """Answers with bytes that are not an HTTP status line."""

    def __init__(self):
        super().__init__(daemon=True)
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(4)
        self.url = "http://127.0.0.1:%d/v1" % self.sock.getsockname()[1]

    def run(self):
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            conn.sendall(b"SSH-2.0-OpenSSH_9.6\r\n")
            conn.close()


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.key_file = os.path.join(self.dir, "repo", "api_key.txt")
        self.models = os.path.join(self.dir, "repo", "models")
        os.makedirs(self.models)
        with open(self.key_file, "w") as fh:
            fh.write(KEY)
        self.cfg = os.path.join(self.dir, "cfg", "opencode.jsonc")

        self.saved = [(m, n, getattr(m, n)) for m, n in
                      ((server, "KEY_FILE"), (plan, "MODELS_DIR"),
                       (platform, "ROOT"), (server, "PORT"),
                       (platform, "environment"))]
        self.saved_gpu = plan.hardware.detect_gpu
        server.KEY_FILE = self.key_file
        plan.MODELS_DIR = self.models
        platform.ROOT = os.path.join(self.dir, "repo")
        # A closed port on Windows otherwise costs two seconds per
        # request. These probes only ever address local test fixtures.
        timeout = mock.patch.object(server, "PROBE_TIMEOUT", 0.3)
        timeout.start()
        self.addCleanup(timeout.stop)
        server.PORT = free_port()
        platform.environment = lambda: "linux"
        plan.hardware.detect_gpu = lambda: (0, "", "unknown")

    def tearDown(self):
        for m, n, v in self.saved:
            setattr(m, n, v)
        plan.hardware.detect_gpu = self.saved_gpu
        self.tmp.cleanup()

    def model_file(self, name):
        with open(os.path.join(self.models, name), "w") as fh:
            fh.write("x")   # an empty file does not count as a model

    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = opencode.main(["--config", self.cfg] + list(argv))
        return code, out.getvalue(), err.getvalue()

    def write_cfg(self, text):
        os.makedirs(os.path.dirname(self.cfg), exist_ok=True)
        with open(self.cfg, "w", encoding="utf-8") as fh:
            fh.write(text)

    def read_cfg(self):
        with open(self.cfg, encoding="utf-8") as fh:
            return fh.read()


class JsoncTest(unittest.TestCase):
    def test_comments_and_trailing_commas(self):
        src = """{
          // line comment
          "a": "http://keep//this", /* block */
          "b": [1, 2, ],
          "c": {"d": "say \\"hi\\" // not a comment", }, /* before brace */
        }"""
        self.assertEqual(json.loads(client_config.strip_jsonc(src)), {
            "a": "http://keep//this", "b": [1, 2],
            "c": {"d": 'say "hi" // not a comment'}})


class WriteTest(Base):
    def test_creates_a_fresh_config(self):
        code, out, _ = self.run_cli()
        self.assertEqual(code, 0)
        doc = json.loads(self.read_cfg())
        self.assertEqual(doc["$schema"], opencode.SCHEMA)
        opts = doc["provider"]["kiln"]["options"]
        self.assertEqual(opts["apiKey"], "{file:%s}"
                         % os.path.abspath(self.key_file).replace("\\", "/"))
        self.assertNotIn(KEY, self.read_cfg())
        self.assertIn("Restart OpenCode", out)

    def test_merges_keeps_the_rest_and_backs_up_once(self):
        original = """{
  // mine
  "$schema": "https://opencode.ai/config.json",
  "provider": {"other": {"options": {"baseURL": "https://x/v1"}},},
  "model": "other/foo",
}
"""
        self.write_cfg(original)
        self.assertEqual(self.run_cli()[0], 0)
        doc = json.loads(self.read_cfg())
        self.assertEqual(sorted(doc["provider"]), ["kiln", "other"])
        self.assertEqual(doc["model"], "other/foo")
        with open(self.cfg + ".kiln.bak", encoding="utf-8") as fh:
            self.assertEqual(fh.read(), original)

        first = self.read_cfg()
        self.assertEqual(self.run_cli()[0], 0)
        self.assertEqual(self.read_cfg(), first)
        with open(self.cfg + ".kiln.bak", encoding="utf-8") as fh:
            self.assertEqual(fh.read(), original)
        self.assertFalse(os.path.exists(self.cfg + ".kiln.tmp"))

    def test_comments_written_after_the_first_backup_are_kept_too(self):
        first = '{"model": "a/b"} // first\n'
        self.write_cfg(first)
        self.run_cli()
        self.run_cli("--remove")
        kept = []
        for text in ('{"model": "a/c"} // second\n',
                     '{"model": "a/d"} // third\n'):
            self.write_cfg(text)
            for _ in range(2):
                self.run_cli()
                self.run_cli("--remove")
            kept.append(text)
        texts = []
        for name in (".kiln.bak", ".kiln.bak2", ".kiln.bak3"):
            with open(self.cfg + name, encoding="utf-8") as fh:
                texts.append(fh.read())
        self.assertEqual(texts, [first] + kept)
        # Nothing is lost by rewriting plain JSON, so no more copies.
        self.write_cfg('{"model":"a/e"}')
        self.run_cli()
        self.assertFalse(os.path.exists(self.cfg + ".kiln.bak4"))

    def test_half_an_emoji_goes_back_as_it_was_escaped(self):
        text = '{"zz": "\\ud83d", "provider": {}}'
        self.write_cfg(text)
        code, _, err = self.run_cli()
        self.assertEqual(code, 0, err)
        doc = json.loads(self.read_cfg())
        self.assertEqual(doc["zz"], json.loads(text)["zz"])
        self.assertIn("kiln", doc["provider"])

    @unittest.skipIf(os.name == "nt", "no POSIX modes on Windows")
    def test_backup_keeps_the_files_mode(self):
        self.write_cfg('{"provider": {"other": {"options": {"apiKey": "sk-x"}}}}')
        os.chmod(self.cfg, 0o600)
        self.assertEqual(self.run_cli()[0], 0)
        for p in (self.cfg, self.cfg + ".kiln.bak"):
            self.assertEqual(oct(os.stat(p).st_mode & 0o777), oct(0o600), p)

    def test_print_writes_nothing(self):
        code, out, _ = self.run_cli("--print")
        self.assertEqual(code, 0)
        self.assertIn('"kiln"', out)
        self.assertFalse(os.path.exists(self.cfg))

    def test_hidden_by_enabled_providers_is_reported(self):
        self.write_cfg('{"enabled_providers": ["other"]}')
        code, out, _ = self.run_cli()
        self.assertEqual(code, 0)
        self.assertIn("enabled_providers", out)

    @unittest.skipIf(os.name == "nt", "symlinks need privileges on Windows")
    def test_symlinked_config_stays_a_symlink(self):
        target = os.path.join(self.dir, "dotfiles", "opencode.jsonc")
        os.makedirs(os.path.dirname(target))
        with open(target, "w") as fh:
            fh.write("{}")
        os.makedirs(os.path.dirname(self.cfg))
        os.symlink(target, self.cfg)
        self.assertEqual(self.run_cli()[0], 0)
        self.assertTrue(os.path.islink(self.cfg))
        with open(target) as fh:
            self.assertIn("kiln", json.load(fh)["provider"])


class RefuseTest(Base):
    def assert_refused(self, *argv):
        before = self.read_cfg() if os.path.exists(self.cfg) else None
        code, _, err = self.run_cli(*argv)
        self.assertEqual(code, 1)
        self.assertIn("was not changed", err)
        after = self.read_cfg() if os.path.exists(self.cfg) else None
        self.assertEqual(before, after)
        self.assertFalse(os.path.exists(self.cfg + ".kiln.bak"))
        return err

    def test_unparseable_config(self):
        self.write_cfg('{"provider": {oops}')
        self.assertIn("cannot parse", self.assert_refused())

    def test_provider_that_is_not_an_object(self):
        self.write_cfg('{"provider": ["not", "an", "object"]}')
        self.assertIn("not an object", self.assert_refused())

    def test_missing_key_file(self):
        os.remove(self.key_file)
        self.assertIn("api_key.txt", self.assert_refused())

    def test_key_path_opencode_cannot_reference(self):
        odd = os.path.join(self.dir, "we}ird", "api_key.txt")
        os.makedirs(os.path.dirname(odd))
        with open(odd, "w") as fh:
            fh.write(KEY)
        server.KEY_FILE = odd
        self.assertIn("{file:}", self.assert_refused())

    def test_url_without_scheme(self):
        self.assertIn("http://", self.assert_refused("--url", "localhost:8080/v1"))


class RemoveTest(Base):
    def test_remove_restores_the_rest(self):
        self.write_cfg('{"provider": {"other": {}}, "model": "other/x"}')
        self.run_cli()
        self.assertEqual(self.run_cli("--remove")[0], 0)
        doc = json.loads(self.read_cfg())
        self.assertEqual(doc["provider"], {"other": {}})
        self.assertEqual(doc["model"], "other/x")

    def test_remove_without_a_config_creates_nothing(self):
        self.assertEqual(self.run_cli("--remove")[0], 0)
        self.assertFalse(os.path.exists(self.cfg))


class ProbeTest(Base):
    def setUp(self):
        super().setUp()
        # A port a closed test server used comes round again, and must not
        # inherit the trust it earned.
        server._AUTHED.clear()

    def test_llama_server(self):
        with serve(FakeLlama) as url:
            info = server.probe(url, KEY)
        self.assertEqual(info, {"auth": True, "alias": "qwen3.8-27b",
                                "ctx": 212992, "vision": True,
                                "slots": 1, "model_file": ""})

    def test_the_weights_file_is_the_name_in_model_path(self):
        # b13019's /props says the path the server was given (-m). Only
        # the name is kept, from a Windows server's path too.
        for path, name in (
                ("/home/u/kiln/models/Qwen4-35B-A3B-Q4_K-00001-of-00003.gguf",
                 "Qwen4-35B-A3B-Q4_K-00001-of-00003.gguf"),
                ("C:\\kiln\\models\\Qwen3.8-27B-UD-Q5_K_XL.gguf",
                 "Qwen3.8-27B-UD-Q5_K_XL.gguf"),
                ("./models/Qwen3.8-9B-Q8_0.gguf", "Qwen3.8-9B-Q8_0.gguf"),
                ("none", "none"),
                (42, "")):
            with self.subTest(path=path):
                handler = type("Named", (FakeLlama,), {"model_path": path})
                with serve(handler) as url:
                    info = server.probe(url, KEY)
                self.assertEqual(info["model_file"], name)

    def test_wrong_key_is_still_recognised(self):
        with serve(FakeLlama) as url:
            self.assertEqual(server.probe(url, "wrong"), {"auth": False})

    def test_key_is_not_sent_to_a_stranger(self):
        strangers = [(200, "application/json", b'{"hello": 1}'),
                     (404, "text/html", b"<html>not found</html>"),
                     (401, "text/plain", b"missing authorization header\n")]
        for reply in strangers:
            with self.subTest(status=reply[0]):
                handler = type("Stranger", (Recorder,),
                               {"reply": reply, "seen": []})
                with serve(handler) as url:
                    self.assertIsNone(server.probe(url, KEY))
                self.assertTrue(handler.seen)
                self.assertFalse(any(handler.seen), "the key went out")

    def test_key_follows_the_identification(self):
        handler = type("Llama", (FakeLlama,), {"seen": []})
        with serve(handler) as url:
            server.probe(url, KEY)
        # The model list is public, so it goes bare; only /props gets the
        # key. Nothing on /health said what it is.
        self.assertEqual([(p, a is not None) for p, a in handler.seen],
                         [("/health", False), ("/v1/models", False),
                          ("/props", True)])

    def test_older_build_is_asked_for_the_key_on_its_model_list(self):
        handler = type("Old", (OldLlama,), {"seen": []})
        with serve(handler) as url:
            info = server.probe(url, KEY)
        self.assertEqual(info, {"auth": True, "alias": "qwen3.8-27b",
                                "ctx": 212992, "vision": True,
                                "slots": 1, "model_file": ""})
        # Its refused /health is the one 401 it costs, as /v1/models was.
        self.assertEqual([(p, a is not None) for p, a in handler.seen],
                         [("/health", False), ("/v1/models", True),
                          ("/props", True)])

    def test_a_guarded_build_gets_the_key_first_once_known(self):
        # Asking bare on every poll drew a 401 each time, which llama-server
        # logs as "unauthorized: Invalid API Key" -- every 3 s in kiln tui.
        handler = type("Old", (OldLlama,), {"seen": []})
        with serve(handler) as url:
            first = server.probe(url, KEY)
            again = server.probe(url, KEY)
        self.assertEqual(first, again)
        self.assertEqual([(p, a is not None) for p, a in handler.seen],
                         [("/health", False), ("/v1/models", True),
                          ("/props", True),
                          ("/v1/models", True), ("/props", True)])

    def test_a_build_that_names_itself_is_never_refused(self):
        # b13494 logged every bare /v1/models as "unauthorized: Invalid API
        # Key", which kiln tui showed after each start as a client's fault.
        # Its public /health says "Server: llama.cpp" instead.
        for handler in (NewLlama, OldLlama):
            with self.subTest(handler=handler.__name__):
                server._AUTHED.clear()
                h = type("Seen", (handler,), {"seen": [], "named": True})
                with serve(h) as url:
                    first = server.probe(url, KEY)
                    again = server.probe(url, KEY)
                self.assertEqual(first, again)
                self.assertTrue(first["auth"])
                seen = [(p, a is not None) for p, a in h.seen]
                # The key only after a reply named llama-server; a build
                # that guards /health too pays the one 401 it did before.
                self.assertEqual(seen, [("/health", False)]
                                 + [("/v1/models", True), ("/props", True)] * 2)

    def test_a_build_that_does_not_name_itself_is_asked_bare(self):
        # The same server without the header: the key waits for its
        # authentication error, as before.
        h = type("Unnamed", (NewLlama,), {"seen": [], "named": False})
        with serve(h) as url:
            self.assertTrue(server.probe(url, KEY)["auth"])
        self.assertEqual([(p, a is not None) for p, a in h.seen],
                         [("/health", False), ("/v1/models", False),
                          ("/v1/models", True), ("/props", True)])

    def test_whatever_takes_the_port_next_is_not_sent_the_key(self):
        state = {"now": "llama"}

        class Swapped(NewLlama):
            seen = []

            def do_GET(self):
                if state["now"] == "llama":
                    return super().do_GET()
                self.seen.append((self.path,
                                  self.headers.get("Authorization")))
                if state["now"] == "gone":
                    # Shut, with no reply: what get sees as nothing there.
                    self.close_connection = True
                    return
                self._send(200, {"hello": 1})

            def version_string(self):
                return ("llama.cpp" if state["now"] == "llama"
                        else "BaseHTTP/0.6")

        with serve(Swapped) as url:
            self.assertTrue(server.probe(url, KEY)["auth"])
            self.assertIn(url, server._AUTHED)
            state["now"] = "gone"
            self.assertIsNone(server.probe(url, KEY))
            self.assertNotIn(url, server._AUTHED)
            del Swapped.seen[:]
            state["now"] = "stranger"
            self.assertIsNone(server.probe(url, KEY))
        self.assertTrue(Swapped.seen)
        self.assertFalse(any(a for p, a in Swapped.seen), "the key went out")

    def test_a_base_where_nothing_answers_is_asked_bare_again(self):
        url = "http://127.0.0.1:%d/v1" % free_port()
        server._AUTHED.add(url)
        self.assertIsNone(server.probe(url, KEY))
        self.assertNotIn(url, server._AUTHED)
        server._AUTHED.add(url)
        server.forget(url)
        self.assertNotIn(url, server._AUTHED)

    def test_older_build_with_a_wrong_key(self):
        with serve(OldLlama) as url:
            self.assertEqual(server.probe(url, "wrong"), {"auth": False})
            self.assertEqual(server.probe(url, ""), {"auth": False})

    def test_other_service_on_the_port(self):
        with serve(OtherService) as url:
            self.assertIsNone(server.probe(url, KEY))
            self.assertTrue(server.occupied(url))

    def test_non_http_service_on_the_port(self):
        t = NotHttp()
        t.start()
        try:
            self.assertIsNone(server.probe(t.url, KEY))
        finally:
            t.sock.close()

    def test_nothing_listening(self):
        url = "http://127.0.0.1:%d/v1" % free_port()
        self.assertIsNone(server.probe(url, KEY))
        self.assertFalse(server.occupied(url))


class WindowsByNameTest(Base):
    """On Windows, kiln asks by the machine's name when another program
    holds 127.0.0.1:8080. That costs about 2 s per address the name
    resolves to, so it is asked only then."""

    def setUp(self):
        super().setUp()
        self.asked = []
        saved = server.probe
        self.addCleanup(setattr, server, "probe", saved)
        server.probe = lambda url, key: self.asked.append(url)

    def test_nothing_on_the_port_is_not_asked_by_name(self):
        notes = []
        self.assertEqual(server.choose_url("windows", KEY, notes),
                         ("http://127.0.0.1:%d/v1" % server.PORT, None))
        self.assertEqual((self.asked, notes), ([], []))

    def test_another_program_on_the_port_still_sends_it_by_name(self):
        with serve(OtherService) as url:
            server.PORT = int(url.rsplit(":", 1)[1].split("/")[0])
            notes = []
            got = server.choose_url("windows", KEY, notes)
        by_name = "http://%s:%d/v1" % (socket.gethostname(), server.PORT)
        self.assertEqual(got, (by_name, None))
        self.assertIn(by_name, self.asked)
        self.assertEqual(notes, [server._shadowed_warning("OpenCode")])


class ContextTest(Base):
    def setUp(self):
        super().setUp()
        self.model_file("Qwen3.8-27B-UD-Q5_K_XL.gguf")
        self.saved_plan = plan.planned_ctx
        plan.planned_ctx = lambda *a: 114688

    def tearDown(self):
        plan.planned_ctx = self.saved_plan
        super().tearDown()

    def test_a_relative_path_is_from_the_folder_kiln_was_typed_in(self):
        there = os.path.abspath(os.path.join(os.sep, "some", "project"))
        with mock.patch.dict(os.environ, KILN_CWD=there):
            self.assertEqual(util.from_caller("rel.json"), os.path.join(there, "rel.json"))
            full = os.path.abspath("full.json")
            self.assertEqual(util.from_caller(full), full)
            self.assertEqual(util.from_caller("~"), os.path.abspath(os.path.expanduser("~")))
            del os.environ["KILN_CWD"]
            self.assertEqual(util.from_caller("rel.json"), os.path.abspath("rel.json"))

    def test_a_relative_config_is_the_callers_file(self):
        from kiln.features import opencode, pi_agent
        there = os.path.abspath(os.path.join(os.sep, "some", "project"))
        with mock.patch.dict(os.environ, KILN_CWD=there):
            want = os.path.join(there, "rel.json")
            self.assertEqual(opencode.config_paths("rel.json"), [want])
            self.assertEqual(pi_agent.config_path("rel.json"), want)

    def test_a_guessed_window_blames_what_is_missing(self):
        os.remove(os.path.join(plan.MODELS_DIR, "Qwen3.8-27B-UD-Q5_K_XL.gguf"))
        for vram, says in ((32607, "There is no window to size yet"),
                           (0, "Could not read the GPU")):
            notes = []
            with self.subTest(vram=vram), mock.patch.object(
                    plan.hardware, "detect_gpu", lambda: (vram, "", "")):
                self.assertEqual(plan.local_models(None, notes)[0]["ctx"], plan.FALLBACK_CTX)
                self.assertIn(says + ", so context is set to 32K.", notes[-1])

    def ctx_for(self, live_ctx):
        live = {"auth": True, "alias": "qwen3.8-27b", "ctx": live_ctx,
                "vision": False}
        models = opencode.models_for(plan.local_models(live, []))
        return models["qwen3.8-27b"]["limit"]

    def test_larger_live_window_is_capped_to_the_planned_one(self):
        self.assertEqual(self.ctx_for(212992)["context"], 114688)

    def test_smaller_live_window_wins(self):
        self.assertEqual(self.ctx_for(65536)["context"], 65536)

    def test_a_start_lists_the_window_it_opened(self):
        # kiln start writes this again on every start, so the larger
        # window of a --no-mtp start is safe to use.
        live = {"auth": True, "alias": "qwen3.8-27b", "ctx": 212992,
                "vision": False}
        local = plan.local_models(live, [], exact=True)
        self.assertEqual(local[0]["ctx"], 212992)

    def test_output_leaves_room_for_input(self):
        limit = self.ctx_for(16384)
        self.assertLess(limit["output"], limit["context"])

    def test_a_window_slots_share_lists_one_conversations_part(self):
        # kiln slots: the server says how many share the window it
        # opened, and a client is told that less 32K for each other one.
        live = {"auth": True, "alias": "qwen3.8-27b", "ctx": 212992,
                "vision": False, "slots": 4}
        local = plan.local_models(live, [], exact=True)
        self.assertEqual(local[0]["ctx"], 212992 - 3 * 32768)
        # A served model that kiln has no files for is listed the same.
        live["alias"] = "someone-elses"
        local = plan.local_models(live, [], exact=True)
        self.assertEqual([m["ctx"] for m in local
                          if m["alias"] == "someone-elses"],
                         [212992 - 3 * 32768])

    def test_the_slots_the_next_start_opens_are_planned_for(self):
        self.assertEqual(self.ctx_for(0)["context"], 114688)
        with mock.patch.dict(os.environ, {"KILN_SLOTS": "2"}):
            self.assertEqual(self.ctx_for(0)["context"], 114688 - 32768)
            # The window running now is whole: one slot opened it.
            self.assertEqual(self.ctx_for(65536)["context"], 65536)


class DefaultModelTest(Base):
    def test_the_model_being_served_becomes_the_default(self):
        self.write_cfg('{"model": "other/foo"}')
        with serve(FakeLlama) as url:
            code, out, _ = self.run_cli("--url", url)
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(self.read_cfg())["model"],
                         "kiln/qwen3.8-27b")
        self.assertIn("It starts on kiln/qwen3.8-27b", out)

    def test_with_no_server_the_default_is_left_alone(self):
        self.write_cfg('{"model": "other/foo"}')
        self.assertEqual(self.run_cli()[0], 0)
        self.assertEqual(json.loads(self.read_cfg())["model"], "other/foo")


class DisplacedModelTest(Base):
    """docs/user-stories/03-opencode.md: removing kiln gives back the
    default it displaced, and a hidden kiln is never made the default."""

    ORIGINAL = """{
  // mine
  "$schema": "https://opencode.ai/config.json",
  "provider": {"other": {"options": {"baseURL": "https://x/v1"}},},
  "model": "other/foo",%s
}
"""

    def connect(self, url=None):
        if url is None:
            with serve(FakeLlama) as url:
                return self.connect(url)
        code, out, err = self.run_cli("--url", url)
        self.assertEqual(code, 0, err)
        return out

    def model(self):
        return json.loads(self.read_cfg()).get("model")

    def set_model(self, model):
        doc = json.loads(self.read_cfg())
        doc["model"] = model
        self.write_cfg(json.dumps(doc, indent=2) + "\n")

    def remove(self, server_up=False):
        if server_up:
            with serve(FakeLlama):
                code, out, err = self.run_cli("--remove")
        else:
            code, out, err = self.run_cli("--remove")
        self.assertEqual(code, 0, err)
        self.assertFalse(os.path.exists(client_config.displaced_path(self.cfg)))
        return out

    def test_remove_gives_back_the_displaced_default(self):
        self.write_cfg(self.ORIGINAL % "")
        self.connect()
        self.assertEqual(self.model(), "kiln/qwen3.8-27b")
        out = self.remove()
        doc = json.loads(self.read_cfg())
        self.assertEqual(doc["model"], "other/foo")
        self.assertEqual(sorted(doc["provider"]), ["other"])
        self.assertIn("starts on other/foo again", out)

    def test_remove_while_the_server_still_runs(self):
        self.write_cfg(self.ORIGINAL % "")
        self.connect()
        self.remove(server_up=True)
        self.assertEqual(self.model(), "other/foo")

    def test_reconnecting_keeps_the_first_default(self):
        self.write_cfg(self.ORIGINAL % "")
        with serve(FakeLlama) as url:
            self.connect(url)
            first = self.read_cfg()
            with open(client_config.displaced_path(self.cfg), "rb") as fh:
                kept = fh.read()
            self.connect(url)
        self.assertEqual(self.read_cfg(), first)
        with open(client_config.displaced_path(self.cfg), "rb") as fh:
            self.assertEqual(fh.read(), kept)
        self.remove()
        self.assertEqual(self.model(), "other/foo")

    def test_a_default_picked_after_connecting_stays(self):
        self.write_cfg(self.ORIGINAL % "")
        self.connect()
        self.set_model("other/bar")
        self.remove()
        self.assertEqual(self.model(), "other/bar")

    def test_a_default_kiln_displaced_later_is_the_one_given_back(self):
        self.write_cfg(self.ORIGINAL % "")
        self.connect()
        self.set_model("other/bar")
        self.connect()
        self.assertEqual(self.model(), "kiln/qwen3.8-27b")
        self.remove()
        self.assertEqual(self.model(), "other/bar")

    def test_no_default_before_means_none_after(self):
        self.write_cfg('{"provider": {"other": {}}}')
        self.connect()
        self.assertEqual(self.model(), "kiln/qwen3.8-27b")
        out = self.remove()
        self.assertNotIn("model", json.loads(self.read_cfg()))
        self.assertIn("default model is unset again", out)

    def test_a_fresh_config_loses_kilns_default_on_remove(self):
        self.connect()
        self.remove()
        self.assertEqual(json.loads(self.read_cfg()),
                         {"$schema": opencode.SCHEMA})

    def test_a_damaged_record_is_kept_and_does_not_block_removal(self):
        record = client_config.displaced_path(self.cfg)
        for damage in ("{", "[]", '{"other": 1}'):
            self.write_cfg(self.ORIGINAL % "")
            self.connect()
            with open(record, "w") as fh:
                fh.write(damage)
            code, out, err = self.run_cli("--remove")
            self.assertEqual(code, 0, err)
            self.assertIn("is damaged", out)
            self.assertIn("default model is unset again", out)
            doc = json.loads(self.read_cfg())
            self.assertEqual(sorted(doc["provider"]), ["other"])
            self.assertNotIn("model", doc)
            with open(record) as fh:
                self.assertEqual(fh.read(), damage)
        # Connecting again does not write over it either.
        self.connect()
        with open(record + ".damaged") as fh:
            self.assertEqual(fh.read(), damage)

    def test_a_config_connected_before_this_loses_kilns_default(self):
        self.write_cfg(json.dumps({"model": "kiln/qwen3.8-27b",
                                   "provider": {"kiln": {}, "other": {}}}))
        self.remove()
        self.assertEqual(json.loads(self.read_cfg()),
                         {"provider": {"other": {}}})

    def test_kiln_start_then_remove_gives_it_back(self):
        self.write_cfg(json.dumps({"model": "other/foo", "provider": {
            "other": {}, "kiln": {"options": {}}}}))
        with mock.patch.object(opencode, "config_paths",
                               lambda override, side=None: [self.cfg]):
            self.assertEqual(opencode.follow(
                platform.here(), "http://127.0.0.1:9/v1", LOCAL,
                "qwen3.8-27b", []), self.cfg)
        self.assertEqual(self.model(), "kiln/qwen3.8-27b")
        self.remove()
        self.assertEqual(self.model(), "other/foo")

    def test_a_start_on_another_model_keeps_the_first_default(self):
        self.write_cfg(self.ORIGINAL % "")
        self.connect()
        with mock.patch.object(opencode, "config_paths",
                               lambda override, side=None: [self.cfg]):
            opencode.follow(platform.here(), "http://127.0.0.1:9/v1", LOCAL,
                            "qwen3.8-9b", [])
        self.assertEqual(self.model(), "kiln/qwen3.8-9b")
        self.remove()
        self.assertEqual(self.model(), "other/foo")

    def assert_hidden_left_alone(self, extra, word):
        self.write_cfg(self.ORIGINAL % extra)
        out = self.connect()
        self.assertIn(word, out)
        self.assertIn("was not made OpenCode's default", out)
        self.assertNotIn("starts on this", out)
        self.assertNotIn("It starts on kiln/", out)
        doc = json.loads(self.read_cfg())
        self.assertEqual(doc["model"], "other/foo")
        self.assertIn("kiln", doc["provider"])
        self.remove()
        self.assertEqual(self.model(), "other/foo")

    def test_hidden_by_enabled_providers_is_not_made_the_default(self):
        self.assert_hidden_left_alone('\n  "enabled_providers": ["other"],',
                                      "enabled_providers")

    def test_hidden_by_disabled_providers_is_not_made_the_default(self):
        self.assert_hidden_left_alone('\n  "disabled_providers": ["kiln"],',
                                      "disabled_providers")

    def test_hiding_kiln_later_moves_the_default_back(self):
        self.write_cfg(self.ORIGINAL % "")
        self.connect()
        doc = json.loads(self.read_cfg())
        doc["enabled_providers"] = ["other"]
        self.write_cfg(json.dumps(doc))
        out = self.connect()
        self.assertIn("moved back off kiln", out)
        self.assertEqual(self.model(), "other/foo")

    def test_print_keeps_nothing(self):
        self.write_cfg(self.ORIGINAL % "")
        with serve(FakeLlama) as url:
            self.assertEqual(self.run_cli("--print", "--url", url)[0], 0)
        self.assertEqual(self.read_cfg(), self.ORIGINAL % "")
        self.assertFalse(os.path.exists(client_config.displaced_path(self.cfg)))


LOCAL = [{"alias": "qwen3.8-27b", "name": "Qwen3.8-27B (local)",
          "ctx": 163840, "vision": True},
         {"alias": "qwen3.8-9b", "name": "Qwen3.8-9B (local)",
          "ctx": 65536, "vision": False}]


class FollowTest(Base):
    """What kiln start does: only a config with a kiln provider moves."""

    def setUp(self):
        super().setUp()
        xdg = os.path.join(self.dir, "xdg")
        p = mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": xdg})
        p.start()
        self.addCleanup(p.stop)
        self.cfg = os.path.join(xdg, "opencode", "opencode.json")

    def follow(self):
        notes = []
        path = opencode.follow(platform.here(), "http://127.0.0.1:9/v1",
                               LOCAL, "qwen3.8-27b", notes)
        return path, notes

    def test_no_config_is_made(self):
        self.assertEqual(self.follow()[0], "")
        self.assertFalse(os.path.exists(self.cfg))

    def test_a_config_kiln_never_wrote_is_left_alone(self):
        self.write_cfg('{"model": "other/foo", "provider": {"other": {}}}')
        self.assertEqual(self.follow()[0], "")
        self.assertEqual(self.read_cfg(),
                         '{"model": "other/foo", "provider": {"other": {}}}')

    def test_a_kept_config_moves_to_the_model_served(self):
        self.write_cfg(json.dumps({
            "model": "other/foo",
            "provider": {"other": {"x": 1}, "kiln": {"options": {
                "baseURL": "http://VENGEANCE:8080/v1"}}}}))
        path, notes = self.follow()
        self.assertEqual(path, self.cfg)
        doc = json.loads(self.read_cfg())
        self.assertEqual(doc["model"], "kiln/qwen3.8-27b")
        self.assertEqual(doc["provider"]["other"], {"x": 1})
        kiln = doc["provider"]["kiln"]
        self.assertEqual(kiln["options"]["baseURL"], "http://127.0.0.1:9/v1")
        self.assertEqual(kiln["models"]["qwen3.8-27b"]["limit"]["context"],
                         163840)
        self.assertEqual(sorted(kiln["models"]), ["qwen3.8-27b", "qwen3.8-9b"])


class SeveralConfigsTest(Base):
    """OpenCode lays opencode.jsonc over opencode.json over config.json."""

    def setUp(self):
        super().setUp()
        xdg = os.path.join(self.dir, "xdg")
        p = mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": xdg})
        p.start()
        self.addCleanup(p.stop)
        self.folder = os.path.join(xdg, "opencode")
        os.makedirs(self.folder)

    def put(self, name, doc):
        with open(os.path.join(self.folder, name), "w") as fh:
            json.dump(doc, fh)

    def get(self, name):
        with open(os.path.join(self.folder, name), encoding="utf-8") as fh:
            return json.load(fh)

    def connect(self):
        out = io.StringIO()
        with serve(FakeLlama) as url, contextlib.redirect_stdout(out):
            self.assertEqual(opencode.main(["--url", url]), 0)
        return out.getvalue()

    def test_a_list_in_another_file_hides_kiln_too(self):
        for mine in ({"enabled_providers": ["anthropic"]},
                     {"disabled_providers": ["kiln"]}):
            with self.subTest(mine):
                self.put("opencode.jsonc", {"theme": "x"})
                self.put("opencode.json", dict(mine, model="anthropic/x"))
                out = self.connect()
                self.assertIn(list(mine)[0], out)
                self.assertNotIn("It starts on kiln/", out)
                self.assertNotIn("model", self.get("opencode.jsonc"))
                row = opencode.diagnose({"port": 1, "alias": ""})
                self.assertEqual(row[1], "Provider hidden")

    def test_the_file_that_ranks_higher_has_the_say(self):
        self.put("opencode.jsonc", {"enabled_providers": ["kiln"]})
        self.put("opencode.json", {"enabled_providers": ["anthropic"]})
        self.assertIn("It starts on kiln/", self.connect())

    def test_a_config_that_comes_later_does_not_end_the_following(self):
        self.put("opencode.json", {"model": "anthropic/x"})
        self.connect()
        self.put("opencode.jsonc", {"theme": "x"})
        path = opencode.follow(platform.here(), "http://127.0.0.1:9/v1",
                               LOCAL, "qwen3.8-9b", [])
        self.assertEqual(path, os.path.join(self.folder, "opencode.json"))
        self.assertEqual(self.get("opencode.json")["model"],
                         "kiln/qwen3.8-9b")
        self.assertEqual(self.get("opencode.jsonc"), {"theme": "x"})
        row = opencode.board_row({})
        self.assertEqual((row["wired"], row["starts_on"]),
                         (True, "kiln/qwen3.8-9b"))
        with mock.patch.object(client_config.shutil, "which",
                               lambda name: "/x/" + name):
            self.assertIsNone(opencode.next_hint({"front": "sh"}))
            self.assertNotEqual(opencode.diagnose(
                {"port": 1, "alias": ""})[1], "No kiln provider")


def fake_windows(root):
    """Windows as WSL sees it, with C:\\ at root: it names this side's
    files //wsl.localhost/Ubuntu/..."""
    def to_local(p):
        m = re.match(r"^[A-Za-z]:\\(.*)$", p)
        return os.path.join(root, *[x for x in m.group(1).split("\\") if x]) \
            if m else ""
    home = os.path.join(root, "Users", "me")
    os.makedirs(home, exist_ok=True)
    return platform.Side(
        "windows", home, lambda name: None, to_local,
        lambda p: ("\\\\wsl.localhost\\Ubuntu\\"
                   + p.replace("/", "\\").lstrip("\\")),
        ntpath)


class BothSidesTest(Base):
    """From WSL, OpenCode on Windows is written too, once it has run there."""

    def setUp(self):
        super().setUp()
        self.win = fake_windows(os.path.join(self.dir, "c"))
        xdg = os.path.join(self.dir, "xdg")
        for p in (mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": xdg}),
                  mock.patch.object(platform, "sides",
                                    lambda: [platform.here(), self.win])):
            p.start()
            self.addCleanup(p.stop)
        self.here_cfg = os.path.join(xdg, "opencode", "opencode.json")
        self.win_cfg = os.path.join(self.win.home, ".config", "opencode",
                                    "opencode.json")

    def cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = opencode.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def read(self, path):
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)

    def test_windows_is_left_alone_until_opencode_has_run_there(self):
        self.assertEqual(self.cli()[0], 0)
        self.assertTrue(os.path.exists(self.here_cfg))
        self.assertFalse(os.path.exists(os.path.dirname(self.win_cfg)))

    def test_windows_reaches_the_server_and_the_key_in_wsl(self):
        os.makedirs(os.path.dirname(self.win_cfg))
        code, out, _ = self.cli()
        self.assertEqual(code, 0)
        opts = self.read(self.win_cfg)["provider"]["kiln"]["options"]
        self.assertEqual(opts["baseURL"],
                         "http://127.0.0.1:%d/v1" % server.PORT)
        self.assertTrue(opts["apiKey"].startswith(
            "{file://wsl.localhost/Ubuntu/"), opts["apiKey"])
        self.assertIn("OpenCode (Windows)", out)

    def test_config_and_url_write_this_side_only(self):
        os.makedirs(os.path.dirname(self.win_cfg))
        self.cli("--config", self.cfg)
        self.cli("--url", "http://127.0.0.1:9/v1")
        self.assertFalse(os.path.exists(self.win_cfg))

    def test_remove_takes_it_out_of_both(self):
        os.makedirs(os.path.dirname(self.win_cfg))
        self.cli()
        self.assertEqual(self.cli("--remove")[0], 0)
        for p in (self.here_cfg, self.win_cfg):
            self.assertNotIn("provider", self.read(p))

    def test_remove_finds_kiln_behind_a_config_that_came_later(self):
        self.cli()
        before = os.path.join(os.path.dirname(self.here_cfg),
                              "opencode.jsonc")
        for text, status in (('{"model": "a/b"}', 0), ("{oops", 1)):
            with open(before, "w") as fh:
                fh.write(text)
            code, out, err = self.cli("--remove")
            self.assertEqual(code, status, err)
            self.assertIn("Removed the kiln provider from " + self.here_cfg,
                          out)
            self.assertNotIn("provider", self.read(self.here_cfg))
            with open(before) as fh:
                self.assertEqual(fh.read(), text)
            os.remove(before)
            self.cli()

    def test_a_broken_windows_config_stops_nothing_here(self):
        os.makedirs(os.path.dirname(self.win_cfg))
        with open(self.win_cfg, "w") as fh:
            fh.write("{oops")
        code, _, err = self.cli()
        self.assertEqual(code, 1)
        self.assertIn("on Windows was not changed", err)
        self.assertIn("kiln", self.read(self.here_cfg)["provider"])
        with open(self.win_cfg) as fh:
            self.assertEqual(fh.read(), "{oops")


class WindowsFromWslTest(unittest.TestCase):
    def test_the_environment_is_read_by_upper_case_name(self):
        text = ("USERPROFILE=C:\\Users\\Zo\u00eb\r\nPath=C:\\a;C:\\b\r\n"
                "=C:=C:\\\r\n")
        done = subprocess.CompletedProcess([], 0, text.encode("utf-16-le"), b"")
        with mock.patch.object(platform.subprocess, "run",
                               lambda *a, **kw: done):
            env = platform.windows_environ()
        self.assertEqual(env["USERPROFILE"], "C:\\Users\\Zo\u00eb")
        self.assertEqual(env["PATH"], "C:\\a;C:\\b")
        self.assertNotIn("", env)

    def test_no_windows_means_no_other_side(self):
        with mock.patch.object(platform, "windows_environ", lambda: {}):
            self.assertIsNone(platform.windows_side())

    def test_a_key_windows_cannot_name_is_refused(self):
        side = platform.Side("windows", "/nowhere", lambda n: None,
                             lambda p: "", lambda p: "", ntpath)
        with self.assertRaises(util.Refused):
            opencode.key_reference(side)


if __name__ == "__main__":
    unittest.main(verbosity=2)
