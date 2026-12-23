#!/usr/bin/env python3
"""Tests for kiln/features/clients.py, which kiln start runs once the server
answers, to start OpenCode and pi on the model it serves.

What is worth pinning: only a config kiln was asked to manage is
touched, the model served becomes the default at the window it really
opened, WSL's Windows side is kept too, and nothing here can fail a
start. Then the wiring: every start script runs it once the server is
ready, and the benchmark turns it off.

Hermetic: the configs live under a temporary directory, found through
XDG_CONFIG_HOME and PI_CODING_AGENT_DIR; the server is a stand-in on a
free port; the GPU probe is stubbed.
"""
import hermetic  # noqa: F401  (first: moves this to a private copy)
import contextlib
import io
import json
import ntpath
import os
import re
import subprocess
import sys
import tempfile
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
from kiln.features import bench  # noqa: E402
from kiln.core import plan, platform, server  # noqa: E402
from kiln.features import clients  # noqa: E402
from kiln.features import opencode  # noqa: E402

KEY = "0123456789abcdef0123456789abcdef"
ALIAS = "qwen3.8-27b"
# A --no-mtp start: larger than the window kiln plans for MTP.
OPENED = 163840
PLANNED = 114688


class FakeLlama(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/v1/models":
            return self._send(200, {"object": "list", "data": [
                {"id": ALIAS, "object": "model", "owned_by": "llamacpp"}]})
        if self.path == "/props":
            if self.headers.get("Authorization") != "Bearer " + KEY:
                return self._send(401, {"error": {
                    "code": 401, "type": "authentication_error"}})
            return self._send(200, {
                "default_generation_settings": {"n_ctx": OPENED},
                "modalities": {"vision": True}})
        self._send(404, {})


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


OLD_OPENCODE = {"$schema": opencode.SCHEMA, "model": "other/big",
                "provider": {"other": {"options": {"baseURL": "https://x"}},
                             "kiln": {"options": {
                                 "baseURL": "http://VENGEANCE:8080/v1"}}}}
OLD_PI = {"providers": {"kiln": {"baseUrl": "http://VENGEANCE:8080/v1"},
                        "other": {"baseUrl": "https://x"}}}


class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        repo = os.path.join(self.dir, "repo")
        os.makedirs(os.path.join(repo, "models"))
        open(os.path.join(repo, "models", "Qwen3.8-27B-UD-Q5_K_XL.gguf"),
             "w").close()
        with open(os.path.join(repo, "api_key.txt"), "w") as fh:
            fh.write(KEY)

        self.srv = start_server(FakeLlama)
        self.addCleanup(self.srv.server_close)
        self.addCleanup(self.srv.shutdown)

        self.installed = {}
        self.xdg = os.path.join(self.dir, "xdg")
        self.agent = os.path.join(self.dir, "agent")
        for p in (
                mock.patch.object(server, "KEY_FILE",
                                  os.path.join(repo, "api_key.txt")),
                mock.patch.object(plan, "MODELS_DIR",
                                  os.path.join(repo, "models")),
                mock.patch.object(platform, "ROOT", repo),
                mock.patch.object(server, "PORT",
                                  self.srv.server_address[1]),
                mock.patch.object(platform, "environment", lambda: "linux"),
                mock.patch.object(plan, "planned_ctx",
                                  lambda *a: PLANNED),
                mock.patch.object(plan.hardware, "detect_gpu",
                                  lambda: (32768, "GPU", "nvidia")),
                mock.patch.dict(os.environ, {
                    "XDG_CONFIG_HOME": self.xdg,
                    "PI_CODING_AGENT_DIR": self.agent}),
                # Whatever this machine has installed: none, unless a
                # test says otherwise.
                mock.patch.object(clients.shutil, "which",
                                  lambda name: self.installed.get(name))):
            p.start()
            self.addCleanup(p.stop)
        os.environ.pop("KILN_NO_CLIENTS", None)
        self.oc = os.path.join(self.xdg, "opencode", "opencode.json")
        self.pi = os.path.join(self.agent, "models.json")
        self.settings = os.path.join(self.agent, "settings.json")

    def put(self, path, doc):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(doc if isinstance(doc, str) else json.dumps(doc))

    def read(self, path):
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)

    def run_main(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(out):
            code = clients.main([])
        return code, out.getvalue()


class Following(Base):
    def test_kept_configs_move_to_the_model_served(self):
        self.put(self.oc, OLD_OPENCODE)
        self.put(self.pi, OLD_PI)
        self.put(self.settings, {"theme": "dark"})
        code, out = self.run_main()
        self.assertEqual(code, 0, out)

        doc = self.read(self.oc)
        self.assertEqual(doc["model"], "kiln/" + ALIAS)
        self.assertEqual(doc["provider"]["other"],
                         OLD_OPENCODE["provider"]["other"])
        kiln = doc["provider"]["kiln"]
        self.assertEqual(kiln["options"]["baseURL"],
                         "http://127.0.0.1:%d/v1" % server.PORT)
        self.assertEqual(kiln["models"][ALIAS]["limit"]["context"], OPENED)

        doc = self.read(self.pi)
        self.assertEqual(doc["providers"]["other"], OLD_PI["providers"]["other"])
        model = doc["providers"]["kiln"]["models"][0]
        self.assertEqual((model["id"], model["contextWindow"]), (ALIAS, OPENED))
        self.assertEqual(self.read(self.settings), {
            "theme": "dark", "defaultProvider": "kiln", "defaultModel": ALIAS})

        self.assertIn("Updated the provider for kiln/%s, %dK context, in:"
                      % (ALIAS, OPENED // 1024), out)
        self.assertIn(self.oc, out)
        self.assertIn(self.pi, out)

    def test_hidden_provider_is_updated_without_claiming_a_new_default(self):
        self.put(self.oc, dict(OLD_OPENCODE, disabled_providers=["kiln"], model="other/big"))
        code, out = self.run_main()
        self.assertEqual(code, 0, out)
        self.assertIn("will hide", out)
        self.assertNotIn("is now the default", out)
        self.assertEqual(self.read(self.oc)["model"], "other/big")

    def test_configs_kiln_never_wrote_are_left_alone(self):
        mine = {"model": "other/big", "provider": {"other": {}}}
        self.put(self.oc, mine)
        code, out = self.run_main()
        self.assertEqual((code, out), (0, ""))
        self.assertEqual(self.read(self.oc), mine)
        self.assertFalse(os.path.exists(self.agent))

    def test_an_installed_tool_never_connected_is_named(self):
        # A simulated pi user met "No API key found" and found `kiln pi`
        # only by reading kiln --help.
        self.installed = {"pi": "/usr/bin/pi"}
        self.put(self.oc, OLD_OPENCODE)
        code, out = self.run_main()
        self.assertEqual(code, 0, out)
        self.assertIn("pi is installed but not connected: `kiln pi`", out)
        self.assertNotIn("OpenCode is installed", out)   # it is connected
        self.assertFalse(os.path.exists(self.pi))         # only named

    def test_no_server_changes_nothing(self):
        self.put(self.oc, OLD_OPENCODE)
        self.srv.shutdown()
        self.srv.server_close()
        code, out = self.run_main()
        self.assertEqual((code, out), (0, ""))
        self.assertEqual(self.read(self.oc), OLD_OPENCODE)

    def test_KILN_NO_CLIENTS_turns_it_off(self):
        self.put(self.oc, OLD_OPENCODE)
        with mock.patch.dict(os.environ, {"KILN_NO_CLIENTS": "1"}):
            code, out = self.run_main()
        self.assertEqual((code, out), (0, ""))
        self.assertEqual(self.read(self.oc), OLD_OPENCODE)

    def test_a_config_it_cannot_parse_is_named_and_the_rest_goes_on(self):
        self.put(self.oc, "{oops")
        self.put(self.pi, OLD_PI)
        code, out = self.run_main()
        self.assertEqual(code, 0)
        self.assertIn("OpenCode (Linux)", out)
        self.assertIn("not updated", out)
        self.assertEqual(self.read(self.settings)["defaultModel"], ALIAS)

    def test_nothing_can_fail_the_start(self):
        self.put(self.oc, OLD_OPENCODE)

        def boom(*a, **kw):
            raise RuntimeError("unexpected")
        with mock.patch.object(plan, "local_models", boom):
            code, out = self.run_main()
        self.assertEqual(code, 0)
        self.assertIn("were not updated: unexpected", out)


class FromWsl(Base):
    def setUp(self):
        super().setUp()
        self.win = fake_windows(os.path.join(self.dir, "c"))
        p = mock.patch.object(platform, "sides",
                              lambda: [platform.here(), self.win])
        p.start()
        self.addCleanup(p.stop)
        self.win_oc = os.path.join(self.win.home, ".config", "opencode",
                                   "opencode.json")
        self.win_pi = os.path.join(self.win.home, ".pi", "agent",
                                   "models.json")

    def test_windows_is_kept_too(self):
        for path, doc in ((self.oc, OLD_OPENCODE), (self.pi, OLD_PI),
                          (self.win_oc, OLD_OPENCODE),
                          (self.win_pi, OLD_PI)):
            self.put(path, doc)
        code, out = self.run_main()
        self.assertEqual(code, 0, out)
        url = "http://127.0.0.1:%d/v1" % server.PORT
        kiln = self.read(self.win_oc)["provider"]["kiln"]
        self.assertEqual(kiln["options"]["baseURL"], url)
        self.assertTrue(kiln["options"]["apiKey"].startswith(
            "{file://wsl.localhost/Ubuntu/"))
        self.assertEqual(self.read(self.win_oc)["model"], "kiln/" + ALIAS)
        kiln = self.read(self.win_pi)["providers"]["kiln"]
        self.assertEqual(kiln["baseUrl"], url)
        self.assertTrue(kiln["apiKey"].startswith(
            "!cat '//wsl.localhost/Ubuntu/"))
        settings = os.path.join(os.path.dirname(self.win_pi), "settings.json")
        self.assertEqual(self.read(settings)["defaultModel"], ALIAS)
        self.assertIn("OpenCode (Windows)", out)
        self.assertIn("pi (Windows)", out)
        # Shown as Windows names it.
        self.assertIn("\\\\wsl.localhost\\Ubuntu\\", out)

    def test_a_side_kiln_was_never_asked_into_is_left_alone(self):
        self.put(self.oc, OLD_OPENCODE)
        self.put(self.win_oc, {"model": "other/big"})
        self.run_main()
        self.assertEqual(self.read(self.win_oc), {"model": "other/big"})
        self.assertEqual(self.read(self.oc)["model"], "kiln/" + ALIAS)


class Wiring(unittest.TestCase):
    """Every kiln start runs it once the server answers, before the
    tunnel, so a start without one runs it too; the benchmark does not."""

    def read(self, *parts):
        with open(os.path.join(ROOT, *parts), encoding="utf-8") as fh:
            return fh.read()

    # Through the ready hooks with no URL, which run before the tunnel
    # (kiln/core/features.py); clients.main checks KILN_NO_CLIENTS.
    def test_unix_start_script(self):
        text = self.read("scripts", "unix", "start.sh")
        ready = text.index('echo "Server is ready."')
        follow = text.index("kiln_hooks ready\n")
        self.assertLess(ready, follow)
        self.assertLess(follow, text.index("Starting Cloudflare tunnel"))

    def test_windows_start(self):
        text = self.read("scripts", "windows", "start.bat")
        call = text.index("call :hooks ready\n")
        self.assertLess(text.index(":ready"), call)
        # The public URL step follows the local hooks. Earlier checks
        # decide whether a switch can keep the existing tunnel.
        self.assertLess(call, text.index("if defined KILN_NO_TUNNEL ("))
        self.assertIn('"%~dp0..\\..\\kiln\\__main__.py" hooks %*', text)

    def test_the_ready_hook_is_clients_main(self):
        from kiln.core import features
        calls = []
        with mock.patch.object(clients, "main", calls.append):
            features.run_hook("ready", settings={"features": {}})
        self.assertEqual(calls, [[]])
        calls.clear()
        # Off, or with client_config off, it does not run.
        for off in ("clients", "client_config"):
            with mock.patch.object(clients, "main", calls.append):
                features.run_hook("ready", settings={"features": {off: False}})
            self.assertEqual(calls, [], off)

    def test_the_benchmark_turns_it_off(self):
        self.assertEqual(bench.BENCH_ENV.get("KILN_NO_CLIENTS"), "1")

    @unittest.skipIf(os.name == "nt", "lib_features.sh is the Unix half")
    def test_kiln_hooks_runs_python_and_never_fails(self):
        lib = os.path.join(ROOT, "scripts", "unix", "lib_features.sh")
        with tempfile.TemporaryDirectory() as tmp:
            marker = os.path.join(tmp, "ran")
            fake = os.path.join(tmp, "py")
            with open(fake, "w") as fh:
                fh.write('#!/bin/sh\necho "$1 $2 $3" > %s\nexit 3\n' % marker)
            os.chmod(fake, 0o755)
            script = ('. "$1"; KILN_PY="$2"; kiln_hooks ready; '
                      'echo done')
            # Without Python, nothing.
            r = subprocess.run(["bash", "-c", script, "-", lib, ""],
                               cwd=tmp, capture_output=True, text=True)
            self.assertEqual(r.stdout.strip(), "done", r.stderr)
            self.assertFalse(os.path.exists(marker))
            r = subprocess.run(["bash", "-c", "set -e; " + script, "-", lib,
                                fake], cwd=tmp, capture_output=True,
                               text=True)
            # A failure in it never fails the start, even under set -e.
            self.assertEqual(r.stdout.strip(), "done", r.stderr)
            with open(marker) as fh:
                self.assertEqual(fh.read().strip(),
                                 "kiln/__main__.py hooks ready")


if __name__ == "__main__":
    unittest.main(verbosity=2)
