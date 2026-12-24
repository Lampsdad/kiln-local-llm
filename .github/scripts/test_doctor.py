"""kiln doctor against a temporary checkout and an ephemeral loopback server."""
import hermetic  # noqa: F401  (first: moves this to a private copy)
import contextlib
from http.server import BaseHTTPRequestHandler
import io
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from http_fixture import start_server
from test_gguf import write_gguf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.dont_write_bytecode = True
from kiln.core import config, control, hardware, plan, server  # noqa: E402
from kiln.features import cursor, doctor, opencode, pi_agent, tunnel  # noqa: E402

KEY = "private test value"
ALIAS = hardware.MODELS["4b"]["alias"]
AUTH_ERROR = {"error": {"type": "authentication_error", "message": KEY}}
TOOL_CALL = {"type": "function", "id": "example", "function": {
    "name": "kiln_echo", "arguments": '{"word":"kiln"}'}}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        self.handle_request(None)

    def do_POST(self):
        self.handle_request(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))

    def handle_request(self, payload):
        fixture = self.server.fixture
        auth = self.headers.get("Authorization")
        fixture.seen.append((self.path, auth, payload))
        route = self.path if payload is None else "tools" if "tools" in payload else "chat"
        if (fixture.guard_health or self.path != "/health") and fixture.guard and (
                auth != "Bearer " + KEY):
            status, body = 401, AUTH_ERROR
        else:
            status, body = fixture.responses.get(route, (404, {}))
        self.send_response_only(status)
        if fixture.named:
            self.send_header("Server", "llama.cpp")
        if status == 302:
            self.send_header("Location", "/other")
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())


def completion(**msg):
    return 200, {"choices": [{"message": {"role": "assistant", **msg}}]}


class Doctor(unittest.TestCase):
    def patch(self, module, name, value):
        p = mock.patch.object(module, name, value)
        self.addCleanup(p.stop)
        return p.start()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        self.patch(config, "PATH", str(root / "config.json"))
        self.patch(server, "KEY_FILE", str(root / "api_key.txt"))
        self.patch(plan, "MODELS_DIR", str(root))
        self.patch(cursor, "PENDING", str(root / "pending.json"))
        self.patch(cursor, "RECORD", str(root / "record.json"))
        self.patch(tunnel, "TUNNEL_ERROR", str(root / "tunnel-error"))
        self.patch(opencode, "config_paths", lambda *_: [str(root / "opencode.jsonc")])
        self.patch(pi_agent, "config_path", lambda _: str(root / "models.json"))
        self.patch(control, "processes", lambda *args: (False, False))
        self.patch(control, "llama_facts", lambda: dict(installed=True, build="13500", mtp=True))
        self.patch(hardware, "detect_gpu", lambda: (16384, "Test GPU", "nvidia"))
        self.patch(hardware, "gpu_now", lambda: {"used_mib": 1024})
        self.patch(hardware, "detect_ram_mib", lambda: 32768)
        self.patch(hardware, "detect_free_disk_mib", lambda _: 65536)
        self.patch(control, "kiln_facts", mock.Mock(side_effect=AssertionError("update check")))
        self.patch(hardware, "installed_build_is_cuda", lambda: True)
        self.driver = SimpleNamespace(stdout="Driver Version: 610.21   CUDA UMD Version: 13.5",
                                      stderr="")
        self.patch(control, "run", lambda argv, **kwargs: self.driver if argv[0] == "nvidia-smi"
                   else SimpleNamespace(stdout="v1.2.3-4-g1234567", stderr=""))
        Path(server.KEY_FILE).write_text(KEY)
        fam = hardware.MODELS["4b"]
        self.quant = fam["quants"][0][0]
        self.weights = root / hardware.weights_file(fam, self.quant)
        write_gguf(self.weights, {}, [("a", 128)])
        changed = dict(fam, quants=[(self.quant, self.weights.stat().st_size)])
        self.patch(hardware, "MODELS", dict(hardware.MODELS, **{"4b": changed}))
        self.guard, self.guard_health, self.named = True, False, True
        self.seen = []
        self.responses = {
            "/health": (200, {"status": "ok"}),
            "/v1/models": (200, {"data": [{"id": ALIAS, "owned_by": "llamacpp"}]}),
            "/props": (200, {"model_path": str(self.weights), "n_ctx": 65536}),
            "chat": completion(content=KEY),
            "tools": completion(tool_calls=[TOOL_CALL]),
        }
        http = start_server(Handler)
        self.addCleanup(http.server_close)
        self.addCleanup(http.shutdown)
        http.fixture = self
        self.port = http.server_port
        self.patch(control, "server_port", lambda _: self.port)
        self.url = "http://127.0.0.1:%d/v1" % self.port

    def report(self, *flags):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = doctor.main(["--json", *flags])
        text = buf.getvalue()
        for private in (KEY, self.root.name, "trycloudflare.com", "example.invalid"):
            self.assertNotIn(private, text)
        result = json.loads(text)
        self.assertEqual(code, 0 if result["ok"] else 1)
        self.rows = {c["name"]: c for c in result["checks"]}
        return result

    def test_model_answers_and_returns_a_correct_call(self):
        self.assertTrue(self.report()["ok"])
        self.assertIn("v1.2.3-4-g1234567", self.rows["System"]["detail"])
        for name in ("Hardware", "Driver", "Model files", "API key", "Chat", "Tool call"):
            self.assertEqual(self.rows[name]["status"], "ok")
        self.assertEqual([p for p, _, _ in self.seen], [
            "/health", "/v1/models", "/props", "/v1/chat/completions",
            "/v1/chat/completions"])
        self.assertIsNone(self.seen[0][1])
        self.assertTrue(all(a == "Bearer " + KEY for _, a, _ in self.seen[1:]))
        self.assertEqual(self.seen[-1][2]["tools"], [doctor.TOOL])
        self.assertEqual(self.seen[-1][2]["model"], ALIAS)
        self.assertEqual(self.seen[-2][2]["chat_template_kwargs"], {"enable_thinking": False})
        self.assertFalse(Path(config.PATH).exists())
        self.assertEqual(Path(server.KEY_FILE).read_text(), KEY)

    def test_driver_and_space_before_download(self):
        self.patch(doctor.platform, "environment", lambda: "windows")
        self.driver.stdout = "Driver Version: 550.00   CUDA Version: 12.8"
        self.assertIn("CUDA 13", self.report()["next"])
        self.driver.stdout = "Driver Version: 610.21   CUDA UMD Version: 13.5"
        self.patch(server, "listening", lambda _: False)
        self.patch(hardware, "detect_free_disk_mib", lambda _: 30)
        self.weights.unlink()
        self.assertIn("free space", self.report()["next"])
        self.assertEqual(self.rows["Disk space"]["status"], "warn")

    def test_gpu_in_use_before_start(self):
        self.patch(server, "listening", lambda _: False)
        self.patch(hardware, "gpu_now", lambda: {"used_mib": 16380})
        self.patch(plan, "planned_ctx", lambda variant, files, vram: 100000 if vram > 4000 else 0)
        self.assertIn("Free GPU memory", self.report()["next"])
        self.assertEqual(self.rows["Fit"]["status"], "warn")

    def test_minimum_build_and_split_weights(self):
        fam = hardware.MODELS["qwen4-35b"]
        self.weights.unlink()
        parts = [self.root / f for f in hardware.weights_files(fam, "Q4_K")]
        for p in parts:
            write_gguf(p, {}, [("a", 128)])
        self.patch(server, "listening", lambda _: False)
        self.patch(control, "llama_facts", lambda: dict(installed=True, build="9200", mtp=True))
        self.assertEqual(self.report()["next"], "kiln update")
        self.assertEqual(self.rows["Model files"]["status"], "warn")
        parts[0].write_bytes(b"broken")
        self.report()
        self.assertEqual(self.rows["Model files"]["status"], "fail")
        parts[0].unlink()
        self.assertEqual(self.report()["next"], "kiln get")

    def test_no_inference_and_older_guarded_health(self):
        self.guard_health, self.named = True, False
        self.assertTrue(self.report("--no-inference")["ok"])
        self.assertEqual(self.rows["Inference"]["status"], "skip")
        self.assertFalse(any(payload for _, _, payload in self.seen))
        self.assertEqual([p for p, _, _ in self.seen[:2]], ["/health", "/health"])

    def test_wrong_key_even_when_health_is_guarded(self):
        Path(server.KEY_FILE).write_text("different")
        for self.guard_health in (True, False):
            self.assertFalse(self.report()["ok"])
            self.assertIn("Rejected", self.rows["API key"]["detail"])
            self.assertFalse(any(payload for _, _, payload in self.seen))

    def test_no_key_is_created(self):
        Path(server.KEY_FILE).unlink()
        self.assertFalse(self.report()["ok"])
        self.assertEqual(self.rows["API key"]["status"], "fail")
        self.assertFalse(Path(server.KEY_FILE).exists())
        self.assertFalse(any(a or payload for _, a, payload in self.seen))

    def test_foreign_listener_never_gets_key_or_redirect(self):
        self.named = self.guard = False
        for status in (200, 302):
            self.responses["/v1/models"] = status, {"data": [{"id": KEY}]}
            self.assertFalse(self.report()["ok"])
            self.assertEqual(self.rows["Server"]["status"], "fail")
        self.assertTrue(all(path != "/other" and not auth and not payload
                            for path, auth, payload in self.seen))

    def test_busy_or_loading_skips_generation(self):
        self.responses["/health"] = 503, {"error": {"message": KEY}}
        self.patch(plan, "planned_ctx", lambda *args: 0)
        report = self.report()
        self.assertFalse(report["ok"])
        self.assertEqual(self.rows["Fit"]["status"], "warn")
        self.assertEqual(report["next"], "Wait and retry kiln doctor")
        self.assertIn("loading", self.rows["Server"]["detail"])
        self.assertEqual(len(self.seen), 1)

    def test_a_loading_model_is_not_other_programs_memory(self):
        # Loading, it holds the memory it needs, so little is free.
        self.patch(hardware, "gpu_now", lambda: {"used_mib": 16380})
        self.patch(plan, "planned_ctx", lambda variant, files, vram: 100000 if vram > 4000 else 0)
        self.responses["/health"] = 503, {"error": {"message": "Loading model"}}
        self.report()
        self.assertNotIn("Fit", self.rows)
        # Before it listens, only its process says so.
        self.patch(server, "listening", lambda _: False)
        self.patch(control, "processes", lambda *args: (True, False))
        self.report()
        self.assertNotIn("Fit", self.rows)

    def test_a_server_failure_comes_before_a_fit_or_disk_warning(self):
        self.patch(plan, "planned_ctx", lambda *args: 0)
        self.responses["/health"] = 500, {}
        self.assertIn("owns the port", self.report()["next"])
        self.assertEqual(self.rows["Fit"]["status"], "warn")
        # Stopped: making room comes before the start that needs it.
        self.patch(server, "listening", lambda _: False)
        self.assertIn("smaller setup", self.report()["next"])

    def test_a_tunnel_left_open_is_reported(self):
        self.patch(control, "processes", lambda *args: (False, True))
        self.patch(tunnel, "tunnel_url",
                   lambda: "https://example.trycloudflare.com")
        for on in (True, False):    # a switch is no reason to hide it
            config.set_enabled("tunnel", on)
            with mock.patch.object(server, "listening", lambda _: False):
                self.report()
            self.assertEqual((self.rows["tunnel"]["status"],
                              self.rows["tunnel"]["fix"]),
                             ("warn", "kiln stop"))
        config.set_enabled("tunnel", True)
        Path(server.KEY_FILE).write_text("different")
        self.report()
        self.assertEqual(self.rows["tunnel"]["fix"], "kiln stop")
        # kiln's own server, on the key from before `kiln key rotate`.
        with mock.patch.object(control, "processes", lambda *args: (True, True)):
            self.report()
        self.assertEqual(self.rows["API key"]["status"], "fail")
        self.assertEqual(self.rows["tunnel"]["status"], "ok")
        # Behind a model that is still loading it is expected.
        self.responses["/health"] = 503, {"error": {}}
        self.report()
        self.assertEqual(self.rows["tunnel"]["status"], "ok")

    def test_empty_chat_or_http_error_stops_before_tool_request(self):
        for self.responses["chat"] in (completion(content="  "), (400, AUTH_ERROR),
                                       (200, {"choices": [None]})):
            self.assertFalse(self.report()["ok"])
            self.assertEqual(self.rows["Chat"]["status"], "fail")
            self.assertNotIn("Tool call", self.rows)

    def test_bad_tool_output_is_a_failure_without_echoing_it(self):
        for calls in ([], [None], [TOOL_CALL, TOOL_CALL],
                      [{"function": {"name": "kiln_echo", "arguments": KEY}}],
                      [{"function": {"name": "other", "arguments": '{"word":"kiln"}'}}]):
            self.responses["tools"] = completion(tool_calls=calls)
            self.assertFalse(self.report()["ok"])
            self.assertEqual(self.rows["Chat"]["status"], "ok")
            self.assertEqual(self.rows["Tool call"]["status"], "fail")

    def test_no_setup_order_and_damaged_weights(self):
        self.patch(server, "listening", lambda _: False)
        self.weights.write_bytes(b"not a model")
        self.assertIn("kiln get 4b", self.report()["next"])
        self.weights.unlink()
        self.assertEqual(self.report()["next"], "kiln get")
        self.patch(control, "llama_facts", lambda: dict(installed=False, build="", mtp=False))
        self.patch(doctor.platform, "windows_build_only", lambda: False)
        self.assertEqual(self.report()["next"], "kiln setup")

    def test_unknown_alias_omitted_and_no_generation(self):
        self.responses["/v1/models"][1]["data"][0]["id"] = KEY
        self.report()
        self.assertEqual(self.rows["Inference"]["status"], "skip")
        self.assertFalse(any(payload for _, _, payload in self.seen))

    def test_effort_model_gets_its_supported_thinking_level(self):
        fam = hardware.MODELS["glimmer-30b"]
        self.responses["/v1/models"][1]["data"][0]["id"] = fam["alias"]
        self.report()
        for _, _, payload in self.seen[-2:]:
            self.assertEqual(payload["reasoning_effort"], "low")
            self.assertNotIn("chat_template_kwargs", payload)

    def test_stale_models_and_hidden_provider(self):
        model = {"name": "Test", "alias": "stale", "ctx": 65536, "vision": False}
        doc = {"provider": {"kiln": opencode.provider_block(self.url, [model])}}
        path = Path(opencode.config_path(None))
        path.write_text(json.dumps(doc))
        self.report()
        self.assertIn("Model missing", self.rows["opencode"]["detail"])
        doc["disabled_providers"] = ["kiln"]
        path.write_text(json.dumps(doc))
        self.report()
        self.assertIn("hidden", self.rows["opencode"]["detail"])

    def test_local_configs_checked_without_running_client_or_key_command(self):
        model = {"name": "Test", "alias": ALIAS, "ctx": 65536, "vision": False}
        for cli in (opencode, pi_agent):
            cfg = {cli.KEY: {"kiln": cli.provider_block(self.url, [model])}}
            Path(cli.config_path(None)).write_text(json.dumps(cfg), encoding="utf-8")
        self.assertTrue(self.report()["ok"])
        for name in ("opencode", "pi"):
            self.assertEqual(self.rows[name]["status"], "ok")
        cfg["providers"]["kiln"]["apiKey"] = "!echo " + KEY
        Path(pi_agent.config_path(None)).write_text(json.dumps(cfg))
        Path(opencode.config_path(None)).write_text("not json " + KEY)
        self.assertTrue(self.report()["ok"])
        for name in ("opencode", "pi"):
            self.assertEqual(self.rows[name]["status"], "warn")
        config.set_enabled("opencode", False)
        config.set_enabled("pi", False)
        self.report()
        self.assertNotIn("opencode", self.rows)
        self.assertNotIn("pi", self.rows)

    def test_cursor_and_tunnel_report_only_local_evidence(self):
        url = "https://example.trycloudflare.com/v1"
        db = self.root / "cursor.db"
        con = sqlite3.connect(db)
        with con:
            con.execute("create table ItemTable (key text, value text)")
            data = {"useOpenAIKey": True, "openAIBaseUrl": url}
            con.execute("insert into ItemTable values (?,?)", (cursor.KEY, json.dumps(data)))
        con.close()
        Path(cursor.RECORD).write_text(json.dumps({"db": str(db), "url": url}))
        self.patch(control, "processes", lambda *args: (True, True))
        self.patch(tunnel, "tunnel_url", lambda: url[:-3])
        self.report()
        self.assertEqual(self.rows["cursor"]["status"], "ok")
        self.assertIn("untested", self.rows["tunnel"]["detail"])
        Path(cursor.PENDING).write_text('{"op":"connect"}')
        self.report()
        self.assertIn("Quit Cursor", self.rows["cursor"]["fix"])
        Path(tunnel.TUNNEL_ERROR).write_text("private: " + KEY)
        self.patch(control, "processes", lambda *args: (True, False))
        self.report()
        self.assertEqual(self.rows["tunnel"]["status"], "warn")

    def test_text_report_omits_raw_responses_and_client_urls(self):
        block = opencode.provider_block("https://example.invalid", [])
        Path(opencode.config_path(None)).write_text(json.dumps({"provider": {"kiln": block}}))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(doctor.main([]), 0)
        for private in (KEY, self.root.name, "example.invalid"):
            self.assertNotIn(private, buf.getvalue())
        self.assertIn("different endpoint", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
