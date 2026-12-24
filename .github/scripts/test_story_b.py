#!/usr/bin/env python3
"""User stories for daily use, run through kiln.sh as a user types it:
start, stop, status, switch, slots, optimize, doctor, share, the three
clients and the judge. One test per acceptance criterion, taken from
README.md, docs/reference.md and docs/clients.md rather than from the
code.

Hermetic: each test copies kiln.sh, kiln/ and scripts/ into a temp folder
with a HOME of its own, and moves kiln's port there to a free one. The
programs kiln runs are stand-ins on a PATH of the test's own: nvidia-smi
(a card whose used memory the test sets), cloudflared (prints a quick
tunnel address, forwards nothing) and llama-server (answers /health,
/props, /slots, /v1/models and /v1/chat/completions, and can be told to
crash, run out of memory, load slowly or be busy). The weights are GGUF
headers in sparse files of the catalog's size. No clipboard, Cursor
profile or coding tool of this machine's is touched.

A start takes about two seconds, most of it kiln's own waiting, so the
whole file runs six boxes at a time (load_tests). One test by name runs
as usual.
"""
import hermetic  # noqa: F401  (first: moves this to a private copy)
import concurrent.futures
import contextlib
import http.server
import json
import os
import random
import re
import shutil
import signal
import socket
import sqlite3
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True
from kiln.core import hardware  # noqa: E402

CURSOR_KEY = ("src.vs.platform.reactivestorage.browser."
              "reactiveStorageServiceImpl.persistentStorage.applicationUser")
READY = "Press Ctrl+C"
AT_ONCE = 6
# What a shell runs in the background is deaf to Ctrl+C, and so is all it
# starts: these tests may be one such job.
HEARS_CTRL_C = ("import os, signal, sys; signal.signal(signal.SIGINT, signal.SIG_DFL); "
                "os.execv(sys.argv[1], sys.argv[1:])")

# llama-server, as far as kiln can tell. `state` is a JSON file the test
# rewrites while it runs; every launch's arguments go to `launches`.
LLAMA = r'''
import json, os, socketserver, sys, threading, time
from http.server import BaseHTTPRequestHandler, HTTPServer
here = os.path.dirname(os.path.abspath(__file__))
argv = sys.argv[1:]
def opt(name, default=""):
    return argv[argv.index(name) + 1] if name in argv else default
def state():
    try:
        with open(os.path.join(here, "state.json")) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}
with open(os.path.join(here, "launches"), "a") as fh:
    fh.write(json.dumps(argv) + "\n")
log = open(opt("--log-file", os.devnull), "a")
def say(text):
    log.write(text + "\n")
    log.flush()
    print(text, flush=True)
ctx, slots = int(opt("--ctx-size", "4096")), int(opt("--parallel", "1"))
model, alias = opt("--model"), opt("--alias")
key = open(opt("--api-key-file")).read().strip()
st = state()
born, load = time.time(), float(st.get("load", 0))
say("main: loading model %s" % model)
if st.get("crash") and st["crash"] in model:
    say("llama_model_load: error loading model: tensor 'blk.0' is corrupt")
    sys.exit(1)
if ctx > int(st.get("fits", 1 << 30)):
    say("ggml_backend_cuda_buffer_type_alloc_buffer: failed to allocate CUDA0 buffer")
    say("llama_init_from_model: failed to initialize the context: out of memory")
    sys.exit(1)
class Handler(BaseHTTPRequestHandler):
    server_version, sys_version = "llama.cpp", ""
    def version_string(self):
        return "llama.cpp"
    def log_message(self, *args):
        pass
    def reply(self, code, doc):
        body = json.dumps(doc).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def refused(self):
        if time.time() - born < load:
            self.reply(503, {"error": {"code": 503, "message": "Loading model",
                                       "type": "unavailable_error"}})
        elif self.path != "/health" and self.headers.get("Authorization") != "Bearer " + key:
            self.reply(401, {"error": {"code": 401, "message": "Invalid API Key",
                                       "type": "authentication_error"}})
        else:
            return False
        return True
    def do_GET(self):
        if self.refused():
            return
        if self.path == "/health":
            self.reply(200, {"status": "ok"})
        elif self.path == "/v1/models":
            self.reply(200, {"object": "list", "data": [
                {"id": alias, "object": "model", "owned_by": "llamacpp"}]})
        elif self.path == "/props":
            self.reply(200, {"default_generation_settings": {"n_ctx": ctx},
                             "total_slots": slots, "model_path": model,
                             "modalities": {"vision": "--mmproj" in argv}})
        elif self.path == "/slots":
            busy = bool(state().get("busy"))
            self.reply(200, [{"id": i, "is_processing": busy and i == 0}
                             for i in range(slots)])
        else:
            self.reply(404, {"error": {"message": "not found"}})
    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.refused():
            return
        req, now = json.loads(body.decode()), state()
        with open(os.path.join(here, "asked"), "a") as fh:
            fh.write(json.dumps(req) + "\n")
        if now.get("fail"):
            self.reply(500, {"error": {"code": 500, "message": "boom"}})
            return
        msg = {"role": "assistant", "content": now.get("say", "OK")}
        if req.get("tools"):
            msg = {"role": "assistant", "content": None, "tool_calls": [
                {"id": "1", "type": "function", "function": {
                    "name": "kiln_echo", "arguments": '{"word": "kiln"}'}}]}
        self.reply(200, {"object": "chat.completion", "model": alias, "choices": [
            {"index": 0, "finish_reason": "stop", "message": msg}]})
class Server(socketserver.ThreadingMixIn, HTTPServer):
    daemon_threads = True
    def server_bind(self):
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = "localhost", int(opt("--port"))
# On this machine only, whatever --host says: a test opens nothing.
srv = Server(("127.0.0.1", int(opt("--port"))), Handler)
def orphan(parent=os.getppid()):
    while os.getppid() == parent:
        time.sleep(0.2)
    os._exit(1)
threading.Thread(target=orphan, daemon=True).start()
say("server is listening")
srv.serve_forever()
'''

# A copy of bash under the program's own name runs these: macOS's ps names
# a script's interpreter, so a script would never be recognised there.
LLAMA_BODY = r'''
"$STORY_PYTHON" "$(dirname "$0")/llama.py" "$@" &
child=$!
trap 'kill $child 2>/dev/null; wait $child 2>/dev/null; exit 143' TERM INT HUP
wait $child
exit $?
'''
CLOUDFLARED_BODY = r'''
here="$(dirname "$0")"
if [ -f "$here/refuse" ]; then
    echo 'ERR Error unmarshaling QuickTunnel response: error code: 1015 status 429 Too Many Requests'
    exit 1
fi
n=$(($(cat "$here/count" 2>/dev/null || echo 0) + 1))
echo "$n" > "$here/count"
echo "INF |  https://quiet-story-$n.trycloudflare.com  |"
trap 'exit 0' TERM INT HUP
while :; do sleep 1 & wait $!; done
'''
HELP = ("--spec-type [draft-mtp|draft-dflash2] --kv-unified --cache-ram N "
        "--spec-draft-sampling --slot-prompt-similarity")

CLAIMED = set()


def free_port():
    """A port nothing listens on, below the range the system hands out."""
    for _ in range(200):
        port = random.randint(20000, 30000)
        if port in CLAIMED:
            continue
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
            except OSError:
                continue
        CLAIMED.add(port)
        return port
    raise RuntimeError("no free port found")


def write(path, text, mode=0o644):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.chmod(path, mode)


def read(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.read()
    except OSError:
        return ""


def pid_alive(pid):
    out = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)],
                         stdout=subprocess.PIPE).stdout.decode().strip()
    return bool(out) and not out.startswith("Z")


class Start:
    """A `kiln start` (or a switch) left running in its own terminal."""

    def __init__(self, box, args, env):
        self.path = os.path.join(box.tmp, "start-%d.out" % len(box.starts))
        with open(self.path, "w") as fh:
            self.proc = subprocess.Popen(
                [sys.executable, "-c", HEARS_CTRL_C, box.kiln_sh] + list(args),
                stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT,
                env=box.environ(env), cwd=box.home, start_new_session=True)

    @property
    def out(self):
        return read(self.path)

    def wait_for(self, text, timeout=30):
        end = time.monotonic() + timeout
        while text not in self.out:
            if self.proc.poll() is not None and text not in self.out:
                raise AssertionError("the start ended (%s) without %r:\n%s"
                                     % (self.proc.returncode, text, self.out))
            if time.monotonic() > end:
                raise AssertionError("no %r after %d s:\n%s" % (text, timeout, self.out))
            time.sleep(0.05)
        return self

    def interrupt(self):
        """Ctrl+C: the terminal sends it to the whole foreground group."""
        os.killpg(self.proc.pid, signal.SIGINT)


class Box:
    """A checkout, a HOME and a PATH of its own."""

    def __init__(self, port=None):
        self.made = tempfile.mkdtemp(prefix="kiln-story-")
        self.tmp = os.path.realpath(self.made)
        self.root = os.path.join(self.tmp, "kiln box")
        self.home = os.path.join(self.tmp, "home")
        self.bin = os.path.join(self.tmp, "bin")
        self.llama = os.path.join(self.root, "llama-bin")
        self.kiln_sh = os.path.join(self.root, "kiln.sh")
        self.starts = []
        self.port = port or free_port()
        self.judge_port = free_port()
        for d in (self.home, self.bin, os.path.join(self.root, "models")):
            os.makedirs(d)
        for name in ("kiln", "scripts"):
            shutil.copytree(os.path.join(ROOT, name), os.path.join(self.root, name),
                            ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy(os.path.join(ROOT, "kiln.sh"), self.kiln_sh)
        # kiln always serves on 8080. Its two halves each say so once.
        for name, line in (("scripts/unix/start.sh", "PORT=%d"),
                           ("kiln/core/server.py", "PORT = %d")):
            path = os.path.join(self.root, *name.split("/"))
            text = read(path)
            if "\n" + line % 8080 + "\n" not in text:
                raise AssertionError("%s no longer says %s" % (name, line % 8080))
            write(path, text.replace("\n" + line % 8080 + "\n",
                                     "\n" + line % self.port + "\n"),
                  os.stat(path).st_mode & 0o777)
        self.programs()

    # ---- the box ---------------------------------------------

    def script(self, name, body):
        write(os.path.join(self.bin, name), "#!/bin/sh\n" + body + "\n", 0o755)

    def programs(self):
        self.script("python3", 'exec "%s" "$@"' % sys.executable)
        self.gpu(used=600)
        self.script("nvidia-smi", r'''gpu="%s"; . "$gpu"
case "$*" in
    *memory.total,name*) echo "$total, NVIDIA GeForce RTX 5090" ;;
    *utilization.gpu*)   echo "3, $used, $total, 60.0, 40" ;;
    *memory.used,memory.total*) echo "$used, $total" ;;
    *name,memory.total*) echo "NVIDIA GeForce RTX 5090, $total MiB" ;;
    *) echo "Driver Version: 610.10    CUDA Version: 13.5" ;;
esac''' % os.path.join(self.tmp, "gpu"))
        # Nothing here may reach the clipboard of whoever runs the tests.
        for name in ("wl-copy", "xclip", "xsel", "pbcopy", "clip.exe"):
            self.script(name, 'cat > "%s"' % os.path.join(self.tmp, "clipboard"))
        self.cf = os.path.join(self.tmp, "cf")
        self.program("cloudflared", self.cf, CLOUDFLARED_BODY)
        self.script("cloudflared", 'exec "%s/cloudflared" "%s/body.sh" "$@"'
                    % (self.cf, self.cf))
        self.build(self.llama, 13600)

    def program(self, name, folder, body):
        os.makedirs(folder, exist_ok=True)
        shutil.copy(shutil.which("bash"), os.path.join(folder, name))
        write(os.path.join(folder, "body.sh"), body)

    def build(self, folder, number):
        """A llama.cpp build: the launcher answers --version and --help,
        and becomes the stand-in server for anything else."""
        real = os.path.join(folder, "real")
        self.program("llama-server", real, LLAMA_BODY)
        write(os.path.join(real, "llama.py"), LLAMA)
        write(os.path.join(folder, "llama-server"), '''#!/bin/sh
case "$1" in
    --version) echo "version: 0.4.0-dev (build %d, commit abcdef0)" >&2; exit ;;
    --help) echo "%s"; exit ;;
esac
here="$(cd "$(dirname "$0")" && pwd)"
exec "$here/real/llama-server" "$here/real/body.sh" "$@"
''' % (number, HELP), 0o755)
        write(os.path.join(folder, "libggml-cuda.so"), "")

    def gpu(self, used, total=32607):
        write(os.path.join(self.tmp, "gpu"), "used=%d\ntotal=%d\n" % (used, total))

    def server_state(self, **state):
        path = os.path.join(self.llama, "real", "state.json")
        write(path + ".new", json.dumps(state))
        os.replace(path + ".new", path)

    def model(self, variant, quant, head="", vision=""):
        """Weights of the catalog's size: a GGUF header in a sparse file."""
        fam = hardware.MODELS[variant]
        parts = hardware.weights_files(fam, quant)
        files = [(n, dict(fam["quants"])[quant] // len(parts)) for n in parts]
        for kind, want in (("mtp_heads", head), ("mmproj", vision)):
            if want:
                files.append((fam[kind][want].local, fam[kind][want].bytes))
        for name, size in files:
            with open(os.path.join(self.root, "models", name), "wb") as fh:
                fh.write(b"GGUF" + struct.pack("<IQQ", 3, 1, 0) + struct.pack("<Q", 1)
                         + b"a" + struct.pack("<IQIQ", 1, size // 4, 0, 0))
                fh.truncate(size)

    def environ(self, extra=None):
        env = {"HOME": self.home, "PATH": self.bin + ":/usr/bin:/bin:/usr/sbin:/sbin",
               "LANG": "C.UTF-8", "TMPDIR": self.tmp, "USER": "story",
               "PYTHONDONTWRITEBYTECODE": "1", "KILN_NO_UPDATE_CHECK": "1",
               "KILN_JUDGE_PORT": str(self.judge_port), "STORY_PYTHON": sys.executable}
        env.update(extra or {})
        return env

    def kiln(self, *args, rc=0, timeout=60, **env):
        proc = subprocess.run([self.kiln_sh] + list(args), cwd=self.home,
                              env=self.environ(env), stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              timeout=timeout)
        out, err = proc.stdout.decode("utf-8", "replace"), proc.stderr.decode("utf-8", "replace")
        self.stdout = out
        if rc is not None and proc.returncode != rc:
            raise AssertionError("kiln %s: exit %s, not %s\n%s%s" % (
                " ".join(args), proc.returncode, rc, out, err))
        return out + err

    def begin(self, *args, **env):
        start = Start(self, args, env)
        self.starts.append(start)
        return start

    def start(self, *args, tunnel=False, **env):
        """kiln start, once it says it is up."""
        if not tunnel:
            env.setdefault("KILN_NO_TUNNEL", "1")
        return self.begin("start", *args, **env).wait_for(READY)

    def end(self):
        with contextlib.suppress(subprocess.SubprocessError, OSError, AssertionError):
            self.kiln("stop", rc=None, timeout=30)
        for start in self.starts:
            with contextlib.suppress(OSError):
                os.killpg(start.proc.pid, signal.SIGKILL)
            start.proc.wait()
        # Whatever is left names the box it came from.
        for _ in range(3):
            pids = subprocess.run(["pgrep", "-f", re.escape(self.tmp)],
                                  stdout=subprocess.PIPE).stdout.split()
            for pid in pids:
                with contextlib.suppress(OSError):
                    os.kill(int(pid), signal.SIGKILL)
            if not pids:
                break
            time.sleep(0.1)
        shutil.rmtree(self.made, ignore_errors=True)

    # ---- what a user or a client sees -------------------------

    def key(self):
        return read(os.path.join(self.root, "api_key.txt")).strip()

    def ask(self, path, key=None, port=None, payload=None, headers=None):
        """(status, JSON) from this machine; (0, None) when nothing answers."""
        req = urllib.request.Request("http://127.0.0.1:%d%s" % (port or self.port, path),
                                     data=json.dumps(payload).encode() if payload else None,
                                     headers=dict(headers or {}))
        if key is None:
            key = self.key()
        if key:
            req.add_header("Authorization", "Bearer " + key)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(req, timeout=10) as r:
                return r.status, json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            e.close()
            return e.code, None
        except OSError:
            return 0, None

    def serving(self):
        """The alias that answers on kiln's port, or ""."""
        status, doc = self.ask("/v1/models")
        return doc["data"][0]["id"] if status == 200 else ""

    def launches(self):
        """The arguments of every llama-server started, oldest first."""
        return [json.loads(line) for line in
                read(os.path.join(self.llama, "real", "launches")).splitlines()]

    def flag(self, name, launch=-1):
        argv = self.launches()[launch]
        return argv[argv.index(name) + 1] if name in argv else ""

    def pids(self, pattern):
        out = subprocess.run(["pgrep", "-f", pattern], stdout=subprocess.PIPE).stdout
        return [int(p) for p in out.split() if pid_alive(int(p))]

    def server_pids(self):
        return self.pids(re.escape(os.path.join(self.llama, "real", "body.sh")))

    def address(self):
        """The public address the last tunnel printed, ending /v1."""
        return "https://quiet-story-%s.trycloudflare.com/v1" % read(
            os.path.join(self.cf, "count")).strip()

    def questions(self):
        """How many replies the model was asked for."""
        return len(read(os.path.join(self.llama, "real", "asked")).splitlines())

    def fails(self, *args, **env):
        """A start that must end by itself, with an error: what it said."""
        env.setdefault("KILN_NO_TUNNEL", "1")
        start = self.begin("start", *args, **env)
        code = start.proc.wait(40)
        if code == 0:
            raise AssertionError("the start says it went well:\n" + start.out)
        return start.out

    def tunnels(self):
        return self.pids(re.escape(os.path.join(self.cf, "body.sh")))

    def until(self, what, ask, timeout=20):
        end = time.monotonic() + timeout
        while not ask():
            if time.monotonic() > end:
                raise AssertionError("not within %d s: %s" % (timeout, what))
            time.sleep(0.1)


    # ---- the coding tools' own settings -----------------------

    def cursor_db(self):
        base = ("Library/Application Support" if sys.platform == "darwin" else ".config")
        return os.path.join(self.home, base, "Cursor/User/globalStorage/state.vscdb")

    def cursor(self, settings=None):
        """Cursor's settings now, or with some given, a profile that has them."""
        db = self.cursor_db()
        if settings is not None:
            os.makedirs(os.path.dirname(db), exist_ok=True)
        with contextlib.closing(sqlite3.connect(db)) as con:
            if settings is not None:
                con.execute("CREATE TABLE IF NOT EXISTS ItemTable "
                            "(key TEXT UNIQUE ON CONFLICT REPLACE, value BLOB)")
                con.execute("INSERT INTO ItemTable VALUES (?, ?)",
                            (CURSOR_KEY, json.dumps(settings)))
                con.execute("INSERT INTO ItemTable VALUES ('other', 'untouched')")
                con.commit()
            row = con.execute("SELECT value FROM ItemTable WHERE key=?", (CURSOR_KEY,))
            return json.loads(row.fetchone()[0])


@unittest.skipIf(sys.platform == "win32", "kiln.sh is the Unix half")
class Story(unittest.TestCase):
    """Each test in a box of its own."""
    maxDiff = None

    def setUp(self):
        self.box = Box()
        self.addCleanup(self.box.end)

    def stock(self):
        """The 27B with its head and projector, and the 9B: what most
        stories have on disk."""
        self.box.model("base", "UD-Q5_K_XL", head="q8_0", vision="f16")
        self.box.model("9b", "Q8_0")
        return self.box

    def nothing_left(self, box):
        box.until("the server has gone", lambda: not box.server_pids(), 10)
        box.until("the tunnel has gone", lambda: not box.tunnels(), 10)


class Starting(Story):
    def test_a_bare_start_runs_the_best_model_on_disk(self):
        box = self.stock()
        box.model("gemma-12b", "UD-Q5_K_XL")
        box.start()
        self.assertEqual(box.serving(), "qwen3.8-27b")

    def test_a_default_model_is_what_a_bare_start_runs(self):
        box = self.stock()
        box.kiln("default", "9b")
        box.start()
        self.assertEqual(box.serving(), "qwen3.8-9b")

    def test_no_mtp_trades_the_head_for_a_larger_window(self):
        box = self.stock()
        box.start("base", "--no-mtp")
        self.assertNotIn("--spec-type", box.launches()[-1])
        # The README's 32 GB card opens 112K with the head.
        self.assertGreater(int(box.flag("--ctx-size")), 112 * 1024)

    def test_no_mtp_is_not_told_that_the_head_is_missing(self):
        box = self.stock()
        start = box.begin("start", "base", "--no-mtp", KILN_NO_TUNNEL="1")
        start.wait_for("speculative decoding")
        self.assertNotIn("no MTP head for this build", start.out)

    def test_quant_picks_the_file_to_load(self):
        box = self.stock()
        box.model("base", "UD-Q4_K_XL")
        box.start("base", QUANT="UD-Q4_K_XL")
        self.assertIn("UD-Q4_K_XL", box.flag("--model"))

    def test_a_missing_quant_names_the_command_that_gets_that_quant(self):
        box = self.stock()
        said = box.fails("base", QUANT="UD-Q4_K_XL")
        self.assertRegex(said, r"QUANT=UD-Q4_K_XL\b.*kiln\.sh get|kiln\.sh get.*UD-Q4_K_XL")

    def test_no_tunnel_means_no_public_address(self):
        box = self.stock()
        start = box.start("9b", KILN_NO_TUNNEL="1")
        self.assertEqual(box.tunnels(), [])
        self.assertNotIn("trycloudflare", start.out)
        self.assertIn("http://localhost:%d/v1" % box.port, start.out)

    def test_a_port_another_program_holds_is_left_to_it(self):
        box = self.stock()

        class Quiet(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.end_headers()

            def log_message(self, *args):
                pass
        other = http.server.HTTPServer(("127.0.0.1", box.port), Quiet)
        self.addCleanup(other.server_close)
        self.addCleanup(other.shutdown)
        threading.Thread(target=other.serve_forever, daemon=True).start()
        self.assertIn("another program is using port %d" % box.port, box.fails())
        self.assertEqual((box.launches(), box.tunnels()), ([], []))

    def test_a_model_that_crashes_on_load_ends_the_start(self):
        box = self.stock()
        box.server_state(crash="9B")
        self.assertIn("server.log", box.fails("9b", KILN_NO_TUNNEL=""))
        # Only running out of memory is worth another try.
        self.assertEqual(len(box.launches()), 1)
        self.assertEqual(box.tunnels(), [])

    def test_out_of_memory_tries_smaller_windows_and_remembers_the_one_that_worked(self):
        box = self.stock()
        box.server_state(fits=150 * 1024)
        box.start("9b")
        # Three quarters each time, in 4K blocks.
        self.assertEqual([box.flag("--ctx-size", i) for i in range(3)],
                         [str(k * 1024) for k in (256, 192, 144)])
        self.assertIn("%d tokens" % (144 * 1024), box.kiln("optimize"))
        box.start("9b")
        self.assertEqual([len(box.launches()), box.flag("--ctx-size")],
                         [4, str(144 * 1024)])

    def test_out_of_memory_gives_up_after_two_smaller_windows(self):
        box = self.stock()
        box.server_state(fits=9000)
        self.assertIn("--no-mtp", box.fails("9b"))
        self.assertEqual(len(box.launches()), 3)

    def test_memory_other_apps_hold_makes_the_window_smaller(self):
        box = self.stock()
        box.gpu(used=6000)
        box.start("base")
        self.assertEqual(len(box.launches()), 1)
        self.assertLess(int(box.flag("--ctx-size")), 112 * 1024)

    def test_a_second_start_takes_over_from_the_first(self):
        box = self.stock()
        first = box.start("9b", tunnel=True)
        box.start("9b", tunnel=True)
        first.proc.wait(10)
        self.assertEqual((len(box.server_pids()), len(box.tunnels())), (1, 1))
        self.assertEqual(box.serving(), "qwen3.8-9b")

    def test_ctrl_c_while_loading_leaves_nothing_running(self):
        box = self.stock()
        box.server_state(load=60)
        start = box.begin("start", "9b")
        box.until("the server is loading", box.server_pids)
        start.interrupt()
        start.proc.wait(20)
        self.nothing_left(box)

    def test_a_refused_tunnel_is_not_called_public(self):
        box = self.stock()
        write(os.path.join(box.cf, "refuse"), "")
        said = box.start("9b", tunnel=True).out
        self.assertIn("WARNING: no tunnel", said)
        self.assertNotIn("The tunnel URL is public", said)


class Stopping(Story):
    def test_stop_ends_kilns_server_and_tunnel_and_no_one_elses(self):
        box = self.stock()
        box.start("9b", tunnel=True)
        other = subprocess.Popen(
            [os.path.join(box.cf, "cloudflared"), os.path.join(box.cf, "body.sh"),
             "tunnel", "--url", "http://127.0.0.1:%d" % (box.port + 1)],
            stdout=subprocess.DEVNULL)
        self.addCleanup(other.wait)
        self.addCleanup(other.kill)
        said = box.kiln("stop")
        self.assertIn("stopped llama-server", said)
        self.assertIn("stopped cloudflared", said)
        box.until("only the other tunnel is up", lambda: box.tunnels() == [other.pid], 5)
        self.assertEqual(box.server_pids(), [])

    def test_stopping_twice_says_nothing_was_running(self):
        self.assertIn("was not running", self.box.kiln("stop"))

    def test_the_tunnel_closes_when_the_server_dies_by_itself(self):
        box = self.stock()
        start = box.start("9b", tunnel=True)
        os.kill(box.server_pids()[0], signal.SIGKILL)
        box.until("the tunnel is closed", lambda: not box.tunnels(), 15)
        start.proc.wait(10)
        self.assertIn("stopped by itself", start.out)


class Switching(Story):
    def test_the_address_and_the_key_stay(self):
        box = self.stock()
        box.start("base", tunnel=True)
        before = box.key(), box.tunnels(), box.address()
        self.assertIn(box.address(), box.kiln("switch", "9b"))
        self.assertEqual(box.serving(), "qwen3.8-9b")
        self.assertEqual((box.key(), box.tunnels(), box.address()), before)

    def test_back_returns_to_the_quant_and_draft_setting_before(self):
        box = self.stock()
        box.model("base", "UD-Q4_K_XL")
        box.start("base", "--no-mtp", QUANT="UD-Q4_K_XL")
        box.kiln("switch", "9b")
        box.kiln("switch", "--back")
        self.assertIn("UD-Q4_K_XL", box.flag("--model"))
        self.assertNotIn("--spec-type", box.launches()[-1])

    def test_a_model_that_does_not_load_brings_the_old_one_back(self):
        box = self.stock()
        box.start("base", tunnel=True)
        tunnel = box.tunnels()
        box.server_state(crash="9B")
        self.assertIn("previous model is serving again", box.kiln("switch", "9b", rc=1))
        self.assertEqual((box.serving(), box.tunnels()), ("qwen3.8-27b", tunnel))

    def test_it_waits_for_a_reply_in_progress(self):
        box = self.stock()
        box.start("base")
        old = box.server_pids()
        box.server_state(busy=True)
        switch = box.begin("switch", "9b").wait_for("Waiting for active replies")
        self.assertEqual(box.server_pids(), old)
        box.server_state()
        self.assertEqual(switch.proc.wait(30), 0, switch.out)
        self.assertEqual(box.serving(), "qwen3.8-9b")

    def test_force_does_not_wait_for_a_reply(self):
        box = self.stock()
        box.start("base")
        box.server_state(busy=True)
        box.kiln("switch", "9b", "--force")
        self.assertEqual(box.serving(), "qwen3.8-9b")

    def test_cancel_while_the_new_model_loads_leaves_nothing_and_says_how_to_go_back(self):
        box = self.stock()
        box.start("base", "--no-mtp", tunnel=True)
        box.server_state(load=60)
        switch = box.begin("switch", "9b")
        box.until("the new model is loading", lambda: "9B" in box.flag("--model"))
        box.kiln("switch", "--cancel")
        self.assertEqual(switch.proc.wait(30), 1)
        self.assertIn("kiln switch base --quant UD-Q5_K_XL --no-mtp", switch.out)
        self.nothing_left(box)

    def test_with_nothing_serving_it_starts_the_model(self):
        box = self.stock()
        box.begin("switch", "9b", KILN_NO_TUNNEL="1").wait_for(READY)
        self.assertEqual(box.serving(), "qwen3.8-9b")


class Slots(Story):
    def test_slots_open_with_the_next_start_and_clients_are_told_less(self):
        box = self.stock()
        box.kiln("opencode")
        box.kiln("slots", "4")
        box.start("9b")
        self.assertEqual(box.flag("--parallel"), "4")
        self.assertIn("--kv-unified", box.launches()[-1])
        doc = json.loads(read(os.path.join(box.home, ".config/opencode/opencode.json")))
        told = doc["provider"]["kiln"]["models"]["qwen3.8-9b"]["limit"]["context"]
        self.assertEqual(told, int(box.flag("--ctx-size")) - 3 * 32 * 1024)

    def test_a_window_without_room_stays_at_one(self):
        box = self.stock()
        box.kiln("slots", "4")
        box.start("base")
        self.assertEqual((box.flag("--ctx-size"), box.flag("--parallel")),
                         (str(112 * 1024), "1"))


class Builds(Story):
    def test_restore_brings_back_the_older_build_that_worked(self):
        box = self.stock()
        box.start("9b")
        box.kiln("stop")
        # As kiln update leaves it.
        os.rename(box.llama, os.path.join(box.root, "llama-bin-b13600"))
        box.build(box.llama, 13700)
        self.assertIn("b13600", box.kiln("optimize", "--restore"))
        self.assertIn("build 13600", box.kiln("status"))
        self.assertTrue(os.path.isdir(os.path.join(box.root, "llama-bin-b13700")))

    def test_reset_forgets_the_windows_and_what_restore_needs(self):
        box = self.stock()
        box.start("9b")
        box.kiln("stop")
        box.kiln("optimize", "--reset")
        self.assertIn("No working windows", box.kiln("optimize"))
        box.kiln("optimize", "--restore", rc=1)


class Checking(Story):
    def test_doctor_with_the_server_down_fails_and_says_to_start_it(self):
        said = self.stock().kiln("doctor", rc=1)
        self.assertTrue(said.rstrip().endswith("Next: kiln start"), said)

    def test_doctor_counts_a_loading_model_as_a_failed_check(self):
        box = self.stock()
        box.server_state(load=60)
        box.begin("start", "9b")
        box.until("the server answers", lambda: box.ask("/health", key="")[0] == 503)
        self.assertIn("still loading", box.kiln("doctor", rc=1))

    def test_doctor_names_a_key_the_server_does_not_know(self):
        box = self.stock()
        box.start("9b")
        box.kiln("key", "rotate")
        self.assertRegex(box.kiln("doctor", rc=1), r"FAIL +API key")
        self.assertEqual(box.questions(), 0)

    def test_status_does_not_say_cursor_follows_a_tunnel_that_is_not_there(self):
        box = self.stock()
        box.cursor(CURSOR)
        box.kiln("cursor")
        box.start("9b", KILN_NO_TUNNEL="1")
        self.assertNotIn("Cursor follows its tunnel", box.kiln("status"))


class Sharing(Story):
    MEASURED = {
        "when": "2026-12-20 10:00",
        "machine": {"gpu": "NVIDIA GeForce RTX 5090", "vram_mib": 32607,
                    "kiln": "v1.4.2", "llama_build": 13600},
        "results": [
            {"id": "base", "variant": "base", "quant": "UD-Q5_K_XL", "mtp": True,
             "gen_tps": 121.5, "prefill_tps": 3303, "ctx": 114688, "llama_build": 13600},
            {"id": "9b", "variant": "9b", "quant": "Q8_0", "mtp": False,
             "error": "failed: /home/someone/secret"}]}

    def setUp(self):
        super().setUp()
        write(os.path.join(self.box.root, "kiln-benchmark.json"), json.dumps(self.MEASURED))
        self.report = os.path.join(self.box.root, "kiln-community-report.json")

    def test_share_saves_a_report_without_paths_and_prints_a_link(self):
        said = self.box.kiln("share")
        self.assertIn("https://github.com/Lampsdad/kiln-local-llm/issues/new?", said)
        setups = json.loads(read(self.report))["setups"]
        self.assertEqual([(s["variant"], s["ok"]) for s in setups],
                         [("9b", False), ("base", True)])
        for text in (said, read(self.report)):
            self.assertNotIn("someone", text)

    def test_share_json_prints_the_report_and_makes_no_file(self):
        self.box.kiln("share", "--json")
        self.assertEqual(json.loads(self.box.stdout)["gpu"], "RTX 5090")
        self.assertFalse(os.path.exists(self.report))


CURSOR = {"useOpenAIKey": True, "openAIBaseUrl": "https://openrouter.ai/api/v1",
          "aiSettings": {"userAddedModels": ["my-own"],
                         "modelOverrideEnabled": ["my-own", "gpt-9"],
                         "modelOverrideDisabled": ["claude-x", "qwen3.8-27b"],
                         "modelConfig": {"composer": {"modelName": "claude-x", "maxMode": True},
                                         "cmd-k": {"modelName": "gpt-9"}}},
          "somethingElse": {"left": "alone"}}
OPENCODE = {"$schema": "https://opencode.ai/config.json", "model": "anthropic/claude-x",
            "provider": {"mine": {"npm": "x", "options": {"baseURL": "https://x/v1"}}},
            "permission": {"bash": "ask"}}
PI_MODELS = {"providers": {"mine": {"baseUrl": "https://x/v1", "api": "openai-completions",
                                    "apiKey": "K", "models": [{"id": "a"}]}}}
PI_SETTINGS = {"defaultProvider": "mine", "defaultModel": "a", "theme": "dark"}


class Clients(Story):
    def client_file(self, name, doc):
        path = os.path.join(self.box.home, *name.split("/"))
        write(path, json.dumps(doc))
        return path, lambda: json.loads(read(path))

    def test_cursor_follows_the_model_and_gets_its_own_settings_back(self):
        box = self.stock()
        box.cursor(CURSOR)

        def points_at():
            now = box.cursor()
            return now["openAIBaseUrl"], now["aiSettings"]["modelConfig"]["composer"]["modelName"]
        own = CURSOR["openAIBaseUrl"], "claude-x"
        box.start("base", tunnel=True)
        box.kiln("cursor")
        self.assertEqual(points_at(), (box.address(), "qwen3.8-27b"))
        box.kiln("switch", "9b")
        self.assertEqual(points_at(), (box.address(), "qwen3.8-9b"))
        box.kiln("stop")
        self.assertEqual(points_at(), own)
        box.kiln("cursor", "--off")
        back = box.cursor()
        # A set to Cursor: the order carries nothing.
        for doc in (back, CURSOR):
            doc["aiSettings"]["modelOverrideDisabled"].sort()
        self.assertEqual(back, CURSOR)

    def test_opencode_follows_the_model_and_gets_its_own_settings_back(self):
        box = self.stock()
        path, now = self.client_file(".config/opencode/opencode.json", OPENCODE)
        box.kiln("opencode")
        self.assertEqual(now()["model"], OPENCODE["model"])     # nothing serves yet
        box.start("base")
        self.assertEqual(now()["model"], "kiln/qwen3.8-27b")
        box.kiln("switch", "9b")
        self.assertEqual(now()["model"], "kiln/qwen3.8-9b")
        self.assertNotIn(box.key(), read(path))
        box.kiln("stop")
        box.kiln("opencode", "--remove")
        self.assertEqual(now(), OPENCODE)

    def test_pi_follows_the_model_and_gets_its_own_settings_back(self):
        box = self.stock()
        path, models = self.client_file(".pi/agent/models.json", PI_MODELS)
        _, settings = self.client_file(".pi/agent/settings.json", PI_SETTINGS)

        def default():
            return settings()["defaultProvider"], settings()["defaultModel"]
        box.kiln("pi")
        box.start("base")
        self.assertEqual(default(), ("kiln", "qwen3.8-27b"))
        box.kiln("switch", "9b")
        self.assertEqual(default(), ("kiln", "qwen3.8-9b"))
        self.assertNotIn(box.key(), read(path))
        box.kiln("stop")
        box.kiln("pi", "--remove")
        self.assertEqual((models(), settings()), (PI_MODELS, PI_SETTINGS))


@unittest.skipIf(sys.platform == "win32", "kiln.sh is the Unix half")
class Shared(unittest.TestCase):
    """Tests that look at one served box and leave it as it was."""

    @classmethod
    def setUpClass(cls):
        cls.box = Box()
        cls.addClassCleanup(cls.box.end)
        cls.box.model("base", "UD-Q5_K_XL", head="q8_0", vision="f16")
        cls.box.model("9b", "Q8_0")


class WhileServing(Shared):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.up = cls.box.start("base", tunnel=True)
        cls.pids = cls.box.server_pids()

    def tearDown(self):
        self.assertEqual(self.box.server_pids(), self.pids, "the server was replaced")

    def test_start_prints_the_public_address_and_the_key(self):
        self.assertIn(self.box.address(), self.up.out)
        self.assertIn(self.box.key(), self.up.out)

    def test_a_request_without_the_key_is_refused(self):
        self.assertEqual(self.box.ask("/v1/models", key="wrong")[0], 401)
        self.assertEqual(self.box.serving(), "qwen3.8-27b")

    def test_the_key_file_is_the_owners_alone(self):
        path = os.path.join(self.box.root, "api_key.txt")
        self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)

    def test_status_says_it_is_running_and_hides_the_key(self):
        said = self.box.kiln("status")
        self.assertRegex(said, r"server +running")
        self.assertNotIn(self.box.key(), said)

    def test_doctor_passes_and_tries_a_reply_and_a_tool_call(self):
        said = self.box.kiln("doctor", rc=0)
        self.assertRegex(said, r"OK +Chat")
        self.assertRegex(said, r"OK +Tool call")

    def test_doctor_json_can_be_shared(self):
        said = self.box.kiln("doctor", "--json", rc=0)
        self.assertTrue(json.loads(self.box.stdout)["ok"])
        for private in (self.box.key(), self.box.tmp, "trycloudflare"):
            self.assertNotIn(private, said)

    def test_doctor_no_inference_asks_the_model_nothing(self):
        before = self.box.questions()
        self.box.kiln("doctor", "--no-inference", rc=0)
        self.assertEqual(self.box.questions(), before)

    def test_a_missing_model_leaves_the_served_one_alone(self):
        self.assertIn("kiln.sh get", self.box.fails("gemma-12b"))

    def test_switching_to_the_model_already_served_restarts_nothing(self):
        self.assertIn("Already serving", self.box.kiln("switch", "base", rc=0))

    def test_switch_lists_the_models_and_marks_the_served_one(self):
        said = self.box.kiln("switch")
        self.assertRegex(said, r"base +UD-Q5_K_XL +\(serving\)")
        self.assertRegex(said, r"9b +Q8_0\n")

    def test_switch_refuses_files_it_cannot_read(self):
        path = os.path.join(self.box.root, "models", "Qwen3.8-9B-Q8_0.gguf")
        with open(path, "r+b") as fh:
            fh.write(b"XXXX")
            fh.flush()
            try:
                self.box.kiln("switch", "9b", rc=1)
            finally:
                fh.seek(0)
                fh.write(b"GGUF")

    def test_a_busy_model_is_kept_when_the_wait_runs_out(self):
        self.box.server_state(busy=True)
        try:
            self.assertIn("still busy", self.box.kiln("switch", "9b", "--wait", "0", rc=1))
        finally:
            self.box.server_state()

    def test_restore_refuses_while_it_serves(self):
        self.assertIn("kiln stop", self.box.kiln("optimize", "--restore", rc=1))


class Judging(Shared):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        write(os.path.join(cls.box.home, ".config/opencode/opencode.json"), json.dumps(OPENCODE))
        cls.box.kiln("opencode")
        cls.box.kiln("enable", "judge")
        cls.up = cls.box.start("9b")
        cls.plugin = os.path.join(cls.box.home, ".config/opencode/plugins/kiln-judge.ts")

    def verdict(self, command, **state):
        self.box.server_state(**state)
        return self.box.ask("/judge", port=self.box.judge_port, payload={
            "client": "story", "tool": "bash", "input": {"command": command},
            "cwd": "/project", "user": ["carry on"]})[1]["verdict"]

    def test_a_safe_call_runs(self):
        self.assertEqual(self.verdict(
            "make test", say='{"verdict": "allow", "reason": "a build"}'), "allow")

    def test_a_dangerous_call_is_denied(self):
        self.assertEqual(self.verdict(
            "rm -rf ~", say='{"verdict": "deny", "reason": "wipes home"}'), "deny")

    def test_a_call_the_model_cannot_answer_for_is_asked_about(self):
        self.assertEqual(self.verdict("make test", fail=True), "ask")
        self.assertEqual(self.verdict("make test", say="looks fine to me"), "ask")

    def test_a_web_page_is_refused(self):
        self.assertEqual(self.box.ask("/judge", port=self.box.judge_port,
                                      payload={"tool": "bash", "input": {}},
                                      headers={"Origin": "https://example.com"})[0], 403)

    def test_the_judge_gets_a_slot_of_its_own(self):
        self.assertEqual(self.box.flag("--parallel"), "2")

    def test_status_says_it_is_up_and_who_asks_it(self):
        said = self.box.kiln("judge")
        self.assertIn("The judge is up on 127.0.0.1:%d" % self.box.judge_port, said)
        self.assertIn(self.plugin, said)


class JudgeOff(Story):
    def test_enable_starts_it_beside_a_served_model_and_disable_takes_it_away(self):
        box = self.stock()
        write(os.path.join(box.home, ".config/opencode/opencode.json"), json.dumps(OPENCODE))
        plugin = os.path.join(box.home, ".config/opencode/plugins/kiln-judge.ts")
        box.start("9b")
        box.kiln("opencode")
        self.assertIn("turned off", box.kiln("judge", rc=1))
        box.kiln("enable", "judge")
        self.assertEqual(box.ask("/health", port=box.judge_port)[0], 200)
        self.assertTrue(os.path.isfile(plugin))
        box.kiln("disable", "judge")
        self.assertEqual(box.ask("/health", port=box.judge_port)[0], 0)
        self.assertFalse(os.path.exists(plugin))

    def test_disable_does_not_say_it_removed_a_hooks_file_it_kept(self):
        box = self.stock()
        hooks = os.path.join(box.home, ".cursor/hooks.json")
        mine = {"version": 1, "hooks": {"stop": [{"command": "./hooks/mine.sh"}]}}
        write(hooks, json.dumps(mine))
        box.cursor(CURSOR)
        box.start("9b", tunnel=True)
        box.kiln("cursor")
        box.kiln("enable", "judge")
        self.assertIn("kiln-judge", read(hooks))
        said = box.kiln("disable", "judge")
        self.assertEqual(json.loads(read(hooks)), mine)
        self.assertNotIn("removed %s" % hooks, said)


# ---- several boxes at a time ---------------------------------------

class Notes(unittest.TestResult):
    """What a test run said, to be said again from the main thread."""

    def __init__(self):
        super().__init__()
        self.said = []

    def __getattribute__(self, name):
        if name in ("startTest", "stopTest") or name.startswith("add"):
            return lambda *args: self.said.append((name, args))
        return super().__getattribute__(name)


class Together(unittest.TestSuite):
    def run(self, result, debug=False):
        def one(suite):
            notes = Notes()
            suite.run(notes)
            return notes.said
        with concurrent.futures.ThreadPoolExecutor(AT_ONCE) as pool:
            for done in concurrent.futures.as_completed([pool.submit(one, s) for s in self]):
                for name, args in done.result():
                    getattr(result, name)(*args)
        return result


def load_tests(loader, tests, pattern):
    """A test in a box of its own is run by itself; those that share one
    stay together. No test depends on another or on its position."""
    units = []
    for case in tests:
        for test in case:
            if units and isinstance(test, Shared) and type(units[-1][0]) is type(test):
                units[-1].append(test)
            else:
                units.append([test])
    return Together(unittest.TestSuite(u) for u in units)


if __name__ == "__main__":
    unittest.main()
