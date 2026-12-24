#!/usr/bin/env python3
"""User stories for getting going with kiln and keeping house, run end to
end through ./kiln.sh: the first run up to a served model, setup and PATH,
sizing, downloads, removals, the key, updates, and the feature switches.

Each test is one promise the README or docs/reference.md makes, checked on
what a person would see: the output, the exit code and the files left.

Hermetic: a copy of this checkout and a home folder of its own in a
temporary directory, on a random port. PATH holds this machine's tools
except the ones kiln would reach outside with; those are stand-ins: an
nvidia-smi that reports the card a test asks for, a curl that answers for
GitHub from fixtures (and passes loopback on), a huggingface_hub that
writes small sparse files, a llama-server and a cloudflared.
"""
import hermetic  # noqa: F401  (first: moves this to a private copy)
import json
import os
import random
import re
import select
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
try:
    import pty
except ImportError:     # Windows, where every test here is skipped
    pty = None

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NEWEST = 13600          # the llama.cpp build "GitHub" has
RELEASES = "https://github.com/ggml-org/llama.cpp/releases/download/b%d/%s"
# Never taken from this machine: what tells kiln about real hardware, and
# what reaches a network, a browser, an editor or the clipboard.
OUTSIDE = {"nvidia-smi", "rocm-smi", "cloudflared", "brew", "sudo", "curl",
           "cursor", "opencode", "pi", "llama-server", "pip", "pip3",
           "xclip", "xsel", "wl-copy", "pbcopy", "xdg-open", "open", "code",
           "cmd.exe", "powershell.exe", "clip.exe", "wslpath", "wslvar",
           "python", "python3", "kiln", "systemctl", "notify-send"}

LLAMA_SERVER = r"""#!%(python)s
# A llama-server: enough of one for kiln to start, ask and stop.
import json, os, signal, socketserver, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
argv = sys.argv[1:]
if "--version" in argv:
    sys.stderr.write("version: %(build)d (0123abcd)\nbuilt with GNU for Linux\n")
    sys.exit(0)
if "--help" in argv:
    print("usage: llama-server [options]\n  --spec-type [none|draft-mtp|draft-dflash2]\n"
          "  --kv-unified\n  --cache-ram N\n  --fit [on|off]\n  --spec-draft-sampling MODE\n"
          "  --slot-prompt-similarity F")
    sys.exit(0)
def opt(name, default=""):
    return argv[argv.index(name) + 1] if name in argv else default
fix = os.environ.get("FIXTURES", "")
with open(os.path.join(fix, "server-argv"), "a") as fh:
    fh.write(json.dumps(argv) + "\n")
log = open(opt("--log-file", os.devnull), "a")
if os.path.exists(os.path.join(fix, "server-crash")):
    log.write("E failed to load model\n"); log.close()
    sys.exit(1)
signal.signal(signal.SIGTERM, lambda *a: os._exit(0))
while os.path.exists(os.path.join(fix, "server-hang")):
    time.sleep(0.05)
key = open(opt("--api-key-file")).read().strip()
alias, ctx = opt("--alias"), int(opt("--ctx-size", "4096"))
class H(BaseHTTPRequestHandler):
    def reply(self, code, doc):
        body = json.dumps(doc).encode()
        self.send_response(code)
        self.send_header("Server", "llama.cpp")
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        if self.path == "/health":
            return self.reply(200, {"status": "ok"})
        if self.headers.get("Authorization") != "Bearer " + key:
            return self.reply(401, {"error": {"code": 401, "message": "Invalid API Key",
                                              "type": "authentication_error"}})
        if self.path == "/v1/models":
            return self.reply(200, {"object": "list", "data": [
                {"id": alias, "object": "model", "owned_by": "llamacpp"}]})
        if self.path == "/props":
            return self.reply(200, {"default_generation_settings": {"n_ctx": ctx},
                                    "total_slots": 1, "model_path": opt("--model"),
                                    "build_info": "b%(build)d-0123abcd"})
        if self.path == "/slots":
            return self.reply(200, [{"id": 0, "is_processing": False}])
        self.reply(404, {"error": {"code": 404, "message": "File Not Found"}})
    def log_message(self, *a):
        pass
class S(ThreadingHTTPServer):
    daemon_threads = True
    def server_bind(self):
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = "localhost", self.server_address[1]
S(("127.0.0.1", int(opt("--port"))), H).serve_forever()
"""

# GitHub from fixtures; this machine's own ports through the real curl.
CURL = r"""#!/bin/sh
for a in "$@"; do case "$a" in https://*) exec "%(python)s" "%(fix)s/github.py" "$@" ;; esac; done
exec "%(curl)s" "$@"
"""
GITHUB = r"""
import os, shutil, sys
fix = os.environ["FIXTURES"]
args = sys.argv[1:]
out = args[args.index("-o") + 1] if "-o" in args else None
url = [a for a in args if a.startswith("https://")][0]
with open(os.path.join(fix, "requests"), "a") as fh:
    fh.write(url + "\n")
if os.path.exists(os.path.join(fix, "offline")):
    sys.stderr.write("curl: (6) Could not resolve host\n"); sys.exit(6)
name = "releases.json" if "/releases?" in url else os.path.basename(url)
src = os.path.join(fix, name)
if not os.path.isfile(src):
    sys.stderr.write("curl: (22) The requested URL returned error: 404\n"); sys.exit(22)
if out:
    shutil.copyfile(src, out)
else:
    sys.stdout.write(open(src).read())
"""

# hf_hub_download as kiln calls it. A file is sparse, as big as the
# registry says, with a GGUF header; an interrupted one
# leaves its bytes under .cache, as the real one does.
HUB = r"""
import os, signal, struct, sys, time
sys.path.insert(0, os.getcwd())
def size_of(name):
    from kiln.core import hardware
    for fam in hardware.MODELS.values():
        for quant, total in fam["quants"]:
            files = hardware.weights_files(fam, quant)
            if name in files:
                return total // len(files)
        for field in ("mtp_heads", "mmproj"):
            for x in fam[field].values():
                if name in (x.remote, x.local):
                    return x.bytes
    raise SystemExit("hub: 404 no such file " + name)
def hf_hub_download(repo_id, filename, local_dir):
    fix = os.environ["FIXTURES"]
    if os.path.exists(os.path.join(fix, "offline")):
        raise OSError("LocalEntryNotFoundError: cannot reach huggingface.co")
    size, cache = size_of(filename), os.path.join(local_dir, ".cache", "huggingface", "download")
    os.makedirs(cache, exist_ok=True)
    part = os.path.join(cache, filename + ".incomplete")
    have = os.path.getsize(part) if os.path.exists(part) else 0
    with open(os.path.join(fix, "downloads"), "a") as fh:
        fh.write("%s %s from %d\n" % (repo_id, filename, have))
    with open(part, "ab") as fh:
        if not have:
            fh.write(b"GGUF" + struct.pack("<IQQ", 3, 0, 0))
        fh.truncate(size // 2)
    if os.path.exists(os.path.join(fix, "stall")):
        open(os.path.join(fix, "stalled"), "w").close()
        time.sleep(60)
    if os.path.exists(os.path.join(fix, "disk-full")):
        raise OSError(28, "No space left on device")
    with open(part, "ab") as fh:
        fh.truncate(size)
    os.replace(part, os.path.join(local_dir, filename))
    return os.path.join(local_dir, filename)
"""

NVIDIA_SMI = r"""#!/bin/sh
# %(name)s, %(mib)d MiB
case "$*" in *query-gpu=*) ;; *)
  echo "| NVIDIA-SMI 615.65    Driver Version: 615.65    CUDA UMD Version: 13.4 |"; exit 0 ;; esac
exec "%(python)s" - "$@" <<'PY'
import sys
v = {"name": "%(name)s", "memory.total": "%(mib)d MiB", "memory.used": "600 MiB",
     "memory.free": "%(free)d MiB", "utilization.gpu": "0 %%", "power.draw": "20.00 W",
     "temperature.gpu": "40", "driver_version": "615.65", "index": "0"}
ask = [a.split("=", 1)[1].split(",") for a in sys.argv if a.startswith("--query-gpu=")][0]
row = [v.get(f.strip(), "[N/A]") for f in ask]
if "nounits" in " ".join(sys.argv):
    row = [r if f.strip() == "name" else r.split(" ")[0] for f, r in zip(ask, row)]
print(", ".join(row))
PY
"""

CLOUDFLARED = r"""#!/bin/sh
echo "$*" >> "$FIXTURES/tunnels"
echo "INF |  https://quiet-fox-1.trycloudflare.com  |" >&2
while :; do sleep 1; done
"""

# Seen by every Python kiln starts: the free space a test asks for, and
# for the Apple test, macOS.
SITE = r"""
import os, shutil, sys
if os.environ.get("STORY_PLATFORM"):
    sys.platform = os.environ["STORY_PLATFORM"]
if os.environ.get("STORY_FREE"):
    _real = shutil.disk_usage
    def disk_usage(path):
        u = _real(path)
        return type(u)(u.total, u.used, int(os.environ["STORY_FREE"]))
    shutil.disk_usage = disk_usage
"""

shared = None


def setUpModule():
    """The tools of this machine, less the ones in OUTSIDE."""
    global shared
    if sys.platform == "win32":
        return
    shared = tempfile.mkdtemp(prefix="kiln-story-")
    tools = os.path.join(shared, "tools")
    os.mkdir(tools)
    for d in os.environ.get("PATH", "").split(os.pathsep) + ["/usr/bin", "/bin", "/usr/sbin", "/sbin"]:
        if d.startswith("/mnt/") or not os.path.isdir(d):
            continue
        for name in os.listdir(d):
            if name not in OUTSIDE and not os.path.lexists(os.path.join(tools, name)):
                os.symlink(os.path.join(d, name), os.path.join(tools, name))
    for name in ("python3", "python"):
        with open(os.path.join(tools, name), "w") as fh:
            fh.write('#!/bin/sh\nexec "%s" "$@"\n' % sys.executable)
        os.chmod(os.path.join(tools, name), 0o755)


def tearDownModule():
    if shared:
        shutil.rmtree(shared, ignore_errors=True)


def free_port():
    for _ in range(100):
        port = random.randint(20000, 30000)     # below the ephemeral range
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                pass
    raise RuntimeError("no free port found")


class Done:
    """What one command did."""
    def __init__(self, code, out):
        self.code, self.out = code, out.replace("\r\n", "\n")

    def __str__(self):
        return "exit %d\n%s" % (self.code, self.out)


@unittest.skipIf(sys.platform == "win32", "kiln.sh is the macOS and Linux front door")
class Story(unittest.TestCase):
    """A machine with kiln cloned and nothing else done."""

    def setUp(self):
        self.tmp = os.path.realpath(tempfile.mkdtemp(prefix="kiln-story-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.servers = []
        self.build_machine()
        self.addCleanup(self.kill_everything)

    def build_machine(self):
        self.root, self.home, self.bin, self.fix, self.site = (
            os.path.join(self.tmp, d) for d in ("my kiln", "home", "bin", "fixtures", "site"))
        for d in (self.home, self.bin, self.fix, self.site):
            os.makedirs(d)
        for d in ("kiln", "scripts"):
            shutil.copytree(os.path.join(ROOT, d), os.path.join(self.root, d),
                            ignore=shutil.ignore_patterns("__pycache__"))
        for f in ("kiln.sh", ".gitignore"):
            shutil.copy(os.path.join(ROOT, f), self.root)
        self.port = free_port()
        self.patch("scripts/unix/start.sh", "\nPORT=8080\n", "\nPORT=%d\n" % self.port)
        # The same machine wherever the tests run: a plain Linux.
        self.patch("kiln.sh", "/etc/os-release", "/nonexistent")
        self.stub("curl", CURL % {"python": sys.executable, "fix": self.fix,
                                  "curl": shutil.which("curl") or "/usr/bin/curl"})
        self.stub("cloudflared", CLOUDFLARED)
        self.fixture("github.py", GITHUB)
        for name, text in (("sitecustomize", SITE), ("huggingface_hub", HUB), ("hf_transfer", "")):
            self.write(os.path.join(self.site, name + ".py"), text)
        self.env = {"HOME": self.home, "USER": "story", "SHELL": "/bin/bash",
                    "LANG": "C.UTF-8", "TERM": "xterm",
                    "PATH": self.bin + ":" + os.path.join(shared, "tools"),
                    "TMPDIR": self.tmp, "FIXTURES": self.fix, "PYTHONPATH": self.site,
                    "PYTHONDONTWRITEBYTECODE": "1", "GIT_CONFIG_NOSYSTEM": "1",
                    "GIT_CONFIG_GLOBAL": os.path.join(self.home, "gitconfig")}
        if not sys.platform.startswith("linux"):
            self.stub("uname", "#!/bin/sh\necho Linux\n")
            self.env["STORY_PLATFORM"] = "linux"
        self.write(self.env["GIT_CONFIG_GLOBAL"],
                   "[user]\n\tname = story\n\temail = story@example.com\n"
                   "[commit]\n\tgpgsign = false\n[tag]\n\tgpgsign = false\n")

    # ---- the machine -----------------------------------------------
    def write(self, path, text, mode=0o644):
        path = os.path.join(self.root, path)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.chmod(path, mode)
        return path

    def read(self, path):
        try:
            with open(os.path.join(self.root, path), encoding="utf-8") as fh:
                return fh.read()
        except FileNotFoundError:
            return None

    def patch(self, path, old, new):
        text = self.read(path)
        self.assertIn(old, text)
        mode = os.stat(os.path.join(self.root, path)).st_mode & 0o777
        self.write(path, text.replace(old, new), mode)

    def stub(self, name, text):
        self.write(os.path.join(self.bin, name), text, 0o755)

    def fixture(self, name, text=""):
        return self.write(os.path.join(self.fix, name), text)

    def fixed(self, name):
        """The lines a stand-in wrote down."""
        return (self.read(os.path.join(self.fix, name)) or "").splitlines()

    def gpu(self, gb, name="NVIDIA GeForce RTX 0000"):
        mib = {8: 8188, 12: 12282, 16: 16376, 24: 24564, 32: 32607, 48: 49140}[gb]
        self.stub("nvidia-smi", NVIDIA_SMI % {"python": sys.executable, "name": name,
                                              "mib": mib, "free": mib - 600})

    def publish_llama(self, build=NEWEST):
        """GitHub's newest llama.cpp: a CUDA, a Vulkan and a CPU build."""
        assets = []
        for kind in ("cuda-13.5-x64", "vulkan-x64", "x64"):
            top = "llama-b%d" % build
            d = os.path.join(self.fix, kind, top)
            libs = {"cuda-13.5-x64": ["libggml-cuda.so"],
                    "vulkan-x64": ["libggml-vulkan.so"]}.get(kind, [])
            self.write(os.path.join(d, "llama-server"),
                       LLAMA_SERVER % {"python": sys.executable, "build": build}, 0o755)
            for lib in libs:
                self.write(os.path.join(d, lib), lib)
            assets.append(("llama-b%d-bin-ubuntu-%s.tar.gz" % (build, kind), kind, top))
        self.write(os.path.join(self.fix, "rt", "libcudart.so.13"), "cudart")
        assets.append(("cudart-llama-b%d-bin-ubuntu-cuda-13.5-x64.tar.gz" % build, "rt", "."))
        for name, d, top in assets:
            subprocess.run(["tar", "-czf", os.path.join(self.fix, name), "-C",
                            os.path.join(self.fix, d), top], check=True)
        self.fixture("releases.json", json.dumps([
            {"tag_name": "v0.7.0", "assets": []},
            {"tag_name": "b%d" % build, "assets": [
                {"name": n, "browser_download_url": RELEASES % (build, n)}
                for n, _, _ in assets]}]))

    def llama(self, build=NEWEST, cuda=True):
        """llama-bin/ as setup leaves it."""
        self.write("llama-bin/llama-server",
                   LLAMA_SERVER % {"python": sys.executable, "build": build}, 0o755)
        if cuda:
            self.write("llama-bin/libggml-cuda.so", "")
            self.write("llama-bin/libcudart.so.13", "")

    def model(self, *names, size=5000):
        for name in names:
            path = self.write("models/" + name, "GGUF")
            os.truncate(path, size)

    def models(self):
        d = os.path.join(self.root, "models")
        return sorted(n for n in (os.listdir(d) if os.path.isdir(d) else ())
                      if n.endswith(".gguf"))

    # ---- the person ------------------------------------------------
    def kiln(self, *args, cwd=None, exe=None, **env):
        """./kiln.sh ARGS with nobody at the keyboard."""
        p = subprocess.run([exe or "./kiln.sh", *args], cwd=cwd or self.root,
                           env=dict(self.env, **env), stdin=subprocess.DEVNULL,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           universal_newlines=True, errors="replace", timeout=60)
        return Done(p.returncode, p.stdout)

    def at_terminal(self, *args, answer=(), until=None, then=b"\x03", **env):
        """./kiln.sh ARGS at a terminal. answer: (text to wait for, what to
        type) in turn. until: type `then` (Ctrl+C) once this text shows, or
        this function says so."""
        pid, fd = pty.fork()
        if pid == 0:
            # Ignored in a test run started in the background, and inherited.
            signal.signal(signal.SIGINT, signal.SIG_DFL)
            os.chdir(self.root)
            os.execvpe("./kiln.sh", ["./kiln.sh", *args], dict(self.env, **env))
        out, seen, steps, end = "", 0, list(answer), time.monotonic() + 40
        while time.monotonic() < end:
            if select.select([fd], [], [], 0.05)[0]:
                try:
                    data = os.read(fd, 65536)
                except OSError:
                    break
                if not data:
                    break
                out += data.decode(errors="replace")
            if steps and steps[0][0] in out[seen:]:
                seen = len(out)
                os.write(fd, steps.pop(0)[1].encode())
            if until and not steps and (until() if callable(until) else until in out):
                os.write(fd, then)
                until = None
        else:
            os.kill(pid, signal.SIGKILL)
            out += "\n[the story gave up waiting]"
        os.close(fd)
        status = os.waitpid(pid, 0)[1]
        return Done(os.WEXITSTATUS(status) if os.WIFEXITED(status)
                    else 128 + os.WTERMSIG(status), out)

    def ok(self, *args, **kw):
        r = self.kiln(*args, **kw)
        self.assertEqual(r.code, 0, r)
        return r

    def next_step(self):
        """The command after Next: on the board."""
        r = self.ok("status")
        m = re.search(r"^ Next:  \./kiln\.sh (.+?)(?:  |$)", r.out, re.M)
        return m.group(1).split() if m else None

    def serve(self, *args, until="Press Ctrl+C", **env):
        """kiln start left running, as in another terminal window."""
        log = open(os.path.join(self.tmp, "start.out"), "w+")
        self.addCleanup(log.close)
        self.server = subprocess.Popen(["./kiln.sh", "start", *args], cwd=self.root,
                                       env=dict(self.env, **env), stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
        self.servers.append(self.server)
        end = time.monotonic() + 30
        while time.monotonic() < end:
            text = self.read(log.name)
            if until in text or self.server.poll() is not None:
                break
            time.sleep(0.05)
        return self.read(log.name)

    def ours(self):
        """PIDs of the server and tunnel this test's kiln started."""
        return self.pgrep(r"(llama-server .*--port |--url http://[a-z0-9.]+:)%d( |$)" % self.port)

    @staticmethod
    def pgrep(pattern):
        r = subprocess.run(["pgrep", "-f", "--", pattern], stdout=subprocess.PIPE,
                           universal_newlines=True)
        return [int(p) for p in r.stdout.split()]

    def kill_everything(self):
        for server in self.servers:
            if server.poll() is None:
                os.killpg(server.pid, signal.SIGKILL)
            server.wait()
        # The path of its folder is on the command line of the rest.
        for pid in self.ours() + self.pgrep(re.escape(self.tmp)):
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass

    def tree(self):
        """Every file in the checkout and the home folder, and its size."""
        found = {}
        for top in (self.root, self.home):
            for d, _, names in os.walk(top):
                for n in names:
                    path = os.path.join(d, n)
                    found[path] = os.lstat(path).st_size
        return found

    def picked(self, *args):
        """The model kiln start goes for. Without a llama.cpp it says which
        and stops there."""
        r = self.kiln("start", *args)
        self.assertIn("Run: ./kiln.sh setup", r.out)
        return re.search(r"build +: (.+)", r.out).group(1)


# ps names a script by its own file name on Linux only, and that is how
# kiln knows its own server.
serves = unittest.skipUnless(sys.platform.startswith("linux"),
                             "a stand-in llama-server is only recognised on Linux")
DISTILL_9B = "Qwen3.8-9B-Q5_K_M.gguf"


class FirstRun(Story):
    """As someone who has just cloned kiln, I want to do what it says next
    until a model answers, so that I need no guide."""

    @serves
    def test_following_next_from_a_bare_clone_ends_with_a_model_that_answers(self):
        self.gpu(12)
        self.publish_llama()
        done = []
        while True:
            step = self.next_step()
            if step == ["start"]:
                break
            self.assertNotIn(step, done, "the board asks for the same step twice")
            done.append(step)
            self.ok(*step)
        self.assertEqual(done, [["setup"], ["get"]])
        out = self.serve(KILN_NO_TUNNEL="1")
        self.assertIn("Server is ready", out)
        key = self.read("api_key.txt")
        self.assertIn("API key: " + key, out)
        req = urllib.request.Request("http://127.0.0.1:%d/v1/models" % self.port,
                                     headers={"Authorization": "Bearer " + key})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=10) as resp:
            self.assertEqual(json.load(resp)["data"][0]["id"], "qwen3.8-9b")
        self.assertRegex(self.ok("status").out, r"server +running")
        self.assertNotIn(self.next_step(), (["setup"], ["get"], ["start"]))

    @serves
    def test_start_prints_the_tunnel_address_and_the_key_for_cursor(self):
        self.gpu(12)
        self.llama()
        self.model(DISTILL_9B)
        out = self.serve()
        self.assertIn("https://quiet-fox-1.trycloudflare.com/v1", out)
        self.assertIn(self.read("api_key.txt"), out)
        r = self.ok("stop")
        self.assertIn("stopped llama-server", r.out)
        self.assertIn("stopped cloudflared", r.out)
        self.server.wait(20)
        self.assertEqual(self.ours(), [])

    @serves
    def test_ctrl_c_while_the_model_loads_leaves_nothing_running(self):
        self.gpu(12)
        self.llama()
        self.model(DISTILL_9B)
        self.fixture("server-hang")
        r = self.at_terminal("start", until=lambda: self.fixed("server-argv"))
        self.assertIn("Shutting down", r.out)
        self.assertEqual(self.ours(), [])

    def test_kiln_with_no_command_and_no_terminal_prints_the_board(self):
        r = self.ok()
        self.assertIn("not a terminal", r.out)
        self.assertIn("Next:  ./kiln.sh setup", r.out)

    def test_start_before_setup_names_setup(self):
        self.model(DISTILL_9B)
        r = self.kiln("start")
        self.assertEqual(r.code, 1, r)
        self.assertIn("./kiln.sh setup", r.out)

    def test_start_before_get_points_at_the_model_for_this_card(self):
        # 12 GB: kiln's pick is the 9B, and "a 27B is the wrong model".
        self.gpu(12)
        self.llama()
        r = self.kiln("start")
        self.assertEqual(r.code, 1, r)
        self.assertIn("./kiln.sh get", r.out)
        self.assertNotIn("VARIANT=base", r.out)

    def test_start_names_a_file_a_full_disk_left_empty(self):
        self.gpu(12)
        self.llama()
        self.model(DISTILL_9B, size=0)
        r = self.kiln("start")
        self.assertEqual(r.code, 1, r)
        self.assertIn(DISTILL_9B + " is empty (0 bytes)", r.out)

    def test_the_board_names_an_empty_file_and_get_replaces_it(self):
        self.gpu(12)
        self.llama()
        self.model(DISTILL_9B, size=0)
        self.assertIn(DISTILL_9B + "  0 bytes, cannot load", self.ok("status").out)
        self.ok("get")
        self.assertEqual(self.next_step(), ["start"])


class SetUp(Story):
    """As a newcomer, I want one setup command that leaves kiln on my PATH,
    so that I can type kiln anywhere, and take it off again."""

    def test_setup_installs_the_cuda_build_and_kiln_works_from_any_folder(self):
        self.gpu(24)
        self.publish_llama()
        r = self.ok("setup")
        self.assertIn("b%d (cuda)" % NEWEST, r.out)
        self.assertIn("libcudart.so.13", os.listdir(os.path.join(self.root, "llama-bin")))
        # Not on PATH yet, so it prints the line that adds it.
        self.assertIn('export PATH="$HOME/.local/bin:$PATH"', r.out)
        link = os.path.join(self.home, ".local", "bin", "kiln")
        self.assertIn("Next:  ./kiln.sh get", self.ok("status", exe=link, cwd="/").out)

    def test_setup_again_downloads_nothing(self):
        self.gpu(24)
        self.llama()
        self.assertIn("skipping download", self.ok("setup").out)
        self.assertEqual(self.fixed("requests"), [])

    def test_without_an_nvidia_card_setup_takes_the_vulkan_build(self):
        self.publish_llama()
        self.assertIn("b%d (vulkan)" % NEWEST, self.ok("setup").out)

    def test_setup_offline_fails_and_the_board_still_asks_for_it(self):
        self.gpu(24)
        self.fixture("offline")
        r = self.kiln("setup")
        self.assertNotEqual(r.code, 0, r)
        self.assertIn("could not reach the GitHub API", r.out)
        self.assertEqual(self.next_step(), ["setup"])

    def test_the_board_sees_the_cloudflared_setup_just_installed(self):
        # As on Ubuntu, where ~/.local/bin joins PATH at the next login.
        # kiln start finds it there already.
        self.llama()
        os.remove(os.path.join(self.bin, "cloudflared"))
        self.fixture("cloudflared-linux-amd64", CLOUDFLARED)
        self.assertIn("cloudflared installed to", self.ok("setup").out)
        self.assertRegex(self.ok("status").out, r"cloudflared +installed")

    def test_path_remove_undoes_path(self):
        link = os.path.join(self.home, ".local", "bin", "kiln")
        self.ok("path")
        self.assertTrue(os.path.islink(link))
        self.ok("path", "--remove")
        self.assertFalse(os.path.lexists(link))
        self.assertIn("Nothing to remove", self.ok("path", "--remove").out)

    def test_path_leaves_someone_elses_kiln_alone(self):
        link = self.write(os.path.join(self.home, ".local", "bin", "kiln"), "mine")
        for args in (("path",), ("path", "--remove")):
            self.assertEqual(self.kiln(*args).code, 1)
            self.assertEqual(self.read(link), "mine")


class Hardware(Story):
    """As the owner of some card, I want to know what it can run before I
    download it, so that I do not fetch 30 GB for nothing."""

    def report(self, **env):
        out = self.ok("hardware", **env).out
        return dict(re.findall(r"^  (model|quant|context|MTP head|vision|download) +(.+)$",
                               out, re.M))

    def test_each_card_gets_what_the_readme_table_says(self):
        with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as fh:
            readme = fh.read()
        rows = re.findall(r"^\| (\d+) GB \| \w+ \| ([^|]+) \| `([^`]+)` \| (\S+) \| (\S+)"
                          r" \| (\d+)K \|$", readme, re.M)
        self.assertEqual([int(r[0]) for r in rows], [12, 16, 24, 32, 48])
        for gb, model, quant, mtp, vision, ctx in rows:
            with self.subTest(card=gb):
                self.gpu(int(gb))
                if model.startswith("**"):
                    # In bold: recommended, but only fetched by name.
                    self.assertEqual((model, mtp), ("**Muse Glimmer 1.5 30B**", "DFlash"))
                    out = self.ok("get", "glimmer-30b", "--dry-run").out
                    self.assertIn("Download: Muse Glimmer 1.5 30B (%s)" % quant, out)
                    self.assertIn("Context : %sK tokens" % ctx, out)
                    self.assertIn("  dflash-Muse-Glimmer", out)
                    self.assertIn("  mmproj-Muse-Glimmer", out)
                    continue
                got = self.report()
                self.assertEqual(
                    (got["model"], got["quant"], got["MTP head"], got["vision"],
                     got["context"]),
                    (model, quant, mtp, vision, "%d tokens" % (int(ctx) * 1024)))

    def test_big_cards_get_the_default_the_readme_names(self):
        with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as fh:
            said = re.search(r"`kiln get` still downloads (\S+)\s+on\s+these\s+cards"
                             r"\s+\(([^)]+)\)", fh.read())
        picks = re.findall(r"`([^`]+)`\s+at\s+(\d+)K\s+on\s+(\d+)\s+GB", said.group(2))
        self.assertEqual([int(gb) for _, _, gb in picks], [32, 48])
        for quant, ctx, gb in picks:
            with self.subTest(card=gb):
                self.gpu(int(gb))
                got = self.report()
                self.assertEqual((got["model"], got["quant"], got["context"]),
                                 (said.group(1), quant, "%d tokens" % (int(ctx) * 1024)))

    def test_an_8_gb_card_gets_the_4b(self):
        self.gpu(8)
        self.assertEqual(self.report()["model"], "Qwen3.8-4B distill")

    def test_get_downloads_exactly_what_hardware_said(self):
        for gb in (12, 32):
            with self.subTest(card=gb):
                self.gpu(gb)
                size = re.search(r"[\d.]+ GB", self.report()["download"]).group(0)
                self.assertIn("To download: ~%s " % size, self.ok("get", "--dry-run").out)

    def test_an_amd_card_of_48_gb_gets_the_27b(self):
        self.stub("rocm-smi", "#!/bin/sh\necho 'device,VRAM Total Memory (B)'\n"
                              "echo card0,51522830336\n")
        self.assertEqual(self.report()["model"], "Qwen3.8-27B")

    def test_a_mac_with_64_gb_gets_the_27b(self):
        self.stub("sysctl", '#!/bin/sh\ncase "$2" in hw.memsize) echo 68719476736 ;;\n'
                            'machdep.cpu.brand_string) echo Apple M4 Max ;;\n'
                            'hw.optional.arm64) echo 1 ;; hw.physicalcpu) echo 12 ;; esac\n')
        self.assertEqual(self.report(STORY_PLATFORM="darwin")["model"], "Qwen3.8-27B")

    def test_a_lower_context_bar_buys_a_better_quant(self):
        self.gpu(24)
        self.assertEqual(self.report()["quant"], "UD-IQ4_XS")
        self.assertEqual(self.report(KILN_MIN_CTX="32K")["quant"], "UD-Q4_K_XL")

    def test_with_no_gpu_it_does_not_promise_a_download_it_did_not_name(self):
        # It says nothing fits; kiln get then fetches 21 GB of the 27B.
        out = self.ok("hardware").out
        self.assertIn("no fit", out)
        self.assertNotIn("downloads exactly this", out)


class Get(Story):
    """As someone on a slow line, I want to see a download before it starts
    and to be able to stop it, so that nothing is fetched by surprise."""

    def setUp(self):
        super().setUp()
        self.gpu(12)
        self.llama()

    def test_get_fetches_every_file_of_the_pick(self):
        self.gpu(32)
        self.ok("get")
        self.assertEqual(self.models(), [
            "Qwen4-35B-A3B-Q4_K-0000%d-of-00003.gguf" % n for n in (1, 2, 3)] + [
            "mmproj-Qwen4-35B-A3B-Q8_0.gguf", "mtp-Qwen4-35B-A3B-Q8_0.gguf"])
        self.assertEqual(self.next_step(), ["start"])

    def test_a_dry_run_changes_nothing_and_upgrades_nothing(self):
        self.gpu(32)
        self.llama(build=9200)
        before = self.tree()
        r = self.ok("get", "--dry-run")
        self.assertIn("To download: ~35.5 GB", r.out)
        self.assertIn("needs llama.cpp b13005 or newer, and this one is b9200", r.out)
        self.assertEqual(self.tree(), before)
        self.assertEqual(self.fixed("downloads") + self.fixed("requests"), [])

    def test_no_at_the_question_downloads_nothing(self):
        r = self.at_terminal("get", answer=[("[Y/n]", "n\n")])
        self.assertIn("Nothing was downloaded", r.out)
        self.assertEqual((r.code, self.fixed("downloads")), (1, []), r)

    def test_ctrl_d_at_the_question_downloads_nothing(self):
        r = self.at_terminal("get", answer=[("[Y/n]", "\x04")])
        self.assertEqual(self.fixed("downloads"), [], r)

    def test_yes_does_not_ask(self):
        r = self.at_terminal("get", "--yes")
        self.assertEqual(r.code, 0, r)
        self.assertNotIn("[Y/n]", r.out)
        self.assertEqual(self.models(), [DISTILL_9B])

    def test_both_fetches_the_shared_head_and_projector_once(self):
        self.gpu(32)
        self.ok("get", "both")
        fetched = [line.split()[1] for line in self.fixed("downloads")]
        self.assertEqual(sorted(fetched), [
            "Huihui-Qwen3.8-27B-abliterated-UD-Q5_K_XL.gguf",
            "Qwen3.8-27B-UD-Q5_K_XL.gguf", "mmproj-F16.gguf", "mtp-Qwen3.8-27B-Q8_0.gguf"])
        self.assertEqual(self.ok("get", "both").out.count("already in models/"), 6)

    def test_ctrl_c_stops_a_download_and_the_next_get_resumes_it(self):
        self.fixture("stall")
        r = self.at_terminal("get", "--yes",
                             until=lambda: os.path.exists(os.path.join(self.fix, "stalled")))
        self.assertNotEqual(r.code, 0, r)
        self.assertEqual(self.models(), [])
        self.assertEqual(self.next_step(), ["get"])
        os.remove(os.path.join(self.fix, "stall"))
        self.ok("get")
        self.assertEqual(self.models(), [DISTILL_9B])
        first, second = (int(line.split()[-1]) for line in self.fixed("downloads"))
        self.assertEqual(first, 0)
        self.assertGreater(second, 10 ** 9)

    def test_too_little_room_is_said_before_the_question(self):
        r = self.at_terminal("get", answer=[("[Y/n]", "n\n")], STORY_FREE="1000000000")
        self.assertLess(r.out.index("not enough free space"), r.out.index("[Y/n]"), r)

    def test_both_says_when_there_is_room_for_only_one(self):
        # 25.0 GB, then 20.7 GB more.
        self.gpu(32)
        r = self.ok("get", "both", "--dry-run", STORY_FREE="30000000000")
        self.assertIn("not enough free space", r.out)

    def test_an_old_llama_cpp_is_left_alone_when_the_upgrade_is_declined(self):
        self.gpu(32)
        self.llama(build=9200)
        r = self.at_terminal("get", answer=[("Upgrade llama.cpp now? [Y/n]", "n\n")])
        self.assertIn("llama.cpp was left as it was, and nothing was downloaded", r.out)
        self.assertEqual(self.fixed("downloads") + self.fixed("requests"), [])

    def test_an_old_llama_cpp_is_upgraded_and_kept_by_its_number(self):
        self.gpu(32)
        self.llama(build=9200)
        self.publish_llama()
        r = self.ok("get", "gemma-12b", "--yes")
        self.assertIn("llama.cpp is now b%d" % NEWEST, r.out)
        self.assertTrue(os.path.isfile(os.path.join(self.root, "llama-bin-b9200/llama-server")))
        self.assertIn("gemma-4-12b-it-UD-Q8_K_XL.gguf", self.models())

    def test_a_failed_upgrade_downloads_nothing(self):
        self.gpu(32)
        self.llama(build=9200)
        self.fixture("offline")
        r = self.kiln("get")
        self.assertEqual(r.code, 1, r)
        self.assertIn("could not be upgraded, so nothing was downloaded", r.out)
        self.assertEqual(self.fixed("downloads"), [])

    def test_a_build_that_cannot_be_read_is_a_warning_not_a_stop(self):
        self.patch("llama-bin/llama-server", "version: %d" % NEWEST, "version: unknown")
        r = self.ok("get", "gemma-e4b")
        self.assertIn("needs llama.cpp b11059 or newer", r.out)
        self.assertIn("could not be read", r.out)
        self.assertTrue(self.models())

    def test_an_offline_download_fails_in_words(self):
        self.fixture("offline")
        r = self.kiln("get")
        self.assertNotEqual(r.code, 0, r)
        self.assertNotIn("Traceback", r.out)

    def test_a_card_too_small_for_the_named_model_is_told_so(self):
        # 8 GB: kiln read the card, and nothing of the 27B loads on it.
        self.gpu(8)
        r = self.ok("get", "base", "--dry-run")
        self.assertIn("8188 MiB", r.out)
        self.assertNotIn("could not size this GPU", r.out)

    def test_a_typo_is_refused_with_the_names_there_are(self):
        for args, says in ((("get", "bse"), "unknown variant 'bse'"),
                           (("get", "base", "9b"), "takes one variant"),
                           (("get", "--dryrun"), "unknown get option '--dryrun'")):
            with self.subTest(args):
                r = self.kiln(*args)
                self.assertEqual(r.code, 1, r)
                self.assertIn(says, r.out)
        r = self.kiln("get", VARIANT="9b", QUANT="UD-Q4_K_XL")
        self.assertEqual(r.code, 1, r)
        self.assertIn("VARIANT=base QUANT=UD-Q4_K_XL ./kiln.sh get", r.out)
        self.assertEqual(self.fixed("downloads"), [])


class Default(Story):
    """As someone with several models, I want one of them to be mine, so
    that kiln start runs it without a name."""

    def setUp(self):
        super().setUp()
        self.gpu(32)
        self.model("Qwen3.8-9B-Q8_0.gguf", "gemma-4-12b-it-UD-Q8_K_XL.gguf")

    def test_start_runs_the_default_and_none_goes_back_to_kilns_order(self):
        self.assertEqual(self.picked(), "Qwen3.8-9B distill")
        self.ok("default", "gemma-12b")
        self.assertEqual(self.picked(), "Gemma 4 12B")
        self.assertEqual(self.picked("9b"), "Qwen3.8-9B distill")
        self.assertIn("Gemma 4 12B", self.ok("default").out)
        self.ok("default", "none")
        self.assertEqual(self.picked(), "Qwen3.8-9B distill")

    def test_a_default_waits_for_its_download(self):
        r = self.ok("default", "4b")
        self.assertIn("./kiln.sh get 4b", r.out)
        self.assertEqual(self.picked(), "Qwen3.8-9B distill")
        self.ok("get", "4b")
        self.assertEqual(self.picked(), "Qwen3.8-4B distill")
        self.ok("rm", "4b", "--yes")
        self.assertEqual(self.picked(), "Qwen3.8-9B distill")

    def test_an_unknown_default_changes_nothing(self):
        self.ok("default", "gemma-12b")
        self.assertEqual(self.kiln("default", "gemma").code, 1)
        self.assertIn("Gemma 4 12B", self.ok("default").out)

    def test_no_mtp_is_not_blamed_on_a_missing_head(self):
        self.llama()
        self.model("Qwen3.8-27B-UD-Q5_K_XL.gguf", "mtp-Qwen3.8-27B-Q8_0.gguf")
        self.fixture("server-crash")
        r = self.kiln("start", "base", "--no-mtp", KILN_NO_TUNNEL="1")
        self.assertNotIn("--spec-draft-model", self.fixed("server-argv")[-1])
        self.assertNotIn("no MTP head for this build", r.out)


class Remove(Story):
    """As someone short of disk, I want to see what goes and to have the
    space back, so that I delete the right files."""

    def setUp(self):
        super().setUp()
        self.gpu(32)
        self.llama()

    def test_a_dry_run_lists_the_files_and_deletes_none(self):
        self.model(DISTILL_9B)
        self.assertIn(DISTILL_9B, self.ok("rm", "9b", "--dry-run").out)
        self.assertEqual(self.models(), [DISTILL_9B])

    def test_anything_but_yes_deletes_nothing(self):
        self.model(DISTILL_9B)
        for typed in ("\n", "n\n", "\x04", "\x03"):
            with self.subTest(repr(typed)):
                self.at_terminal("rm", "9b", answer=[("[y/N]", typed)])
                self.assertEqual(self.models(), [DISTILL_9B])
        self.assertEqual(self.kiln("rm", "9b").code, 1)     # nobody to ask
        self.assertEqual(self.models(), [DISTILL_9B])

    def test_a_head_the_other_build_uses_stays_until_that_goes_too(self):
        shares = ["mmproj-F16.gguf", "mtp-Qwen3.8-27B-Q8_0.gguf"]
        self.model("Qwen3.8-27B-UD-Q5_K_XL.gguf",
                   "Huihui-Qwen3.8-27B-abliterated-UD-Q5_K_XL.gguf", *shares)
        self.assertIn("Kept: mtp-", self.ok("rm", "ablit", "--yes").out)
        self.assertEqual(self.models(), ["Qwen3.8-27B-UD-Q5_K_XL.gguf"] + shares)
        self.ok("rm", "base", "--yes")
        self.assertEqual(self.models(), [])

    def test_hard_links_are_listed_and_go_with_the_file(self):
        self.model(DISTILL_9B)
        other = os.path.join(self.home, "LM Studio", "copy.gguf")
        os.makedirs(os.path.dirname(other))
        os.link(os.path.join(self.root, "models", DISTILL_9B), other)
        self.assertIn(other, self.ok("rm", "9b", "--dry-run").out)
        # --yes cannot show them, so it stops.
        r = self.kiln("rm", "9b", "--yes")
        self.assertEqual(r.code, 1, r)
        self.assertEqual(self.models(), [DISTILL_9B])
        r = self.at_terminal("rm", "9b", answer=[("[y/N]", "y\n")])
        self.assertEqual(r.code, 0, r)
        self.assertLess(r.out.index(other), r.out.index("[y/N]"))
        self.assertFalse(os.path.exists(other))
        self.assertEqual(self.models(), [])

    @serves
    def test_the_model_being_served_is_refused_but_can_be_previewed(self):
        self.model(DISTILL_9B, "Qwen3.8-4B-Q8_0.gguf")
        self.serve("9b", KILN_NO_TUNNEL="1")
        for key in ("the server's", "a new one"):
            with self.subTest(key=key):
                r = self.kiln("rm", "9b", "--yes")
                self.assertEqual(r.code, 1, r)
                self.assertIn("./kiln.sh stop", r.out)
                self.assertIn(DISTILL_9B, self.models())
            self.ok("rm", "9b", "--dry-run")
            if key == "the server's":
                self.ok("rm", "4b", "--yes")
                self.ok("key", "rotate")

    def test_what_a_stopped_download_left_can_still_be_resumed(self):
        self.model("Qwen4-35B-A3B-Q4_K-00002-of-00003.gguf")
        part = "models/.cache/huggingface/download/x.incomplete"
        self.write(part, "bytes")
        self.ok("rm", "qwen4-35b", "--yes")
        self.assertEqual((self.models(), self.read(part)), ([], "bytes"))

    def test_clean_deletes_only_superseded_files_and_only_for_DELETE(self):
        old = "Qwen3.6-27B-UD-Q4_K_XL.gguf"
        self.assertIn("Nothing to reclaim", self.ok("clean").out)
        self.model(DISTILL_9B, old)
        self.at_terminal("clean", answer=[("> ", "delete\n")])
        self.assertEqual(self.models(), [old, DISTILL_9B])
        r = self.at_terminal("clean", answer=[("> ", "DELETE\n")])
        self.assertIn("[deleted] " + old, r.out)
        self.assertEqual(self.models(), [DISTILL_9B])


class Key(Story):
    """As someone whose server is on a public URL, I want to see, change
    and choose the key, so that only I can use it."""

    def test_show_makes_one_key_and_keeps_it_private(self):
        first = self.ok("key", "show").out
        key = self.read("api_key.txt")
        self.assertRegex(key, r"^[0-9a-f]{48}$")
        self.assertIn(key, first)
        self.assertIn(key, self.ok("key").out)
        self.assertEqual(os.stat(os.path.join(self.root, "api_key.txt")).st_mode & 0o777, 0o600)
        self.assertNotIn(key, self.ok("status").out)

    def test_rotate_makes_a_new_key_and_says_when_it_counts(self):
        self.ok("key")
        old = self.read("api_key.txt")
        r = self.ok("key", "rotate")
        new = self.read("api_key.txt")
        self.assertNotEqual(new, old)
        self.assertIn(new, r.out)
        # Until then the server takes the old key, the one being replaced.
        self.assertRegex(r.out, r"(?i)restart")

    def test_set_stores_the_line_as_typed(self):
        for key in ('MY SECRET', '$x "q" \\ %'):
            with self.subTest(key):
                self.ok("key", "set", key)
                self.assertEqual(self.read("api_key.txt"), key)

    def test_set_refuses_what_is_not_one_key(self):
        self.ok("key", "set", "mine")
        for args in ((), ("",), ("a\nb",), ("ünï",), (" mine",)):
            with self.subTest(args):
                self.assertEqual(self.kiln("key", "set", *args).code, 1)
                self.assertEqual(self.read("api_key.txt"), "mine")

    def test_a_passphrase_without_quotes_is_not_cut_to_its_first_word(self):
        self.kiln("key", "set", "correct", "horse", "battery")
        self.assertNotEqual(self.read("api_key.txt"), "correct")


class Update(Story):
    """As someone a new llama.cpp has made slower, I want to update it and
    go back, so that trying the newest costs nothing."""

    def setUp(self):
        super().setUp()
        self.gpu(24)

    def test_update_keeps_the_old_build_by_its_number(self):
        self.llama(build=13019)
        self.publish_llama()
        self.assertIn("mv llama-bin-b13019 llama-bin", self.ok("update").out)
        self.assertIn("build %d" % NEWEST, self.ok("status").out)
        self.assertTrue(os.path.isfile(os.path.join(self.root, "llama-bin-b13019/llama-server")))
        r = self.ok("update")
        self.assertIn("Nothing to download", r.out)

    def test_update_repairs_the_newest_build_when_a_library_has_gone(self):
        self.llama()
        self.publish_llama()
        os.remove(os.path.join(self.root, "llama-bin/libcudart.so.13"))
        self.ok("update")
        self.assertTrue(os.path.isfile(os.path.join(self.root, "llama-bin/libcudart.so.13")))

    def test_an_update_that_cannot_download_changes_nothing(self):
        self.llama(build=13019)
        before = self.tree()
        self.fixture("offline")
        self.assertNotEqual(self.kiln("update").code, 0)
        self.assertEqual(self.tree(), before)


class SelfUpdate(Story):
    """As someone who installed kiln weeks ago, I want to move to the
    newest release and nothing else, so that my files are safe."""

    def setUp(self):
        super().setUp()
        self.origin = os.path.join(self.tmp, "github.git")
        self.git("init", "-q")
        self.git("symbolic-ref", "HEAD", "refs/heads/main")
        self.git("add", "-A")
        self.git("commit", "-qm", "one")
        self.git("tag", "v1.0.0")
        self.git("clone", "-q", "--bare", self.root, self.origin)
        self.git("remote", "add", "origin", self.origin)
        self.git("fetch", "-q", "origin")
        self.git("branch", "-q", "-u", "origin/main")
        self.dev = os.path.join(self.tmp, "dev")
        self.git("clone", "-q", self.origin, self.dev)

    def git(self, *args, cwd=None):
        p = subprocess.run(["git", *args], cwd=cwd or self.root, env=self.env,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           universal_newlines=True)
        self.assertEqual(p.returncode, 0, p.stdout)
        return p.stdout.strip()

    def publish(self, text, tag=None):
        self.write(os.path.join(self.dev, "NEWS"), text)
        self.git("add", "-A", cwd=self.dev)
        self.git("commit", "-qm", text, cwd=self.dev)
        if tag:
            self.git("tag", tag, cwd=self.dev)
        self.git("push", "-q", "origin", "main", "--tags", cwd=self.dev)

    def assertRefused(self, says):
        before = self.git("rev-parse", "HEAD")
        r = self.kiln("self-update")
        self.assertEqual(r.code, 1, r)
        self.assertIn(says, r.out)
        self.assertEqual(self.git("rev-parse", "HEAD"), before)

    def test_it_moves_to_the_newest_release_and_keeps_my_files(self):
        self.assertIn("Up to date: v1.0.0", self.ok("self-update").out)
        self.publish("two", "v1.1.0")
        self.publish("three")
        self.model(DISTILL_9B)
        self.ok("key", "set", "mine")
        self.assertIn("Update available: v1.1.0", self.ok("self-update", "--check").out)
        self.assertIsNone(self.read("NEWS"))
        self.assertIn("Updated to v1.1.0", self.ok("self-update").out)
        self.assertEqual(self.read("NEWS"), "two")
        self.assertEqual((self.models(), self.read("api_key.txt")), ([DISTILL_9B], "mine"))

    def test_main_is_followed_until_release_switches_back(self):
        self.publish("two")
        self.ok("self-update", "--main")
        self.publish("three")
        self.ok("self-update")
        self.assertEqual(self.read("NEWS"), "three")
        self.ok("self-update", "--release")
        self.publish("four")
        self.ok("self-update")
        self.assertEqual(self.read("NEWS"), "three")

    def test_my_edits_my_commits_and_my_branch_are_left_alone(self):
        self.publish("two", "v1.1.0")
        text = self.read("kiln.sh")
        self.write("kiln.sh", text + "# mine\n", 0o755)
        self.assertRefused("git stash")
        self.assertTrue(self.read("kiln.sh").endswith("# mine\n"))
        self.git("commit", "-qam", "mine")
        self.assertRefused("GitHub does not have")
        self.git("checkout", "-qb", "feature")
        self.assertRefused("git switch main")

    def test_offline_it_fails_and_the_board_still_comes(self):
        shutil.move(self.origin, self.origin + ".gone")
        self.assertRefused("failed")
        self.assertRegex(self.ok("status").out, r"kiln +v1\.0\.0\n")

    def test_the_board_offers_a_new_release_unless_told_not_to_ask(self):
        self.publish("two", "v1.1.0")
        offer = "v1.1.0 available"
        self.assertNotIn(offer, self.ok("status", KILN_NO_UPDATE_CHECK="1").out)
        self.ok("disable", "selfupdate")
        self.assertNotIn(offer, self.ok("status").out)
        self.ok("enable", "selfupdate")
        self.assertIn(offer, self.ok("status").out)


class Features(Story):
    """As someone who wants only part of kiln, I want to turn the rest off
    and find out how to turn it back on."""
    VERBS = {"opencode": ["opencode"], "pi": ["pi"], "cursor": ["cursor"],
             "doctor": ["doctor"], "optimize": ["optimize"],
             "switch": ["switch", "switch --cancel"], "community": ["share"],
             "tui": ["tui"], "bench": ["bench", "quality"], "judge": ["judge"]}

    def states(self):
        return dict((name, state) for state, name in re.findall(
            r"^   (on|off) +(\w+)", self.ok("features").out, re.M))

    def test_everything_is_on_but_the_judge(self):
        with open(os.path.join(ROOT, "docs", "reference.md"), encoding="utf-8") as fh:
            table = fh.read().split("| Feature | Off means |")[1].split("\n\n")[0]
        names = [n for row in re.findall(r"^\| (`.+?`) \|", table, re.M)
                 for n in re.findall(r"`(\w+)`", row)]
        states = self.states()
        self.assertEqual(sorted(states), sorted(names))
        self.assertEqual([n for n in names if states[n] == "off"], ["judge"])

    def test_each_command_of_a_feature_that_is_off_says_how_to_turn_it_on(self):
        for name, verbs in self.VERBS.items():      # tui before bench, which it needs
            self.ok("disable", name)
            for verb in verbs:
                with self.subTest(verb):
                    r = self.kiln(*verb.split())
                    self.assertEqual(r.code, 1, r)
                    self.assertIn("kiln enable " + name, r.out)
        # With the app off, kiln alone is the board, and does not say why.
        r = self.ok()
        self.assertTrue("Next:" in r.out and "not a terminal" not in r.out, r)
        for name in ("bench", "tui", "opencode"):
            self.ok("enable", name)
        self.assertEqual(self.states()["tui"], "on")

    def test_a_feature_another_one_needs_stays_on(self):
        r = self.kiln("disable", "bench")
        self.assertEqual(r.code, 1, r)
        self.assertIn("kiln disable tui", r.out)
        self.assertEqual(self.states()["bench"], "on")

    def test_a_settings_file_kiln_cannot_read_is_named_and_the_defaults_hold(self):
        self.write(".kiln/config.json", "{bad")
        self.assertEqual(self.ok("features").out.count("config.json cannot be used"), 1)
        self.assertEqual(self.states()["tunnel"], "on")

    @serves
    def test_turning_the_tunnel_off_closes_it_and_the_next_start_opens_none(self):
        self.gpu(12)
        self.llama()
        self.model(DISTILL_9B)
        self.serve()
        r = self.ok("disable", "tunnel")
        self.assertIn("stopped cloudflared", r.out)
        out = self.ok("status").out
        self.assertRegex(out, r"server +running")
        self.assertNotIn("cloudflared", out)
        self.serve()
        self.assertEqual(len(self.fixed("tunnels")), 1)


class Help(Story):
    """As an impatient newcomer, I want typos and --help to do no harm."""

    def test_help_has_every_command_the_readme_lists(self):
        with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as fh:
            table = fh.read().split("## Everyday commands")[1].split("\n\n")[1]
        verbs = set(re.findall(r"`\./kiln\.sh ([\w-]+)", table))
        self.assertGreater(len(verbs), 25)
        shown = set(re.findall(r"^   ([a-z][\w-]*)", self.ok("help").out, re.M))
        self.assertEqual(verbs - shown, set())

    def test_an_unknown_command_is_named_and_does_nothing(self):
        before = self.tree()
        r = self.kiln("stauts")
        self.assertEqual(r.code, 1, r)
        self.assertIn("unknown command 'stauts'", r.out)
        self.assertEqual(self.tree(), before)

    def test_help_after_a_command_does_not_run_it(self):
        before = self.tree()
        for verb in ("setup", "update", "stop", "start", "rm", "default", "slots", "key",
                     "path", "get", "clean", "status", "hardware", "self-update", "doctor"):
            with self.subTest(verb):
                self.assertRegex(self.ok(verb, "--help").out, "(?i)usage")
        self.assertEqual(self.tree(), before)


if __name__ == "__main__":
    unittest.main(verbosity=2)
