#!/usr/bin/env python3
"""Tests for scripts/unix/lib_llama_bin.sh, which every Unix setup uses to
fetch llama.cpp into llama-bin/.

What is worth pinning down is which build it takes. GitHub's
/releases/latest is llama.cpp's v0.x line, which has no binaries; the
builds are the bNNNN releases. A Mac has to get the macOS tarball for its
own CPU from the newest release that has one, never an Ubuntu one, and
only Apple Silicon gets Metal. The macOS dylibs reach each other through
versioned symlinks, so those have to survive the copy into llama-bin/.

Hermetic: curl is a stub that serves fixture release JSON and tarballs
built here, and nvidia-smi is a stub that finds no card. The asset names
are the ones llama.cpp published for b11669.
"""
import hermetic  # noqa: F401  (first: moves this to a private copy)
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LIB = os.path.join(ROOT, "scripts", "unix", "lib_llama_bin.sh")
URL = "https://github.com/ggml-org/llama.cpp/releases/download/%s/%s"

# Stands in for llama-server: --help is all setup runs.
SERVER = "#!/bin/sh\necho '  --spec-type [none|ngram|draft-mtp]'\n"

# b11669 as published, minus the Windows, Android, CUDA and other builds
# no Unix setup picks.
B11669 = [
    "llama-b11669-bin-macos-arm64.tar.gz",
    "llama-b11669-bin-macos-x64.tar.gz",
    "llama-b11669-bin-ubuntu-arm64.tar.gz",
    "llama-b11669-bin-ubuntu-vulkan-x64.tar.gz",
    "llama-b11669-bin-ubuntu-x64.tar.gz",
    "llama-b11669-bin-win-cpu-x64.zip",
    "llama-b11669-xcframework.zip",
]
# A newer build whose macOS tarballs have not been uploaded yet.
B11670 = [
    "llama-b11670-bin-ubuntu-vulkan-x64.tar.gz",
    "llama-b11670-bin-ubuntu-x64.tar.gz",
]


def release(tag, names):
    return {"tag_name": tag,
            "assets": [{"name": n, "browser_download_url": URL % (tag, n)}
                       for n in names]}


def add(tar, name, data=b"", mode=0o644, link=None):
    info = tarfile.TarInfo(name)
    if link:
        info.type, info.linkname = tarfile.SYMTYPE, link
    else:
        info.size, info.mode = len(data), mode
    tar.addfile(info, None if link else io.BytesIO(data))


def build_tarball(path, name, server=SERVER):
    """The layout of llama.cpp's tarballs: one llama-bNNNN/ folder holding
    llama-server and its libraries. On macOS each dylib is a versioned
    file plus symlinks, and only the arm64 build has a Metal backend."""
    tag = name.split("-")[1]
    top = "llama-%s/" % tag
    libs = []
    if "-macos-" in name:
        libs.append("ggml-base")
    if name.endswith("-macos-arm64.tar.gz"):
        libs.append("ggml-metal")
    with tarfile.open(path, "w:gz") as tar:
        add(tar, top + "llama-server", server.encode(), 0o755)
        for lib in libs:
            add(tar, top + "lib%s.0.27.0.dylib" % lib, lib.encode())
            add(tar, top + "lib%s.0.dylib" % lib, link="lib%s.0.27.0.dylib" % lib)
            add(tar, top + "lib%s.dylib" % lib, link="lib%s.0.dylib" % lib)


CURL = r'''#!%s
import os, shutil, sys
fix = os.environ["FIXTURES"]
args = sys.argv[1:]
out = args[args.index("-o") + 1] if "-o" in args else None
url = [a for a in args if a.startswith("https://")][0]
with open(os.path.join(fix, "requests"), "a") as fh:
    fh.write(url + "\n")
if url.startswith("https://api.github.com/repos/ggml-org/llama.cpp/releases?"):
    src = os.path.join(fix, "releases.json")
else:
    src = os.path.join(fix, os.path.basename(url))
if not os.path.isfile(src):
    sys.stderr.write("curl: (22) 404 " + url + "\n")
    sys.exit(22)
if out:
    shutil.copyfile(src, out)
else:
    sys.stdout.write(open(src).read())
''' % sys.executable

# Real mv, except that moving the staged build into place fails when the
# fixtures folder holds a fail-mv marker.
MV = r'''#!/bin/sh
if [ -e "$FIXTURES/fail-mv" ] && [ "${1##*/}" = out ]; then
    exit 1
fi
exec %s "$@"
'''


class Sandbox(unittest.TestCase):
    """A repo folder, fixture releases and stubs for curl and nvidia-smi."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = os.path.join(tmp.name, "repo")
        self.fix = os.path.join(tmp.name, "fixtures")
        self.stubs = os.path.join(tmp.name, "stubs")
        for d in (self.root, self.fix, self.stubs):
            os.makedirs(d)
        self.write_stub("curl", CURL)
        self.write_stub("nvidia-smi", "#!/bin/sh\nexit 0\n")
        self.releases([release("v0.7.0", ["nightly-tag.txt"]),
                       release("b11670", B11670),
                       release("b11669", B11669)])
        for name in B11669 + B11670:
            if name.endswith(".tar.gz"):
                build_tarball(os.path.join(self.fix, name), name)

    def write_stub(self, name, body):
        path = os.path.join(self.stubs, name)
        with open(path, "w") as fh:
            fh.write(body)
        os.chmod(path, 0o755)

    def releases(self, rels):
        with open(os.path.join(self.fix, "releases.json"), "w") as fh:
            json.dump(rels, fh)

    def env(self):
        return dict(os.environ, FIXTURES=self.fix,
                    PATH=self.stubs + os.pathsep + os.environ.get("PATH", ""))

    def install(self, *args, fn="kiln_install_llama_bin"):
        return subprocess.run(
            ["bash", "-c", 'set -euo pipefail; . "$1"; fn="$2"; shift 2; "$fn" "$@"',
             "_", LIB, fn, *args],
            cwd=self.root, env=self.env(), capture_output=True, text=True, timeout=120)

    def update(self, *args):
        return self.install(*args, fn="kiln_update_llama_bin")

    def requests(self):
        try:
            with open(os.path.join(self.fix, "requests")) as fh:
                return fh.read().split()
        except FileNotFoundError:
            return []

    def bin(self, *parts):
        return os.path.join(self.root, "llama-bin", *parts)


@unittest.skipIf(sys.platform == "win32", "lib_llama_bin.sh is the macOS/Linux half")
class Install(Sandbox):
    def test_apple_silicon_gets_the_metal_build(self):
        r = self.install("macos", "arm64")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("b11669 (metal)", r.stdout)
        # b11670 is newer but has no macOS tarball yet.
        self.assertEqual(self.requests()[-1],
                         URL % ("b11669", "llama-b11669-bin-macos-arm64.tar.gz"))
        self.assertTrue(os.stat(self.bin("llama-server")).st_mode & stat.S_IXUSR)
        self.assertNotIn("does not advertise draft-mtp", r.stdout)

    def test_the_dylib_symlinks_survive(self):
        self.assertEqual(self.install("macos", "arm64").returncode, 0)
        self.assertEqual(os.readlink(self.bin("libggml-metal.0.dylib")),
                         "libggml-metal.0.27.0.dylib")
        self.assertEqual(os.readlink(self.bin("libggml-metal.dylib")),
                         "libggml-metal.0.dylib")
        with open(self.bin("libggml-metal.dylib"), "rb") as fh:
            self.assertEqual(fh.read(), b"ggml-metal")

    def test_intel_gets_the_x64_build_on_the_cpu(self):
        r = self.install("macos", "x86_64")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("b11669 (cpu)", r.stdout)
        self.assertEqual(self.requests()[-1],
                         URL % ("b11669", "llama-b11669-bin-macos-x64.tar.gz"))
        self.assertTrue(os.path.isfile(self.bin("llama-server")))
        self.assertFalse(os.path.lexists(self.bin("libggml-metal.dylib")))

    def test_asks_for_the_release_list_not_releases_latest(self):
        self.install("macos", "arm64")
        reqs = self.requests()
        self.assertTrue(reqs[0].startswith(
            "https://api.github.com/repos/ggml-org/llama.cpp/releases?"), reqs)
        self.assertFalse([u for u in reqs if "/releases/latest" in u])

    def test_says_so_when_no_release_has_a_mac_build(self):
        self.releases([release("v0.7.0", ["nightly-tag.txt"]),
                       release("b11670", B11670)])
        r = self.install("macos", "arm64")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("no macOS arm64 llama.cpp build", r.stdout)
        self.assertFalse(os.path.exists(self.bin()))

    def test_a_populated_llama_bin_is_left_alone(self):
        os.makedirs(self.bin())
        with open(self.bin("llama-server"), "w") as fh:
            fh.write("old")
        r = self.install("macos", "arm64")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("already populated", r.stdout)
        self.assertEqual(self.requests(), [])

    def test_it_unpacks_beside_llama_bin_and_leaves_nothing(self):
        # In $TMPDIR, most often another file system, the last mv was a
        # copy that a full disk or Ctrl+C could cut short.
        self.write_stub("mv", '#!/bin/sh\necho "$1" >> "$FIXTURES/moved"\n'
                              'exec %s "$@"\n' % shutil.which("mv"))
        # One a killed setup left, and one whose setup still runs.
        dead = subprocess.Popen(["true"])
        dead.wait()
        for pid in (dead.pid, os.getpid()):
            os.mkdir(os.path.join(self.root, "llama-bin-build.%d" % pid))
        self.assertEqual(self.install("vulkan").returncode, 0)
        with open(os.path.join(self.fix, "moved")) as fh:
            self.assertRegex(fh.read().split()[-1], r"^llama-bin-build\.\d+/out$")
        self.assertEqual(sorted(os.listdir(self.root)),
                         ["llama-bin", "llama-bin-build.%d" % os.getpid()])

    def test_the_staging_folder_is_ignored_by_git(self):
        r = subprocess.run(["git", "check-ignore", "-q", "llama-bin-build.123/"], cwd=ROOT)
        self.assertEqual(r.returncode, 0)

    def test_a_stop_halfway_puts_the_old_build_back(self):
        # Stopped just after llama-bin/ was moved aside, before the new one
        # is in its place.
        os.makedirs(self.bin())
        with open(self.bin("llama-server"), "w") as fh:
            fh.write("#!/bin/sh\necho 'version: 11000 (old)'\n")
        os.chmod(self.bin("llama-server"), 0o755)
        for sig in ("INT", "TERM", "HUP"):
            with self.subTest(sig):
                self.write_stub("mv", '#!/bin/sh\n%s "$@" || exit\n'
                                '[ "$1" != llama-bin ] || kill -%s $PPID\n'
                                % (shutil.which("mv"), sig))
                r = self.update("vulkan")
                self.assertEqual(r.returncode, 130, r.stdout + r.stderr)
                self.assertEqual(os.listdir(self.root), ["llama-bin"])
                with open(self.bin("llama-server")) as fh:
                    self.assertIn("11000", fh.read())

    def test_linux_still_gets_ubuntu_builds(self):
        r = self.install("vulkan")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("b11670 (vulkan)", r.stdout)
        self.assertEqual(self.requests()[-1],
                         URL % ("b11670", "llama-b11670-bin-ubuntu-vulkan-x64.tar.gz"))

    def test_a_windows_build_is_refused_before_any_download(self):
        os.makedirs(self.bin())
        with open(self.bin("llama-server.exe"), "w") as fh:
            fh.write("windows")
        r = self.install("auto")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("holds the Windows build", r.stdout)
        clone = r.stdout.find(
            "git clone https://github.com/Lampsdad/kiln-local-llm ~/kiln-local-llm")
        self.assertIn("cd ~/kiln-local-llm && ./kiln.sh setup", r.stdout)
        # Moving the Windows build aside is still on offer, but second and
        # with the reason not to: models load from the Windows drive over
        # WSL's 9p, many times slower than from WSL's own disk.
        slower = r.stdout.find("many times slower")
        aside = r.stdout.find("mv llama-bin llama-bin-windows")
        self.assertTrue(0 <= clone < slower < aside, r.stdout)
        self.assertEqual(self.requests(), [])
        with open(self.bin("llama-server.exe")) as fh:
            self.assertEqual(fh.read(), "windows")

    def test_an_installed_build_replaces_the_old_one_cleanly(self):
        os.makedirs(self.bin())
        with open(self.bin("marker.txt"), "w") as fh:
            fh.write("old")
        r = self.install("vulkan")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertFalse(os.path.exists(self.bin("marker.txt")))
        self.assertTrue(os.path.isfile(self.bin("llama-server")))
        self.assertEqual([n for n in os.listdir(self.root) if n.startswith("llama-bin")],
                         ["llama-bin"])

    def test_a_failed_move_puts_the_old_build_back(self):
        self.write_stub("mv", MV % shutil.which("mv"))
        os.makedirs(self.bin())
        with open(self.bin("marker.txt"), "w") as fh:
            fh.write("old")
        with open(os.path.join(self.fix, "fail-mv"), "w"):
            pass
        r = self.install("vulkan")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("The previous llama-bin/ is back in place", r.stdout)
        with open(self.bin("marker.txt")) as fh:
            self.assertEqual(fh.read(), "old")
        self.assertEqual([n for n in os.listdir(self.root) if n.startswith("llama-bin")],
                         ["llama-bin"])

    def test_a_failing_nvidia_smi_falls_back_with_a_warning(self):
        self.write_stub("nvidia-smi", "#!/bin/sh\n"
                        "echo 'Failed to initialize NVML: driver/library version mismatch' >&2\n"
                        "exit 9\n")
        r = self.install("auto")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("WARNING: could not read the driver's CUDA version", r.stdout)
        # Not setup, which leaves a llama-bin/ that is there alone.
        self.assertIn("run kiln update for the CUDA build", r.stdout)
        self.assertIn("b11670 (vulkan)", r.stdout)

    def test_a_long_help_text_still_advertises_mtp(self):
        # About 200 KB of help, with draft-mtp in the first line. A pipe to
        # grep -q would cut the server off partway and report no MTP.
        big = r"""#!/bin/sh
echo '  --spec-type [none|ngram|draft-mtp]'
head -c 200000 /dev/zero | tr '\0' 'x'
echo
"""
        build_tarball(os.path.join(self.fix, "llama-b11670-bin-ubuntu-vulkan-x64.tar.gz"),
                      "llama-b11670-bin-ubuntu-vulkan-x64.tar.gz", server=big)
        r = self.install("vulkan")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertNotIn("does not advertise draft-mtp", r.stdout)


# b12600's Ubuntu CUDA builds: 12.8 and 13.5, each with its cudart.
B12600_CUDA = [
    "llama-b12600-bin-ubuntu-cuda-12.8-x64.tar.gz",
    "cudart-llama-b12600-bin-ubuntu-cuda-12.8-x64.tar.gz",
    "llama-b12600-bin-ubuntu-cuda-13.5-x64.tar.gz",
    "cudart-llama-b12600-bin-ubuntu-cuda-13.5-x64.tar.gz",
    "llama-b12600-bin-ubuntu-vulkan-x64.tar.gz",
    "llama-b12600-bin-ubuntu-x64.tar.gz",
]


@unittest.skipIf(sys.platform == "win32", "lib_llama_bin.sh is the macOS/Linux half")
class CudaChoice(Sandbox):
    """Which CUDA build a driver gets. A build runs on any driver of its
    own major version, so a 13.4 driver takes the 13.5 build. A 12.x
    driver cannot start a 13.x build at all."""

    def setUp(self):
        super().setUp()
        self.use(B12600_CUDA)

    def use(self, names):
        self.releases([release("b12600", names)])
        for name in names:
            build_tarball(os.path.join(self.fix, name), name)

    def driver(self, version):
        self.write_stub("nvidia-smi", "#!/bin/sh\n"
                        "echo '| NVIDIA-SMI 616.64   KMD Version: 616.64   "
                        "CUDA UMD Version: %s |'\n" % version)

    def fetched(self):
        return [u.rsplit("/", 1)[1] for u in self.requests()
                if "/releases/download/" in u]

    def test_a_13_driver_takes_the_newest_13_build(self):
        self.driver("13.4")
        r = self.install("auto")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("b12600 (cuda)", r.stdout)
        self.assertEqual(self.fetched(),
                         ["llama-b12600-bin-ubuntu-cuda-13.5-x64.tar.gz",
                          "cudart-llama-b12600-bin-ubuntu-cuda-13.5-x64.tar.gz"])

    def test_a_12_driver_never_gets_a_13_build(self):
        self.driver("12.9")
        r = self.install("auto")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(self.fetched()[0], "llama-b12600-bin-ubuntu-cuda-12.8-x64.tar.gz")

    def test_a_12_driver_with_only_13_builds_gets_vulkan(self):
        self.use([n for n in B12600_CUDA if "cuda-12.8" not in n])
        self.driver("12.9")
        r = self.install("auto")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("b12600 (vulkan)", r.stdout)

    def test_a_build_without_its_cudart_is_skipped(self):
        self.use([n for n in B12600_CUDA if n != "cudart-llama-b12600-bin-ubuntu-cuda-13.5-x64.tar.gz"])
        self.driver("13.4")
        r = self.install("auto")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(self.fetched()[0], "llama-b12600-bin-ubuntu-cuda-12.8-x64.tar.gz")


def versioned(tag):
    """A llama-server stub that also answers --version, as the real one
    does, on stderr, so an update can tell which build it is."""
    return ("#!/bin/sh\n"
            "echo 'version: 0.7.0-dev (build %s, commit 0000000)' >&2\n"
            "echo '  --spec-type [none|ngram|draft-mtp]'\n" % tag[1:])


class UpdateSandbox(Sandbox):
    def setUp(self):
        super().setUp()
        self.versioned_tarballs()

    def versioned_tarballs(self):
        for name in os.listdir(self.fix):
            if name.endswith(".tar.gz"):
                build_tarball(os.path.join(self.fix, name), name,
                              server=versioned(name.split("-")[1]))

    def installed(self, tag, libs=(), root=None):
        """llama-bin/ holding build tag, its libs, and a marker to follow."""
        d = os.path.join(root or self.root, "llama-bin")
        os.makedirs(d)
        for name, data, mode in ([("llama-server", versioned(tag), 0o755),
                                  ("old.txt", tag, 0o644)]
                                 + [(lib, "", 0o644) for lib in libs]):
            path = os.path.join(d, name)
            with open(path, "w") as fh:
                fh.write(data)
            os.chmod(path, mode)

    def downloads(self):
        return [u for u in self.requests() if "/releases/download/" in u]

    def build_in(self, *parts):
        with open(os.path.join(self.root, *parts)) as fh:
            return fh.read()


@unittest.skipIf(sys.platform == "win32", "lib_llama_bin.sh is the macOS/Linux half")
class Update(UpdateSandbox):
    """kiln update on macOS and Linux: the newest build over the one there,
    which is kept by its number, in llama-bin-bNNNNN/, as update.bat
    keeps it on Windows. A model can run faster on one build than the
    next, so a build kept earlier is never deleted to make room."""

    def listing(self):
        return sorted(n for n in os.listdir(self.root) if n.startswith("llama-bin"))

    def test_an_older_build_is_replaced_and_kept_by_its_number(self):
        self.installed("b11000", ["libggml-vulkan.so"])
        r = self.update("vulkan")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("Installed: llama.cpp b11000", r.stdout)
        self.assertIn("b11670 (vulkan)", r.stdout)
        self.assertIn("(build 11670,", self.build_in("llama-bin", "llama-server"))
        self.assertFalse(os.path.exists(self.bin("old.txt")))
        self.assertEqual(self.build_in("llama-bin-b11000", "old.txt"), "b11000")
        self.assertIn("The build it replaced is in llama-bin-b11000/", r.stdout)
        self.assertIn("mv llama-bin llama-bin-b11670 && mv llama-bin-b11000 llama-bin", r.stdout)
        self.assertEqual(self.listing(), ["llama-bin", "llama-bin-b11000"])

    def test_builds_kept_earlier_are_left_alone(self):
        for name, tag in (("llama-bin-backup", "b10000"), ("llama-bin-b10500", "b10500")):
            os.makedirs(os.path.join(self.root, name))
            with open(os.path.join(self.root, name, "older.txt"), "w") as fh:
                fh.write(tag)
        self.installed("b11000", ["libggml-vulkan.so"])
        r = self.update("vulkan")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(self.listing(), ["llama-bin", "llama-bin-b10500", "llama-bin-b11000",
                                          "llama-bin-backup"])
        self.assertEqual(self.build_in("llama-bin-backup", "older.txt"), "b10000")
        self.assertEqual(self.build_in("llama-bin-b10500", "older.txt"), "b10500")

    def test_a_build_whose_number_cannot_be_read_goes_to_llama_bin_backup(self):
        self.installed("b11000", ["libggml-vulkan.so"])
        with open(self.bin("llama-server"), "w") as fh:
            fh.write("#!/bin/sh\nexit 1\n")
        r = self.update("vulkan")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("a llama.cpp build whose number cannot be read", r.stdout)
        self.assertEqual(self.build_in("llama-bin-backup", "old.txt"), "b11000")
        self.assertEqual(self.listing(), ["llama-bin", "llama-bin-backup"])

    def test_the_same_build_reinstalled_replaces_its_own_copy_only_once_it_is_in(self):
        os.makedirs(os.path.join(self.root, "llama-bin-b11670"))
        with open(os.path.join(self.root, "llama-bin-b11670", "stale.txt"), "w") as fh:
            fh.write("stale")
        self.installed("b11670")        # no backend: reinstalled
        r = self.update("vulkan")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(self.build_in("llama-bin-b11670", "old.txt"), "b11670")
        self.assertEqual(self.listing(), ["llama-bin", "llama-bin-b11670"])
        # Nothing to go back to: the hint would rename a folder onto itself.
        self.assertIn("Delete it once this one works", r.stdout)
        self.assertNotIn("mv llama-bin", r.stdout)

    def test_the_way_back_does_not_move_into_a_folder_already_there(self):
        # Left by going back once before: mv llama-bin llama-bin-b11670
        # would put llama-bin inside it.
        os.makedirs(os.path.join(self.root, "llama-bin-b11670"))
        self.installed("b11000", ["libggml-vulkan.so"])
        r = self.update("vulkan")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("mv llama-bin llama-bin-b11670.new && mv llama-bin-b11000 llama-bin",
                      r.stdout)

    def test_a_failed_move_keeps_the_copy_already_kept(self):
        self.write_stub("mv", MV % shutil.which("mv"))
        with open(os.path.join(self.fix, "fail-mv"), "w"):
            pass
        os.makedirs(os.path.join(self.root, "llama-bin-b11670"))
        with open(os.path.join(self.root, "llama-bin-b11670", "kept.txt"), "w") as fh:
            fh.write("kept")
        self.installed("b11670")
        r = self.update("vulkan")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertEqual(self.build_in("llama-bin", "old.txt"), "b11670")
        self.assertEqual(self.build_in("llama-bin-b11670", "kept.txt"), "kept")
        self.assertEqual(self.listing(), ["llama-bin", "llama-bin-b11670"])

    def test_a_failed_download_leaves_nothing_in_the_temp_folder(self):
        os.remove(os.path.join(self.fix, "llama-b11670-bin-ubuntu-vulkan-x64.tar.gz"))
        tmp = os.path.join(os.path.dirname(self.root), "tmp")
        os.makedirs(tmp)
        env = self.env
        self.env = lambda: dict(env(), TMPDIR=tmp)
        self.installed("b11000", ["libggml-vulkan.so"])
        r = self.update("vulkan")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("the download failed. llama-bin/ was left as it was", r.stdout)
        self.assertEqual(os.listdir(tmp), [])
        self.assertEqual(self.build_in("llama-bin", "old.txt"), "b11000")

    def test_the_newest_build_whole_is_left_alone(self):
        self.installed("b11670", ["libggml-vulkan.so"])
        r = self.update("vulkan")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("Already on the newest llama.cpp build (b11670)", r.stdout)
        self.assertEqual(self.downloads(), [])
        self.assertTrue(os.path.exists(self.bin("old.txt")))
        self.assertEqual(self.listing(), ["llama-bin"])

    def test_the_newest_build_without_its_backend_is_reinstalled(self):
        # kiln update is how a damaged llama-bin/ gets repaired too.
        self.installed("b11670")
        r = self.update("vulkan")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertNotIn("Already on the newest", r.stdout)
        self.assertEqual(self.downloads(),
                         [URL % ("b11670", "llama-b11670-bin-ubuntu-vulkan-x64.tar.gz")])
        self.assertTrue(os.path.exists(os.path.join(self.root, "llama-bin-b11670", "old.txt")))

    def test_a_mac_keeps_metal_through_an_update(self):
        self.installed("b11000", ["libggml-metal.dylib"])
        r = self.update("macos", "arm64")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("b11669 (metal)", r.stdout)
        self.assertTrue(os.path.lexists(self.bin("libggml-metal.dylib")))
        # Whole now, so a second update downloads nothing.
        r = self.update("macos", "arm64")
        self.assertIn("Already on the newest llama.cpp build (b11669)", r.stdout)
        self.assertEqual(len(self.downloads()), 1)

    def test_nothing_installed_is_installed_with_no_backup(self):
        r = self.update("vulkan")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertTrue(os.path.isfile(self.bin("llama-server")))
        self.assertEqual(self.listing(), ["llama-bin"])
        self.assertNotIn("The build it replaced", r.stdout)

    def test_a_new_build_that_will_not_run_leaves_the_old_one(self):
        build_tarball(os.path.join(self.fix, "llama-b11670-bin-ubuntu-vulkan-x64.tar.gz"),
                      "llama-b11670-bin-ubuntu-vulkan-x64.tar.gz",
                      server="#!/bin/sh\necho 'error while loading shared libraries' >&2\nexit 127\n")
        self.installed("b11000", ["libggml-vulkan.so"])
        r = self.update("vulkan")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("the new llama-server will not run on this machine", r.stdout)
        self.assertIn("error while loading shared libraries", r.stdout)
        self.assertEqual(self.build_in("llama-bin", "old.txt"), "b11000")
        self.assertEqual(self.listing(), ["llama-bin"])

    def test_a_failed_move_puts_the_old_build_back(self):
        self.write_stub("mv", MV % shutil.which("mv"))
        with open(os.path.join(self.fix, "fail-mv"), "w"):
            pass
        self.installed("b11000", ["libggml-vulkan.so"])
        r = self.update("vulkan")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("The previous llama-bin/ is back in place", r.stdout)
        self.assertEqual(self.build_in("llama-bin", "old.txt"), "b11000")

    def test_a_windows_build_is_refused_before_any_download(self):
        os.makedirs(self.bin())
        with open(self.bin("llama-server.exe"), "w") as fh:
            fh.write("windows")
        r = self.update("auto")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("holds the Windows build", r.stdout)
        self.assertEqual(self.requests(), [])


@unittest.skipIf(sys.platform == "win32", "lib_llama_bin.sh is the macOS/Linux half")
class UpdateCuda(UpdateSandbox):
    """A CUDA build is whole when its cudart is the major the plan picks,
    so a driver that has moved from CUDA 12 to 13 gets the 13 build."""

    def setUp(self):
        Sandbox.setUp(self)
        self.releases([release("b12600", B12600_CUDA)])
        for name in B12600_CUDA:
            build_tarball(os.path.join(self.fix, name), name)
        self.versioned_tarballs()
        self.write_stub("nvidia-smi", "#!/bin/sh\n"
                        "echo '| NVIDIA-SMI 616.64   KMD Version: 616.64   "
                        "CUDA UMD Version: 13.4 |'\n")

    def test_the_cudart_for_the_driver_counts_as_whole(self):
        self.installed("b12600", ["libggml-cuda.so", "libcudart.so.13"])
        r = self.update("auto")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("Already on the newest llama.cpp build (b12600)", r.stdout)
        self.assertEqual(self.downloads(), [])

    def test_the_cuda_12_build_under_a_13_driver_is_replaced(self):
        self.installed("b12600", ["libggml-cuda.so", "libcudart.so.12"])
        r = self.update("auto")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual([u.rsplit("/", 1)[1] for u in self.downloads()],
                         ["llama-b12600-bin-ubuntu-cuda-13.5-x64.tar.gz",
                          "cudart-llama-b12600-bin-ubuntu-cuda-13.5-x64.tar.gz"])

    def test_a_driver_that_is_down_costs_no_cuda_build(self):
        self.installed("b11000", ["libggml-cuda.so", "libcudart.so.13"])
        self.write_stub("nvidia-smi", "#!/bin/sh\n"
                        "echo 'NVIDIA-SMI has failed because it could not reach the driver'\n"
                        "exit 9\n")
        r = self.update("auto")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("the NVIDIA driver did not answer", r.stdout)
        self.assertEqual(self.requests(), [])
        self.assertEqual(self.build_in("llama-bin", "old.txt"), "b11000")

    def test_the_vulkan_build_setup_fell_back_to_gives_way_to_cuda(self):
        self.installed("b12600", ["libggml-vulkan.so"])
        r = self.update("auto")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("b12600 (cuda)", r.stdout)

    def test_the_build_without_ggml_cuda_is_replaced(self):
        self.installed("b12600", ["libcudart.so.13"])
        r = self.update("auto")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertNotIn("Already on the newest", r.stdout)


@unittest.skipIf(sys.platform == "win32", "kiln.sh is the macOS/Linux front door")
class UpdateFromAnyDirectory(UpdateSandbox):
    """kiln update is typed wherever the user happens to be, through the
    ~/.local/bin/kiln link setup makes. It acts on the checkout's own
    llama-bin/, never on one in the current directory."""

    def setUp(self):
        super().setUp()
        shutil.copy2(os.path.join(ROOT, "kiln.sh"), self.root)
        # kiln/ too: update.sh reads the installed build through
        # kiln/__main__.py, and without it every update would reinstall.
        for tree in ("scripts", "kiln"):
            shutil.copytree(os.path.join(ROOT, tree), os.path.join(self.root, tree),
                            ignore=shutil.ignore_patterns("__pycache__"))
        self.elsewhere = os.path.join(os.path.dirname(self.root), "elsewhere")
        os.makedirs(self.elsewhere)
        self.link = os.path.join(os.path.dirname(self.root), "bin", "kiln")
        os.makedirs(os.path.dirname(self.link))
        os.symlink(os.path.join(self.root, "kiln.sh"), self.link)

    def test_kiln_update_from_another_directory(self):
        self.installed("b11000")
        r = subprocess.run([self.link, "update"], cwd=self.elsewhere, env=self.env(),
                           stdin=subprocess.DEVNULL, capture_output=True, text=True,
                           timeout=120)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("Update llama.cpp", r.stdout)
        self.assertIn("installed to llama-bin/", r.stdout)
        self.assertEqual(self.build_in("llama-bin-b11000", "old.txt"), "b11000")
        self.assertNotIn("(build 11000,", self.build_in("llama-bin", "llama-server"))
        self.assertEqual(os.listdir(self.elsewhere), [])

    def test_help_names_update(self):
        r = subprocess.run([self.link, "help"], cwd=self.elsewhere, env=self.env(),
                           stdin=subprocess.DEVNULL, capture_output=True, text=True,
                           timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("   update            upgrade llama.cpp", r.stdout)


@unittest.skipIf(sys.platform == "win32", "install.sh is the macOS/Linux half")
class Setup(UpdateSandbox):
    """install.sh over a llama-bin/ that is there, in a HOME of its own."""

    def setUp(self):
        super().setUp()
        for tree in ("scripts", "kiln"):
            shutil.copytree(os.path.join(ROOT, tree), os.path.join(self.root, tree),
                            ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy2(os.path.join(ROOT, "kiln.sh"), self.root)
        self.home = os.path.join(os.path.dirname(self.root), "home")
        self.installed("b11000")

    def setup_linux(self):
        # No cloudflared but the one in ~/.local/bin: not this machine's.
        tools = os.path.join(os.path.dirname(self.root), "tools")
        os.makedirs(tools, exist_ok=True)
        for name in ("bash", "sh", "dirname", "basename", "mkdir", "ln", "readlink", "rm",
                     "python3", "uname", "tr", "sed", "head", "cat", "chmod"):
            if not os.path.lexists(os.path.join(tools, name)):
                os.symlink(shutil.which(name), os.path.join(tools, name))
        r = subprocess.run(["bash", os.path.join(self.root, "scripts", "unix", "install.sh"),
                            "linux"], stdin=subprocess.DEVNULL, capture_output=True, text=True,
                           timeout=120, env=dict(self.env(), HOME=self.home,
                                                 PATH=self.stubs + os.pathsep + tools))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        return r.stdout

    def test_an_error_is_not_a_gpus_name(self):
        local = os.path.join(self.home, ".local", "bin")
        os.makedirs(local)
        with open(os.path.join(local, "cloudflared"), "w") as fh:
            fh.write("#!/bin/sh\n")
        os.chmod(os.path.join(local, "cloudflared"), 0o755)
        self.write_stub("nvidia-smi", "#!/bin/sh\necho 'Card One'; echo 'Card Two'\n")
        out = self.setup_linux()
        self.assertIn("[OK] NVIDIA GPU detected: Card One\n", out)
        # The one an earlier setup put there, not on PATH until a login.
        self.assertIn("[OK] cloudflared already installed.", out)
        self.assertEqual(self.requests(), [])
        self.write_stub("nvidia-smi", "#!/bin/sh\necho 'NVIDIA-SMI has failed'\nexit 9\n")
        out = self.setup_linux()
        self.assertNotIn("NVIDIA-SMI has failed", out)
        self.assertIn("the NVIDIA driver did not answer it", out)


class SetupUsesIt(unittest.TestCase):
    """Every Unix installer goes through the one bNNNN lookup."""

    def read(self, name):
        with open(os.path.join(ROOT, "scripts", "unix", name), encoding="utf-8") as fh:
            return fh.read()

    def test_every_unix_installer(self):
        # install.sh is the one installer; install_{linux,fedora,mac}.sh
        # only run it.
        text = self.read("install.sh")
        for call in ("kiln_install_llama_bin auto", 'kiln_install_llama_bin macos "$ARCH"',
                     'ARCH="$(kiln_mac_arch)"'):
            with self.subTest(call):
                self.assertIn(call, text)
        self.assertNotIn("llama.cpp/releases/latest", text)

    def test_update_takes_the_same_builds(self):
        text = self.read("update.sh")
        for call in ("kiln_update_llama_bin auto",
                     'kiln_update_llama_bin macos "$(kiln_mac_arch)"'):
            with self.subTest(call):
                self.assertIn(call, text)

    def test_no_message_still_says_to_move_llama_bin_by_hand(self):
        # Typed outside the checkout, a relative mv finds no llama-bin.
        for parts in (("kiln.sh",), ("kiln", "core", "download.py"),
                      ("scripts", "unix", "lib_select.sh")):
            with self.subTest(parts=parts):
                with open(os.path.join(ROOT, *parts), encoding="utf-8") as fh:
                    self.assertNotIn("mv llama-bin llama-bin-backup", fh.read())


if __name__ == "__main__":
    unittest.main(verbosity=2)
