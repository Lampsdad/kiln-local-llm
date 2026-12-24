#!/usr/bin/env python3
"""Tests for scripts\\windows\\update.bat, which kiln update runs.

What is worth pinning down: an install already on the newest build is
left alone, without the 400 MB download; and one that is on it but has
lost a DLL is still reinstalled, because kiln update is how a damaged
llama-bin gets repaired too. llama-server --version answers even with
the CUDA runtime DLLs gone, so the build number alone cannot tell.

update.bat runs for real under cmd.exe, in a copy made in a temporary
folder. PowerShell, which it uses for every GitHub call and for the
download, and llama-server.exe are one small C# program compiled there,
which acts as whichever its file is named. The download it stands in
fails unless a test asks for it not to, and nothing touches the
network. When the extraction is asked to work too, it puts a copy of
the stub in llama-bin as the new llama-server.exe.
"""
import hermetic  # noqa: F401  (first: moves this to a private copy)
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WIN = sys.platform == "win32"

TAG = "b13056"
DLLS = ("ggml-cuda.dll", "cudart64_13.dll", "cublas64_13.dll", "cublasLt64_13.dll")

# C# 5, the newest the csc that ships with .NET Framework 4 compiles.
STUB = r"""
using System;
using System.IO;
using System.Reflection;

static class Stub {
    static string Env(string name) {
        return Environment.GetEnvironmentVariable(name) ?? "";
    }

    static int Main() {
        string me = Path.GetFileNameWithoutExtension(
            Assembly.GetEntryAssembly().Location).ToLowerInvariant();
        string line = Environment.CommandLine;
        if (me == "llama-server") {
            // The real one prints its version to stderr.
            Console.Error.WriteLine("version: " + Env("STUB_VERSION"));
            Console.Error.WriteLine("built with a stub for Windows x86_64");
            return 0;
        }
        if (line.Contains("releases?per_page")) {
            Console.WriteLine(Env("STUB_TAG"));
            Console.WriteLine("b1");
            return 0;
        }
        if (line.Contains("nvidia-smi")) {
            Console.WriteLine(Env("STUB_CUDA_MAJOR"));
            return 0;
        }
        if (line.Contains("Expand-Archive") && Env("STUB_EXTRACT") == "ok") {
            Directory.CreateDirectory("llama-bin");
            File.Copy(Assembly.GetEntryAssembly().Location,
                      Path.Combine("llama-bin", "llama-server.exe"), true);
        }
        if (line.Contains("releases/tags/")) {
            string v = Env("STUB_CUDA");
            Console.WriteLine("013005 llama-" + Env("STUB_TAG") + "-bin-win-cuda-"
                              + v + "-x64.zip cudart-llama-bin-win-cuda-" + v + "-x64.zip");
            return 0;
        }
        // Anything else is the download, which fails unless asked not to.
        Console.WriteLine("STUB-DOWNLOAD");
        return Env("STUB_DOWNLOAD") == "ok" ? 0 : 1;
    }
}
"""


def csc():
    """The C# compiler that comes with .NET Framework 4, or None."""
    windir = os.environ.get("WINDIR", r"C:\Windows")
    for fw in ("Framework64", "Framework"):
        path = os.path.join(windir, "Microsoft.NET", fw, "v4.0.30319", "csc.exe")
        if os.path.isfile(path):
            return path
    return None


@unittest.skipUnless(WIN, "runs update.bat under cmd.exe")
class Update(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = csc()
        if not compiler:
            raise unittest.SkipTest("no csc.exe to build the stubs with")
        cls.stubs = tempfile.mkdtemp()
        src = os.path.join(cls.stubs, "stub.cs")
        with open(src, "w") as fh:
            fh.write(STUB)
        exe = os.path.join(cls.stubs, "powershell.exe")
        subprocess.run([compiler, "/nologo", "/out:" + exe, src], check=True,
                       stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.stubs, ignore_errors=True)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        os.makedirs(os.path.join(self.root, "scripts", "windows"))
        shutil.copy(os.path.join(ROOT, "scripts", "windows", "update.bat"),
                    os.path.join(self.root, "scripts", "windows"))

    def install(self, dlls=DLLS, folder="llama-bin"):
        """A llama-bin holding the stub llama-server and `dlls`. The stub
        reports the version update() is given."""
        bin_dir = os.path.join(self.root, folder)
        os.makedirs(bin_dir)
        shutil.copy(os.path.join(self.stubs, "powershell.exe"),
                    os.path.join(bin_dir, "llama-server.exe"))
        for name in dlls:
            open(os.path.join(bin_dir, name), "w").close()

    def mark(self, folder):
        """Leave a file in `folder` to tell that copy apart."""
        os.makedirs(os.path.join(self.root, folder), exist_ok=True)
        open(os.path.join(self.root, folder, "marker.txt"), "w").close()

    def has(self, folder, name):
        return os.path.exists(os.path.join(self.root, folder, name))

    def listing(self):
        """The folders update.bat may leave beside scripts\\."""
        return sorted(n for n in os.listdir(self.root) if n != "scripts")

    def update(self, version="", cuda="13.5", driver="13", **extra):
        """Run update.bat with stdin from NUL, as kiln tui does. Returns
        (exit code, output)."""
        env = dict(os.environ, STUB_TAG=TAG, STUB_VERSION=version,
                   STUB_CUDA=cuda, STUB_CUDA_MAJOR=driver, **extra)
        env["PATH"] = self.stubs + os.pathsep + env.get("PATH", "")
        bat = os.path.join(self.root, "scripts", "windows", "update.bat")
        p = subprocess.run('cmd.exe /d /c ""%s""' % bat, stdin=subprocess.DEVNULL,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           env=env, timeout=120)
        return p.returncode, p.stdout.decode("latin-1")

    def assertLeftAlone(self, code, out):
        self.assertEqual(code, 0, out)
        self.assertIn("Already on the newest llama.cpp build (%s)" % TAG, out)
        self.assertNotIn("Downloading", out)
        self.assertNotIn("STUB-DOWNLOAD", out)

    def assertReinstalls(self, code, out):
        # The stub download fails, so update.bat stops there with 1,
        # with llama-bin, if there was one, where it was.
        self.assertEqual(code, 1, out)
        self.assertIn("Downloading llama-%s-bin-win-cuda-" % TAG, out)
        self.assertNotIn("Already on the newest", out)
        self.assertIn(self.listing(), ([], ["llama-bin"]))

    def test_the_newest_build_with_every_dll_is_left_alone(self):
        # Both forms --version has printed.
        for version in ("13056 (abcdef0)", "0.7.0-dev (build 13056, commit 0000000)"):
            with self.subTest(version=version):
                shutil.rmtree(os.path.join(self.root, "llama-bin"), ignore_errors=True)
                self.install()
                self.assertLeftAlone(*self.update(version))

    def test_the_newest_build_missing_a_dll_is_reinstalled(self):
        for missing in DLLS:
            with self.subTest(missing=missing):
                shutil.rmtree(os.path.join(self.root, "llama-bin"), ignore_errors=True)
                self.install([d for d in DLLS if d != missing])
                code, out = self.update("13056 (abcdef0)")
                self.assertReinstalls(code, out)
                self.assertIn("some of its DLLs are missing", out)
                self.assertTrue(os.path.exists(
                    os.path.join(self.root, "llama-bin", "llama-server.exe")))

    def test_any_other_build_is_replaced(self):
        for version in ("13055 (abcdef0)", "0.7.0-dev (build 130560, commit 0000000)",
                        "0.7.0-dev", ""):
            with self.subTest(version=version):
                shutil.rmtree(os.path.join(self.root, "llama-bin"), ignore_errors=True)
                self.install()
                self.assertReinstalls(*self.update(version))

    def test_no_install_is_installed_whatever_the_environment_says(self):
        self.assertReinstalls(*self.update(CURRENT="13056 (abcdef0)"))

    def test_a_llama_bin_in_use_is_left_as_it_was(self):
        # A running llama-server holds its folder, so Windows will not
        # move it. A file held open in it does the same. kiln get runs
        # this while another model may be serving.
        self.install()
        held = open(os.path.join(self.root, "llama-bin", "ggml-cuda.dll"), "rb")
        try:
            code, out = self.update("13055 (abcdef0)", STUB_DOWNLOAD="ok")
        finally:
            held.close()
        self.assertEqual(code, 1, out)
        self.assertIn("could not be moved aside, so nothing was changed", out)
        self.assertIn("kiln stop", out)
        # Found out before the download, not after it.
        self.assertNotIn("Downloading", out)
        self.assertEqual(sorted(os.listdir(os.path.join(self.root, "llama-bin"))),
                         sorted(DLLS + ("llama-server.exe",)))
        self.assertEqual(self.listing(), ["llama-bin"])

    def test_the_build_replaced_is_kept_by_its_number(self):
        self.install()
        code, out = self.update("13055 (abcdef0)", STUB_DOWNLOAD="ok", STUB_EXTRACT="ok")
        self.assertEqual(code, 0, out)
        self.assertIn("Updated to %s. The build it replaced is in llama-bin-b13055" % TAG, out)
        self.assertIn("rename llama-bin to llama-bin-%s" % TAG, out)
        self.assertEqual(self.listing(), ["llama-bin", "llama-bin-b13055"])
        self.assertEqual(sorted(os.listdir(os.path.join(self.root, "llama-bin-b13055"))),
                         sorted(DLLS + ("llama-server.exe",)))
        # The new build has no cudart zip of its own here, so it gets
        # the old one's CUDA runtime.
        self.assertTrue(self.has("llama-bin", "cudart64_13.dll"))

    def test_builds_kept_earlier_are_left_alone(self):
        self.mark("llama-bin-b12000")
        self.mark("llama-bin-backup")
        self.install()
        code, out = self.update("13055 (abcdef0)", STUB_DOWNLOAD="ok", STUB_EXTRACT="ok")
        self.assertEqual(code, 0, out)
        self.assertEqual(self.listing(), ["llama-bin", "llama-bin-b12000",
                                          "llama-bin-b13055", "llama-bin-backup"])
        self.assertTrue(self.has("llama-bin-b12000", "marker.txt"))
        self.assertTrue(self.has("llama-bin-backup", "marker.txt"))

    def test_a_build_whose_number_cannot_be_read_goes_to_llama_bin_backup(self):
        self.install()
        code, out = self.update("0.7.0-dev", STUB_DOWNLOAD="ok", STUB_EXTRACT="ok")
        self.assertEqual(code, 0, out)
        self.assertEqual(self.listing(), ["llama-bin", "llama-bin-backup"])

    def test_the_same_build_reinstalled_replaces_its_own_copy_only_once_it_is_in(self):
        self.mark("llama-bin-b13056")
        self.install(DLLS[1:])
        code, out = self.update("13056 (abcdef0)", STUB_DOWNLOAD="ok", STUB_EXTRACT="ok")
        self.assertEqual(code, 0, out)
        self.assertEqual(self.listing(), ["llama-bin", "llama-bin-b13056"])
        # The copy kept now is the install just replaced.
        self.assertFalse(self.has("llama-bin-b13056", "marker.txt"))
        self.assertTrue(self.has("llama-bin-b13056", "llama-server.exe"))
        # Nothing to go back to: the hint would rename a folder onto itself.
        self.assertIn("Reinstalled %s. The copy it replaced is in llama-bin-b13056" % TAG, out)
        self.assertNotIn("rename llama-bin to", out)

    def test_the_way_back_does_not_rename_onto_a_folder_already_there(self):
        # Left by going back once before.
        self.mark("llama-bin-b13056")
        self.install()
        code, out = self.update("13055 (abcdef0)", STUB_DOWNLOAD="ok", STUB_EXTRACT="ok")
        self.assertEqual(code, 0, out)
        self.assertIn("rename llama-bin to llama-bin-b13056.new", out)

    def test_a_build_that_will_not_run_is_taken_back_out(self):
        # The extraction "works" but leaves no llama-server.exe, so the
        # check that the new build runs fails.
        self.mark("llama-bin-b13055")
        self.install()
        code, out = self.update("13055 (abcdef0)", STUB_DOWNLOAD="ok")
        self.assertEqual(code, 1, out)
        self.assertIn("Putting the previous build back", out)
        self.assertEqual(self.listing(), ["llama-bin", "llama-bin-b13055"])
        self.assertEqual(sorted(os.listdir(os.path.join(self.root, "llama-bin"))),
                         sorted(DLLS + ("llama-server.exe",)))
        self.assertEqual(os.listdir(os.path.join(self.root, "llama-bin-b13055")),
                         ["marker.txt"])

    def test_a_first_install_that_will_not_run_leaves_nothing(self):
        code, out = self.update(STUB_DOWNLOAD="ok")
        self.assertEqual(code, 1, out)
        self.assertEqual(self.listing(), [])

    def test_a_first_install_without_the_cuda_runtime_is_not_complete(self):
        # The cudart zip that did not arrive. kiln setup reads the code.
        code, out = self.update(STUB_DOWNLOAD="ok", STUB_EXTRACT="ok")
        self.assertEqual(code, 1, out)
        self.assertIn("the CUDA runtime could not be downloaded", out)
        self.assertEqual(self.listing(), ["llama-bin"])
        # With no NVIDIA driver to ask there is no GPU to miss it.
        shutil.rmtree(os.path.join(self.root, "llama-bin"))
        code, out = self.update(driver="", STUB_DOWNLOAD="ok", STUB_EXTRACT="ok")
        self.assertEqual(code, 0, out)

    def test_the_dlls_are_the_ones_for_the_cuda_version_picked(self):
        cuda12 = ("ggml-cuda.dll", "cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll")
        self.install(cuda12)
        self.assertLeftAlone(*self.update("13056 (abcdef0)", cuda="12.4", driver="12"))
        # The driver has moved to CUDA 13 since: the 13 build replaces it.
        self.assertReinstalls(*self.update("13056 (abcdef0)"))


if __name__ == "__main__":
    unittest.main()
