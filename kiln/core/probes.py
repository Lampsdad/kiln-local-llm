"""What this machine has: its GPU, cores, RAM and disk, and which llama.cpp
build is installed. Nothing here knows about models or sizing.

hardware.py is the way in for the rest of kiln. A probe that runs other
helpers takes them as arguments, and hardware.py passes its own.
"""
import os
import re
import shutil
import subprocess
import sys

MIB = 1024 * 1024


def mib(nbytes):
    """Bytes to MiB, rounded: the sizing was validated with that."""
    return int(round(nbytes / MIB))


# Programs a kill did not end, by name. They wait in the kernel until their
# driver answers, as the next one would: under WSL, with the GPU busy, that
# has taken from minutes to hours.
_stuck = {}
# nvidia-smi answers in well under a second. One that has waited on the
# driver for this many is stuck, and another would only join it.
HUNG_AFTER = 30


def ask(argv, timeout=20, **kw):
    """subprocess.run with its output captured as text, for a question to
    another program, except that it always comes back. At its timeout
    subprocess.run kills the program and then waits for it to end, which
    one waiting on a GPU driver that hangs never does: kiln waited with
    it, and each new kiln left one more behind. This stops waiting, and
    starts no other while one is stuck. Raises what subprocess.run does."""
    name = os.path.basename(argv[0])
    if name in _stuck and _stuck[name].poll() is not None:
        del _stuck[name]
    if name == "nvidia-smi":
        # By PATH on Windows too, which otherwise looks in System32 first.
        argv = [shutil.which(argv[0]) or argv[0]] + list(argv[1:])
    if name in _stuck or (name == "nvidia-smi" and not is_script(argv[0])
                          and hung(name)):
        raise subprocess.TimeoutExpired(argv, 0)
    proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            universal_newlines=True, errors="replace", **kw)
    try:
        out, err = proc.communicate(timeout=timeout)
    except BaseException:
        proc.kill()
        try:
            proc.communicate(timeout=1)
        except (subprocess.TimeoutExpired, ValueError, OSError):
            _stuck[name] = proc
        raise
    return subprocess.CompletedProcess(argv, proc.returncode, out, err)


def is_script(path):
    """A script by nvidia-smi's name, as the tests use, asks no driver."""
    try:
        with open(path, "rb") as fh:
            return fh.read(2) == b"#!"
    except OSError:
        return False


def hung(name, proc="/proc"):
    """Linux: whether a program of this name, from any kiln or none, has
    waited in the kernel for HUNG_AFTER seconds, where no kill reaches."""
    try:
        with open(os.path.join(proc, "uptime")) as fh:
            now = float(fh.read().split()[0])
        pids = [p for p in os.listdir(proc) if p.isdigit()]
        tick = os.sysconf("SC_CLK_TCK")
    except (AttributeError, OSError, ValueError):
        return False
    for pid in pids:
        try:
            with open(os.path.join(proc, pid, "stat"), errors="replace") as fh:
                comm, _, rest = fh.read().partition("(")[2].rpartition(")")
            # Field 3 is the state, field 22 the start, in ticks after boot.
            rest = rest.split()
            if (comm == name and rest[0] == "D"
                    and now - int(rest[19]) / tick > HUNG_AFTER):
                return True
        except (OSError, ValueError, IndexError):
            pass        # it ended meanwhile
    return False


def _run(cmd):
    try:
        out = ask(cmd)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout


def detect_gpu(run=_run):
    """(vram_mib, name, vendor). vram_mib 0 means 'no idea', which is
    a different situation from 'too small' and gets different advice."""
    # NVIDIA. Multi-GPU: llama.cpp defaults to the largest single
    # device, so that is what gets budgeted -- not the sum.
    out = run(["nvidia-smi", "--query-gpu=memory.total,name",
                "--format=csv,noheader,nounits"])
    if out:
        best, name = 0, ""
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and parts[0].isdigit():
                if int(parts[0]) > best:
                    best, name = int(parts[0]), parts[1]
        if best:
            return best, name, "nvidia"

    # AMD via ROCm. rocm-smi's --showmeminfo prints bytes.
    out = run(["rocm-smi", "--showmeminfo", "vram", "--csv"])
    if out:
        best = 0
        for m in re.finditer(r"(\d{9,})", out):
            best = max(best, int(m.group(1)))
        if best:
            return mib(best), "AMD GPU (ROCm)", "amd"

    # Apple Silicon: unified memory, of which Metal gives one process
    # about 75%. Intel Macs run on the CPU, out of RAM: half of it, to
    # leave macOS the rest. hw.optional.arm64 tells them apart, since
    # platform.machine() says x86_64 under Rosetta.
    if sys.platform == "darwin":
        out = run(["sysctl", "-n", "hw.memsize"])
        if out and out.strip().isdigit():
            total = mib(int(out.strip()))
            brand = run(["sysctl", "-n", "machdep.cpu.brand_string"])
            arm = run(["sysctl", "-n", "hw.optional.arm64"])
            if not arm or arm.strip() != "1":
                name = (brand or "").strip() or "Intel Mac"
                return int(total * 0.5), name + " (CPU only, no Metal)", "cpu"
            name = "Apple Silicon (unified memory)"
            if brand:
                name = brand.strip() + " (unified memory)"
            return int(total * 0.75), name, "apple"

    return 0, "", "unknown"


# What the card is doing, for kiln tui's Activity dashboard, as
# nvidia-smi names it and as gpu_now() hands it back.
GPU_NOW = (("utilization.gpu", "util"), ("memory.used", "used_mib"),
           ("memory.total", "total_mib"), ("power.draw", "watts"),
           ("temperature.gpu", "temp"))


def gpu_now(timeout=2):
    """The NVIDIA card's load right now, from one nvidia-smi query: a
    dict with whichever of util (%), used_mib, total_mib, watts and temp
    (C) it reports. {} when the query failed or timed out, None with no
    nvidia-smi here (no NVIDIA card, or a Mac): there is nothing to ask
    again. Polled every few seconds, so without a console window of its
    own on Windows, and never longer than timeout."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = ask([exe, "--query-gpu=" + ",".join(q for q, _ in GPU_NOW),
                   "--format=csv,noheader,nounits"], timeout,
                  creationflags=0x08000000 if os.name == "nt" else 0)
    except (OSError, subprocess.SubprocessError):
        return {}
    return parse_gpu_now(out.stdout) if out.returncode == 0 else {}


def parse_gpu_now(text):
    """gpu_now's dict from nvidia-smi's CSV. A field the card does not
    report ([N/A], [Not Supported]) is left out. With several cards, the
    one detect_gpu sizes for: the most memory, the first of equals."""
    best = {}
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != len(GPU_NOW):
            continue
        got = {}
        for (_, key), raw in zip(GPU_NOW, parts):
            try:
                got[key] = float(raw)
            except ValueError:
                pass
        if got and (not best or got.get("total_mib", 0) > best.get("total_mib", 0)):
            best = got
    return best


# Peak memory bandwidth (decimal GB/s) for identifiable configurations.
# Match the complete device name so an unknown laptop, Ti or Max variant
# never inherits a different chip's bandwidth.
BANDWIDTH_GBS = {
    "RTX 5090 Laptop": 896, "RTX 5080 Laptop": 896, "RTX 5070 Ti Laptop": 672,
    "RTX 5070 Laptop": 384, "RTX 5060 Laptop": 384, "RTX 5050 Laptop": 384,
    "RTX 4090 Laptop": 576, "RTX 4080 Laptop": 432, "RTX 4070 Laptop": 256,
    "RTX 4060 Laptop": 256,
    "RTX PRO 6000 Blackwell Workstation Edition": 1792, "RTX 6000 Ada Generation": 960,
    "RTX A6000": 768, "RTX 5090": 1792, "RTX 5080": 960, "RTX 5070 Ti": 896,
    "RTX 5070": 672, "RTX 5060 Ti": 448, "RTX 5060": 448, "RTX 5050": 320,
    "RTX 4090": 1008, "RTX 4080 SUPER": 736, "RTX 4080": 717,
    "RTX 4070 Ti SUPER": 672, "RTX 4070 Ti": 504, "RTX 4070 SUPER": 504,
    "RTX 4060 Ti": 288, "RTX 4060": 272, "RTX 3090 Ti": 1008, "RTX 3090": 936,
    "RTX 3080 Ti": 912, "RTX 3070 Ti": 608, "RTX 3070": 448,
    "A100-PCIE-80GB": 1935, "A100-SXM4-80GB": 2039, "A100-SXM4-40GB": 1555,
    "L40S": 864, "L4": 300,
    "M1 Ultra": 800, "M2 Ultra": 800, "M3 Ultra": 819,
    "M1 Max": 400, "M2 Max": 400, "M1 Pro": 200, "M2 Pro": 200,
    "M3 Pro": 150, "M4 Pro": 273, "M5 Pro": 307,
    "M1": 68, "M2": 100, "M3": 100, "M4": 120,
}


def memory_bandwidth(name, run=_run):
    """Peak GB/s from the GPU name, or zero for an unknown configuration."""
    chip = re.sub(r"^(NVIDIA (?:GeForce )?|Apple )", "", name or "")
    chip = re.sub(r" (?:GPU|\(unified memory\))$", "", chip)
    if chip in ("M3 Max", "M4 Max"):
        cores = (run(["sysctl", "-n", "hw.physicalcpu"]) or "").strip()
        widths = {"14": 300, "16": 400} if chip == "M3 Max" else {"14": 410, "16": 546}
        return widths.get(cores, 0)
    return BANDWIDTH_GBS.get(chip, 0)


def detect_cores(run=_run, windows_cores=None):
    """Physical cores. SMT siblings are not extra cores: with every
    layer on the GPU the CPU only feeds batches, so counting them
    adds contention rather than throughput."""
    if sys.platform == "darwin":
        out = run(["sysctl", "-n", "hw.physicalcpu"])
        if out and out.strip().isdigit():
            return int(out.strip())
    elif sys.platform.startswith("linux"):
        try:
            with open("/proc/cpuinfo") as fh:
                text = fh.read()
            # Distinct (physical id, core id) pairs = physical cores.
            ids, phys, core = set(), None, None
            for line in text.splitlines():
                if line.startswith("physical id"):
                    phys = line.split(":")[1].strip()
                elif line.startswith("core id"):
                    core = line.split(":")[1].strip()
                    if phys is not None:
                        ids.add((phys, core))
            if ids:
                return len(ids)
        except OSError:
            pass
    elif os.name == "nt":
        # Asked of kernel32 directly. Get-CimInstance through PowerShell
        # gave the same number but took 1.3 s, on every start and status.
        cores = (windows_cores or _windows_cores)()
        if cores:
            return cores

    # Fall back to half the logical count rather than the whole of it.
    logical = os.cpu_count() or 2
    return max(1, logical // 2)


def detect_ram_mib(run=_run, windows_ram_bytes=None):
    if sys.platform == "darwin":
        out = run(["sysctl", "-n", "hw.memsize"])
        if out and out.strip().isdigit():
            return mib(int(out.strip()))
    elif sys.platform.startswith("linux"):
        try:
            with open("/proc/meminfo") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        return int(line.split()[1]) // 1024
        except OSError:
            pass
    elif os.name == "nt":
        total = (windows_ram_bytes or _windows_ram_bytes)()
        if total:
            return mib(total)
    return 0


def _windows_cores():
    """Physical cores from GetLogicalProcessorInformationEx, or 0 when
    it will not say. It returns one record per core across every
    processor group, so a machine past 64 logical processors counts in
    full."""
    try:
        import ctypes
        import struct
        from ctypes import wintypes
        # A handle of our own: argtypes set on the shared ctypes.windll
        # one would change the call for everything else in the process.
        kernel32 = ctypes.WinDLL("kernel32")
        info = kernel32.GetLogicalProcessorInformationEx
        info.argtypes = [ctypes.c_int, ctypes.c_void_p,
                         ctypes.POINTER(wintypes.DWORD)]
        info.restype = wintypes.BOOL
        core = 0   # RelationProcessorCore
        size = wintypes.DWORD(0)
        # Without a buffer the call fails, but it says how big one to pass.
        info(core, None, ctypes.byref(size))
        if not size.value:
            return 0
        buf = ctypes.create_string_buffer(size.value)
        if not info(core, buf, ctypes.byref(size)):
            return 0
        # The records vary in length. Each starts with two DWORDs, its
        # relationship and its own size, which is the step to the next.
        raw, count, off = buf.raw[:size.value], 0, 0
        while off + 8 <= len(raw):
            relation, step = struct.unpack_from("<II", raw, off)
            if not step:
                break
            if relation == core:
                count += 1
            off += step
        return count
    except Exception:  # noqa: BLE001 -- the caller falls back to an estimate
        return 0


def _windows_ram_bytes():
    """Total physical memory from GlobalMemoryStatusEx, or 0 when it will
    not say. The same figure as Win32_ComputerSystem.TotalPhysicalMemory."""
    try:
        import ctypes
        from ctypes import wintypes

        class MemoryStatusEx(ctypes.Structure):
            _fields_ = [("dwLength", wintypes.DWORD),
                        ("dwMemoryLoad", wintypes.DWORD),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        status = MemoryStatusEx()
        # The call refuses a structure whose length is not filled in.
        status.dwLength = ctypes.sizeof(status)
        kernel32 = ctypes.WinDLL("kernel32")
        if kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.ullTotalPhys
    except Exception:  # noqa: BLE001 -- 0 is "no idea", which callers handle
        pass
    return 0


def detect_free_disk_mib(path="."):
    try:
        return int(shutil.disk_usage(path).free / MIB)
    except OSError:
        return 0


def installed_build_is_cuda(bin_dir):
    """True or False for the llama.cpp build in bin_dir, or None when
    this OS's llama-server is not there."""
    if sys.platform == "win32":
        server, cuda_lib = "llama-server.exe", "ggml-cuda.dll"
    else:
        server, cuda_lib = "llama-server", "libggml-cuda.so"
    if not os.path.isfile(os.path.join(bin_dir, server)):
        return None
    return os.path.isfile(os.path.join(bin_dir, cuda_lib))


def llama_build(exe):
    """The build number of a llama-server binary, or 0 if it cannot be
    read. Newer builds print "version: 0.4.0-dev (build 10901, commit
    ...)", older ones "version: 9431 (94ca829b6)". Never match a bare
    "build": the "built with Clang" line would answer -- see docs/NOTES.md."""
    # Not _run: --version prints to stderr, which that does not keep.
    try:
        proc = ask([exe, "--version"],
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError):
        return 0
    out = proc.stdout + proc.stderr
    m = re.search(r"\(build (\d+)", out) or re.search(r"version:\s*(\d+)", out)
    return int(m.group(1)) if m else 0
