"""Every name of a hard-linked file, for kiln rm.

A file is only gone, and its space free, once each of its names is. A
model hard-linked into models/ to save space (from a second checkout,
a scratch folder, another app's model folder) keeps its bytes while
any other name remains.

Windows lists a file's names itself (FindFirstFileNameW). Elsewhere
nothing does, so kiln looks: the home folder first, then the rest of
the disk the file is on, shallow folders before deep ones, until it
has as many names as the file says it has, or LOOK_S runs out. A home
folder of 365,000 folders took 4 s with the disk cache warm and over
two minutes cold, which is why there is a limit, and why a name it
did not find is counted and said rather than ignored.
"""
import collections
import os
import stat
import sys
import time

LOOK_S = 30.0


def identity(path):
    """(device, inode) of the file at path, not following a symlink, or
    None when it is not a regular file."""
    try:
        st = os.lstat(path)
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode):
        return None
    return st.st_dev, st.st_ino


def _real(path):
    return os.path.normcase(os.path.realpath(path))


def inside(path, folder):
    path, folder = _real(path), _real(folder)
    return path == folder or path.startswith(folder.rstrip(os.sep) + os.sep)


def other_names(paths, budget=LOOK_S, roots=None):
    """The names elsewhere of each of paths that has more than one, as
    (found, missing): found maps such a path to the absolute names
    found, missing to how many of its names were not. Two of paths
    that are one file count as one, under the first."""
    want = {}                       # (dev, ino) -> [first path, nlink]
    mine = set(_real(p) for p in paths)
    for path in paths:
        try:
            st = os.lstat(path)
        except OSError:
            continue
        if not stat.S_ISREG(st.st_mode) or st.st_nlink < 2:
            continue
        key = (st.st_dev, st.st_ino)
        if key in want:
            want[key][1] -= 1       # another of paths, not one to find
        else:
            want[key] = [path, st.st_nlink - 1]
    found = {first: [] for first, _ in want.values()}
    if want:
        if sys.platform == "win32":
            _ask_windows(want, mine, found)
        else:
            _look(want, mine, found, budget, roots)
    missing = {first: max(0, n - len(found[first]))
               for first, n in want.values()}
    return found, missing


def _ask_windows(want, mine, found):
    for first, _ in want.values():
        try:
            names = _windows_names(first)
        except OSError:
            continue                # counted as not found
        found[first] = [n for n in names if _real(n) not in mine]


def _windows_names(path):
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.FindFirstFileNameW.restype = wintypes.HANDLE
    k32.FindFirstFileNameW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD),
        wintypes.LPWSTR]
    k32.FindNextFileNameW.restype = wintypes.BOOL
    k32.FindNextFileNameW.argtypes = [
        wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD), wintypes.LPWSTR]
    k32.FindClose.argtypes = [wintypes.HANDLE]
    k32.GetVolumePathNameW.argtypes = [
        wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD]
    path = os.path.abspath(path)
    volume = ctypes.create_unicode_buffer(1024)
    if not k32.GetVolumePathNameW(path, volume, 1024):
        raise ctypes.WinError(ctypes.get_last_error())
    size = 32768
    buf = ctypes.create_unicode_buffer(size)
    n = wintypes.DWORD(size)
    handle = k32.FindFirstFileNameW(path, 0, ctypes.byref(n), buf)
    if handle == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    names = []
    try:
        while True:
            # Each name is the path on its volume: \Users\x\a.gguf
            names.append(os.path.join(volume.value, buf.value.lstrip("\\")))
            n = wintypes.DWORD(size)
            if not k32.FindNextFileNameW(handle, ctypes.byref(n), buf):
                break
    finally:
        k32.FindClose(handle)
    return names


def search_roots(paths):
    """Where to look, in order: the home folder, if it is on the disk
    of one of paths, then the top of each disk they are on."""
    devs, tops = set(), []
    for path in paths:
        try:
            dev = os.lstat(path).st_dev
        except OSError:
            continue
        devs.add(dev)
        # Real: models/ can be a symlink to a folder on another disk.
        top = os.path.dirname(os.path.realpath(path))
        while True:
            up = os.path.dirname(top)
            try:
                if up == top or os.lstat(up).st_dev != dev:
                    break
            except OSError:
                break
            top = up
        if top not in tops:
            tops.append(top)
    home = os.path.expanduser("~")
    try:
        first = [home] if os.stat(home).st_dev in devs else []
    except OSError:
        first = []
    return first + [t for t in tops if t not in first]


def _look(want, mine, found, budget, roots):
    left = {key: n for key, (first, n) in want.items() if n > 0}
    firsts = {key: first for key, (first, _) in want.items()}
    devs = set(dev for dev, _ in want)
    inodes = set(ino for _, ino in want)
    end = time.monotonic() + budget
    seen = set()
    queue = collections.deque()
    for root in roots if roots is not None else search_roots(
            [first for first, _ in want.values()]):
        try:
            st = os.stat(root)
        except OSError:
            continue
        if st.st_dev in devs and (st.st_dev, st.st_ino) not in seen:
            seen.add((st.st_dev, st.st_ino))
            queue.append(root)
    got = set()
    while queue and left and time.monotonic() < end:
        folder = queue.popleft()
        try:
            entries = os.scandir(folder)
        except OSError:
            continue
        with entries:
            for e in entries:
                try:
                    if e.is_dir(follow_symlinks=False):
                        st = e.stat(follow_symlinks=False)
                        key = (st.st_dev, st.st_ino)
                        if st.st_dev in devs and key not in seen:
                            seen.add(key)
                            queue.append(e.path)
                        continue
                    # inode() is in the folder listing: no stat for
                    # the files that cannot be one.
                    if e.inode() not in inodes:
                        continue
                    st = e.stat(follow_symlinks=False)
                except OSError:
                    continue
                key = (st.st_dev, st.st_ino)
                if key not in left or not stat.S_ISREG(st.st_mode):
                    continue
                real = _real(e.path)
                if real in mine or real in got:
                    continue
                got.add(real)
                found[firsts[key]].append(os.path.abspath(e.path))
                left[key] -= 1
                if not left[key]:
                    del left[key]


def plan(names, models_dir, budget=LOOK_S, roots=None):
    """What deleting these files of models_dir, and every other name
    they have outside it, would do:

      delete   the other names outside models_dir, to delete as well
      kept     other names inside models_dir: another model's files,
               which kiln rm never deletes
      missing  how many names were looked for and not found
      frees    bytes freed once all of `delete` is gone too
    """
    paths = [os.path.join(models_dir, n) for n in names]
    found, missing = other_names(paths, budget, roots)
    delete, kept, frees = [], [], 0
    for path in paths:
        try:
            st = os.lstat(path)
        except OSError:
            continue
        others = found.get(path, [])
        ours = [o for o in others if inside(o, models_dir)]
        delete += [o for o in others if o not in ours]
        kept += ours
        if st.st_nlink < 2 or (not ours and not missing.get(path)
                               and path in found):
            frees += st.st_size
    return {"delete": delete, "kept": kept,
            "missing": sum(missing.values()), "frees": frees}
