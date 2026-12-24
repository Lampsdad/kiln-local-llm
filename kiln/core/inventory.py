"""Model file metadata for one read of a board, menu or launch plan.

On Windows drives under WSL even looking up a missing path can be slow.
List the directory once and inspect only names the caller needs. Never
retain this object between polls or reuse a displayed plan for deletion.
"""
import os
import stat


def file_size(path):
    """Bytes of a regular file, following links. None if unavailable."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return st.st_size if stat.S_ISREG(st.st_mode) else None


class Inventory:
    def __init__(self, directory):
        self.directory = directory
        try:
            self.names = os.listdir(directory)
        except (FileNotFoundError, NotADirectoryError):
            self.names = []
        except OSError:
            # A directory may allow lookup by name but deny listing.
            self.names = None
        # Only reject definite misses. For a case-only difference, let
        # the filesystem decide whether the requested spelling exists.
        self._possible = ({n.casefold() for n in self.names}
                          if self.names is not None else None)
        self._entries = {}
        self._sizes = {}

    def entry(self, name):
        """lstat of a removable file or link, including a dangling link."""
        if name not in self._entries:
            info = None
            if self._possible is None or name.casefold() in self._possible:
                try:
                    # DirEntry.stat() can report zero links on Windows.
                    st = os.lstat(os.path.join(self.directory, name))
                    if stat.S_ISREG(st.st_mode) or stat.S_ISLNK(st.st_mode):
                        info = st
                except OSError:
                    pass
            self._entries[name] = info
        return self._entries[name]

    def size(self, name):
        """Reuse the entry for a regular file. Only links need a second lookup."""
        if name not in self._sizes:
            st = self.entry(name)
            if st and stat.S_ISLNK(st.st_mode):
                self._sizes[name] = file_size(os.path.join(self.directory, name))
            else:
                self._sizes[name] = st.st_size if st else None
        return self._sizes[name]


def scan(directory):
    """Accept a directory for a fresh read, or share this operation's inventory."""
    return directory if isinstance(directory, Inventory) else Inventory(directory)
