"""Small pieces shared by core and the features: the refusal a client
config write raises, a quiet read of a JSON file, how a background
process is started, and UTF-8 output for what kiln prints."""
import json
import os
import sys

CREATE_NO_WINDOW = 0x08000000
CREATE_NEW_PROCESS_GROUP = 0x00000200


class Refused(Exception):
    """Writing would leave OpenCode worse off than not writing."""


def read_json(path):
    """The JSON object in path, or {} when there is none to read: quietly,
    for a file whose loss costs nothing worth a message."""
    try:
        with open(path, encoding="utf-8") as fh:
            doc = json.load(fh)
    except (OSError, ValueError, RecursionError):
        return {}
    return doc if isinstance(doc, dict) else {}


def from_caller(path):
    """path in full, ~ expanded, with a relative one taken from the folder
    kiln was typed in (KILN_CWD): kiln.sh and kiln.bat move to the
    checkout before Python starts."""
    return os.path.abspath(os.path.join(os.environ.get("KILN_CWD") or os.curdir,
                                        os.path.expanduser(path)))


def background():
    """Popen arguments for a process that outlives this one and the window
    it runs in, and that its Ctrl+C does not reach."""
    if os.name == "nt":
        # Not DETACHED_PROCESS: a venv's python.exe starts the real one,
        # which with no console to inherit is given a new one, and that
        # has taken up to 40 s.
        return {"creationflags": CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def utf8_stdout():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass
