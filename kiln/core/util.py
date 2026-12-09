"""Small pieces shared by core and the features: the refusal a client
config write raises, and UTF-8 output for what kiln prints."""
import sys


class Refused(Exception):
    """Writing would leave OpenCode worse off than not writing."""


def utf8_stdout():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass
