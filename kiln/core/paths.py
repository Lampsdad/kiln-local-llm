"""Where kiln's files are, worked out from where this file sits:
kiln/core/paths.py, two folders below the root of the checkout.

A module takes what it needs into its own namespace
(`from kiln.core.paths import ROOT`), so a test patches the name in the
module that reads it.
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# The one Python entry point. A child process runs this file, never the
# folder; see its docstring.
ENTRY = os.path.join(ROOT, "kiln", "__main__.py")
STATE_DIR = os.path.join(ROOT, ".kiln")
KEY_FILE = os.path.join(ROOT, "api_key.txt")
MODELS_DIR = os.path.join(ROOT, "models")
