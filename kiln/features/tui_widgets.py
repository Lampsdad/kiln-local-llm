"""
What kiln tui's screens share: text shown as it is given, the API key
masked, the log pane, the yes / no dialog and the width a terminal
counts as narrow under. tui_app.py and tui_bench.py both draw with
these. Nothing here imports either of them.
"""

import sys

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.content import Content
from textual.screen import ModalScreen
from textual.widgets import Button, Label, RichLog, Static

sys.dont_write_bytecode = True
from kiln.core import server  # noqa: E402

# Columns below this: the machine panel folds into one line of the
# server panel, and tables drop their least useful columns.
NARROW = 100


def gib(mib):
    return ("%.0f GB" if mib >= 10240 else "%.1f GB") % (mib / 1024)


def plain(text):
    """Text shown exactly as given -- no markup."""
    return Content(text)


def cell(text):
    """The same, for DataTable, which parses a str as markup and can
    only measure Rich text for its column widths."""
    return Text(text)


def sentence(text):
    """First letter up, the rest as written (str.capitalize lowercases
    it: "cursor's", "96k"), and a full stop."""
    return text[:1].upper() + text[1:] + ("" if text.endswith(".") else ".")


def at_quant(model, quant):
    """The installed quant's row with its own context estimates."""
    if not model or not quant or quant == model["quant"]:
        return model
    return next((dict(model, **q) for q in model.get("quant_options", ())
                 if q["quant"] == quant), None)


def log_view(**kw):
    # Wrapped, so a long download line is readable without scrolling
    # sideways; never markup, since it shows whatever a script printed.
    return RichLog(wrap=True, markup=False, highlight=False, min_width=20,
                   **kw)


def say(log, line):
    log.write(Text(line))


def visible(line):
    """What a terminal would show for a line with carriage returns in
    it: the last thing written over the start of the line."""
    line = line.rstrip("\r")
    return line.rsplit("\r", 1)[-1]


class Confirm(ModalScreen):
    """Yes / no. Dismisses with True or False. With danger, for what
    cannot be undone, Enter answers no: Yes must be chosen."""

    DEFAULT_CSS = """
    Confirm { align: center middle; }
    #dialog {
        width: 70; max-width: 90%; height: auto;
        border: thick $primary; background: $surface; padding: 1 2;
    }
    #dialog-title { text-style: bold; margin-bottom: 1; }
    #dialog-buttons { height: auto; margin-top: 1; align-horizontal: right; }
    #dialog-buttons Button { margin-left: 2; }
    """
    BINDINGS = [Binding("y", "answer(True)", "Yes"),
                Binding("n,escape", "answer(False)", "No")]

    def __init__(self, heading, body, yes="Yes", no="Cancel", danger=False):
        super().__init__()
        self.heading, self.body, self.yes, self.no = heading, body, yes, no
        self.danger = danger

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog"):
            yield Label(plain(self.heading), id="dialog-title")
            yield Static(plain(self.body))
            with Horizontal(id="dialog-buttons"):
                yield Button(self.no + "  (n)", id="no")
                yield Button(self.yes + "  (y)", id="yes",
                             variant="error" if self.danger else "primary")

    def on_mount(self):
        self.query_one("#no" if self.danger else "#yes", Button).focus()

    def on_button_pressed(self, event):
        self.dismiss(event.button.id == "yes")

    def action_answer(self, value):
        self.dismiss(value)


def redact(text, key):
    """text with the API key masked as the server panel shows it. A
    start's output prints the whole key for pasting into Cursor, and the
    Activity pane is on screen for anyone looking or sharing it; k still
    copies the key."""
    # Each line: llama-server takes one key a line from the file. A key
    # of your own (kiln key set) can be short, and shows none of itself,
    # or have spaces in it.
    for one in (key or "").splitlines():
        one = one.strip()
        if len(one) >= server.SHORT_KEY:
            text = text.replace(one, one[:6] + "\u2026" + one[-4:])
        elif len(one) >= 4:
            text = text.replace(one, "********")
    return text
