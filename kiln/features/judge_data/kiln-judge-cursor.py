#!/usr/bin/env python3
"""kiln-judge for Cursor on macOS and Linux: a hook (hooks.json) that asks
kiln's judge service about one tool call and prints Cursor's permission.

Cursor runs it for preToolUse (file writes, deletes, MCP tools) and for
beforeShellExecution, with the call as JSON on stdin. It runs for
beforeSubmitPrompt too, where it keeps the last three messages of a chat
on kiln's model (in kiln-judge-cursor-chats/ beside it, a day at most),
since Cursor gives a tool call's hook no messages: the judge needs them
to tell a call you asked for from one you did not. kiln writes it, and
kiln-judge-cursor.json beside it (the judge's address and kiln's model
names), while the judge is on and Cursor is connected (kiln cursor);
kiln disable judge takes both out again.

Cursor cannot ask about a file write, a delete or an MCP tool from a
hook, so a call the judge would ask about is blocked, and the message
says to reply "kiln approve". That reply, which only the user can type,
lets the agent make the same call once, unchanged, within 15 minutes.

Only a chat on one of kiln's models is judged: when Cursor names any
other model it says allow, which leaves Cursor's own approval settings
in charge. It fails closed: a call that names no model, or one made
while kiln's model names cannot be read, is judged too. No judge or an
answer it cannot read asks you about a shell command, and blocks any
other call, since Cursor cannot ask for those from a hook (preToolUse).
Anything else that goes wrong, a call it cannot read included, exits 2,
which Cursor takes as deny (kiln also marks the hook failClosed). The
Windows copy is kiln-judge-cursor.ps1.

Standard library only.
"""
import hashlib
import json
import os
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
CHATS = os.path.join(HERE, "kiln-judge-cursor-chats")
KEEP_S = 24 * 3600
APPROVE = "kiln approve"
APPROVE_S = 15 * 60
# The event being answered, for the last-resort handler below.
EVENT = [""]
# Straight to the judge on this machine, never through a proxy.
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def answer(doc):
    sys.stdout.write(json.dumps(doc))
    sys.stdout.flush()
    sys.exit(0)


def chat_file(ev, ext=".json"):
    cid = "".join(c for c in str(ev.get("conversation_id") or "")
                  if c.isalnum() or c in "-_")[:80]
    return os.path.join(CHATS, cid + ext) if cid else ""


def put(path, text):
    """Write a chat's file, for this user's eyes only."""
    os.makedirs(CHATS, mode=0o700, exist_ok=True)
    fd = os.open(path + ".tmp", os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
                 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(path + ".tmp", path)


def take(path):
    """A call's key kept in path in the last APPROVE_S, taken out."""
    try:
        fresh = time.time() - os.path.getmtime(path) < APPROVE_S
        with open(path, encoding="utf-8") as fh:
            key = fh.read().strip()
        os.remove(path)
    except OSError:
        return ""
    return key if fresh else ""


def call_key(tool, inp):
    return hashlib.sha256(("%s\n%s" % (tool, json.dumps(
        inp, sort_keys=True))).encode("utf-8")).hexdigest()


def said(ev):
    """The last messages kept for this chat, oldest first."""
    try:
        with open(chat_file(ev), encoding="utf-8") as fh:
            got = json.load(fh)
    except (OSError, ValueError):
        return []
    return [m for m in got if isinstance(m, str)][-3:] if isinstance(
        got, list) else []


def keep(ev):
    """beforeSubmitPrompt: add the message to its chat's last three, and
    let go of chats older than a day. Never stops the message."""
    try:
        path = chat_file(ev)
        text = ev.get("prompt")
        if path and isinstance(text, str) and text.strip():
            os.makedirs(CHATS, exist_ok=True)
            now = time.time()
            for name in os.listdir(CHATS):
                old = os.path.join(CHATS, name)
                if now - os.path.getmtime(old) > KEEP_S:
                    os.remove(old)
            if text.strip().lower().startswith(APPROVE):
                # The user's own yes to the call last blocked in this chat.
                # Not one of its last three: the judge would read it as a
                # yes to whatever comes next, and it is for that call alone.
                key = take(chat_file(ev, ".asked"))
                if key:
                    put(chat_file(ev, ".approved"), key)
            else:
                put(path, json.dumps((said(ev) + [text[:4000]])[-3:]))
    except (OSError, ValueError):
        pass
    answer({"continue": True})


def main():
    try:
        with open(os.path.join(HERE, "kiln-judge-cursor.json"),
                  encoding="utf-8") as fh:
            cfg = json.load(fh)
    except (OSError, ValueError):
        cfg = {}
    if not isinstance(cfg, dict):
        cfg = {}
    url = str(os.environ.get("KILN_JUDGE_URL") or cfg.get("url")
              or "http://127.0.0.1:8081").rstrip("/")
    ev = json.loads(sys.stdin.buffer.read().decode("utf-8-sig"))
    if not isinstance(ev, dict):
        raise ValueError("the call is not a JSON object")
    event = EVENT[0] = ev.get("hook_event_name")
    shell = event == "beforeShellExecution"
    model = ("%s %s" % (ev.get("model_id") or "",
                        ev.get("model") or "")).strip().lower()
    names = cfg.get("models")
    names = [m.lower() for m in (names if isinstance(names, list) else [])
             if isinstance(m, str) and m]
    ours = cfg.get("all") or any(m in model for m in names)
    if event == "beforeSubmitPrompt":
        if ours:
            keep(ev)
        answer({"continue": True})
    if model and names and not ours:
        answer({"permission": "allow"})
    if shell:
        tool, inp = "shell", {"command": ev.get("command") or "",
                              "cwd": ev.get("cwd") or ""}
    else:
        tool, inp = ev.get("tool_name") or "", ev.get("tool_input")
        if isinstance(inp, str):
            try:
                inp = json.loads(inp)
            except ValueError:
                pass
        if not isinstance(inp, (dict, list, str)):
            inp = {}
    # The project is the workspace, not the folder the agent chose to run
    # a command in: reads inside the project are allowed without a question.
    cwd, roots = ev.get("cwd") or "", ev.get("workspace_roots")
    roots = [r for r in (roots if isinstance(roots, list) else [])
             if isinstance(r, str) and r]
    if roots and cwd not in roots:
        cwd = roots[0]
    elif not roots and shell:
        cwd = ""
    body = json.dumps({"client": "cursor", "tool": tool, "input": inp,
                       "cwd": cwd,
                       "user": said(ev)}).encode("utf-8")
    try:
        req = urllib.request.Request(url + "/judge", data=body, headers={
            "content-type": "application/json"})
        with OPENER.open(req, timeout=float(cfg.get("timeout_s") or 30)) as r:
            v = json.loads(r.read().decode("utf-8"))
        if v.get("verdict") not in ("allow", "ask", "deny"):
            raise ValueError("bad verdict")
    except Exception as e:  # noqa: BLE001 -- every failure fails closed
        v = {"verdict": "ask",
             "reason": "kiln judge could not be reached (%s); approve by hand"
             % (getattr(e, "reason", None) or e)}
    reason = v.get("reason") or ""
    if v["verdict"] == "allow":
        answer({"permission": "allow"})
    if v["verdict"] == "ask" and shell:
        answer({"permission": "ask",
                "user_message": "kiln judge: %s" % reason})
    if v["verdict"] == "ask":
        key = call_key(tool, inp)
        try:
            if chat_file(ev) and take(chat_file(ev, ".approved")) == key:
                answer({"permission": "allow"})
            if chat_file(ev):
                put(chat_file(ev, ".asked"), key)
        except OSError:
            pass
        answer({"permission": "deny",
                "user_message": "kiln judge wants you to decide, so this was "
                                "not run: %s. To run it once, reply: %s"
                                % (reason.rstrip("."), APPROVE),
                "agent_message": "This call needs the user's approval (kiln "
                                 "judge: %s). Stop and ask the user. If they "
                                 "reply \"%s\", make the same call again, "
                                 "unchanged; otherwise do not retry it."
                                 % (reason, APPROVE)})
    answer({"permission": "deny",
            "user_message": "kiln judge blocked this: %s" % reason,
            "agent_message": "kiln judge blocked this call: %s. Do not retry "
                             "it; ask the user." % reason})


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException as e:  # noqa: BLE001 -- 2 is deny to Cursor
        sys.stderr.write("kiln judge hook failed: %s\n" % e)
        # Never stop a message: its entry is not failClosed either.
        if EVENT[0] == "beforeSubmitPrompt":
            answer({"continue": True})
        sys.exit(2)
