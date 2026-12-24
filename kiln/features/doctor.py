"""Check this checkout and the local coding endpoint without changing either.

Only fixed requests go to the loopback port. Never use a URL from a client,
follow a redirect, execute a returned tool, or put raw replies, paths, keys
or log lines in the report. Text and JSON use the same checks.
"""
import argparse
import http.client
import json
import os
import re
import struct
import sys

from kiln.backends import gguf
from kiln.core import config, control, features, hardware, inventory, plan, platform, server
from kiln.core.paths import ROOT


WAIT_FOR_SERVER = "Wait and retry kiln doctor"


def request(port, path, key="", payload=None):
    """(HTTP status, JSON object, named llama.cpp). Bypass system proxies."""
    conn = http.client.HTTPConnection(
        "127.0.0.1", port, timeout=30 if payload else server.PROBE_TIMEOUT)
    headers = {"Authorization": "Bearer " + key} if key else {}
    try:
        if payload is None:
            conn.request("GET", path, headers=headers)
        else:
            headers["Content-Type"] = "application/json"
            conn.request("POST", path, json.dumps(payload), headers)
        with conn.getresponse() as reply:
            doc = server.parse_json(reply.read(1024 * 1024))
            return (reply.status, doc if isinstance(doc, dict) else {},
                    reply.getheader("Server") == "llama.cpp")
    except (OSError, ValueError, http.client.HTTPException, RecursionError):
        return 0, {}, False
    finally:
        conn.close()


def check_server(add, port, running, key):
    """Identify the listener before sending a key, even on a shared port."""
    if not server.listening(port):
        if running:
            add("Server", "fail", "Starting, no listener yet", WAIT_FOR_SERVER)
        else:
            add("Server", "fail", "Stopped", "kiln start")
        return None
    status, doc, named = request(port, "/health")
    guarded = status == 401 and server.auth_error(doc)
    if guarded and key:
        status, doc, _ = request(port, "/health", key)
    if status == 503 and isinstance(doc.get("error"), dict):
        add("Server", "fail", "Model still loading", WAIT_FOR_SERVER)
        return None
    if status == 401 and guarded:
        add("API key", "fail", "Rejected" if key else "Missing or unreadable",
            "Restart the server to load this checkout's key")
        return None
    if status != 200 or doc.get("status") != "ok":
        add("Server", "fail", "No llama-server health reply on port %d" % port,
            "Check which program owns the port before running kiln start")
        return None
    if not key:
        add("API key", "fail", "Missing or unreadable",
            "Check api_key.txt and restart with kiln start")
        return None

    # A generic {"status":"ok"} is insufficient. Older servers without
    # the header must identify themselves on /models first.
    if not (named or guarded):
        status, doc, _ = request(port, "/v1/models")
        if not (status == 401 and server.auth_error(doc)) and (
                server.served_alias(status, doc) is None):
            add("Server", "fail", "Another service answered on port %d" % port,
                "Free the port before running kiln start")
            return None
    status, doc, _ = request(port, "/v1/models", key)
    alias = server.served_alias(status, doc)
    if status in (401, 403):
        add("API key", "fail", "Rejected by the server",
            "Restart the server to load this checkout's key")
        return None
    if not alias:
        add("Server", "fail", "No llama.cpp model on port %d" % port,
            "Check kiln status and the program using that port")
        return None
    status, doc, _ = request(port, "/props", key)
    if status in (401, 403):
        add("API key", "fail", "Rejected by the server",
            "Restart the server to load this checkout's key")
        return None
    live = server.model_info(alias, doc if status == 200 else None)
    variant = next((v for v, f in hardware.MODELS.items() if f["alias"] == alias), "")
    info = "%s on port %d" % (variant or "Unlisted model", port)
    if live["ctx"]:
        unit = "slot" if live["slots"] == 1 else "slots"
        info += ", %d tokens, %d %s" % (live["ctx"], live["slots"], unit)
    if variant:
        add("Server", "ok", info)
    else:
        add("Server", "warn", info, "Start a kiln model to test chat and tools")
    add("API key", "ok", "Model list accepted the request with this key")
    live["variant"] = variant
    return live


def check_driver(add, env):
    # nvidia-smi has used both "CUDA Version" and "CUDA UMD Version".
    # Only Windows requires a CUDA 13 driver. Linux can use Vulkan.
    out = control.output(control.run(["nvidia-smi"], timeout=5))
    driver = re.search(r"(?:Driver|KMD) Version:\s*([0-9.]+)", out)
    cuda = re.search(r"CUDA (?:UMD )?Version:\s*(\d+)\.(\d+)", out)
    if not (driver or cuda):
        add("Driver", "warn", "Could not read NVIDIA driver version", "Check nvidia-smi")
        return
    detail = "NVIDIA" + (" " + driver[1] if driver else "")
    if cuda:
        detail += ", CUDA %s.%s" % cuda.groups()
    if env == "windows" and cuda and int(cuda[1]) < 13:
        add("Driver", "fail", detail, "Update the NVIDIA driver for CUDA 13")
    elif hardware.installed_build_is_cuda() is False:
        add("Driver", "warn", detail + ", non-CUDA build installed",
            "Check the installed backend before running kiln update")
    else:
        add("Driver", "ok", detail)


def check_machine(add):
    env = platform.environment()
    system = "%s, Python %d.%d.%d" % ((platform.LABELS[env],) + sys.version_info[:3])
    # No update check, and never include arbitrary tag text in a report.
    version = control.output(control.run([
        "git", "-C", ROOT, "describe", "--tags", "--match", "v[0-9]*",
        "--always"], timeout=5)).strip()
    if re.fullmatch(r"v\d+\.\d+\.\d+(?:-\d+-g[0-9a-f]+)?|[0-9a-f]{7,40}", version):
        system += ", kiln " + version
    add("System", "ok", system)
    vram, name, vendor = hardware.detect_gpu()
    free_vram = None
    if vram:
        detail = "%s, %d MiB budget" % (name, vram)
        if vendor == "nvidia":
            now = hardware.gpu_now() or {}
            if 0 <= now.get("used_mib", -1) <= vram:
                free_vram = int(vram - now["used_mib"])
                detail += ", %d MiB free" % free_vram
        add("Hardware", "ok", detail)
        if vendor == "nvidia":
            check_driver(add, env)
    else:
        add("Hardware", "fail" if env == "windows" else "warn",
            "Could not read GPU memory", "Check the GPU driver and run kiln hardware")
    ram = hardware.detect_ram_mib()
    # models/ can be a link to another disk.
    free = hardware.detect_free_disk_mib(
        plan.MODELS_DIR if os.path.isdir(plan.MODELS_DIR) else ROOT)
    if ram or free:
        add("RAM and disk", "ok", ", ".join(s for s in (
            "%d MiB system RAM" % ram if ram else "",
            "%.1f GiB free on disk" % (free / 1024) if free else "") if s))
    llama = control.llama_facts()
    if not llama["installed"]:
        if env == "wsl" and platform.windows_build_only():
            add("llama.cpp", "fail", "Only the Windows build is installed",
                "Run kiln doctor in Windows or use a separate WSL checkout")
        else:
            add("llama.cpp", "fail", "llama-server missing or not executable", "kiln setup")
    elif not llama["build"]:
        add("llama.cpp", "warn" if llama["mtp"] else "fail",
            "Could not read the build number", "Check llama-server --version or run kiln update")
    else:
        add("llama.cpp", "ok", "Installed build " + llama["build"])
    return vram, free_vram, free, llama


def check_files(add, live, vram, free_vram, disk, llama):
    """Read headers, never tensor data. Prefer the exact serving quant."""
    models = inventory.scan(plan.MODELS_DIR)
    variant = (live or {}).get("variant") or hardware.default_pick(
        lambda v: hardware.on_disk(v, models), config.default_model())
    if not variant:
        pick = hardware.recommend(vram) if vram else None
        if pick:
            fam = hardware.MODELS[pick["family"]]
            size = pick["quant_bytes"]
            for key, extras in (("mtp", "mtp_heads"), ("mmproj", "mmproj")):
                if pick[key]:
                    size += fam[extras][pick[key]].bytes
            if disk and disk * hardware.MIB < size:
                add("Disk space", "warn", "A fresh %s download needs %.1f GiB" %
                    (pick["family"], size / 1024**3), "Check free space before kiln get")
        add("Model files", "fail", "No complete model in this checkout", "kiln get")
        return
    fam = hardware.MODELS[variant]
    if control.too_old(llama, fam):
        add("Compatibility", "fail", "%s needs build %d or newer" %
            (variant, fam["min_build"]), "kiln update")
    files = plan.on_disk(variant, models)
    quant = hardware.served_quant(live["alias"], live["model_file"]) if live else ""
    fix = "kiln get " + variant
    if not files:
        add("Model files", "fail", "Missing weights for " + variant, fix)
        return
    weights, head, projector = files
    if quant:
        weights = os.path.join(plan.MODELS_DIR, hardware.weights_file(fam, quant))
    else:
        quant = hardware.quant_of(fam, weights)
    name = variant + " " + quant
    try:
        for path in hardware.parts_of(weights) + [head, projector]:
            if path:
                gguf.read(path)
        size = hardware.weights_bytes(weights)
    except (OSError, ValueError, OverflowError, struct.error):
        add("Model files", "fail", name + " has missing or unreadable GGUF data",
            "Check the files, move the damaged copy aside and run " + fix)
        return
    if size != dict(fam["quants"])[quant]:
        add("Model files", "warn", name + " differs from the catalog size",
            "Check the download if you expected the stock files")
    else:
        add("Model files", "ok", name + ", GGUF headers and weight size checked")
    if (head and not llama["mtp"] and llama["installed"]
            and hardware.draft_name(fam) == "MTP"):
        add("Draft model", "warn", "Installed build lacks draft-mtp", "kiln update")
    if live or not vram:
        return
    if not plan.planned_ctx(variant, files, vram):
        add("Fit", "warn", name + " may exceed GPU memory",
            "Run kiln hardware to find a smaller setup")
    elif free_vram is not None and not plan.planned_ctx(
            variant, files, min(vram, free_vram + hardware.DRIVER_RESERVE)):
        # The planner already subtracts the driver's reserve.
        add("Fit", "warn", "Other GPU workloads may prevent loading " + name,
            "Free GPU memory before running kiln start")


TOOL = {"type": "function", "function": {
    "name": "kiln_echo", "description": "Echo a word.",
    "parameters": {"type": "object", "properties": {"word": {"type": "string"}},
                   "required": ["word"]}}}


def valid_call(message):
    calls = message.get("tool_calls")
    if not isinstance(calls, list) or len(calls) != 1 or not isinstance(calls[0], dict):
        return False
    fn = calls[0].get("function")
    if (calls[0].get("type") != "function" or not isinstance(fn, dict)
            or fn.get("name") != "kiln_echo"):
        return False
    try:
        return json.loads(fn.get("arguments")) == {"word": "kiln"}
    except (TypeError, ValueError, RecursionError):
        return False


def check_inference(add, port, key, live):
    fam = hardware.MODELS[live["variant"]]
    for title, prompt in (("Chat", "Reply with just the word OK."),
                          ("Tool call", "Call kiln_echo once with word set to kiln.")):
        payload = {"model": live["alias"], "temperature": 0, "max_tokens": 256,
                   "messages": [{"role": "user", "content": prompt}]}
        if fam.get("effort") or fam.get("effort_levels"):
            payload["reasoning_effort"] = "low"
        else:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        if title == "Tool call":
            payload["tools"] = [TOOL]
        status, doc, _ = request(port, "/v1/chat/completions", key, payload)
        if status != 200:
            detail = "HTTP %d" % status if status else "No response within the request limit"
            add(title, "fail", detail, "Check server.log and retry when the server is idle")
            return
        choices = doc.get("choices")
        first = choices[0] if isinstance(choices, list) and choices else None
        msg = first.get("message") if isinstance(first, dict) else None
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            msg = {}
        if title == "Chat":
            text = msg.get("content")
            if not isinstance(text, str) or not text.strip():
                add(title, "fail", "No assistant text", "Check the model's chat template")
                return
            add(title, "ok", "Received assistant text")
        elif valid_call(msg):
            add(title, "ok", "Correct function and arguments, nothing executed")
        else:
            add(title, "fail", "Expected one kiln_echo call with the requested word",
                "Retry, then check tool support and the model's chat template")


def diagnose(inference=True, emit=None):
    checks = []

    def add(name, status, detail, fix=""):
        row = dict(name=name, status=status, detail=detail, fix=fix)
        checks.append(row)
        if emit:
            emit(row)

    vram, free_vram, disk, llama = check_machine(add)
    plat = control.platform_id()
    port = control.server_port(plat)
    running, tunnel = control.processes(plat, port)
    key = server.read_key()
    live = check_server(add, port, running, key)
    # A tunnel is expected while the model loads, as in a switch, and one
    # to a server that refuses this key still has a server behind it.
    state = ("ready" if live else "loading" if running or any(
        c["fix"] == WAIT_FOR_SERVER for c in checks) else "stopped")
    # What a loading model holds is its own, not another program's.
    check_files(add, live, vram, None if state == "loading" else free_vram,
                disk, llama)
    left_open = tunnel and state == "stopped"
    if left_open:
        add("tunnel", "warn", "A public tunnel is open with no working kiln server behind it",
            "kiln stop")
    ctx = {"alias": live["alias"] if live else "", "port": port, "tunnel": None}
    if features.is_on("tunnel"):
        ctx["tunnel"] = features.get("tunnel").board_rows({"state": state, "running": tunnel})
    for feature in features.enabled():
        if feature.diagnose and not (left_open and feature.name == "tunnel"):
            try:
                result = feature.diagnose(ctx)
            except Exception:  # Never print a client exception (paths, keys or URLs).
                result = ("warn", "Could not read local settings", "Check the config file")
            if result:
                add(feature.name, *result)
    if inference and live and live["variant"]:
        check_inference(add, port, key, live)
    else:
        why = ("--no-inference" if not inference else
               "Unlisted model" if live else "No authenticated local model")
        add("Inference", "skip", why)
    problems = [c for c in checks if c["status"] == "fail"]
    warnings = [c for c in checks if c["status"] == "warn"]
    # Suggest a fix for a missing prerequisite before a download or start.
    ordered = ([c for c in problems if c["name"] not in ("Server", "Model files")]
               or [c for c in problems if c["name"] == "Server" and c["fix"] != "kiln start"]
               or [c for c in warnings if c["name"] in ("Disk space", "Fit")]
               or [c for c in problems if c["name"] == "Model files"]
               or problems or warnings)
    return {"ok": not problems, "checks": checks,
            "next": ordered[0]["fix"] if ordered else ""}


def print_check(row):
    label = {"opencode": "OpenCode", "cursor": "Cursor",
             "tunnel": "Tunnel"}.get(row["name"], row["name"])
    print("  %-4s  %-14s %s" % (row["status"].upper(), label, row["detail"]),
          flush=True)
    if row["fix"]:
        print("        %-14s %s" % ("", row["fix"]), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="kiln doctor", allow_abbrev=False,
        description="Check the local setup, clients, chat and a simulated tool call.")
    ap.add_argument("--no-inference", action="store_true",
                    help="skip the two generation requests")
    ap.add_argument("--json", action="store_true", help="print a shareable JSON report")
    args = ap.parse_args(argv)
    if not args.json:
        print("\n kiln doctor\n", flush=True)
    report = diagnose(not args.no_inference, None if args.json else print_check)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        counts = [sum(c["status"] == s for c in report["checks"])
                  for s in ("ok", "warn", "fail", "skip")]
        print("\n %d passed, %d warnings, %d failed, %d skipped." % tuple(counts))
        if report["next"]:
            print(" Next: " + report["next"])
    return 0 if report["ok"] else 1


FEATURE = features.Feature(
    "doctor", "kiln doctor: check the local setup, coding clients and model replies",
    verbs=("doctor",), tui_actions={"doctor": (["doctor"], "Check kiln")},
    tui_keys=("simple:doctor",))


if __name__ == "__main__":
    sys.exit(main())
