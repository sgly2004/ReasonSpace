#!/usr/bin/env python3
"""Probe Chrome CDP endpoints.

Preferred: the Agent-dedicated instance on 127.0.0.1:9223 (isolated profile).
That mode exposes /json/version and /json/list and needs no Allow dialog.

Optional: the user's main Chrome on 9222 (chrome://inspect/#remote-debugging),
where /json/* is 404 and a no-Origin handshake waits for Allow.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import base64
import time
from pathlib import Path

from chatgpt_cdp import DEDICATED_DEVTOOLS, MAIN_DEVTOOLS, START_SCRIPT

DEFAULT_PORTS = (9223,)


def http_get(url: str, timeout: float = 3.0) -> tuple[int, str]:
    import urllib.error
    import urllib.request
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace") if exc.fp else ""
        return exc.code, body
    except Exception as exc:  # noqa: BLE001
        return 0, f"{type(exc).__name__}: {exc}"


def read_devtools(path: Path) -> tuple[Path, int, str] | None:
    if not path.is_file():
        return None
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if not lines:
        return None
    try:
        port = int(lines[0].strip())
    except ValueError:
        return None
    ws_path = lines[1].strip() if len(lines) > 1 else ""
    return path, port, ws_path


def ws_handshake(port: int, path: str, origin: str | None, timeout: float) -> tuple[str, int, str]:
    key = base64.b64encode(os.urandom(16)).decode("ascii")
    headers = [
        f"GET {path} HTTP/1.1",
        f"Host: 127.0.0.1:{port}",
        "Upgrade: websocket",
        "Connection: Upgrade",
        f"Sec-WebSocket-Key: {key}",
        "Sec-WebSocket-Version: 13",
    ]
    if origin is not None:
        headers.append(f"Origin: {origin}")
    payload = "\r\n".join(headers) + "\r\n\r\n"
    sock = socket.create_connection(("127.0.0.1", port), timeout=min(timeout, 5))
    sock.settimeout(1.0)
    try:
        sock.sendall(payload.encode("ascii"))
        data = b""
        deadline = time.time() + timeout
        while time.time() < deadline and b"\r\n\r\n" not in data:
            try:
                chunk = sock.recv(4096)
            except socket.timeout:
                continue
            if not chunk:
                break
            data += chunk
    finally:
        sock.close()
    text = data.decode("utf-8", "replace")
    status = 0
    if text.startswith("HTTP/1."):
        try:
            status = int(text.split()[1])
        except (IndexError, ValueError):
            status = 0
    if status == 101:
        return "ok", 101, text.split("\r\n\r\n", 1)[0]
    if status == 403:
        return "origin-rejected", 403, text[:500]
    if not data:
        return "awaiting-approval", 0, "no-bytes-while-waiting; Chrome may be showing an Allow dialog"
    return "rejected-or-other", status, text[:500]


def port_listening(port: int) -> bool:
    sock = socket.socket()
    sock.settimeout(0.4)
    try:
        sock.connect(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def ws_path_for(port: int, version_body: str, files: list) -> str:
    try:
        data = json.loads(version_body)
        ws = data.get("webSocketDebuggerUrl") or ""
        if ws.startswith("ws://"):
            path = "/" + ws.split("/", 3)[-1]
            return path if path.startswith("/") else "/" + path
    except Exception:
        pass
    for rec in files:
        if rec and rec[1] == port and rec[2]:
            return rec[2] if rec[2].startswith("/") else "/" + rec[2]
    return "/devtools/browser"


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe Chrome CDP (prefers dedicated 9223)")
    parser.add_argument("--port", type=int, action="append", default=[])
    parser.add_argument("--wait", type=float, default=3.0, help="seconds to wait on handshake (use 45-180 only for main Chrome 9222)")
    parser.add_argument("--try-origin", action="store_true")
    parser.add_argument("--include-main-ws", action="store_true", help="also handshake the main Chrome on 9222 (may show Allow)")
    args = parser.parse_args()

    result: dict[str, object] = {"listening_ports": [], "json": {}, "websocket": {}, "devtoolsActivePort": []}
    files = [read_devtools(DEDICATED_DEVTOOLS)]
    if args.include_main_ws:
        files.append(read_devtools(MAIN_DEVTOOLS))
    result["devtoolsActivePort"] = [
        {"port": rec[1]} for rec in files if rec
    ]
    ports = list(args.port) if args.port else list(DEFAULT_PORTS)

    usable_dedicated = False
    usable_main = False
    awaiting = False
    for port in ports:
        listening = port_listening(port)
        if listening:
            result["listening_ports"].append(port)
        version_status, version_body = http_get(f"http://127.0.0.1:{port}/json/version") if listening else (0, "not-listening")
        list_status, _ = http_get(f"http://127.0.0.1:{port}/json/list") if listening else (0, "not-listening")
        json_ok = version_status == 200 and version_body.lstrip().startswith("{")
        result["json"][str(port)] = {
            "listening": listening,
            "version": {"status": version_status},
            "list": {"status": list_status},
            "dedicatedJsonApi": json_ok,
            "json404ExpectedForMainChrome": version_status == 404 and list_status == 404,
        }
        if json_ok:
            usable_dedicated = True
        # Do not open a no-Origin socket to the main Chrome (9222) by default:
        # that handshake shows an Allow dialog in the user's everyday browser.
        probe_ws = json_ok or port == 9223 or args.include_main_ws
        if listening and probe_ws:
            path = ws_path_for(port, version_body, files)
            wait = args.wait if not json_ok else min(args.wait, 5)
            probes = {"no-origin": ws_handshake(port, path, None, wait)}
            if args.try_origin:
                probes["with-origin"] = ws_handshake(port, path, "https://example.invalid", 3)
        elif listening:
            result["websocket"][str(port)] = {
                "skipped": True,
                "reason": "main Chrome 9222 left unprobed by default to avoid an Allow dialog; pass --include-main-ws to test it",
            }
            continue
            formatted = {}
            for k, v in probes.items():
                formatted[k] = {"verdict": v[0], "status": v[1], "detail": v[2]}
                if v[1] == 101:
                    if json_ok or port == 9223:
                        usable_dedicated = True
                    else:
                        usable_main = True
                if v[0] == "awaiting-approval":
                    awaiting = True
            result["websocket"][str(port)] = {"path": path, "probes": formatted}

    result["usableDedicated"] = usable_dedicated
    result["usableMainChrome"] = usable_main
    result["awaitingApproval"] = awaiting and not usable_dedicated and not usable_main
    if usable_dedicated:
        result["preferred"] = "dedicated-9223"
        result["nextStep"] = "Dedicated Chrome on 9223 is usable with no Allow dialog. Use chatgpt_cdp.py (default)."
        code = 0
    elif usable_main:
        result["preferred"] = "main-9222"
        result["nextStep"] = "Main Chrome on 9222 accepted the handshake. Prefer starting the dedicated instance on 9223 for unattended use."
        code = 0
    elif awaiting:
        result["nextStep"] = "Main Chrome handshake is waiting for Allow. For unattended use, start the dedicated instance: " + str(START_SCRIPT)
        code = 3
    elif 9223 not in result["listening_ports"]:
        result["nextStep"] = f"Dedicated Chrome is not running. Start it with: {START_SCRIPT}"
        code = 2
    else:
        result["nextStep"] = "See probe details. Do not kill the user's main Chrome on 9222."
        code = 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
