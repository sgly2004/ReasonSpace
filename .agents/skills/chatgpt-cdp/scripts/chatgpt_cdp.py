#!/usr/bin/env python3
"""Connect to the Agent-dedicated Chrome (port 9223) or the user's main Chrome (9222).

Preferred path is the isolated profile on 127.0.0.1:9223, started by
start-chatgpt-chrome.sh. That instance exposes /json/version and does not
show an Allow dialog. Port 9222 remains the optional main-browser mode.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

DEFAULT_PORT = 9223
STATE_DIR = Path(os.environ.get(
    "REASONSPACE_CDP_STATE_DIR",
    Path.home() / "Library/Application Support/ReasonSpace/chatgpt-cdp",
)).expanduser()
DEDICATED_PROFILE = STATE_DIR / "chrome-profile"
DEDICATED_DEVTOOLS = DEDICATED_PROFILE / "DevToolsActivePort"
MAIN_DEVTOOLS = Path.home() / "Library/Application Support/Google/Chrome/DevToolsActivePort"
START_SCRIPT = Path(__file__).with_name("start-chatgpt-chrome.sh")
DEFAULT_OPEN_TIMEOUT_DEDICATED = 8
DEFAULT_OPEN_TIMEOUT_MAIN = 180
DEFAULT_CHAT_TIMEOUT = 150


def _json_version_ws(port: int, timeout: float = 3.0) -> tuple[int, str, str] | None:
    import urllib.error
    import urllib.request
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/json/version",
        headers={"Accept": "application/json"},
    )
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError, OSError):
        return None
    ws = data.get("webSocketDebuggerUrl") or ""
    if not ws.startswith("ws://"):
        return None
    path = "/" + ws.split("/", 3)[-1] if ws.count("/") >= 3 else "/devtools/browser"
    if not path.startswith("/"):
        path = "/" + path
    return port, path, ws


def _devtools_file_ws(path: Path) -> tuple[int, str, str]:
    if not path.is_file():
        raise FileNotFoundError(f"DevToolsActivePort not found: {path}")
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f"DevToolsActivePort is empty: {path}")
    port = int(lines[0])
    ws_path = lines[1] if len(lines) > 1 else "/devtools/browser"
    if not ws_path.startswith("/"):
        ws_path = "/" + ws_path
    return port, ws_path, f"ws://127.0.0.1:{port}{ws_path}"


def read_endpoint(port: int | None = None, main_chrome: bool = False) -> tuple[int, str, str, str]:
    """Return (port, path, ws_url, mode). mode is 'dedicated' or 'main'."""
    if main_chrome:
        p, path, url = _devtools_file_ws(MAIN_DEVTOOLS)
        if port is not None and p != port:
            raise ValueError(f"Main Chrome is on port {p}, expected {port}")
        return p, path, url, "main"

    port = DEFAULT_PORT if port is None else port
    found = _json_version_ws(port)
    if found:
        p, path, url = found
        return p, path, url, "dedicated"
    if port == DEFAULT_PORT and DEDICATED_DEVTOOLS.is_file():
        p, path, url = _devtools_file_ws(DEDICATED_DEVTOOLS)
        if p == port:
            return p, path, url, "dedicated"
    raise FileNotFoundError(
        f"Dedicated Chrome is not listening on 127.0.0.1:{port}. "
        f"Start it with: {START_SCRIPT}"
    )



def safe_url(url: str) -> str:
    try:
        parsed = urlparse(url)
        host = parsed.netloc
        path = parsed.path or "/"
        if "chatgpt.com" in host or "openai.com" in host:
            return f"{parsed.scheme}://{host}{path}"
        if path == "/" or path == "":
            return f"{parsed.scheme}://{host}/"
        first = path.split("/")[1] if path.startswith("/") and len(path) > 1 else ""
        return f"{parsed.scheme}://{host}/{first}/…" if first else f"{parsed.scheme}://{host}{path}"
    except Exception:
        return "<unparseable-url>"


class CdpClient:
    def __init__(self, ws: Any) -> None:
        self.ws = ws
        self._next_id = 1
        self._pending: dict[int, asyncio.Future] = {}
        self._events: asyncio.Queue = asyncio.Queue()
        self._pump = asyncio.create_task(self._reader())

    async def _reader(self) -> None:
        try:
            async for raw in self.ws:
                msg = json.loads(raw)
                mid = msg.get("id")
                if mid in self._pending:
                    fut = self._pending.pop(mid)
                    if not fut.done():
                        fut.set_result(msg)
                else:
                    await self._events.put(msg)
        except Exception as exc:  # noqa: BLE001
            for fut in self._pending.values():
                if not fut.done():
                    fut.set_exception(exc)
            self._pending.clear()

    async def call(self, method: str, params: dict | None = None, session_id: str | None = None, timeout: float = 30) -> Any:
        req_id = self._next_id
        self._next_id += 1
        payload: dict[str, Any] = {"id": req_id, "method": method}
        if params:
            payload["params"] = params
        if session_id:
            payload["sessionId"] = session_id
        fut: asyncio.Future = asyncio.get_event_loop().create_future()
        self._pending[req_id] = fut
        await self.ws.send(json.dumps(payload))
        msg = await asyncio.wait_for(fut, timeout=timeout)
        if "error" in msg:
            raise RuntimeError(f"{method} failed: {msg['error']}")
        return msg.get("result")

    async def wait_event(self, name: str, session_id: str | None = None, timeout: float = 30) -> dict:
        deadline = time.time() + timeout
        leftover = []
        try:
            while True:
                remaining = deadline - time.time()
                if remaining <= 0:
                    raise TimeoutError(f"timed out waiting for event {name}")
                ev = await asyncio.wait_for(self._events.get(), timeout=remaining)
                if ev.get("method") == name and (session_id is None or ev.get("sessionId") == session_id):
                    return ev
                leftover.append(ev)
        finally:
            for ev in leftover:
                self._events.put_nowait(ev)

    async def close(self) -> None:
        self._pump.cancel()
        try:
            await self._pump
        except (asyncio.CancelledError, Exception):
            pass


async def connect_browser(url: str, open_timeout: float) -> CdpClient:
    import websockets
    from websockets.asyncio.client import connect

    # proxy=None: do not send localhost CDP through Clash or another system proxy.
    # origin omitted: Chrome's built-in remote debugging rejects Origin and 403s.
    ws = await connect(
        url,
        open_timeout=open_timeout,
        close_timeout=5,
        max_size=20_000_000,
        proxy=None,
        ping_interval=20,
        ping_timeout=20,
    )
    return CdpClient(ws)


def summarize_targets(targets: list[dict]) -> list[dict]:
    rows = []
    for t in targets:
        info = t.get("targetInfo", t)
        rows.append({
            "targetId": info.get("targetId"),
            "type": info.get("type"),
            "title": (info.get("title") or "")[:80],
            "url_safe": safe_url(info.get("url") or ""),
            "url": info.get("url") or "",
            "attached": info.get("attached"),
        })
    return rows


EVAL_FIND_AND_SEND = r"""
(async (text) => {
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const visible = (el) => {
    if (!el) return false;
    const s = window.getComputedStyle(el);
    const r = el.getBoundingClientRect();
    return s.display !== 'none' && s.visibility !== 'hidden' && r.width + r.height > 0;
  };
  const selectors = [
    '[data-composer-input] [contenteditable="true"]',
    'form [contenteditable="true"]',
    '.ProseMirror[contenteditable="true"]',
    '#prompt-textarea',
    '[data-testid="prompt-textarea"]',
    '[data-testid="composer"] [contenteditable="true"]',
    'div[contenteditable="true"]',
    'textarea[placeholder]',
    'textarea',
    '[contenteditable="true"]',
  ];
  let box = null;
  let boxSelector = null;
  for (const sel of selectors) {
    const found = Array.from(document.querySelectorAll(sel)).filter(visible);
    if (found.length) { box = found[found.length - 1]; boxSelector = sel; break; }
  }
  if (!box) {
    return { ok: false, reason: 'no-composer', title: document.title, href: location.href, bodySnippet: document.body ? document.body.innerText.slice(0, 400) : '' };
  }

  const existingDraft = (box.innerText || box.value || box.textContent || '').trim();
  if (existingDraft) {
    return { ok: false, reason: 'existing-composer-draft' };
  }

  const userSel = '[data-user-message-bubble], [data-conversation-role="user"] [data-user-message-bubble], [data-message-author-role="user"]';
  const asstSel = '[data-chatgpt-assistant-response]';
  const priorUser = document.querySelectorAll('[data-user-message-bubble]').length;
  const priorAsst = document.querySelectorAll('[data-chatgpt-assistant-response]').length;
  const priorText = document.body ? document.body.innerText : '';

  box.focus();
  box.click();
  await sleep(150);
  try {
    document.execCommand('selectAll', false, undefined);
    document.execCommand('insertText', false, text);
  } catch (e) {}
  if (!(box.innerText || box.value || box.textContent || '').includes(text)) {
    try {
      const dt = new DataTransfer();
      dt.setData('text/plain', text);
      box.dispatchEvent(new ClipboardEvent('paste', { clipboardData: dt, bubbles: true, cancelable: true }));
    } catch (e) {}
  }
  if (box.tagName === 'TEXTAREA' || box.tagName === 'INPUT') {
    const proto = box.tagName === 'TEXTAREA' ? window.HTMLTextAreaElement.prototype : window.HTMLInputElement.prototype;
    const desc = Object.getOwnPropertyDescriptor(proto, 'value');
    if (desc && desc.set) desc.set.call(box, text);
    box.dispatchEvent(new Event('input', { bubbles: true }));
    box.dispatchEvent(new Event('change', { bubbles: true }));
  } else if (!(box.innerText || box.textContent || '').includes(text)) {
    box.textContent = text;
    box.dispatchEvent(new InputEvent('input', { bubbles: true, data: text, inputType: 'insertText' }));
  }
  await sleep(300);
  const typed = (box.innerText || box.value || box.textContent || '').trim();
  const norm = (s) => (s || '').replace(/\s+/g, '');
  // ChatGPT's composer may insert newlines before autolinked URLs (e.g. https://),
  // so compare with all whitespace removed to avoid false text-not-accepted.
  if (!norm(typed).includes(norm(text))) {
    return { ok: false, reason: 'text-not-accepted', typed, boxSelector, title: document.title, typedLen: typed.length, textLen: text.length };
  }

  const btnSelectors = [
    '[data-testid="send-button"]',
    'button[data-testid="send-button"]',
    'button[aria-label*="Send" i]',
    'button[aria-label*="发送"]',
    'button[aria-label*="傳送"]',
    'form button[type="submit"]',
  ];
  let send = null;
  let sendSelector = null;
  for (const sel of btnSelectors) {
    const found = Array.from(document.querySelectorAll(sel)).filter(visible);
    if (found.length) { send = found[found.length - 1]; sendSelector = sel; break; }
  }
  if (!send) {
    const buttons = Array.from(document.querySelectorAll('button, [role="button"]')).filter(visible);
    send = buttons.reverse().find((b) => {
      const al = ((b.getAttribute('aria-label') || '') + ' ' + (b.innerText || '') + ' ' + (b.getAttribute('data-testid') || '')).toLowerCase();
      return /send|提交|发送|傳送/.test(al);
    }) || null;
    if (send) sendSelector = 'heuristic-button';
  }
  const sendState = send ? {
    disabled: !!(send.disabled || send.getAttribute('aria-disabled') === 'true' || send.getAttribute('data-disabled') === 'true'),
    aria: send.getAttribute('aria-label') || '',
    testid: send.getAttribute('data-testid') || '',
    rect: send.getBoundingClientRect().toJSON(),
  } : null;

  let clickMethod = null;
  for (let i = 0; i < 15; i++) {
    const blocked = send && (send.disabled || send.getAttribute('aria-disabled') === 'true');
    if (send && !blocked) {
      send.click();
      clickMethod = 'click:' + sendSelector;
      break;
    }
    await sleep(120);
  }
  if (!clickMethod) {
    box.focus();
    const evInit = { key: 'Enter', code: 'Enter', keyCode: 13, which: 13, bubbles: true, cancelable: true };
    box.dispatchEvent(new KeyboardEvent('keydown', evInit));
    box.dispatchEvent(new KeyboardEvent('keypress', evInit));
    box.dispatchEvent(new KeyboardEvent('keyup', evInit));
    clickMethod = 'enter-keydown';
  }

  await sleep(800);
  const afterTyped = (box.innerText || box.value || box.textContent || '').trim();
  const userCount = document.querySelectorAll('[data-user-message-bubble]').length;
  const body = document.body ? document.body.innerText : '';
  const userAppeared = userCount > priorUser;
  return {
    ok: true,
    submitted: userAppeared || afterTyped !== typed,
    composerCleared: afterTyped !== typed && !afterTyped.includes(text),
    afterTyped,
    priorUser,
    priorAsst,
    userCount,
    boxSelector,
    sendSelector,
    sendState,
    clickMethod,
    typed,
    title: document.title,
    href: location.href,
    snippet: body.slice(0, 600),
  };
})
"""

EVAL_READ_REPLY = r"""
(async (priorAsst, promptText) => {
  const visible = (el) => {
    if (!el) return false;
    const s = window.getComputedStyle(el);
    const r = el.getBoundingClientRect();
    return s.display !== 'none' && s.visibility !== 'hidden' && r.width + r.height > 0;
  };
  const clean = (raw) => (raw || '').replace(/^\s*ChatGPT\s*(说|said)\s*[:：]\s*/i, '').trim();
  const nodes = Array.from(document.querySelectorAll('[data-chatgpt-assistant-response]'));
  const last = nodes.length ? nodes[nodes.length - 1] : null;
  const raw = last ? (last.innerText || '').trim() : '';
  const text = clean(raw);
  const final = !!(last && last.hasAttribute('data-final-response'));
  const users = document.querySelectorAll('[data-user-message-bubble]');
  const stop = Array.from(document.querySelectorAll('button, [role="button"]')).find((el) => {
    const label = (el.getAttribute('aria-label') || '') + (el.getAttribute('data-testid') || '');
    return visible(el) && /停止|Stop|中止/i.test(label);
  });
  const streaming = !!stop;
  return {
    assistantCount: nodes.length,
    userCount: users.length,
    grew: nodes.length > priorAsst || text.length > 0,
    streaming,
    final,
    text,
    raw: raw.slice(0, 500),
    title: document.title,
    href: location.href,
  };
})
"""

EVAL_PAGE_STATE = r"""
(() => {
  const text = (document.body && document.body.innerText) ? document.body.innerText.slice(0, 800) : '';
  const hasComposer = !!(
    document.querySelector('#prompt-textarea') ||
    document.querySelector('[data-testid="prompt-textarea"]') ||
    document.querySelector('[data-testid="composer"]') ||
    document.querySelector('[contenteditable="true"]')
  );
  const login = /log in|sign in|sign up|登录|註冊|注册/i.test(text) && !hasComposer;
  const cf = /just a moment|cf-challenge|captcha|unusual traffic|verify you are human/i.test(text + document.documentElement.innerHTML.slice(0, 2000));
  return { title: document.title, href: location.href, hasComposer, login, cf, snippet: text };
})()
"""


async def evaluate(cdp: CdpClient, session_id: str, expression: str, timeout: float = 30) -> Any:
    result = await cdp.call(
        "Runtime.evaluate",
        {
            "expression": expression,
            "awaitPromise": True,
            "returnByValue": True,
        },
        session_id=session_id,
        timeout=timeout,
    )
    if result.get("exceptionDetails"):
        raise RuntimeError(f"JS exception: {result['exceptionDetails']}")
    return (result.get("result") or {}).get("value")


async def list_targets(cdp: CdpClient) -> list[dict]:
    res = await cdp.call("Target.getTargets")
    return res.get("targetInfos") or res.get("targetInfo") or []



async def run_chatgpt_test(cdp: CdpClient, message: str, chat_timeout: float, close_tab: bool = True) -> dict:
    report: dict[str, Any] = {"createdTargetId": None, "login": None, "reply": None, "closedCreatedTab": False}
    before = await list_targets(cdp)
    report["targetsBeforeCount"] = len(before)
    report["chatgptAlreadyOpen"] = any("chatgpt.com" in (t.get("url") or "") or "chat.openai.com" in (t.get("url") or "") for t in before)

    created = await cdp.call("Target.createTarget", {"url": "about:blank"})
    target_id = created.get("targetId")
    report["createdTargetId"] = target_id
    attached = await cdp.call("Target.attachToTarget", {"targetId": target_id, "flatten": True})
    session_id = attached.get("sessionId")
    report["sessionId"] = session_id
    await cdp.call("Page.enable", session_id=session_id)
    await cdp.call("Runtime.enable", session_id=session_id)
    try:
        await cdp.call("Page.navigate", {"url": "https://chatgpt.com/"}, session_id=session_id, timeout=30)
        try:
            await cdp.wait_event("Page.loadEventFired", session_id=session_id, timeout=45)
            report["loadEvent"] = "fired"
        except TimeoutError:
            report["loadEvent"] = "timeout-continue"
        await asyncio.sleep(3)

        state = None
        deadline = time.time() + 45
        while time.time() < deadline:
            state = await evaluate(cdp, session_id, EVAL_PAGE_STATE)
            report["pageState"] = {k: state.get(k) for k in ("hasComposer", "login", "cf") if k in (state or {})}
            if state and (state.get("hasComposer") or state.get("login") or state.get("cf")):
                break
            await asyncio.sleep(1.5)

        if not state:
            report["ok"] = False
            report["reason"] = "no-page-state"
            return report
        if state.get("cf"):
            report["ok"] = False
            report["reason"] = "captcha-or-bot-check"
            return report
        if state.get("login") and not state.get("hasComposer"):
            report["ok"] = False
            report["reason"] = "login-wall"
            report["login"] = True
            return report
        report["login"] = False

        await asyncio.sleep(2)
        sent_expr = f"({EVAL_FIND_AND_SEND})({json.dumps(message, ensure_ascii=False)})"
        sent = await evaluate(cdp, session_id, sent_expr, timeout=30)
        report["send"] = {key: sent.get(key) for key in ("ok", "reason", "submitted") if key in sent} if isinstance(sent, dict) else {}
        if not isinstance(sent, dict) or not sent.get("ok"):
            report["ok"] = False
            report["reason"] = (sent or {}).get("reason") if isinstance(sent, dict) else "send-failed"
            return report

        prior_user = sent["priorUser"]
        prior_asst = sent["priorAsst"]
        last_text = ""
        stable = 0
        poll_deadline = time.time() + chat_timeout
        last_poll = None
        while time.time() < poll_deadline:
            poll_expr = f"({EVAL_READ_REPLY})({prior_asst}, {json.dumps(message, ensure_ascii=False)})"
            got = await evaluate(cdp, session_id, poll_expr, timeout=20)
            last_poll = got
            text_val = (got or {}).get("text") or ""
            streaming = bool((got or {}).get("streaming"))
            final = bool((got or {}).get("final"))
            new_turn = (
                (got or {}).get("userCount", 0) > prior_user
                and (got or {}).get("assistantCount", 0) > prior_asst
            )
            if new_turn and text_val:
                if text_val == last_text and (final or not streaming):
                    stable += 1
                else:
                    stable = 0
                last_text = text_val
                # data-final-response is the reliable completion signal on current ChatGPT.
                if final and not streaming:
                    report["reply"] = text_val
                    report["ok"] = True
                    report["reason"] = "reply-final"
                    report["lastPoll"] = {k: got.get(k) for k in ("assistantCount", "userCount", "streaming", "final", "href") if k in (got or {})}
                    return report
                if stable >= 3 and not streaming:
                    report["reply"] = text_val
                    report["ok"] = True
                    report["reason"] = "reply-ready"
                    report["lastPoll"] = {k: got.get(k) for k in ("assistantCount", "userCount", "streaming", "final", "href") if k in (got or {})}
                    return report
            await asyncio.sleep(1)

        report["reply"] = last_text or None
        report["ok"] = False
        report["reason"] = "reply-timeout" if last_text else "no-reply"
        if last_poll:
            report["lastPoll"] = {k: last_poll.get(k) for k in ("assistantCount", "userCount", "streaming", "final", "href") if k in last_poll}
        return report
    finally:
        if close_tab and report.get("createdTargetId"):
            try:
                await cdp.call("Target.closeTarget", {"targetId": report["createdTargetId"]}, timeout=10)
                report["closedCreatedTab"] = True
            except Exception as exc:  # noqa: BLE001
                report["closeError"] = f"{type(exc).__name__}: {exc}"


async def async_main(args: argparse.Namespace) -> int:
    port, ws_path, url, connect_mode = read_endpoint(port=args.port, main_chrome=args.main_chrome)
    open_timeout = args.open_timeout
    if open_timeout is None:
        open_timeout = DEFAULT_OPEN_TIMEOUT_DEDICATED if connect_mode == "dedicated" else DEFAULT_OPEN_TIMEOUT_MAIN
    summary: dict[str, Any] = {
        "endpoint": {"port": port, "path": ws_path, "url": url},
        "connectMode": connect_mode,
        "openTimeoutSec": open_timeout,
        "noOrigin": True,
        "proxyDisabled": True,
    }
    print(json.dumps({"phase": "connecting", **summary}), flush=True)
    if connect_mode == "main":
        print(
            "Main Chrome mode: waiting for the Allow dialog. Leave this process running and click Allow.",
            flush=True,
            file=sys.stderr,
        )
    else:
        print(
            f"Dedicated Chrome mode on port {port}: expecting an immediate handshake (no Allow dialog).",
            flush=True,
            file=sys.stderr,
        )
    started = time.time()
    try:
        cdp = await connect_browser(url, open_timeout)
    except Exception as exc:  # noqa: BLE001
        summary["ok"] = False
        summary["connectError"] = f"{type(exc).__name__}: {exc}"
        summary["elapsedSec"] = round(time.time() - started, 2)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 2
    summary["connected"] = True
    summary["handshakeSec"] = round(time.time() - started, 2)
    print(json.dumps({"phase": "connected", "handshakeSec": summary["handshakeSec"]}), flush=True)
    try:
        targets = summarize_targets(await list_targets(cdp))
        types: dict[str, int] = {}
        chatgpt_open = False
        page_count = 0
        for t in targets:
            typ = t.get("type") or "unknown"
            types[typ] = types.get(typ, 0) + 1
            if typ == "page":
                page_count += 1
            if "chatgpt.com" in (t.get("url") or "") or "chat.openai.com" in (t.get("url") or ""):
                chatgpt_open = True
        summary["targetCount"] = len(targets)
        summary["pageCount"] = page_count
        summary["targetsByType"] = types
        summary["chatgptAlreadyOpen"] = chatgpt_open
        if args.mode == "connect":
            summary["ok"] = True
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            return 0
        leftover = args.close_target
        if leftover:
            try:
                await cdp.call("Target.closeTarget", {"targetId": leftover}, timeout=10)
                summary["closedLeftoverTarget"] = leftover
            except Exception as exc:  # noqa: BLE001
                summary["closeLeftoverError"] = f"{type(exc).__name__}: {exc}"
        chat = await run_chatgpt_test(cdp, args.message, args.chat_timeout, close_tab=not args.keep_tab)
        summary["chatgptTest"] = chat
        summary["ok"] = bool(chat.get("ok"))
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0 if chat.get("ok") else 3
    finally:
        await cdp.close()
        try:
            await cdp.ws.close()
        except Exception:
            pass


def main() -> int:
    parser = argparse.ArgumentParser(description="CDP connect / ChatGPT test via Chrome Agent Remote Debugging")
    parser.add_argument("--mode", choices=["connect", "chatgpt"], default="connect")
    parser.add_argument("--port", type=int, default=None, help="CDP port (default 9223 dedicated Chrome)")
    parser.add_argument("--main-chrome", action="store_true", help="use the user's main Chrome on 9222 (may require Allow)")
    parser.add_argument("--open-timeout", type=float, default=None, help="handshake timeout; default 8s on 9223, 180s on 9222")
    parser.add_argument("--chat-timeout", type=float, default=DEFAULT_CHAT_TIMEOUT)
    parser.add_argument("--message", default="只回复：pong")
    parser.add_argument("--keep-tab", action="store_true", help="do not close the ChatGPT tab created by this run")
    parser.add_argument("--close-target", default="", help="close a leftover targetId from a previous test first")
    args = parser.parse_args()
    if args.mode == "chatgpt" and not args.message.strip():
        parser.error("--message must contain text")
    return asyncio.run(async_main(args))


if __name__ == "__main__":
    raise SystemExit(main())
