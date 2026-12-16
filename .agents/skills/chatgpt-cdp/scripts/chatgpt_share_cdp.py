#!/usr/bin/env python3
"""Continue a verified writable ChatGPT conversation in the dedicated Chrome."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from urllib.parse import urlsplit

from chatgpt_cdp import (
    EVAL_FIND_AND_SEND,
    EVAL_PAGE_STATE,
    EVAL_READ_REPLY,
    connect_browser,
    evaluate,
    read_endpoint,
)


def conversation_id(url: str) -> str | None:
    parsed = urlsplit(url)
    if parsed.scheme != "https" or parsed.netloc != "chatgpt.com":
        return None
    match = re.fullmatch(r"(?:/g/[^/]+)?/c/([a-fA-F0-9-]+)/?", parsed.path)
    return match[1] if match else None


async def run(args: argparse.Namespace) -> dict:
    expected_id = conversation_id(args.conversation)
    _, _, endpoint, _ = read_endpoint(port=args.port)
    cdp = await connect_browser(endpoint, args.open_timeout)
    try:
        targets = (await cdp.call("Target.getTargets")).get("targetInfos", [])
        target_id = next((
            target["targetId"] for target in targets
            if target.get("type") == "page"
            and conversation_id(target.get("url", "")) == expected_id
        ), None)
        if target_id is None:
            created = await cdp.call("Target.createTarget", {"url": args.conversation})
            target_id = created["targetId"]
        attached = await cdp.call("Target.attachToTarget", {"targetId": target_id, "flatten": True})
        session_id = attached["sessionId"]
        await cdp.call("Runtime.enable", session_id=session_id)

        loop = asyncio.get_running_loop()
        deadline = loop.time() + 45
        while loop.time() < deadline:
            state = await evaluate(cdp, session_id, EVAL_PAGE_STATE)
            if state.get("cf") or state.get("login"):
                return {"ok": False, "reason": "browser-login-or-verification-required"}
            on_conversation = conversation_id(state.get("href", "")) == expected_id
            if on_conversation and state.get("hasComposer"):
                break
            await asyncio.sleep(1)
        else:
            return {"ok": False, "reason": "writable-conversation-unavailable"}

        message = json.dumps(args.message, ensure_ascii=False)
        sent = await evaluate(cdp, session_id, f"({EVAL_FIND_AND_SEND})({message})")
        if not sent.get("ok"):
            return {"ok": False, "reason": sent.get("reason", "send-failed")}

        prior_user = sent["priorUser"]
        prior_asst = sent["priorAsst"]
        last_text = ""
        stable = 0
        deadline = loop.time() + args.chat_timeout
        while loop.time() < deadline:
            reply = await evaluate(cdp, session_id, f"({EVAL_READ_REPLY})({prior_asst}, {message})")
            if conversation_id(reply.get("href", "")) != expected_id:
                return {"ok": False, "reason": "conversation-changed-after-submission"}
            if reply["userCount"] > prior_user and reply["assistantCount"] > prior_asst:
                text = reply.get("text", "")
                if text and not reply["streaming"]:
                    stable = stable + 1 if text == last_text else 1
                    if reply["final"] or stable >= 3:
                        return {"ok": True, "reason": "reply-complete", "reply": text}
                else:
                    stable = 0
                last_text = text
            await asyncio.sleep(1)
        return {"ok": False, "reason": "reply-unconfirmed-check-conversation-before-retrying"}
    finally:
        await cdp.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conversation", "--url", required=True, help="verified writable ChatGPT URL")
    parser.add_argument("--message", required=True)
    parser.add_argument("--port", type=int, default=9223)
    parser.add_argument("--open-timeout", type=float, default=8)
    parser.add_argument("--chat-timeout", type=float, default=600)
    args = parser.parse_args()
    if not conversation_id(args.conversation):
        parser.error("--conversation requires a writable https://chatgpt.com/.../c/... URL")
    if not args.message.strip():
        parser.error("--message must contain text")

    try:
        result = asyncio.run(run(args))
    except Exception as exc:
        result = {"ok": False, "reason": str(exc), "checkConversationBeforeRetry": True}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
