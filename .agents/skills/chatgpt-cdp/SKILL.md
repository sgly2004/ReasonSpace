---
name: chatgpt-cdp
description: Use a dedicated local Google Chrome through CDP to submit ReasonSpace plans, experiment checkpoints, and blocking questions to ChatGPT, and read the completed response. Prefer continuing one verified writable conversation.
---

# 在专用 Chrome 中使用 ChatGPT

本技能从 RSI 的 `chatgpt-cdp` 迁入，保留专用 Chrome 启动、CDP 探测、新会话与续会话脚本。命令从技能目录运行。使用 macOS、Google Chrome、Python 3.10+ 和 `websockets>=15,<17`。在项目的独立虚拟环境中用 `python3 -m pip install -r requirements.txt` 安装依赖。

## 连接专用浏览器

```bash
python3 scripts/cdp_probe.py
bash scripts/start-chatgpt-chrome.sh
python3 scripts/chatgpt_cdp.py --mode connect
```

默认端点为 `127.0.0.1:9223`。若探测已确认是用户的专用 Chrome，可直接复用。首次启动使用 `~/Library/Application Support/ReasonSpace/chatgpt-cdp` 下的隔离配置和日志，也可以通过 `REASONSPACE_CDP_STATE_DIR` 指定本机目录。需要登录或出现验证时，在该 Chrome 窗口处理。调试端口留在本机。主 Chrome 模式只在用户明确指定时用于连接诊断。

## 续用 ReasonSpace 会话

1. 按 [Agent.md](../../../Agent.md#chatgpt-审查会话) 核对实际可写的会话地址，保存在本地。共享链接用于确认研究上下文。
2. 将 Issue 链接、材料版本、审查问题和判断标准交给该会话。按目标会话地址续用已有标签或打开该会话。发送前检查会话身份与输入框状态。
3. 获取本轮回复后，保存审查结论与阻塞项。发送状态不明时，先查原会话的消息记录。

```bash
python3 scripts/chatgpt_share_cdp.py \
  --conversation "$REASONSPACE_CHATGPT_CONVERSATION" \
  --message "$REVIEW_PROMPT"
```

需要另开会话时，用下列命令发送首轮审查材料并保留标签。从专用 Chrome 核对新的可写地址，再用上面的续会话命令。

```bash
python3 scripts/chatgpt_cdp.py --mode chatgpt --keep-tab --message "$REVIEW_PROMPT"
```

审查材料仅包含获准发送的内容。凭据、浏览器配置和私有日志留在本机。输出含 ChatGPT 回复，存档前按项目的发布边界检查。登录失效、会话不可写或回复无法确认时，记录实际状态。
