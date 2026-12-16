# ReasonSpace 执行约定

- 开始工作前读取 [README](README.md) 的项目规范和 [Agent.md](Agent.md) 的网络与 ChatGPT 约定。开始一轮实验前，按 [模板](docs/run-template.md) 登记额度、边界和检查点。每轮额度使用用户本轮给出的基线与上限。
- 通过对应的 ChatGPT 检查点后执行约定范围内的下一阶段。出现阻塞时，记录证据并修复对应问题。通过后直接进入下一阶段。
- 运行脚本、随机种子、配置、运行账本与结果对应到唯一 `run_id`。复用前核验数据和模型身份。保留失败、未决和覆盖率证据。
- 优先复用服务器已有 Qwen3-Embedding-4B 服务和兼容环境。共享服务器只操作本项目资源。仓库为公开仓库，提交、Issue 和 ChatGPT 审查材料使用各目的地已获授权的内容。
- ChatGPT 审查前读取本仓库的 [chatgpt-cdp 技能](.agents/skills/chatgpt-cdp/SKILL.md)，按 [Agent.md](Agent.md#chatgpt-审查会话) 续用本项目的审查会话。
