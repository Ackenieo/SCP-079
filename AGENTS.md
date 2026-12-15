# AGENTS.md — SCP-079 (`son`) 协作与开发铁律

- **核心底座 (`src/son/agent/` + `src/son/memory/` + `src/son/{state,skills,hooks,llm}.py`)**：单一伴侣统一内核（`pipelines/` 跑批时在 Runner 边界做临时隔离）；纯 OpenAI 兼容协议 + 模块化双区/可插拔记忆栈 + SQLite FTS5 轨迹库 + 零开销异常隔离钩子槽位 `HookBus`（预留未来网安 Agent）。
- **工具与边缘能力 (`src/son/tools/` + `src/son/backends/` + `src/son/{gateway,browser,speech,cron}/`)**：按领域分区的原生工具、受治理 MCP 客户端（ATK-04/05）、Connectors 生命周期与 5 种执行后端（`local`/`docker`/`modal`/`daytona`/`ssh`），加上 IM 网关、CDP 浏览器、TTS/STT 语音与定时提醒。
- **知识检索与闭环合成 (`mcp_servers/` + `pipelines/`)**：本地 SQLite 混合 RAG MCP、LightRAG 桥接 MCP、受控缓存搜索 MCP，以及信息遮蔽患者模拟器 + 4 层硬过滤 SFT/GRPO 轨迹导出流水线。

---

## 0. Git 提交与文档极简铁律

- **提交身份**：使用开发者本人本地已配置的 Git 身份（`git config user.name` / `user.email`，不得固定硬编码他人身份），严禁 AI 代名或 `Co-authored-by` 署名。
- **分支与 PR 流程**：禁止直接往 `main` 提交；每次开发基于最新 `origin/main` 创建自己的分支（如 `feat/<topic>`、`fix/<topic>`），通过第 5 节门禁后推送并提 PR 合入 `main`。
- **一事一中文提交**：每完成一件独立事项，通过第 5 节门禁后立即原子提交，格式 `<类型>(<模块>): <中文简述>`（`feat|fix|refactor|test|docs|chore|perf`），严禁把无关改动捆绑进同一提交。
- **极简省 Token 铁律**：所有文档只写路径、符号、结论与单行列表，禁写背景散文与客套铺垫；严禁写文档消耗的 Token 超过编码本身。

---

## 1. Worktree 状态三件套与 `Architecture.md` 归档

每次新建或进入 Worktree 开发时，在本地 `.worktree/`（已 gitignore，防污染提交且避开大小写冲突）维护 3 个极简文件：
1. `.worktree/design.md`：本次需求的全局目标、架构边界与约束（低频修改，`<= 30` 行）。
2. `.worktree/working.md`：手头跨轮推进的在办事项、卡点与中间态（弥补单轮 todo 局限，`<= 30` 行）。
3. `.worktree/progress.md`：所有已落地的确定性改动流水（`文件路径: 改动点` 一行一条）。

- **压缩与恢复必读**：上下文压缩或新会话启动时，先回读 `.worktree/{design,progress,working}.md` 与 [Architecture.md](./Architecture.md) 校准基线再动手。
- **删树前归档与终验**：Worktree 任务结束合并前，先将 `.worktree/progress.md` 中的文件/目录结构变更同步到根 [Architecture.md](./Architecture.md)，并通过第 5 节全套门禁后，才算完成、才允许删树。

---

## 2. 整体架构与目录规划

- **洁净室重构原则**：架构设计可借鉴 Hermes 范式，严禁照抄源码，严禁简化核心逻辑或破坏领域分区。
- **目录规划总览**（逐文件职责见 [Architecture.md](./Architecture.md)）：

| 目录 | 规划作用 | 演进边界 |
|---|---|---|
| `src/son/` | 顶层配置、路径隔离、HTTP/LLM 客户端、SQLite 状态库、Skill 闭环、HITL 审批、HookBus 与 CLI 入口 | 保持窄腰；不堆放重型业务或厂商专有 SDK |
| `src/son/memory/` | 双区文件记忆（`§` 分隔/文件锁/漂移 `.bak` 保护/排版宽容匹配 + 哈希链 `CLINICAL_FACTS.json`）、可插拔 `MemoryProvider` ABC、`MemoryManager` 生命周期（`prefetch`/`sync_turn`/`on_pre_compress`/`StuckCallGate`）与 `LightRAGMemoryProvider` | 服从 ATK-06 污染阻断（单轮重置）、HITL/可配置自动提交与单外部 Provider 上限；批跑合成在 Runner 边界关闭外接记忆 |
| `src/son/agent/` | 多阶段 `AgentCore` 主循环与全套子系统（预算、错误分级、凭据池、SSE 传输、Prompt 缓存、上下文压缩、防死循环/复读护栏、脱敏、快照、校验、子 Agent、语音路由） | 所有回合状态机与恢复逻辑内聚于此 |
| `src/son/tools/` | 工具注册中心、Schema 净化/强转、输出溢出落盘、按需延迟发现（`deferral`）与工具集分组（`include` 与 `toolsets` 取交集） | 顶层只放基础设施，具体工具按领域进子包 |
| `src/son/tools/file_ops/` | 工作区路径边界、二进制嗅探、已读追踪、三层模糊补丁（写前快照 + 语法 lint）与结构化检索 | 严禁绕过 `FileSafetyGuard` 越界写盘 |
| `src/son/tools/terminal/` | 命令执行、密钥环境清洗、高危命令拦截与受管后台进程注册表（环形日志/stdin/wait/kill） | 统一委托 `backends/` 执行，不硬编码本地 shell |
| `src/son/tools/code_exec/` | 受隔离 Python 代码执行内核（批量数据清洗/统计分析） | 仅做有界计算，不持有持久化状态 |
| `src/son/tools/mcp/` | 原生 MCP 客户端（in-proc/HTTP/stdio）、集中管理器与 ATK-04 文档投毒扫描 / ATK-05 Schema SHA-256 锁 | 全部 MCP 工具强制 `untrusted_output=True` |
| `src/son/tools/connectors/` | 外部连接器与目录插件生命周期（状态机契约、操作结算、托管网关桥接、Portal 数据使用策略与缓存） | 对外走 PEP 562 懒导出；批跑由 `enabled_toolsets` 屏蔽 |
| `src/son/tools/{memory,skills,workflow}/` | 记忆/会话搜索、Skill AST 安全审计/规范检查/来源锁、待办/澄清/视觉辅助工具 | 由 `enabled_toolsets` 与 `SkillsConfig` 控制裁剪 |
| `src/son/backends/` | 表驱动执行后端抽象与 5 种隔离实现（`local`/`docker`/`modal`/`daytona`/`ssh`） | 未来网安隔离执行统一在此深化（持久容器/ControlMaster/孤儿回收） |
| `src/son/gateway/` | IM 网关契约、两阶段并发守卫、内联控制指令旁路、路由器与 5 平台适配器（Telegram/Discord/Slack/WeChat/Feishu） | 后续深化长轮询/WS 守护与流式编辑 |
| `src/son/browser/` | Chromium / Camofox CDP 会话管理与浏览器工具 | 始终 `untrusted_output=True`；后续深化纯 Python WebSocket CDP |
| `src/son/speech/` | OpenAI 兼容及本地 CLI 的 TTS/STT 抽象与语音工具 | 后续深化分句流式 TTS 与 VAD |
| `src/son/cron/` | 纯 Python 5 字段 Cron 解析、任务持久化与定时提醒工具 | 后续深化后台调度守护与漏跑补发 |
| `mcp_servers/` | 本地 MCP 服务端（JSON-RPC 2.0 协议、临床混合 RAG、LightRAG 桥接、TTL 缓存受控搜索） | 通过标准 MCP 挂载，不侵入 `src/son/` 核心循环 |
| `pipelines/` | 闭环训练数据合成流水线（病例集加载去重分片、防泄密患者模拟器、并发断点续跑、4 层过滤与 SFT/GRPO 导出） | 通过 `ephemeral_case_home` + 受限 `toolsets("medical_loop",)` + 关闭外接记忆/Skill 写入实现单病例临时隔离，严禁读写持久化伴侣状态 |
| `tests/` | 按模块镜像的行为契约测试与端到端闭环测试 | 严禁写源码正则/变更探测测试，严禁污染真实 `~/.son` |

---

## 3. 目录所有权与契约边界

多 Agent 并行开发（`agent/<role>` 分支/Worktree）须严格遵守自有目录边界：

| Role | 自有目录 | 禁改范围 |
|---|---|---|
| `coordinator` | `AGENTS.md`, `Architecture.md`, `README.md`, `pyproject.toml`, `config.example.yaml`, `.env.example`, `.gitignore`, `src/son/{config,paths,hooks,cli,__main__}.py` | — |
| `core` | `src/son/agent/`, `src/son/memory/`, `src/son/{llm,state,skills,approval}.py` | `src/son/tools/*`, `src/son/backends/`, `mcp_servers/`, `pipelines/` |
| `tools` | `src/son/tools/` | `src/son/agent/`, `src/son/backends/`, `mcp_servers/`, `pipelines/` |
| `backends` | `src/son/backends/` | `src/son/agent/`, `src/son/tools/`, `src/son/{gateway,browser,speech,cron}/` |
| `edges` | `src/son/{gateway,browser,speech,cron}/` | `src/son/agent/`, `src/son/tools/connectors/`, `pipelines/` |
| `rag-mcp` | `mcp_servers/` | `src/son/agent/`, `pipelines/` |
| `pipelines` | `pipelines/` | `src/son/` 全部生产包 |
| `security` | `src/son/hooks.py`（契约协商后）、全仓只读审计 | 业务功能目录 |
| `qa` | `tests/` | 全部生产代码包 |

- **契约先行**：跨模块协作一律通过 `ExecutionBackend`、`ToolSpec`/`ToolRegistry`、`HookBus`、`MCPTransport`、`ConnectionOperation`、`SpeechProvider`、`GatewayAdapter` 等显式协议对接；改动公共契约前先对齐调用方与测试。

---

## 4. 六大系统硬性不变量

1. **Prompt 缓存前缀冻结**：`AgentCore._frozen_system_prompt` 在会话启动时一次性装配并冻结，回合中严禁改写历史消息或热切换工具集/记忆（唯一合法例外是 `ContextCompressor` 上下文压缩）。
2. **临时闭环合成隔离（防训练数据串味）**：`src/son/` 不再保留永久 `RuntimeMode` 分支；`pipelines/run_closed_loop.py` 在 Runner 边界通过 `ephemeral_case_home`（`ContextVar` 作用域）、`enabled_toolsets=("medical_loop",)`、关闭外接记忆与 `SkillsConfig(allow_self_evolution=False, curator_enabled=False)` 实现单病例临时隔离。
3. **双区记忆与 ATK-06 防投毒**：`soft_persona`（偏好/习惯/称呼）放开自进化；`clinical_facts`（过敏史/慢病/长期用药/既往史）严禁由外部搜索/RAG/受污染上下文自动写入（`context_tainted` 在 `run_turn()` 开头按回合清零，防止单次检索永久锁死伴侣记忆），写入须经 `WriteApprovalQueue` 显式确认（`require_clinical_approval=False` 时走同一哈希链账本自动提交）。
4. **MCP 供应链治理与纯 OpenAI 协议（ATK-04/05）**：严禁引入厂商专有 OAuth/SDK（只留标准 OpenAI 兼容 API），本地回环地址（`127.0.0.1`/`localhost`/`::1`）强制绕过系统代理；`OpenAICompatClient`/`ChatCompletionsTransport` 复用长连接池、流式固定带 `stream_options={"include_usage": True}`、且 `LLMError` 统一携带 `status_code`/`response`；所有 MCP 工具标记 `untrusted_output=True`，注册前必过 `scan_mcp_tool_docstring` 与 `MCPSchemaLockStore` SHA-256 锁。
5. **Windows/并发卫生与安全预留**：文本读写显式 `encoding="utf-8"`；`StateStore` 使用 `check_same_thread=False` + `RLock` + `BEGIN IMMEDIATE` 支持工具线程池并发访问与哈希链原子写入；可选重依赖禁止顶层硬导入；`HookBus`（`ModelHook`/`ToolMiddleware`/`GatewayHook`）经 `_safe_call` 做异常隔离降级。
6. **生产代码零硬编码样例/假语料红线**：严禁在 `src/`、`mcp_servers/`、`pipelines/` 中内置 `SAMPLE_*` 假知识块、硬编码示例病例、演示数据生成子命令或“空库自动灌入假数据”的兜底逻辑；真实语料与病例一律由外部配置/数据路径/LightRAG 注入，空库必须诚实返回空结果；测试所需最小桩数据仅允许在 `tests/` 内用 `tmp_path` 动态构造。

---

## 5. 构建、测试与验收门禁

```powershell
$env:PYTHONPATH = "src;."
$env:NO_PROXY = "127.0.0.1,localhost,::1"
python -m compileall -q src mcp_servers pipelines tests   # 语法零报错
pytest tests -v                                           # 单元 + 契约 + 闭环全绿
python -m son --config config.example.yaml --help         # CLI 入口可正常装配
```

- 联调外部模型或 LightRAG 时加跑：`python -m son --config config.yaml mcp test`。
- 禁止使用未在 `pyproject.toml` 声明的隐式全局包；所有测试必须在 `tmp_path` 隔离目录中执行，不得写入真实用户目录。

---

## 6. 按需索引

- **全仓文件夹规划与逐文件功能速查**：[Architecture.md](./Architecture.md)
- **配置与密钥模板**：[config.example.yaml](./config.example.yaml) · [.env.example](./.env.example)（`.env` 仅存密钥，行为配置统一写 `config.yaml`）
- **项目依赖与入口定义**：[pyproject.toml](./pyproject.toml) · [README.md](./README.md)
