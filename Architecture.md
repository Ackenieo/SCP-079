# Architecture.md — 项目目录规划与逐文件功能索引

> 维护规则：按“目录规划作用 + 一行一文件职责”维护；每次 Worktree 合并删树前，将 `.worktree/progress.md` 的确定性结构变更同步合入本文件。

## 1. 运行形态与隔离基线

- **核心拓扑**：单核心伴侣架构 `AgentCore`（`src/son/agent/`）+ SQLite/FTS5 轨迹与哈希链审计库（`src/son/state.py`）+ 纯 OpenAI 兼容 LLM（`src/son/llm.py`）+ 领域分区工具与 MCP 治理（`src/son/tools/`），持久化落盘至 `<SON_HOME>`，启用双区记忆、Skill 自进化、Connectors 与边缘能力，并预留 `HookBus` 异常隔离接口接入未来网安护栏。
- **临时合成隔离（Runner 边界）**：`pipelines/run_closed_loop.py` 跑批时为每条病例绑定 `ephemeral_case_home(run_id, case_id)`，在配置层收窄 `enabled_toolsets=("medical_loop",)`、关闭外接记忆预取/同步/压缩检查点与 Skill 自进化，挂载 `mcp_servers/` 产出 SFT/GRPO 训练集。

---

## 2. 根目录 — 项目配置、规则与依赖入口

> 规划作用：集中管理项目元数据、协作铁律、架构索引与配置/密钥模板，不放业务源码。

- `AGENTS.md`：项目协作与开发铁律（Git 规范、Worktree 三件套、目录所有权、五大不变量与验收门禁）
- `Architecture.md`：本文件，全仓目录规划作用与逐文件功能速查索引
- `README.md`：项目概览、伴侣核心与临时闭环合成说明及常用 CLI 命令
- `pyproject.toml`：包元数据、Python 版本约束、`son` CLI 脚本入口与核心依赖声明
- `config.example.yaml`：完整声明式配置模板（runtime/llm/memory/skills/tools/backends/mcp_servers/gateway/browser/speech/cron/security_hooks）
- `.env.example`：环境变量密钥模板（仅放 API Key/Token/SSH Key 路径，严禁放行为开关）
- `.gitignore`：忽略缓存、临时库文件、`.env`、`.worktree/` 与本地机密配置

---

## 3. `src/son/` — 核心底座包（窄腰抽象层）

> 规划作用：承载全局配置校验、Profile/临时路径隔离、纯 OpenAI 兼容客户端、SQLite+FTS5 状态库、双区记忆、Skill 自进化、HITL 审批、安全钩子空壳与 CLI 入口。

- `src/son/__init__.py`：顶层包导出（核心版本与公共入口符号）
- `src/son/__main__.py`：支持 `python -m son` 直接调用 `son.cli.main`
- `src/son/cli.py`：精简 CLI 与 REPL 入口（`son -q`、`son chat`、`son mcp test`、`son memory`、`son cron`、`son rag ingest`、`son synth export`）
- `src/son/config.py`：基于 Pydantic 不可变模型的声明式配置加载与校验（`SonConfig`、`load_config`）
- `src/son/paths.py`：基于 `ContextVar` 的 Profile 作用域目录解析与单病例临时隔离上下文（`get_son_home`、`ephemeral_case_home`）
- `src/son/llm.py`：纯 OpenAI 兼容 `/chat/completions` 客户端（零厂商 OAuth、连接池复用、`LLMError(status_code, response)`、指数退避重试、回环绕过系统代理 `trust_env_for_url`）
- `src/son/hooks.py`：零开销异常隔离扩展空壳（`ModelHook`、`ToolMiddleware`、`GatewayHook`、`HookBus` + `_safe_call` 降级保护），供未来网安护栏与审计无痛挂载
- `src/son/state.py`：线程安全 SQLite + FTS5 会话/轨迹持久化存储（`check_same_thread=False` + `RLock` + `BEGIN IMMEDIATE`）与防篡改哈希链合规审计账本（`StateStore`）
- `src/son/approval.py`：HITL 写审批队列（`WriteApprovalQueue`）与指令注入扫描器（`scan_instruction_injection`）
- `src/son/skills.py`：Skill 持久化仓库与自进化策展闭环（`SkillStore`、`SkillCurator`，由 `SkillsConfig` 开关控制）

---

## 3.5 `src/son/memory/` — 模块化双区记忆与可插拔 `MemoryProvider` 栈

> 规划作用：对齐 `SCP-079` 工业级文件记忆与生命周期架构（`§` 分隔、文件锁、漂移 `.bak` 保护、宽容匹配、`MemoryProvider` + `MemoryManager` 预取/同步/压缩检查点/熔断），同时硬守 `clinical_facts` ATK-06/HITL（或可配置自动入账）底线。

- `src/son/memory/__init__.py`：记忆包门面，统一导出双区存储、Provider 契约与 `MemoryManager`
- `src/son/memory/store.py`：软记忆存储 `SoftMemoryStore`（`MEMORY.md`/`USER.md`：`\n§\n` 分隔、兼容旧列表读取、跨平台文件锁、漂移 `.bak` 拒写、不可读拒覆盖、排版宽容匹配、批量操作与临床实体拦截）
- `src/son/memory/clinical.py`：硬医疗档案存储 `ClinicalFactsStore`（`CLINICAL_FACTS.json`：跨平台文件锁、SHA-256 哈希链账本与完整性校验、ATK-06 污染阻断、HITL 暂存或 `require_approval=False` 自动提交）
- `src/son/memory/dual_zone.py`：双区协调门面 `DualZoneMemory`（协调软/硬两区与健康摘要）
- `src/son/memory/provider.py`：可插拔 `MemoryProvider` 抽象基类、`BuiltinDualZoneProvider`、`RecallStatus`、`TRIVIAL_PROMPT_RE` 与 `ctx_bound`/`spawn_context_thread` 跨线程 Profile 隔离
- `src/son/memory/query_rewrite.py`：召回查询改写（`rewrite_recall_query`，处理短句/指代补全）与临时回合注入格式化（`build_memory_context_block`）
- `src/son/memory/lightrag_provider.py`：可选外部 `LightRAGMemoryProvider`（对接本地 LightRAG `/query/data` 与 `/health`，只读预取不触碰 `clinical_facts`）
- `src/son/memory/manager.py`：`MemoryManager` 生命周期调度器（内置 + 最多 1 个外部 Provider、Profile 归属校验、外发密钥脱敏、`StuckCallGate` 卡死熔断、`prefetch`/`sync_turn`/`on_pre_compress` v2 fail-closed 与健康报告）

---

## 4. `src/son/agent/` — 模块化 AgentCore 主循环与子系统

> 规划作用：实现高可靠、Prompt 缓存安全的多阶段回合执行引擎与恢复子系统，统一支撑数据合成长闭环与伴侣多轮交互。

- `src/son/agent/__init__.py`：`AgentCore` 包门面与子系统公共导出
- `src/son/agent/core.py`：`AgentCore` 主编排器（初始化冻结 System Prompt、按回合重置 `context_tainted`、驱动多阶段回合循环、处理复读重试、挂载内置/MCP/委派工具与上下文压缩）
- `src/son/agent/turn_phases.py`：多阶段回合状态机（`run_preflight` → `assemble_request` → `call_llm_with_failover` → `process_response` → `execute_tool_round` → `finalize_turn`）
- `src/son/agent/budget.py`：线程安全迭代预算（`IterationBudget` 含退款与收尾宽限）、单调截止时间（`Deadline`）、中断/引导控制（`InterruptController`）与急停（`EmergencyStop`）
- `src/son/agent/errors.py`：优先级有序的 API 错误分类器（`FailoverReason`、`classify_error`）、恢复建议与退避计算（`compute_backoff`）
- `src/son/agent/credentials.py`：Profile 作用域密钥（`scoped_secrets`）、多 Key 轮换池（`CredentialPool`）与模型降级路由器（`FallbackRouter`）
- `src/son/agent/transport.py`：流式 SSE（固定 `stream_options.include_usage=True`）与非流式 OpenAI 兼容传输（`ChatCompletionsTransport`、复用连接池与 `LLMError` 状态码透传、`parse_sse_stream`）及 `<think>` 标签提取清洗（`scrub_think_tags`）
- `src/son/agent/prompt_builder.py`：会话启动 System Prompt 装配（`PromptAssembler`）、工作区上下文加载、子目录提示收集与 Skill 指令格式化
- `src/son/agent/prompt_cache.py`：Prompt 缓存前缀分片 blake2b-16 摘要、偏移定位（`diverged_at`）与命中率追踪（`PromptCacheTracker`）
- `src/son/agent/context_engine.py`：两阶段上下文引擎（token 估算、消息轨迹修复 `repair_transcript`、Stage 1 零 LLM 旧工具结果裁剪、Stage 2 保护 `_pinned` 的边界感知压缩 `ContextCompressor`）
- `src/son/agent/guardrails.py`：工具死循环护栏（`ToolLoopGuardrail`：精确/同类失败停机、1–4 周期环检测、>=512 字符重复结果存根化、进展重置）、复读守卫（`RepetitionGuard`）与空响应守卫（`EmptyResponseGuard`）
- `src/son/agent/redaction.py`：密钥与可选 PHI 文本/字典/轨迹脱敏（`redact_text`、`redact_trajectory_messages`）及工作区/破坏性操作安全守卫（`FileSafetyGuard`）
- `src/son/agent/checkpoints.py`：文件写前自动快照与一键回滚管理器（`CheckpointManager`）
- `src/son/agent/verify.py`：验证项执行器（`VerificationRunner`）与未通过验真禁停机门禁（`VerificationStopGate`）
- `src/son/agent/auxiliary.py`：辅助侧路 LLM 客户端（`AuxiliaryClient`：熔断器 `AuxiliaryHealth`、JSON 重试与会话标题生成）
- `src/son/agent/telemetry.py`：Token 用量记账（`UsageAccounting`）、费用计量表（`UsageGauge`）与隐私安全结构化遥测（`TelemetryEmitter`）
- `src/son/agent/subagents.py`：受深度上限约束的并行/串行子 Agent 管理器（`SubagentManager`，继承配置并对输出脱敏）
- `src/son/agent/voice_route.py`：语音回合路由器（`VoiceTurnRouter`：STT → `AgentCore` → TTS）

---

## 5. `src/son/tools/` — 领域分区工具体系

> 规划作用：顶层提供工具注册、Schema 清洗、参数强转、大输出落盘、按需延迟加载与工具集分组；全部具体工具按业务域拆入独立子包，避免巨型单文件。

### `src/son/tools/`（工具核心基础设施）
- `src/son/tools/__init__.py`：工具包门面与各领域子包/基础设施导出
- `src/son/tools/registry.py`：工具注册中心（`ToolSpec`、`ToolRegistry`、`include` 与 `toolsets` 取交集）、JSON Schema 校验、`HookBus` 中间件分发与外部输出污染标记（taint tracking）
- `src/son/tools/toolsets.py`：领域工具集定义与高层组合包展开（`medical_loop`/`data_clean`/`companion`/`sec_ops`，默认包含 `delegation`）
- `src/son/tools/builtins.py`：跨领域子包的内置工具统一发现与注册编排器（`discover_builtin_tools`、`register_builtin_tools`）
- `src/son/tools/arg_coercion.py`：模型工具参数类型宽容强转与多厂商安全 JSON Schema 净化（剥离 `$schema` 等不兼容键）
- `src/son/tools/output_limits.py`：ANSI 转义清理（`strip_ansi`）与超长工具输出自动落盘溢出存储（`ToolResultStorage`）
- `src/son/tools/deferral.py`：延迟工具目录（`DeferredToolCatalog`）与按需检索/详情工具（`tool_search`、`tool_describe`），控制单次 API 的 `tools[]` 体积
- `src/son/tools/mcp_client.py`：向后兼容门面，转发导出 `son.tools.mcp`

### `src/son/tools/file_ops/` — 文件读写与精准补丁域
> 规划作用：提供工作区安全边界内的文件浏览、正则搜索与可回滚手术式补丁，支撑代码/数据脚本维护。

- `src/son/tools/file_ops/__init__.py`：文件操作子包导出
- `src/son/tools/file_ops/paths.py`：工作区路径规范化越界检查、二进制文件嗅探与会话级 `ReadTracker`
- `src/son/tools/file_ops/fuzzy_match.py`：三层模糊文本匹配器（精确 / 去尾空白 / 缩进归一化），提高补丁命中率
- `src/son/tools/file_ops/patch.py`：手术式文件补丁（`apply_patch`：联动 `CheckpointManager` 写前快照、`FileSafetyGuard` 与 `ast`/`json`/`yaml` 语法检查）
- `src/son/tools/file_ops/search.py`：带行号分页文件读取（`read_file_lines`）与结构化正则/Glob 检索（`search_files_structured`）
- `src/son/tools/file_ops/tool.py`：注册 `read_file`、`write_file`、`patch_file`、`search_files` 工具

### `src/son/tools/terminal/` — 终端执行与后台进程域
> 规划作用：封装受后端隔离的命令执行、敏感环境变量清洗、危险命令拦截与后台长进程生命周期管理。

- `src/son/tools/terminal/__init__.py`：终端子包导出
- `src/son/tools/terminal/guards.py`：子进程敏感环境变量脱敏清洗与高危命令拦截守卫
- `src/son/tools/terminal/process_registry.py`：受管后台进程注册表（`ProcessRegistry`：环形日志缓冲、stdin 写入、wait、终止与退出清理）
- `src/son/tools/terminal/tool.py`：注册 `shell_exec` 与 `process_manage` 工具

### `src/son/tools/code_exec/` — 受隔离代码执行域
> 规划作用：提供有界 Python 脚本执行内核，面向训练数据批清洗、统计核验与结构化分析任务。

- `src/son/tools/code_exec/__init__.py`：代码执行子包导出
- `src/son/tools/code_exec/kernel.py`：受隔离 Python 执行内核（`SandboxedCodeKernel`）
- `src/son/tools/code_exec/tool.py`：注册 `execute_code` 工具

### `src/son/tools/mcp/` — 受治理 MCP 客户端域
> 规划作用：原生对接外部/本地 MCP Server（RAG、搜索、未来网安工具），内置供应链防投毒与防篡改治理。

- `src/son/tools/mcp/__init__.py`：MCP 子包导出
- `src/son/tools/mcp/models.py`：MCP 工具定义、服务记录与异常数据模型（`MCPToolDefinition`、`MCPServerRecord`、`MCPError`）
- `src/son/tools/mcp/policy.py`：MCP 安全治理策略——ATK-04 工具描述投毒扫描（`scan_mcp_tool_docstring`）与 ATK-05 Schema SHA-256 持久化锁（`MCPSchemaLockStore`）
- `src/son/tools/mcp/transport.py`：三种 MCP 传输层实现（`InProcessMCPTransport`、`HTTPMCPTransport` 含回环绕过代理、`StdioMCPTransport`）
- `src/son/tools/mcp/manager.py`：`MCPClient`、`MCPManager` 与受治理注册逻辑（`register_mcp_tools`、运行时 rug-pull 复核）
- `src/son/tools/mcp/tool.py`：注册 `mcp_status` 工具查看已挂载 MCP 服务与锁定状态

### `src/son/tools/connectors/` — 外部连接器与目录生命周期域
> 规划作用：提供外部托管应用连接器、本地 MCP 连接与插件/Skill 目录的统一状态机治理、网关桥接与数据使用策略控制。

- `src/son/tools/connectors/__init__.py`：连接器边界门面（PEP 562 `__getattr__` 懒加载，避免冷启动开销）
- `src/son/tools/connectors/contract.py`：连接器生命周期状态机契约（状态枚举、执行者权限与合法迁移校验）
- `src/son/tools/connectors/operation.py`：有状态连接操作对象（`ConnectionOperation`），强制状态迁移与终态结算
- `src/son/tools/connectors/targets.py`：目标规范化与动作合法性校验（区分托管连接器与本地 MCP 服务）
- `src/son/tools/connectors/live.py`：会话级活跃操作注册表（追踪超时截止、跳过与重试）
- `src/son/tools/connectors/managed.py`：托管应用连接器生命周期动作（`status`/`display`/`connect`/`reconnect`/`rename`）
- `src/son/tools/connectors/mcp.py`：本地 MCP 连接器启用与授权动作（`enable`/`authorize`）
- `src/son/tools/connectors/dispatch.py`：连接器工具分发器（强制 `DataUsePolicy` 检查与批量执行）
- `src/son/tools/connectors/catalog.py`：插件/Skill 目录注册表（供 `manage_catalog` 搜索与安装）
- `src/son/tools/connectors/catalog_tool.py`：目录生命周期工具逻辑（`search`/`status`/`install`/`enable`，由 `ConnectionOperation` 驱动）
- `src/son/tools/connectors/tool.py`：注册 `manage_connections` 与 `manage_catalog` 工具
- `src/son/tools/connectors/gateway/__init__.py`：连接器网关客户端子包导出
- `src/son/tools/connectors/gateway/names.py`：连接器工具命名规则与批处理哨兵常量
- `src/son/tools/connectors/gateway/config.py`：连接器网关可用性判断与访客身份配置
- `src/son/tools/connectors/gateway/client.py`：托管应用连接器网关的 HTTP 与内存客户端
- `src/son/tools/connectors/gateway/bridge.py`：将 `ConnectorGatewayClient` 的搜索/描述能力桥接到 `DeferredToolCatalog`
- `src/son/tools/connectors/portal/__init__.py`：Portal 策略与缓存子包导出
- `src/son/tools/connectors/portal/policy.py`：连接器载荷数据使用策略执行（`DataUsePolicy`，如 `no_training` 拦截）
- `src/son/tools/connectors/portal/tools_cache.py`：`<SON_HOME>/cache` 下的 Portal 工具定义 TTL 缓存

### `src/son/tools/memory/`、`skills/`、`workflow/` — 记忆、技能治理与工作流域
> 规划作用：把双区记忆读写、Skill 安全治理与交互工作流封装为标准工具，受 `enabled_toolsets` 与安全规则约束。

- `src/son/tools/memory/__init__.py`：记忆工具子包导出
- `src/son/tools/memory/tool.py`：注册 `memory_manage`、`clinical_facts_propose`、`session_search`
- `src/son/tools/skills/__init__.py`：Skill 治理与工具子包导出
- `src/son/tools/skills/guard.py`：Skill Markdown 与内嵌 Python 代码块的 AST 与危险模式静态审计
- `src/son/tools/skills/linter.py`：Skill 元数据与格式规范检查器
- `src/son/tools/skills/hub.py`：Skill 来源完整性锁（`SkillProvenanceLock`）与本地审计仓库
- `src/son/tools/skills/tool.py`：注册 `skills_list`、`skill_view`、`skill_manage` 工具
- `src/son/tools/workflow/__init__.py`：工作流工具子包导出
- `src/son/tools/workflow/todo.py`：会话级任务清单存储（`TodoStore`）
- `src/son/tools/workflow/clarify.py`：结构化追问澄清辅助工具
- `src/son/tools/workflow/vision.py`：本地图像校验与视觉分析辅助逻辑
- `src/son/tools/workflow/tool.py`：注册 `todo_manage`、`clarify`、`vision_analyze` 工具

---

## 6. `src/son/backends/` — 多执行后端隔离层

> 规划作用：通过统一抽象与表驱动注册表支撑本地脚本洗数据、Docker 隔离沙箱（含未来网安执行）及 Modal/Daytona/SSH 远程算力执行。

- `src/son/backends/__init__.py`：表驱动后端注册表（`BACKEND_REGISTRY`、`create_backend`）
- `src/son/backends/base.py`：抽象基类 `ExecutionBackend` 与标准化执行结果 `ExecResult`
- `src/son/backends/local.py`：本机子进程执行后端（`LocalBackend`）
- `src/son/backends/docker.py`：Docker 容器隔离执行后端（`DockerBackend`，支持断网与内存限额）
- `src/son/backends/modal.py`：Modal 云沙箱执行后端（`ModalBackend`）
- `src/son/backends/daytona.py`：Daytona 云工作区执行后端（`DaytonaBackend`）
- `src/son/backends/ssh.py`：SSH 远程主机执行后端（`SSHBackend`）

---

## 7. `src/son/{gateway,browser,speech,cron}/` — 伴侣边缘能力包

> 规划作用：支撑个人医疗伴侣日常触达（多平台 IM、网页检索浏览、语音交互、用药/复诊定时提醒），后续按 Route A Track 2–3 持续深化。

### `src/son/gateway/` — IM 多平台网关
- `src/son/gateway/__init__.py`：IM 网关子包导出
- `src/son/gateway/base.py`：网关消息契约、两阶段并发忙守卫（`SessionTurnGuard`）与内联控制指令旁路（`/stop`/`/approve` 等）
- `src/son/gateway/router.py`：`GatewayRouter` 串联平台适配器、`HookBus` 入站守卫、内联控制与 `AgentCore`
- `src/son/gateway/adapters.py`：5 个轻量 IM 平台适配器（Telegram、Discord、Slack、WeChat、Feishu）

### `src/son/browser/` — CDP / Camofox 浏览器自动化
- `src/son/browser/__init__.py`：浏览器子包导出
- `src/son/browser/cdp.py`：Chromium / Camofox CDP 会话管理器（页面发现与动作分发）
- `src/son/browser/tool.py`：注册 `browser_action` 工具（恒为 `untrusted_output=True`）

### `src/son/speech/` — TTS / STT 语音交互（含共享底座与 `synthesis/`、`transcription/`、`voice/` 三域）
- `src/son/speech/__init__.py`：语音总包导出
- `src/son/speech/base.py`：抽象语音合成（`TTSProvider`/`StreamingTTSProvider`）、转写（`STTProvider`/`StreamingSTTSession`）契约与异常/信封模型
- `src/son/speech/container.py`：魔数音频容器嗅探与错标扩展名修复（OGG/WAV/MP3/AAC/M4A/FLAC/WebM/CAF）
- `src/son/speech/command_runner.py`：跨平台命令模板引号上下文转义、环境白名单与超时进程树查杀执行器
- `src/son/speech/transcript_guard.py`：Whisper 静音幻觉过滤、全句停止口令匹配与滑窗 TTS 回声自捕获守卫
- `src/son/speech/providers.py`：TTS/STT 提供方构建工厂与向后兼容别名导出
- `src/son/speech/tool.py`：注册 `tts_speak`、`stt_transcribe` 与 `speech_status` 工具（`data_synth` 模式禁用）
- `src/son/speech/synthesis/__init__.py`：TTS 合成子包导出
- `src/son/speech/synthesis/text_normalize.py`：Markdown 剥离、医学/物理单位符号口语化与标识符剪除（`prepare_spoken_text`）
- `src/son/speech/synthesis/delivery.py`：长文本按句/词安全切分、PCM 封 WAV、`ffmpeg` 拼接转码与 IM 平台交付规格
- `src/son/speech/synthesis/streaming.py`：流式增量断句（`<think>` 剥离）、int16 PCM 对齐、打断锁存与异步扬声器管线
- `src/son/speech/synthesis/lifecycle.py`：本地 TTS 引擎引用计数预热与 keep-warm 定时器释放租约（`TTSLeaseManager`）
- `src/son/speech/synthesis/openai_compat.py`：OpenAI 兼容 `/audio/speech` 客户端（回环绕过代理、长文本分片、format 自动降级）
- `src/son/speech/synthesis/local.py`：本地 Piper（CLI/Python 缓存）与用户 Shell 模板 TTS 提供方（支持 `warm`/`release` 钩子）
- `src/son/speech/transcription/__init__.py`：STT 转写子包导出
- `src/son/speech/transcription/audio.py`：录音文件校验、`ffprobe` 时长探测、`ffmpeg` 重采样转码与 CAF 预处理
- `src/son/speech/transcription/chunking.py`：供应商上传字节/时长上限检查与基于静音中点的长音频分段拼接
- `src/son/speech/transcription/openai_compat.py`：OpenAI 兼容 `/audio/transcriptions` 客户端（MIME 嗅探、自动切片与回环直连）
- `src/son/speech/transcription/local.py`：本地 Whisper（`faster-whisper` CUDA→CPU 自动降级与闲置卸载 / CLI）及 Shell 命令 STT
- `src/son/speech/transcription/streaming.py`：有状态 s16le PCM 重采样（`PCMResampler`）与工作线程级 OpenAI Realtime 流式转写会话
- `src/son/speech/transcription/transcriber.py`：统一 STT 编排入口（前置钩子、提供方调度与幻觉过滤 `SpeechTranscriber`）
- `src/son/speech/voice/__init__.py`：语音交互子包导出
- `src/son/speech/voice/vad.py`：纯 Python int16 RMS 能量计算与带 pre-roll/静音悬停的状态机 VAD（`VoiceActivityDetector`）
- `src/son/speech/voice/session.py`：伴侣模式语音对话循环（`VoiceChatSession`：串联 VAD、幻觉/回声/停止守卫、`AgentCore` 与 TTS）

### `src/son/cron/` — 定时任务与用药提醒
- `src/son/cron/__init__.py`：Cron 子包导出
- `src/son/cron/schedule.py`：纯 Python 5 字段 Cron 表达式解析与时间点匹配器
- `src/son/cron/scheduler.py`：定时任务持久化存储与调度器（`CronJobStore`、`CronScheduler`）
- `src/son/cron/tool.py`：注册 `cron_manage` 工具

---

## 8. `mcp_servers/` — 本地知识检索与外部搜索 MCP 服务

> 规划作用：以标准 MCP 进程形态向 `AgentCore` 暴露医学 RAG、LightRAG 知识图谱检索与受控缓存网页搜索，不污染核心依赖。

- `mcp_servers/__init__.py`：本地 MCP 服务端包标记
- `mcp_servers/protocol.py`：零额外依赖 JSON-RPC 2.0 MCP 服务端基座（`MCPServer`、`MCPTool`，支持 stdio 与进程内调用）
- `mcp_servers/clinical_rag/__init__.py`：持久化临床混合 RAG 子包导出
- `mcp_servers/clinical_rag/chunker.py`：医学语料切分与多格式导入（`.jsonl`/`.json`/`.md`/`.txt`）及中英医学分词
- `mcp_servers/clinical_rag/clients.py`：OpenAI 兼容 `/embeddings` 客户端与 Cohere/Jina/BGE `/rerank` 客户端（回环自动绕过代理）
- `mcp_servers/clinical_rag/store.py`：SQLite 持久化语料/float32 向量库（`PersistentClinicalStore`）与 BM25+Dense+RRF+Rerank 混合检索器（`HybridClinicalRetriever`）
- `mcp_servers/clinical_rag_server.py`：`clinical-rag-mcp` 服务入口（暴露 `clinical_rag_search`/`clinical_rag_get_chunk`/`clinical_rag_stats`，空库诚实返回空结果）
- `mcp_servers/lightrag_mcp_server.py`：`lightrag-mcp` 桥接服务入口（对接本地 LightRAG `:9621`，暴露 `lightrag_query_data`/`lightrag_query`/`lightrag_health`）
- `mcp_servers/web_search_server.py`：`web-search-mcp` 服务入口（SQLite TTL 查询/网页缓存、SearXNG/Tavily/Brave/DDG 多源回退、令牌桶限流与网页抓取 `web_fetch_page`）

---

## 9. `pipelines/` — 闭环训练数据合成与清洗导出流水线

> 规划作用：驱动“初诊问询 → RAG/搜索检索 → 缺口核查 → 二次追问确认 → 引用收敛”5 阶段医疗闭环数据合成、断点续跑与 4 层质检导出（SFT/GRPO JSONL）。

- `pipelines/__init__.py`：数据合成流水线包标记
- `pipelines/dataset.py`：临床病例集加载器（兼容原生与 `MedCaseReasoning` 格式）、去重与分片
- `pipelines/patient_simulator.py`：信息遮蔽患者模拟器（首轮仅吐主诉/人口学信息、按问揭露细节、防 Ground Truth 泄露与揭露账本）
- `pipelines/run_closed_loop.py`：5 阶段双端闭环运行器（Runner 边界注入 `ephemeral_case_home`、收窄 `_SYNTH_TOOLSETS` 与禁用外接记忆/Skill 写入；并发批跑、断点续跑 `CheckpointLedger`、成本上限与 CLI）
- `pipelines/export_trajectories.py`：4 层轨迹硬过滤（闭环结构/工具合规/格式去噪/结果一致性）、`chunk_id` 引用忠实度核验、4 维 `ClinicalJudge` 打分与 PHI/密钥脱敏导出

---

## 10. `tests/` — 行为契约与端到端闭环测试集

> 规划作用：按模块镜像验证所有架构不变量、安全边界（ATK-04/05/06）、异常恢复与闭环流水线，全部在隔离临时目录运行。

- `tests/test_core_and_state.py`：验证 `SonConfig`、Profile 路径隔离、`StateStore`+FTS5+审计链、`HookBus` 与 `AgentCore` 基础闭环
- `tests/test_mode_and_memory.py`：验证临时病例目录/受限工具集隔离与双区记忆 ATK-06 防投毒及 HITL 审批流
- `tests/test_agent_subsystems.py`：验证预算/截止时间、Prompt 缓存偏移、两阶段压缩、工具循环护栏、脱敏、快照与验真门禁
- `tests/test_agent_recovery_and_subagents.py`：验证错误分级、溢出压缩与凭据轮换恢复、SSE 流式解析、辅助 LLM、子 Agent 与语音路由
- `tests/test_tools_domains.py`：验证 `file_ops`、`terminal`、`code_exec`、`mcp`（ATK-04/05）、`skills`（AST 审计/来源锁）、`workflow` 与 `deferral`
- `tests/test_tools_connectors.py`：验证 `tools/connectors` 状态机契约、操作结算、网关桥接、Portal 策略/缓存与目录工具
- `tests/test_backends_and_mcp.py`：验证 5 种执行后端与进程内/真实 stdio 子进程 MCP 客户端
- `tests/test_edges.py`：验证 IM 网关守卫/路由/适配器、CDP 浏览器、TTS/STT 语音与 Cron 调度
- `tests/test_closed_loop_pipeline.py`：验证临床 RAG、缓存搜索、患者信息遮蔽、单病例闭环运行与轨迹导出
- `tests/test_production_synthesis.py`：验证 Track 1 持久化混合 RAG、多源搜索限流、MedCase 加载、并发断点续跑与引用忠实度导出
- `tests/test_lightrag_mcp.py`：验证回环代理绕过（`trust_env_for_url`）与 `lightrag-mcp` 桥接服务端工具契约及 ATK-04 扫描
- `tests/test_memory_architecture.py`：验证 `SoftMemoryStore`（`§`/锁/漂移/宽容匹配）、临床账本防篡改、`MemoryManager` 生命周期/熔断/脱敏、`LightRAGMemoryProvider` 与压缩前 fail-closed 检查点
- `tests/test_review_fixes.py`：验证 `StateStore` 多线程并发与哈希链、`tools.include` 交集约束、单轮 taint 重置、流式 usage/错误分类、复读重试、`require_approval=False`、`HookBus` 异常隔离与 `delegate_task` 默认暴露
- `tests/test_speech_architecture.py`：验证语音全链路契约（容器嗅探、命令模板安全执行、幻觉/回声/停止守卫、口语规范化、流式分句、租约、`faster-whisper` 降级、实时重采样、VAD 与 `VoiceChatSession`）
