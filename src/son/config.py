"""Typed declarative configuration models for SCP-079 / son."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

RuntimeMode = Literal["companion", "data_synth"]


class FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")


class RuntimeConfig(FrozenModel):
    mode: RuntimeMode = "companion"
    profile: str = "default"
    max_iterations: int = Field(default=16, ge=1, le=200)
    compact_threshold_messages: int = Field(default=40, ge=6)


class LLMConfig(FrozenModel):
    base_url: str = "https://api.openai.com/v1"
    api_key_env: str = "OPENAI_API_KEY"
    api_key: str | None = None
    model: str = "gpt-4o-mini"
    timeout_seconds: float = Field(default=60.0, gt=0)
    max_retries: int = Field(default=2, ge=0, le=10)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)

    def resolve_api_key(self) -> str:
        if self.api_key:
            return self.api_key
        return os.environ.get(self.api_key_env, "")


class MemoryConfig(FrozenModel):
    soft_char_limit: int = Field(default=4000, ge=200)
    user_char_limit: int = Field(default=2000, ge=200)
    require_clinical_approval: bool = True
    taint_guard: bool = True
    redirect_clinical_from_soft: bool = True
    provider: str = "builtin"  # builtin | lightrag | custom
    provider_url: str = "http://127.0.0.1:9621"
    provider_api_key_env: str = "LIGHTRAG_API_KEY"
    prefetch_enabled: bool = True
    prefetch_timeout_seconds: float = Field(default=6.0, gt=0)
    sync_enabled: bool = True
    pre_compress_checkpoint: bool = True
    strict_pre_compress: bool = False


class SkillsConfig(FrozenModel):
    allow_self_evolution: bool = True
    curator_enabled: bool = True


class ToolsConfig(FrozenModel):
    enabled_toolsets: tuple[str, ...] = ("medical_loop", "companion")
    include: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()


class LocalBackendConfig(FrozenModel):
    timeout_seconds: int = Field(default=60, ge=1)


class DockerBackendConfig(FrozenModel):
    image: str = "python:3.11-slim"
    network_enabled: bool = False
    memory_limit: str = "512m"
    volumes: tuple[str, ...] = ()


class ModalBackendConfig(FrozenModel):
    app_name: str = "son-sandbox"
    token_id_env: str = "MODAL_TOKEN_ID"
    token_secret_env: str = "MODAL_TOKEN_SECRET"


class DaytonaBackendConfig(FrozenModel):
    api_url: str = "https://app.daytona.io/api"
    target: str = "default"
    api_key_env: str = "DAYTONA_API_KEY"


class SSHBackendConfig(FrozenModel):
    host: str = ""
    user: str = ""
    port: int = Field(default=22, ge=1, le=65535)
    key_path_env: str = "SSH_KEY_PATH"
    strict_host_key_checking: str = "accept-new"


class BackendsConfig(FrozenModel):
    default: Literal["local", "docker", "modal", "daytona", "ssh"] = "local"
    local: LocalBackendConfig = Field(default_factory=LocalBackendConfig)
    docker: DockerBackendConfig = Field(default_factory=DockerBackendConfig)
    modal: ModalBackendConfig = Field(default_factory=ModalBackendConfig)
    daytona: DaytonaBackendConfig = Field(default_factory=DaytonaBackendConfig)
    ssh: SSHBackendConfig = Field(default_factory=SSHBackendConfig)


class MCPServerConfig(FrozenModel):
    transport: Literal["stdio", "http"] = "stdio"
    command: tuple[str, ...] = ()
    url: str = ""
    include: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()
    enabled: bool = True
    env: dict[str, str] = Field(default_factory=dict)


class GatewayPlatformConfig(FrozenModel):
    token_env: str = ""
    app_id: str = ""
    secret_env: str = ""
    api_base: str = ""


class GatewayConfig(FrozenModel):
    enabled: bool = False
    telegram: GatewayPlatformConfig = Field(
        default_factory=lambda: GatewayPlatformConfig(token_env="TELEGRAM_BOT_TOKEN")
    )
    discord: GatewayPlatformConfig = Field(
        default_factory=lambda: GatewayPlatformConfig(token_env="DISCORD_BOT_TOKEN")
    )
    slack: GatewayPlatformConfig = Field(
        default_factory=lambda: GatewayPlatformConfig(token_env="SLACK_BOT_TOKEN")
    )
    wechat: GatewayPlatformConfig = Field(
        default_factory=lambda: GatewayPlatformConfig(secret_env="WECHAT_APP_SECRET")
    )
    feishu: GatewayPlatformConfig = Field(
        default_factory=lambda: GatewayPlatformConfig(secret_env="FEISHU_APP_SECRET")
    )


class BrowserConfig(FrozenModel):
    engine: Literal["chromium", "camofox"] = "chromium"
    cdp_url: str = "http://127.0.0.1:9222"
    headless: bool = True
    executable_path: str = ""


class TTSConfig(FrozenModel):
    provider: Literal["openai_compat", "piper", "command"] = "openai_compat"
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o-mini-tts"
    voice: str = "alloy"
    api_key_env: str = "OPENAI_API_KEY"
    response_format: str = "mp3"
    speed: float = Field(default=1.0, ge=0.25, le=4.0)
    max_text_length: int | None = Field(default=None, ge=1)
    normalize_markdown: bool = True
    streaming: bool = False
    stream_min_len: int = Field(default=12, ge=1)
    keep_warm_seconds: float = Field(default=60.0, ge=0.0)
    binary: str = "piper"
    model_path: str = ""
    command_template: str = ""


class STTConfig(FrozenModel):
    provider: Literal["openai_compat", "whisper", "command"] = "openai_compat"
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o-mini-transcribe"
    api_key_env: str = "OPENAI_API_KEY"
    streaming: bool = False
    streaming_model: str = "gpt-4o-mini-transcribe"
    filter_hallucinations: bool = True
    max_upload_bytes: int = Field(default=25 * 1024 * 1024, ge=1024)
    binary: str = "whisper"
    local_backend: Literal["auto", "faster_whisper", "cli"] = "auto"
    local_model: str = "base"
    device: str = "auto"
    compute_type: str = "default"
    idle_unload_seconds: float = Field(default=0.0, ge=0.0)
    command_template: str = ""


class VoiceModeConfig(FrozenModel):
    stop_phrases: tuple[str, ...] = ("stop", "停止", "退出语音")
    echo_similarity_threshold: float = Field(default=0.6, ge=0.0, le=1.0)
    vad_rms_threshold: float = Field(default=300.0, ge=1.0)
    vad_silence_seconds: float = Field(default=1.2, gt=0.0)


class SpeechConfig(FrozenModel):
    tts: TTSConfig = Field(default_factory=TTSConfig)
    stt: STTConfig = Field(default_factory=STTConfig)
    voice: VoiceModeConfig = Field(default_factory=VoiceModeConfig)


class CronConfig(FrozenModel):
    enabled: bool = True
    tick_seconds: int = Field(default=30, ge=1)


class SecurityHooksConfig(FrozenModel):
    enabled: bool = True
    providers: tuple[str, ...] = ()


class SonConfig(FrozenModel):
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    skills: SkillsConfig = Field(default_factory=SkillsConfig)
    tools: ToolsConfig = Field(default_factory=ToolsConfig)
    backends: BackendsConfig = Field(default_factory=BackendsConfig)
    mcp_servers: dict[str, MCPServerConfig] = Field(default_factory=dict)
    gateway: GatewayConfig = Field(default_factory=GatewayConfig)
    browser: BrowserConfig = Field(default_factory=BrowserConfig)
    speech: SpeechConfig = Field(default_factory=SpeechConfig)
    cron: CronConfig = Field(default_factory=CronConfig)
    security_hooks: SecurityHooksConfig = Field(default_factory=SecurityHooksConfig)

    def with_mode(self, mode: RuntimeMode) -> SonConfig:
        return self.model_copy(
            update={"runtime": self.runtime.model_copy(update={"mode": mode})}
        )


def load_config(
    path: str | Path | None = None,
    *,
    mode_override: RuntimeMode | None = None,
    overrides: dict[str, Any] | None = None,
) -> SonConfig:
    """Load YAML config into validated ``SonConfig`` with optional mode override."""
    raw: dict[str, Any] = {}
    if path is not None:
        cfg_path = Path(path).expanduser()
        if not cfg_path.exists():
            raise FileNotFoundError(f"Config file not found: {cfg_path}")
        loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if loaded is not None:
            if not isinstance(loaded, dict):
                raise ValueError(f"Config root must be a mapping, got {type(loaded).__name__}")
            raw = loaded
    if overrides:
        raw = {**raw, **overrides}
    cfg = SonConfig.model_validate(raw)
    if mode_override is not None:
        cfg = cfg.with_mode(mode_override)
    return cfg
