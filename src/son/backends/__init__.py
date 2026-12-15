"""Table-driven execution backend registry (local, docker, modal, daytona, ssh)."""

from __future__ import annotations

from typing import Any

from son.backends.base import ExecResult, ExecutionBackend
from son.backends.daytona import DaytonaBackend
from son.backends.docker import DockerBackend
from son.backends.local import LocalBackend
from son.backends.modal import ModalBackend
from son.backends.ssh import SSHBackend
from son.config import BackendsConfig

BACKEND_REGISTRY: dict[str, tuple[type[ExecutionBackend], str]] = {
    "local": (LocalBackend, "local"),
    "docker": (DockerBackend, "docker"),
    "modal": (ModalBackend, "modal"),
    "daytona": (DaytonaBackend, "daytona"),
    "ssh": (SSHBackend, "ssh"),
}


def create_backend(name: str | None = None, config: BackendsConfig | None = None) -> ExecutionBackend:
    cfg = config or BackendsConfig()
    key = (name or cfg.default).strip().lower()
    entry = BACKEND_REGISTRY.get(key)
    if entry is None:
        supported = ", ".join(sorted(BACKEND_REGISTRY))
        raise ValueError(f"Unknown backend {key!r}; supported: {supported}")
    cls, attr = entry
    sub_cfg: Any = getattr(cfg, attr)
    return cls(sub_cfg)


__all__ = [
    "BACKEND_REGISTRY",
    "ExecResult",
    "ExecutionBackend",
    "LocalBackend",
    "DockerBackend",
    "ModalBackend",
    "DaytonaBackend",
    "SSHBackend",
    "create_backend",
]
