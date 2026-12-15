"""MCP transports (in-process, HTTP JSON-RPC 2.0, and stdio subprocess)."""

from __future__ import annotations

import json
import os
import subprocess
from abc import ABC, abstractmethod
from typing import Any, Callable

import httpx

from son.llm import trust_env_for_url
from son.tools.mcp.models import MCPError


class MCPTransport(ABC):
    @abstractmethod
    def request(self, payload: dict[str, Any]) -> dict[str, Any]:
        ...

    def notify(self, payload: dict[str, Any]) -> None:
        del payload

    def close(self) -> None:
        pass


class InProcessMCPTransport(MCPTransport):
    """Zero-overhead in-process transport calling a local JSON-RPC handler."""

    def __init__(self, handler: Callable[[dict[str, Any]], dict[str, Any] | None]) -> None:
        self._handler = handler

    def request(self, payload: dict[str, Any]) -> dict[str, Any]:
        resp = self._handler(payload)
        if resp is None:
            raise MCPError("In-process MCP handler returned None for a JSON-RPC request")
        return resp

    def notify(self, payload: dict[str, Any]) -> None:
        self._handler(payload)


class HTTPMCPTransport(MCPTransport):
    """HTTP JSON-RPC 2.0 MCP transport over httpx."""

    def __init__(
        self,
        url: str,
        *,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.url = url
        self._client = httpx.Client(
            timeout=timeout,
            transport=transport,
            trust_env=trust_env_for_url(url),
        )

    def request(self, payload: dict[str, Any]) -> dict[str, Any]:
        resp = self._client.post(self.url, json=payload)
        resp.raise_for_status()
        return resp.json()

    def close(self) -> None:
        self._client.close()


class StdioMCPTransport(MCPTransport):
    """Line-delimited JSON-RPC 2.0 stdio subprocess transport."""

    def __init__(
        self,
        command: list[str] | tuple[str, ...],
        *,
        env: dict[str, str] | None = None,
        cwd: str | None = None,
    ) -> None:
        merged_env = os.environ.copy()
        if env:
            merged_env.update(env)
        self._proc = subprocess.Popen(
            list(command),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=merged_env,
            cwd=cwd,
        )

    def _write_line(self, payload: dict[str, Any]) -> None:
        if self._proc.stdin is None:
            raise MCPError("MCP subprocess stdin closed")
        self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self._proc.stdin.flush()

    def request(self, payload: dict[str, Any]) -> dict[str, Any]:
        self._write_line(payload)
        if self._proc.stdout is None:
            raise MCPError("MCP subprocess stdout closed")
        line = self._proc.stdout.readline()
        if not line:
            stderr = self._proc.stderr.read() if self._proc.stderr else ""
            raise MCPError(f"MCP server closed stdout unexpectedly: {stderr[:300]}")
        return json.loads(line)

    def notify(self, payload: dict[str, Any]) -> None:
        self._write_line(payload)

    def close(self) -> None:
        try:
            if self._proc.stdin and not self._proc.stdin.closed:
                self._proc.stdin.close()
        finally:
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait(timeout=2.0)
