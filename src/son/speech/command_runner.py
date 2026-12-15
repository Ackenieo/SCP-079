"""Quote-aware command rendering and process-tree-safe shell runner for speech backends."""

from __future__ import annotations

import os
import shlex
import signal
import subprocess
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from son.speech.base import CommandProviderError

_WINDOWS_CMD_UNSAFE_CHARS = frozenset('&|^<>%!"\r\n')
_BASELINE_ENV_KEYS = (
    "PATH",
    "SYSTEMROOT",
    "COMSPEC",
    "TEMP",
    "TMP",
    "HOME",
    "USERPROFILE",
    "APPDATA",
    "LOCALAPPDATA",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "PYTHONIOENCODING",
)


@dataclass(frozen=True)
class CommandResult:
    command: str
    returncode: int
    stdout: str
    stderr: str


def shell_quote_context(template: str, position: int) -> str | None:
    """Return active shell quote char (``'`` or ``\"``) before *position*, or ``None``."""
    quote: str | None = None
    escaped = False
    i = 0
    limit = max(0, min(position, len(template)))
    while i < limit:
        ch = template[i]
        if quote == "'":
            if ch == "'":
                quote = None
        elif quote == '"':
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                quote = None
        elif ch in ("'", '"'):
            quote = ch
        elif ch == "\\":
            i += 1
        i += 1
    return quote


def quote_placeholder_value(
    value: str,
    quote_ctx: str | None,
    *,
    os_name: str | None = None,
) -> str:
    """Safely quote *value* for *quote_ctx* on POSIX or Windows ``cmd /c``."""
    windows = (os_name or os.name) == "nt"
    if windows:
        bad = _WINDOWS_CMD_UNSAFE_CHARS.intersection(value)
        if bad:
            joined = "".join(sorted(bad))
            raise CommandProviderError(
                f"Placeholder contains characters cmd.exe cannot quote safely: {joined!r}"
            )
    if quote_ctx == "'":
        return value.replace("'", r"'\''")
    if quote_ctx == '"':
        if windows:
            trailing = len(value) - len(value.rstrip("\\"))
            return value + ("\\" * trailing)
        return (
            value.replace("\\", "\\\\")
            .replace('"', r'\"')
            .replace("$", r"\$")
            .replace("`", r"\`")
        )
    if windows:
        return subprocess.list2cmdline([value])
    return shlex.quote(value)


def render_command_template(
    template: str,
    variables: Mapping[str, str],
    *,
    os_name: str | None = None,
) -> str:
    """Render ``{placeholder}`` tokens safely, preserving ``{{``/``}}`` and ``\\{name}``."""
    if not template or not template.strip():
        raise CommandProviderError("Command template must not be empty")
    out: list[str] = []
    i = 0
    length = len(template)
    while i < length:
        ch = template[i]
        if ch == "\\" and i + 1 < length and template[i + 1] in ("{", "}"):
            if template[i + 1] == "{":
                end = template.find("}", i + 2)
                if end != -1 and "{" not in template[i + 2 : end]:
                    out.append("{" + template[i + 2 : end] + "}")
                    i = end + 1
                    continue
            out.append(template[i + 1])
            i += 2
            continue
        if ch == "{":
            if i + 1 < length and template[i + 1] == "{":
                out.append("{")
                i += 2
                continue
            end = template.find("}", i + 1)
            if end == -1:
                raise CommandProviderError("Unclosed '{' in command template")
            key = template[i + 1 : end]
            if not key or any(c.isspace() for c in key):
                raise CommandProviderError(f"Invalid placeholder syntax {{{key}}} in command template")
            if key not in variables:
                raise CommandProviderError(f"Unknown command template placeholder: {{{key}}}")
            ctx = shell_quote_context(template, i)
            out.append(quote_placeholder_value(str(variables[key]), ctx, os_name=os_name))
            i = end + 1
            continue
        if ch == "}":
            if i + 1 < length and template[i + 1] == "}":
                out.append("}")
                i += 2
                continue
            raise CommandProviderError("Unmatched '}' in command template")
        out.append(ch)
        i += 1
    return "".join(out)


def filter_command_env(
    extra_env: Mapping[str, str] | None = None,
    *,
    passthrough_keys: Iterable[str] = (),
) -> dict[str, str]:
    """Build a minimal subprocess environment keeping baseline OS keys plus allowlisted ones."""
    env: dict[str, str] = {}
    for key in _BASELINE_ENV_KEYS:
        val = os.environ.get(key)
        if val is not None:
            env[key] = val
    for key in passthrough_keys:
        val = os.environ.get(key)
        if val is not None:
            env[key] = val
    if extra_env:
        for key, val in extra_env.items():
            env[str(key)] = str(val)
    return env


def terminate_process_tree(proc: subprocess.Popen[Any]) -> None:
    """Terminate *proc* and any spawned child processes cleanly across Windows/POSIX."""
    if proc.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                capture_output=True,
                timeout=5,
                check=False,
            )
        except Exception:
            pass
        if proc.poll() is None:
            try:
                proc.kill()
            except Exception:
                pass
        return

    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGTERM)
        proc.wait(timeout=2)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


def run_command_provider(
    command: str,
    *,
    stdin_text: str | None = None,
    timeout: float = 60.0,
    cwd: str | Path | None = None,
    env: Mapping[str, str] | None = None,
) -> CommandResult:
    """Run rendered shell command inside an isolated process group with timeout tree kill."""
    popen_kwargs: dict[str, Any] = {
        "shell": True,
        "stdin": subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "cwd": str(cwd) if cwd else None,
        "env": dict(env) if env is not None else filter_command_env(),
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        popen_kwargs["start_new_session"] = True

    proc = subprocess.Popen(command, **popen_kwargs)
    try:
        stdout, stderr = proc.communicate(input=stdin_text, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        terminate_process_tree(proc)
        try:
            proc.communicate(timeout=2)
        except Exception:
            pass
        raise CommandProviderError(f"Command provider timed out after {timeout:.1f}s") from exc

    if proc.returncode != 0:
        detail = (stderr or stdout or "").strip()
        if len(detail) > 400:
            detail = detail[-400:]
        raise CommandProviderError(
            f"Command provider exited with code {proc.returncode}: {detail}"
        )

    return CommandResult(
        command=command,
        returncode=int(proc.returncode),
        stdout=stdout or "",
        stderr=stderr or "",
    )
