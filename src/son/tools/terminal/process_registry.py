"""Managed background process registry with ring-buffered logs and stdin control."""

from __future__ import annotations

import subprocess
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from son.tools.output_limits import strip_ansi
from son.tools.terminal.guards import check_terminal_command, scrub_child_env


@dataclass
class ManagedProcess:
    process_id: str
    command: str
    proc: subprocess.Popen[str]
    started_at: float
    lines: deque[str] = field(default_factory=lambda: deque(maxlen=2000))
    lock: threading.Lock = field(default_factory=threading.Lock)
    reader_thread: threading.Thread | None = None

    @property
    def running(self) -> bool:
        return self.proc.poll() is None

    @property
    def exit_code(self) -> int | None:
        return self.proc.poll()


class ProcessRegistry:
    """Spawns, monitors, writes stdin to, and cleans up background processes."""

    def __init__(self) -> None:
        self._procs: dict[str, ManagedProcess] = {}
        self._lock = threading.Lock()

    def start(
        self,
        command: str,
        *,
        cwd: str | Path | None = None,
        env: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        allowed, reason = check_terminal_command(command)
        if not allowed:
            return {"success": False, "blocked": True, "error": reason}

        pid_key = f"proc_{uuid.uuid4().hex[:8]}"
        child_env = scrub_child_env(env)
        proc = subprocess.Popen(
            command,
            shell=True,
            cwd=str(cwd) if cwd is not None else None,
            env=child_env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        mp = ManagedProcess(
            process_id=pid_key,
            command=command,
            proc=proc,
            started_at=time.monotonic(),
        )

        def _pump() -> None:
            if proc.stdout is None:
                return
            try:
                for line in proc.stdout:
                    cleaned = strip_ansi(line.rstrip("\r\n"))
                    with mp.lock:
                        mp.lines.append(cleaned)
            except Exception:
                pass
            finally:
                try:
                    proc.stdout.close()
                except Exception:
                    pass

        t = threading.Thread(target=_pump, name=f"son-proc-{pid_key}", daemon=True)
        mp.reader_thread = t
        t.start()

        with self._lock:
            self._procs[pid_key] = mp
        return {
            "success": True,
            "process_id": pid_key,
            "pid": proc.pid,
            "running": True,
        }

    def _get(self, process_id: str) -> ManagedProcess | None:
        with self._lock:
            return self._procs.get(process_id)

    def list_processes(self) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._procs.values())
        return [
            {
                "process_id": mp.process_id,
                "pid": mp.proc.pid,
                "command": mp.command[:120],
                "running": mp.running,
                "exit_code": mp.exit_code,
            }
            for mp in items
        ]

    def poll(self, process_id: str) -> dict[str, Any]:
        mp = self._get(process_id)
        if mp is None:
            return {"success": False, "error": f"Unknown process_id: {process_id}"}
        return {
            "success": True,
            "process_id": process_id,
            "running": mp.running,
            "exit_code": mp.exit_code,
        }

    def read_log(self, process_id: str, *, tail_lines: int = 100) -> dict[str, Any]:
        mp = self._get(process_id)
        if mp is None:
            return {"success": False, "error": f"Unknown process_id: {process_id}"}
        with mp.lock:
            tail = list(mp.lines)[-max(1, tail_lines) :]
        return {
            "success": True,
            "process_id": process_id,
            "running": mp.running,
            "exit_code": mp.exit_code,
            "lines": tail,
            "output": "\n".join(tail),
        }

    def write_stdin(self, process_id: str, data: str) -> dict[str, Any]:
        mp = self._get(process_id)
        if mp is None:
            return {"success": False, "error": f"Unknown process_id: {process_id}"}
        if not mp.running or mp.proc.stdin is None:
            return {"success": False, "error": f"Process {process_id} is not accepting stdin"}
        mp.proc.stdin.write(data)
        mp.proc.stdin.flush()
        return {"success": True, "process_id": process_id, "bytes_written": len(data.encode("utf-8"))}

    def wait(self, process_id: str, *, timeout: float = 10.0) -> dict[str, Any]:
        mp = self._get(process_id)
        if mp is None:
            return {"success": False, "error": f"Unknown process_id: {process_id}"}
        try:
            code = mp.proc.wait(timeout=timeout)
            if mp.reader_thread is not None:
                mp.reader_thread.join(timeout=1.0)
            return {"success": True, "process_id": process_id, "exit_code": code, "timed_out": False}
        except subprocess.TimeoutExpired:
            return {"success": False, "process_id": process_id, "running": True, "timed_out": True}

    def kill(self, process_id: str) -> dict[str, Any]:
        mp = self._get(process_id)
        if mp is None:
            return {"success": False, "error": f"Unknown process_id: {process_id}"}
        try:
            if mp.proc.stdin and not mp.proc.stdin.closed:
                mp.proc.stdin.close()
        except Exception:
            pass
        if mp.running:
            mp.proc.terminate()
            try:
                mp.proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                mp.proc.kill()
                mp.proc.wait(timeout=2.0)
        if mp.reader_thread is not None:
            mp.reader_thread.join(timeout=1.0)
        return {"success": True, "process_id": process_id, "exit_code": mp.proc.poll()}

    def shutdown_all(self) -> None:
        with self._lock:
            ids = list(self._procs.keys())
        for pid in ids:
            self.kill(pid)
