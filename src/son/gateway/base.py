"""IM gateway contracts, two-stage busy guard, and inline control-command bypass."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

CONTROL_COMMANDS = frozenset({"/stop", "/status", "/approve", "/deny"})


def extract_command(text: str) -> str:
    stripped = text.strip()
    if not stripped.startswith("/"):
        return ""
    return stripped.split()[0].lower().split("@")[0]


def is_control_command(text: str) -> bool:
    return extract_command(text) in CONTROL_COMMANDS


@dataclass(frozen=True)
class InboundMessage:
    platform: str
    chat_id: str
    user_id: str
    text: str
    message_id: str = ""
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def session_key(self) -> str:
        return f"{self.platform}:{self.chat_id}"


@dataclass(frozen=True)
class OutboundMessage:
    chat_id: str
    text: str
    reply_to_message_id: str = ""


class GatewayAdapter(ABC):
    platform: str

    @abstractmethod
    def parse_webhook(self, payload: dict[str, Any]) -> InboundMessage | None:
        ...

    @abstractmethod
    def send(self, message: OutboundMessage) -> dict[str, Any]:
        ...

    def edit_message(self, chat_id: str, message_id: str, text: str) -> dict[str, Any]:
        return self.send(OutboundMessage(chat_id=chat_id, text=text, reply_to_message_id=message_id))


class SessionTurnGuard:
    """Queues regular messages while a session is active; control commands bypass inline."""

    def __init__(self) -> None:
        self.active_sessions: set[str] = set()
        self.pending_messages: dict[str, list[InboundMessage]] = defaultdict(list)

    def admit(self, msg: InboundMessage) -> str:
        """Return 'inline_control', 'queued', or 'run_now'."""
        if is_control_command(msg.text):
            return "inline_control"
        if msg.session_key in self.active_sessions:
            self.pending_messages[msg.session_key].append(msg)
            return "queued"
        self.active_sessions.add(msg.session_key)
        return "run_now"

    def finish(self, session_key: str) -> list[InboundMessage]:
        self.active_sessions.discard(session_key)
        queued = list(self.pending_messages.pop(session_key, []))
        return queued
