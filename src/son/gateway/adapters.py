"""Lightweight IM platform adapters (Telegram, Discord, Slack, WeChat, Feishu)."""

from __future__ import annotations

import os
from typing import Any

import httpx

from son.gateway.base import GatewayAdapter, InboundMessage, OutboundMessage


class _HTTPAdapter(GatewayAdapter):
    def __init__(
        self,
        *,
        token: str = "",
        token_env: str = "",
        api_base: str = "",
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._token = token or (os.environ.get(token_env, "") if token_env else "")
        self.api_base = api_base
        self._transport = transport

    def _post_json(self, url: str, payload: dict[str, Any], headers: dict[str, str] | None = None) -> dict[str, Any]:
        with httpx.Client(timeout=15.0, transport=self._transport) as client:
            resp = client.post(url, json=payload, headers=headers or {})
            resp.raise_for_status()
            return resp.json() if resp.content else {"ok": True}


class TelegramAdapter(_HTTPAdapter):
    platform = "telegram"

    def __init__(self, *, token: str = "", token_env: str = "TELEGRAM_BOT_TOKEN", transport: httpx.BaseTransport | None = None) -> None:
        super().__init__(token=token, token_env=token_env, api_base="https://api.telegram.org", transport=transport)

    def parse_webhook(self, payload: dict[str, Any]) -> InboundMessage | None:
        msg = payload.get("message") or payload.get("edited_message")
        if not isinstance(msg, dict) or not msg.get("text"):
            return None
        chat = msg.get("chat") or {}
        sender = msg.get("from") or {}
        return InboundMessage(
            platform=self.platform,
            chat_id=str(chat.get("id", "")),
            user_id=str(sender.get("id", "")),
            text=str(msg["text"]),
            message_id=str(msg.get("message_id", "")),
            raw=payload,
        )

    def send(self, message: OutboundMessage) -> dict[str, Any]:
        url = f"{self.api_base}/bot{self._token}/sendMessage"
        body: dict[str, Any] = {"chat_id": message.chat_id, "text": message.text}
        if message.reply_to_message_id:
            body["reply_to_message_id"] = message.reply_to_message_id
        return self._post_json(url, body)


class DiscordAdapter(_HTTPAdapter):
    platform = "discord"

    def __init__(self, *, token: str = "", token_env: str = "DISCORD_BOT_TOKEN", transport: httpx.BaseTransport | None = None) -> None:
        super().__init__(token=token, token_env=token_env, api_base="https://discord.com/api/v10", transport=transport)

    def parse_webhook(self, payload: dict[str, Any]) -> InboundMessage | None:
        content = payload.get("content")
        if not content:
            return None
        author = payload.get("author") or {}
        return InboundMessage(
            platform=self.platform,
            chat_id=str(payload.get("channel_id", "")),
            user_id=str(author.get("id", "")),
            text=str(content),
            message_id=str(payload.get("id", "")),
            raw=payload,
        )

    def send(self, message: OutboundMessage) -> dict[str, Any]:
        url = f"{self.api_base}/channels/{message.chat_id}/messages"
        headers = {"Authorization": f"Bot {self._token}"}
        return self._post_json(url, {"content": message.text}, headers=headers)


class SlackAdapter(_HTTPAdapter):
    platform = "slack"

    def __init__(self, *, token: str = "", token_env: str = "SLACK_BOT_TOKEN", transport: httpx.BaseTransport | None = None) -> None:
        super().__init__(token=token, token_env=token_env, api_base="https://slack.com/api", transport=transport)

    def parse_webhook(self, payload: dict[str, Any]) -> InboundMessage | None:
        ev = payload.get("event") if isinstance(payload.get("event"), dict) else payload
        if not isinstance(ev, dict) or not ev.get("text"):
            return None
        return InboundMessage(
            platform=self.platform,
            chat_id=str(ev.get("channel", "")),
            user_id=str(ev.get("user", "")),
            text=str(ev["text"]),
            message_id=str(ev.get("ts", "")),
            raw=payload,
        )

    def send(self, message: OutboundMessage) -> dict[str, Any]:
        url = f"{self.api_base}/chat.postMessage"
        headers = {"Authorization": f"Bearer {self._token}"}
        body: dict[str, Any] = {"channel": message.chat_id, "text": message.text}
        if message.reply_to_message_id:
            body["thread_ts"] = message.reply_to_message_id
        return self._post_json(url, body, headers=headers)


class WeChatAdapter(_HTTPAdapter):
    platform = "wechat"

    def __init__(self, *, token: str = "", token_env: str = "WECHAT_APP_SECRET", transport: httpx.BaseTransport | None = None) -> None:
        super().__init__(token=token, token_env=token_env, api_base="https://api.weixin.qq.com", transport=transport)

    def parse_webhook(self, payload: dict[str, Any]) -> InboundMessage | None:
        text = payload.get("Content") or payload.get("text")
        if not text:
            return None
        return InboundMessage(
            platform=self.platform,
            chat_id=str(payload.get("FromUserName") or payload.get("chat_id") or ""),
            user_id=str(payload.get("FromUserName") or payload.get("user_id") or ""),
            text=str(text),
            message_id=str(payload.get("MsgId") or ""),
            raw=payload,
        )

    def send(self, message: OutboundMessage) -> dict[str, Any]:
        url = f"{self.api_base}/cgi-bin/message/custom/send?access_token={self._token}"
        body = {
            "touser": message.chat_id,
            "msgtype": "text",
            "text": {"content": message.text},
        }
        return self._post_json(url, body)


class FeishuAdapter(_HTTPAdapter):
    platform = "feishu"

    def __init__(self, *, token: str = "", token_env: str = "FEISHU_APP_SECRET", transport: httpx.BaseTransport | None = None) -> None:
        super().__init__(token=token, token_env=token_env, api_base="https://open.feishu.cn/open-apis", transport=transport)

    def parse_webhook(self, payload: dict[str, Any]) -> InboundMessage | None:
        ev = payload.get("event") if isinstance(payload.get("event"), dict) else payload
        msg = ev.get("message") if isinstance(ev.get("message"), dict) else ev
        sender = ev.get("sender") if isinstance(ev.get("sender"), dict) else {}
        sender_id = (sender.get("sender_id") or {}).get("open_id") or sender.get("user_id") or ""
        text = msg.get("content") or msg.get("text")
        if not text:
            return None
        return InboundMessage(
            platform=self.platform,
            chat_id=str(msg.get("chat_id", "")),
            user_id=str(sender_id),
            text=str(text),
            message_id=str(msg.get("message_id", "")),
            raw=payload,
        )

    def send(self, message: OutboundMessage) -> dict[str, Any]:
        url = f"{self.api_base}/im/v1/messages?receive_id_type=chat_id"
        headers = {"Authorization": f"Bearer {self._token}"}
        body = {
            "receive_id": message.chat_id,
            "msg_type": "text",
            "content": f'{{"text": "{message.text}"}}',
        }
        return self._post_json(url, body, headers=headers)
