"""GatewayRouter wiring adapters, HookBus inbound guards, inline controls, and AgentCore."""

from __future__ import annotations

from typing import Any, Callable

from son.agent import AgentCore
from son.gateway.base import GatewayAdapter, InboundMessage, OutboundMessage, SessionTurnGuard
from son.hooks import HookBus


class GatewayRouter:
    """Dispatches IM adapter events to AgentCore in companion mode only."""

    def __init__(
        self,
        agent_factory: Callable[[str], AgentCore],
        *,
        hook_bus: HookBus | None = None,
        adapters: dict[str, GatewayAdapter] | None = None,
        mode: str = "companion",
    ) -> None:
        if mode != "companion":
            raise RuntimeError(f"GatewayRouter is disabled in {mode} mode")
        self.agent_factory = agent_factory
        self.hook_bus = hook_bus or HookBus()
        self.adapters: dict[str, GatewayAdapter] = adapters or {}
        self.guard = SessionTurnGuard()
        self._agents: dict[str, AgentCore] = {}

    def register_adapter(self, adapter: GatewayAdapter) -> None:
        self.adapters[adapter.platform] = adapter

    def _get_agent(self, session_key: str) -> AgentCore:
        if session_key not in self._agents:
            self._agents[session_key] = self.agent_factory(session_key)
        return self._agents[session_key]

    def _handle_control(self, msg: InboundMessage) -> str:
        parts = msg.text.strip().split(maxsplit=2)
        cmd = parts[0].lower().split("@")[0]
        agent = self._get_agent(msg.session_key)
        if cmd == "/stop":
            agent.request_interrupt()
            return "Turn interrupt requested."
        if cmd == "/status":
            pending = len(agent.approval_queue.list_pending())
            return f"session={agent.session_id} mode={agent.mode} pending_approvals={pending}"
        if cmd == "/approve" and len(parts) >= 2:
            res = agent.memory.approve_clinical(parts[1], confirmed_by=f"{msg.platform}:{msg.user_id}")
            return f"Approved {parts[1]}: {res.get('category', 'ok')}"
        if cmd == "/deny" and len(parts) >= 2:
            reason = parts[2] if len(parts) > 2 else "denied_via_gateway"
            agent.approval_queue.reject(parts[1], reason=reason, rejected_by=f"{msg.platform}:{msg.user_id}")
            return f"Rejected {parts[1]}."
        return "Invalid control command syntax."

    def handle_message(self, msg: InboundMessage) -> dict[str, Any]:
        adapter = self.adapters.get(msg.platform)
        hook_ctx = {"session_key": msg.session_key, "chat_id": msg.chat_id}
        decision = self.hook_bus.run_pre_gateway_dispatch(
            msg.platform, msg.user_id, msg.text, hook_ctx
        )
        if decision.action == "block":
            reply = decision.message or "Blocked by gateway security hook."
            if adapter:
                adapter.send(OutboundMessage(chat_id=msg.chat_id, text=reply, reply_to_message_id=msg.message_id))
            return {"status": "blocked", "reply": reply}

        effective_text = str(decision.payload) if (decision.action == "modify" and decision.payload) else msg.text
        effective_msg = InboundMessage(
            platform=msg.platform,
            chat_id=msg.chat_id,
            user_id=msg.user_id,
            text=effective_text,
            message_id=msg.message_id,
            raw=msg.raw,
        )

        verdict = self.guard.admit(effective_msg)
        if verdict == "inline_control":
            reply = self._handle_control(effective_msg)
            if adapter:
                adapter.send(OutboundMessage(chat_id=msg.chat_id, text=reply, reply_to_message_id=msg.message_id))
            return {"status": "inline_control", "reply": reply}

        if verdict == "queued":
            return {"status": "queued", "session_key": msg.session_key}

        replies: list[str] = []
        current: InboundMessage | None = effective_msg
        while current is not None:
            agent = self._get_agent(current.session_key)
            turn = agent.run_turn(current.text)
            replies.append(turn.final_response)
            if adapter:
                adapter.send(
                    OutboundMessage(
                        chat_id=current.chat_id,
                        text=turn.final_response,
                        reply_to_message_id=current.message_id,
                    )
                )
            queued = self.guard.finish(current.session_key)
            if queued:
                self.guard.active_sessions.add(current.session_key)
                current = queued[0]
                if len(queued) > 1:
                    self.guard.pending_messages[current.session_key].extend(queued[1:])
            else:
                current = None

        return {"status": "completed", "replies": replies}

    def close(self) -> None:
        for agent in self._agents.values():
            agent.close()
        self._agents.clear()
