from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import answer_from_facts, estimate_tokens, extract_profile_updates, merge_facts
from model_provider import build_chat_model


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A — chỉ có within-session memory.

    - Mỗi (user, thread) có một `SessionState` riêng, giữ toàn bộ lịch sử thô.
    - Không có `User.md`, không compact: mỗi lượt phải xử lý lại toàn bộ lịch sử của thread.
    - Thread mới = trí nhớ trống, kể cả cùng user.
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        # thread_id → các session key (user::thread) để counter công khai theo thread_id.
        self._thread_keys: dict[str, list[str]] = {}
        self.langchain_agent = None

    @staticmethod
    def _key(user_id: str, thread_id: str) -> str:
        return f"{user_id}::{thread_id}"

    def _session(self, user_id: str, thread_id: str) -> SessionState:
        key = self._key(user_id, thread_id)
        if key not in self.sessions:
            self.sessions[key] = SessionState()
            self._thread_keys.setdefault(thread_id, []).append(key)
        return self.sessions[key]

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        # Live mode là bonus, chưa triển khai: luôn đi đường offline xác định.
        return self._reply_offline(thread_id, message, user_id=user_id)

    def token_usage(self, thread_id: str) -> int:
        return sum(self.sessions[k].token_usage for k in self._thread_keys.get(thread_id, []))

    def prompt_token_usage(self, thread_id: str) -> int:
        return sum(self.sessions[k].prompt_tokens_processed for k in self._thread_keys.get(thread_id, []))

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str, user_id: str = "default") -> dict[str, Any]:
        session = self._session(user_id, thread_id)
        session.messages.append({"role": "user", "content": message})

        # Prompt = toàn bộ lịch sử thread (đã gồm message hiện tại đúng một lần).
        prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)

        # "Trí nhớ" của baseline chỉ là đọc lại các message user trong CHÍNH thread này.
        facts: dict[str, str] = {}
        for item in session.messages:
            if item["role"] == "user":
                facts = merge_facts(facts, extract_profile_updates(item["content"]))
        response = answer_from_facts(facts, message) or "Đã ghi nhận trong phiên này."

        session.messages.append({"role": "assistant", "content": response})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        session.prompt_tokens_processed += prompt_tokens
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — chưa triển khai trong bài này."""

        raise NotImplementedError
