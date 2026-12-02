from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import answer_from_facts, estimate_tokens, extract_profile_updates, merge_facts
from model_provider import build_chat_model, message_text

# ---------------------------------------------------------------------------
# Live mode (bonus B3) — helper dùng chung cho cả hai agent
# ---------------------------------------------------------------------------

LIVE_SYSTEM_PROMPT = (
    "Bạn là trợ lý tiếng Việt. Trả lời ngắn gọn, tối đa 3 bullet. "
    "Chỉ dùng thông tin người dùng đã cung cấp trong ngữ cảnh; nếu ngữ cảnh không có thì nói là chưa biết, "
    "tuyệt đối không bịa thông tin cá nhân. Khi có đính chính, dùng thông tin mới nhất."
)


def to_langchain_messages(system_text: str, messages: list[dict[str, str]]) -> list[tuple[str, str]]:
    """Định dạng tuple (role, content) mà mọi chat model LangChain nhận trực tiếp qua `.invoke()`."""

    converted = [("system", system_text)]
    for item in messages:
        converted.append(("human" if item["role"] == "user" else "ai", item["content"]))
    return converted


def invoke_live(model, system_text: str, messages: list[dict[str, str]]) -> tuple[str, int, int]:
    """Gọi model thật. Trả về (text, input_tokens, output_tokens) theo usage provider báo (0 nếu không có)."""

    result = model.invoke(to_langchain_messages(system_text, messages))
    usage = getattr(result, "usage_metadata", None) or {}
    return message_text(result).strip(), int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0
    provider_input_tokens: int = 0
    provider_output_tokens: int = 0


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
        # Live chỉ bật khi không ép offline VÀ config có provider + credentials.
        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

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
        if self.langchain_agent is not None:
            return self._reply_live(user_id, thread_id, message)
        return self._reply_offline(thread_id, message, user_id=user_id)

    def provider_token_usage(self, thread_id: str) -> tuple[int, int]:
        """(input, output) tokens do provider báo cho thread; (0, 0) ở offline."""

        sessions = [self.sessions[k] for k in self._thread_keys.get(thread_id, [])]
        return sum(s.provider_input_tokens for s in sessions), sum(s.provider_output_tokens for s in sessions)

    def _reply_live(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        session = self._session(user_id, thread_id)
        session.messages.append({"role": "user", "content": message})
        # Cùng estimator với offline; live có thêm system prompt nên tính vào prompt.
        prompt_tokens = estimate_tokens(LIVE_SYSTEM_PROMPT) + sum(estimate_tokens(m["content"]) for m in session.messages)
        response, input_tokens, output_tokens = invoke_live(self.langchain_agent, LIVE_SYSTEM_PROMPT, session.messages)
        session.messages.append({"role": "assistant", "content": response})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        session.prompt_tokens_processed += prompt_tokens
        session.provider_input_tokens += input_tokens
        session.provider_output_tokens += output_tokens
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "live",
                "provider_input_tokens": input_tokens, "provider_output_tokens": output_tokens}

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
        """Bonus B3: chat model của provider đã cấu hình (`LLM_PROVIDER`/`LLM_MODEL`).

        Short-term memory vẫn là `SessionState` của agent (tương đương InMemorySaver theo thread),
        nên Baseline live và offline có cùng phạm vi nhớ: chỉ trong một thread.
        """

        return build_chat_model(self.config.model)
