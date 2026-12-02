from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
import time

from memory_store import (
    PROFILE_FIELDS,
    CompactMemoryManager,
    DecayPolicy,
    UserProfileStore,
    answer_from_facts,
    apply_decay,
    estimate_tokens,
    extract_scored_profile_updates,
    filter_by_confidence,
    parse_profile_facts,
    touch_facts,
)
from model_provider import build_chat_model


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B — ba lớp memory:

    1. within-session: recent messages của thread (trong `CompactMemoryManager`)
    2. persistent: `User.md` riêng từng user (trong `UserProfileStore`, trên đĩa)
    3. compact: summary của phần lịch sử cũ khi thread vượt ngưỡng
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        # thread_id → các key nội bộ (user::thread) trong compact memory.
        self._thread_keys: dict[str, list[str]] = {}
        # Bonus B1: chỉ ghi fact có confidence >= ngưỡng (field có sẵn trong LabConfig).
        self.confidence_threshold = self.config.confidence_threshold
        # Bonus B2: tắt mặc định (benchmark chính không đổi). Bật bằng `agent.decay_policy = DecayPolicy(...)`;
        # `clock` inject được để test thời gian xác định.
        self.decay_policy: DecayPolicy | None = None
        self.clock = time.time
        self.langchain_agent = None

    @staticmethod
    def _key(user_id: str, thread_id: str) -> str:
        # Tách thread theo user: hai user dùng trùng thread_id không đọc lịch sử của nhau.
        return f"{user_id}::{thread_id}"

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        # Live mode là bonus, chưa triển khai: luôn đi đường offline xác định.
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return sum(self.compact_memory.compaction_count(k) for k in self._thread_keys.get(thread_id, []))

    def context_for(self, user_id: str) -> AgentContext:
        return AgentContext(user_id=user_id, memory_path=str(self.profile_store.path_for(user_id)))

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        key = self._key(user_id, thread_id)
        if key not in self._thread_keys.setdefault(thread_id, []):
            self._thread_keys[thread_id].append(key)

        # 0. (B2) Quên fact đã hết hạn trước khi dùng hồ sơ cho lượt này.
        forgotten: list[str] = []
        if self.decay_policy is not None:
            forgotten = apply_decay(self.profile_store, user_id, self.decay_policy, self.clock())
        # 1-2. Trích fact ổn định, lọc theo confidence (B1), ghi vào User.md (correction thay đúng dòng cũ).
        scored = extract_scored_profile_updates(message)
        updates, rejected = filter_by_confidence(scored, self.confidence_threshold)
        self.profile_store.apply_updates(user_id, updates)
        if self.decay_policy is not None:
            touch_facts(self.profile_store, user_id, list(updates), self.clock())
        # 3. Đưa message vào compact memory (có thể kích hoạt compaction).
        self.compact_memory.append(key, "user", message)
        # 4. Đo prompt thực sự mang vào lượt này.
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        # 5. Sinh response từ hồ sơ bền vững.
        response = self._offline_response(user_id, thread_id, message, updates)
        if rejected and not updates:
            response = "Đã ghi nhận, nhưng thông tin chưa chắc chắn nên chưa lưu vào hồ sơ."
        # 6. Append assistant + cộng counter.
        self.compact_memory.append(key, "assistant", response)
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0) + estimate_tokens(message) + estimate_tokens(response)
        )
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        return {
            "response": response,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
            "profile_updates": updates,
            "low_confidence": {k: c for k, (_v, c) in rejected.items()},
            "forgotten": forgotten,
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Profile + summary + recent messages (đã gồm message hiện tại đúng một lần)."""

        ctx = self.compact_memory.context(self._key(user_id, thread_id))
        return (
            estimate_tokens(self.profile_store.read_text(user_id))
            + estimate_tokens(ctx["summary"])
            + sum(estimate_tokens(m["content"]) for m in ctx["messages"])
        )

    def _offline_response(self, user_id: str, thread_id: str, message: str,
                          updates: dict[str, str] | None = None) -> str:
        """Trả lời xác định: câu hỏi recall → đọc `User.md`; câu khẳng định → xác nhận fact đã lưu."""

        facts = parse_profile_facts(self.profile_store.read_text(user_id))
        answer = answer_from_facts(facts, message)
        if answer:
            return answer
        if updates:
            saved = ", ".join(PROFILE_FIELDS.get(k, k) for k in updates)
            return f"Đã ghi nhận vào hồ sơ: {saved}."
        return "Đã ghi nhận."

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — chưa triển khai trong bài này."""

        raise NotImplementedError
