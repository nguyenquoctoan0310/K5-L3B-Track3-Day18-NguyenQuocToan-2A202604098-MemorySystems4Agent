from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from agent_baseline import LIVE_SYSTEM_PROMPT, invoke_live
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
        # Bonus B3: token thật do provider báo, theo thread_id.
        self.thread_provider_tokens: dict[str, tuple[int, int]] = {}
        # Live chỉ bật khi không ép offline VÀ config có provider + credentials.
        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    @staticmethod
    def _key(user_id: str, thread_id: str) -> str:
        # Tách thread theo user: hai user dùng trùng thread_id không đọc lịch sử của nhau.
        return f"{user_id}::{thread_id}"

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        if self.langchain_agent is not None:
            return self._run_turn(user_id, thread_id, message, live=True)
        return self._reply_offline(user_id, thread_id, message)

    def provider_token_usage(self, thread_id: str) -> tuple[int, int]:
        """(input, output) tokens do provider báo cho thread; (0, 0) ở offline."""

        return self.thread_provider_tokens.get(thread_id, (0, 0))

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
        return self._run_turn(user_id, thread_id, message, live=False)

    def _run_turn(self, user_id: str, thread_id: str, message: str, live: bool) -> dict[str, Any]:
        """Một lượt, dùng chung cho offline và live: chỉ bước 5 (sinh response) khác nhau."""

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
        # 4-5. Đo prompt thực sự mang vào lượt này rồi sinh response từ hồ sơ bền vững.
        provider_in = provider_out = 0
        if live:
            system_text = self._live_system_prompt(user_id, key)
            recent = self.compact_memory.context(key)["messages"]
            prompt_tokens = estimate_tokens(system_text) + sum(estimate_tokens(m["content"]) for m in recent)
            response, provider_in, provider_out = invoke_live(self.langchain_agent, system_text, recent)
            old_in, old_out = self.thread_provider_tokens.get(thread_id, (0, 0))
            self.thread_provider_tokens[thread_id] = (old_in + provider_in, old_out + provider_out)
        else:
            prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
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
            "mode": "live" if live else "offline",
            "profile_updates": updates,
            "low_confidence": {k: c for k, (_v, c) in rejected.items()},
            "forgotten": forgotten,
            "provider_input_tokens": provider_in,
            "provider_output_tokens": provider_out,
        }

    def _live_system_prompt(self, user_id: str, key: str) -> str:
        """Dynamic prompt: tiêm User.md + summary vào system; recent messages đi riêng."""

        profile = self.profile_store.read_text(user_id).strip() or "(chưa có)"
        summary = self.compact_memory.context(key)["summary"].strip() or "(chưa có)"
        return (
            f"{LIVE_SYSTEM_PROMPT}\n\n"
            "## Hồ sơ người dùng (User.md — thông tin HIỆN TẠI, ưu tiên hơn mọi nhắc lại cũ)\n"
            f"{profile}\n\n"
            "## Tóm tắt phần hội thoại cũ của thread này\n"
            f"{summary}"
        )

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
        """Bonus B3: chat model của provider đã cấu hình.

        Ba lớp memory vẫn do agent quản lý, model chỉ sinh câu trả lời:
        - User.md + summary được tiêm vào system prompt mỗi lượt (`_live_system_prompt`)
        - recent messages của CompactMemoryManager đi dưới dạng hội thoại
        - ghi/sửa User.md dùng extraction + confidence threshold như offline (xác định, không tốn API)
        """

        return build_chat_model(self.config.model)
