"""Bonus B3: kiểm tra đường live bằng chat model giả — không mạng, không API key.

Chạy thật với OpenAI: `python lab/src/benchmark.py --live` (xem báo cáo).
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from agent_advanced import AdvancedAgent
from agent_baseline import LIVE_SYSTEM_PROMPT, BaselineAgent
from config import load_config


class FakeChatModel:
    """Ghi lại input, trả lời cố định kèm usage_metadata như AIMessage của LangChain."""

    def __init__(self) -> None:
        self.calls: list[list[tuple[str, str]]] = []

    def invoke(self, messages):
        self.calls.append(list(messages))
        return SimpleNamespace(content="Câu trả lời live.", usage_metadata={"input_tokens": 100, "output_tokens": 7})


def make_config(tmp_path: Path):
    return replace(load_config(tmp_path), state_dir=tmp_path / "state",
                   compact_threshold_tokens=120, compact_keep_messages=2)


def test_live_disabled_without_credentials_or_when_forced_offline(tmp_path: Path):
    config = make_config(tmp_path)
    assert config.live_mode is False  # conftest ép LAB_FORCE_OFFLINE=1, không có key
    assert AdvancedAgent(config).langchain_agent is None
    assert BaselineAgent(replace(config, live_mode=True), force_offline=True).langchain_agent is None


def test_advanced_live_prompt_injects_persistent_profile_after_restart(tmp_path: Path):
    config = make_config(tmp_path)
    AdvancedAgent(config, force_offline=True).reply("toan", "learn", "Mình tên là Quốc Toàn. Mình sống ở Huế.")

    agent = AdvancedAgent(config, force_offline=True)
    agent.langchain_agent = fake = FakeChatModel()  # bật live bằng model giả
    result = agent.reply("toan", "fresh", "Mình tên gì và sống ở đâu?")

    assert result["mode"] == "live" and result["response"] == "Câu trả lời live."
    (role, system_text), *rest = fake.calls[0]
    assert role == "system" and LIVE_SYSTEM_PROMPT in system_text
    assert "Quốc Toàn" in system_text and "Huế" in system_text  # đọc từ User.md trên đĩa
    assert rest == [("human", "Mình tên gì và sống ở đâu?")]   # thread mới: chỉ có message hiện tại
    assert agent.provider_token_usage("fresh") == (100, 7)
    assert agent.prompt_token_usage("fresh") == result["prompt_tokens"] > 0


def test_baseline_live_sends_only_current_thread_history(tmp_path: Path):
    agent = BaselineAgent(make_config(tmp_path), force_offline=True)
    agent.langchain_agent = fake = FakeChatModel()
    agent.reply("toan", "old", "Mình tên là Quốc Toàn.")
    agent.reply("toan", "new", "Mình tên gì?")

    assert fake.calls[1] == [("system", LIVE_SYSTEM_PROMPT), ("human", "Mình tên gì?")]
    assert not any("Quốc Toàn" in text for _role, text in fake.calls[1])
    assert agent.provider_token_usage("old") == agent.provider_token_usage("new") == (100, 7)


def test_advanced_live_compacts_long_thread(tmp_path: Path):
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    agent.langchain_agent = fake = FakeChatModel()
    for index in range(12):
        agent.reply("toan", "long", ("Nhật ký vận hành pipeline rất dài. " * 10) + str(index))
    assert agent.compaction_count("long") > 0
    # Model chỉ nhận recent (≤ keep_messages), phần cũ nằm trong summary ở system prompt.
    assert len(fake.calls[-1]) - 1 <= 2 and "Earlier:" in fake.calls[-1][0][1]
