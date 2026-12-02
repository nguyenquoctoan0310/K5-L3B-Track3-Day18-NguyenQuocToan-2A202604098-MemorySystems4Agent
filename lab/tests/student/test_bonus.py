"""Bonus B1 (confidence threshold) và B2 (memory decay): so sánh trước/sau, offline, xác định."""
from __future__ import annotations

import unicodedata
from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from config import load_config
from memory_store import (
    DAY_SECONDS,
    DecayPolicy,
    UserProfileStore,
    apply_decay,
    extract_scored_profile_updates,
    touch_facts,
)


def norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_agent(tmp_path: Path, threshold: float) -> AdvancedAgent:
    config = replace(load_config(tmp_path), state_dir=tmp_path / "state", confidence_threshold=threshold)
    return AdvancedAgent(config, force_offline=True)


HEDGED_TURNS = (
    "Mình tên là Bảo Ngọc. Mình đang sống ở Huế và làm data analyst.",
    "Có lẽ tháng sau mình sẽ chuyển sang sống ở Đà Lạt.",
    "Mình đang cân nhắc chuyển sang làm product manager.",
)


def test_b1_confidence_scores_hedged_lower_than_firm_and_correction():
    firm = extract_scored_profile_updates("Mình đang sống ở Huế.")["location"]
    hedged = extract_scored_profile_updates("Có lẽ tháng sau mình sẽ chuyển sang sống ở Đà Lạt.")["location"]
    correction = extract_scored_profile_updates("Giờ mình đã chuyển sang sống ở Đà Lạt rồi.")["location"]
    assert hedged[0] == "Đà Lạt" and hedged[1] < 0.7 <= firm[1] < correction[1]


def test_b1_threshold_blocks_hedged_facts_before_after(tmp_path: Path):
    answers = {}
    for threshold in (0.0, 0.7):
        agent = make_agent(tmp_path / str(threshold), threshold)
        for index, turn in enumerate(HEDGED_TURNS):
            agent.reply("ngoc", f"learn-{index}", turn)
        answers[threshold] = norm(agent.reply("ngoc", "ask", "Hiện tại mình đang ở đâu và làm nghề gì?")["response"])
    # Trước (không lọc): câu dè dặt ghi đè fact thật.
    assert "đà lạt" in answers[0.0] and "product manager" in answers[0.0]
    # Sau (ngưỡng 0.7): fact thật được giữ.
    assert "huế" in answers[0.7] and "data analyst" in answers[0.7]
    assert "đà lạt" not in answers[0.7] and "product manager" not in answers[0.7]


def test_b1_threshold_still_accepts_confirmed_change(tmp_path: Path):
    agent = make_agent(tmp_path, 0.7)
    agent.reply("ngoc", "a", HEDGED_TURNS[0])
    result = agent.reply("ngoc", "b", "Có lẽ tháng sau mình sẽ chuyển sang sống ở Đà Lạt.")
    assert "location" in result["low_confidence"] and agent.profile_store.facts("ngoc")["location"] == "Huế"
    agent.reply("ngoc", "c", "Giờ mình đã chuyển sang sống ở Đà Lạt rồi.")
    assert agent.profile_store.facts("ngoc")["location"] == "Đà Lạt"


def test_b2_decay_forgets_stale_rare_facts_keeps_frequent_and_protected(tmp_path: Path):
    store = UserProfileStore(tmp_path / "profiles")
    store.apply_updates("u", {"name": "Bảo Ngọc", "pet": "mèo tên Mướp", "favorite_food": "bún bò"})
    touch_facts(store, "u", ["name", "pet", "favorite_food"], now=0)
    touch_facts(store, "u", ["favorite_food"], now=10 * DAY_SECONDS)
    policy = DecayPolicy(ttl_seconds=30 * DAY_SECONDS, min_confirmations=2)

    # Chưa quá TTL: không quên gì.
    assert apply_decay(store, "u", policy, now=29 * DAY_SECONDS) == []
    assert set(store.facts("u")) == {"name", "pet", "favorite_food"}
    # Quá TTL: pet (1 lần) bị quên; food (2 lần) và name (protected) còn.
    size_before = store.file_size("u")
    assert apply_decay(store, "u", policy, now=45 * DAY_SECONDS) == ["pet"]
    assert store.facts("u") == {"name": "Bảo Ngọc", "favorite_food": "bún bò"}
    assert store.file_size("u") < size_before
    # Xác định: chạy lại không quên thêm.
    assert apply_decay(store, "u", policy, now=45 * DAY_SECONDS) == []


def test_b2_agent_decay_on_vs_off_and_reconfirm_resets_timer(tmp_path: Path):
    def run(policy, reconfirm_pet: bool) -> str:
        agent = make_agent(tmp_path / f"{policy is not None}-{reconfirm_pet}", 0.7)
        agent.decay_policy = policy
        now = [0.0]
        agent.clock = lambda: now[0]
        agent.reply("u", "d0", "Mình tên là Bảo Ngọc. Mình nuôi một con mèo tên Mướp.")
        if reconfirm_pet:
            now[0] = 25 * DAY_SECONDS
            agent.reply("u", "d25", "Mình nuôi một con mèo tên Mướp.")
        now[0] = 45 * DAY_SECONDS
        return norm(agent.reply("u", "ask", "Mình tên gì và nuôi con gì?")["response"])

    policy = DecayPolicy(ttl_seconds=30 * DAY_SECONDS, min_confirmations=2)
    assert "mèo" in run(None, False)                 # decay tắt: nhớ mãi
    off_answer = run(policy, False)
    assert "mèo" not in off_answer and "bảo ngọc" in off_answer  # quên pet, giữ tên
    assert "mèo" in run(policy, True)                # nhắc lại → không bị quên
