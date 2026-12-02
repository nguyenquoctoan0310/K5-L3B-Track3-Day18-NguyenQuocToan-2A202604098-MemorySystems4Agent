from __future__ import annotations

import unicodedata
from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens


def make_config(tmp_path: Path):
    """Config cô lập: state trong tmp_path, ngưỡng compact nhỏ để compaction xảy ra nhanh."""

    base = load_config(tmp_path)
    return replace(
        base,
        state_dir=tmp_path / "state",
        compact_threshold_tokens=120,
        compact_keep_messages=2,
        live_mode=False,
    )


def norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def ask(agent, user: str, thread: str, message: str) -> str:
    result = agent.reply(user, thread, message)
    assert isinstance(result, dict) and isinstance(result["response"], str)
    return norm(result["response"])


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("khoa") == "" and store.file_size("khoa") == 0

    path = store.write_text("khoa", "# Hồ sơ\n- location: Cần Thơ\n- note: Cần Thơ\n")
    assert path.exists() and path.name == "User.md"
    assert path.read_bytes().decode("utf-8") == store.read_text("khoa")

    # Edit chỉ thay lần xuất hiện đầu; chuỗi không có → False và file giữ nguyên.
    assert store.edit_text("khoa", "Cần Thơ", "Vũng Tàu") is True
    assert store.read_text("khoa") == "# Hồ sơ\n- location: Vũng Tàu\n- note: Cần Thơ\n"
    before = store.read_text("khoa")
    assert store.edit_text("khoa", "Singapore", "x") is False
    assert store.read_text("khoa") == before

    # upsert ghi đè đúng dòng của field, không nhân bản dòng.
    store.upsert_fact("khoa", "location", "Quy Nhơn")
    assert store.facts("khoa")["location"] == "Quy Nhơn"
    assert store.read_text("khoa").count("- location:") == 1

    # Hai user không dùng chung file; ID nguy hiểm không thoát khỏi root.
    store.write_text("other", "riêng")
    assert store.path_for("other") != store.path_for("khoa")
    assert "Quy Nhơn" in store.read_text("khoa") and store.read_text("other") == "riêng"
    assert store.path_for("../evil").resolve().is_relative_to((tmp_path / "profiles").resolve())
    assert store.file_size("khoa") == len(store.read_text("khoa").encode("utf-8"))


def test_compact_trigger(tmp_path: Path) -> None:
    manager = CompactMemoryManager(threshold_tokens=100, keep_messages=2)
    manager.append("t", "user", "Mình tên là Thu Hà. Mình đang sống ở Vinh.")
    long_texts = [("Nhật ký sự cố pipeline dài dòng số %d. " % i) * 15 for i in range(8)]
    for text in long_texts:
        manager.append("t", "user", text)
        manager.append("t", "assistant", "ok")

    ctx = manager.context("t")
    # Recent giữ nguyên nội dung + thứ tự; phần cũ đã vào summary.
    assert ctx["messages"] == [{"role": "user", "content": long_texts[-1]}, {"role": "assistant", "content": "ok"}]
    assert manager.compaction_count("t") >= 2 and ctx["compactions"] == manager.compaction_count("t")
    # Fact từ message đầu tiên sống sót qua nhiều lần nén.
    assert "thu hà" in norm(ctx["summary"]) and "vinh" in norm(ctx["summary"])
    # Summary thực sự ngắn hơn phần lịch sử bị thay thế.
    replaced = sum(estimate_tokens(t) for t in long_texts[:-1])
    assert 0 < estimate_tokens(ctx["summary"]) < replaced / 3
    # Thread khác không bị ảnh hưởng.
    assert manager.compaction_count("other") == 0 and manager.context("other")["messages"] == []


def test_cross_session_recall(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    advanced = AdvancedAgent(config, force_offline=True)
    baseline = BaselineAgent(config, force_offline=True)
    teach = "Tôi tên là Minh Khoa. Tôi sống ở Cần Thơ và làm data scientist."
    advanced.reply("khoa", "s1", teach)
    baseline.reply("khoa", "s1", teach)

    # Baseline: nhớ trong thread cũ, quên ở thread mới; không tạo User.md.
    assert "minh khoa" in ask(baseline, "khoa", "s1", "Tên tôi là gì?")
    assert "minh khoa" not in ask(baseline, "khoa", "s2", "Tên tôi là gì?")
    assert baseline.memory_file_size("khoa") == 0

    # Advanced: instance mới, thread mới, cùng state_dir → vẫn nhớ (đọc từ đĩa, không phải RAM).
    restarted = AdvancedAgent(config, force_offline=True)
    answer = ask(restarted, "khoa", "s2", "Tôi tên gì, sống ở đâu và làm nghề gì?")
    assert "minh khoa" in answer and "cần thơ" in answer and "data scientist" in answer
    assert restarted.memory_file_size("khoa") > 0


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    for idx in range(30):
        text = ("Báo cáo vận hành dài về hàng đợi, retry và giám sát độ trễ. " * 8) + str(idx)
        baseline.reply("ops", "long", text)
        advanced.reply("ops", "long", text)

    assert advanced.compaction_count("long") > 0 and baseline.compaction_count("long") == 0
    base_prompt = baseline.prompt_token_usage("long")
    adv_prompt = advanced.prompt_token_usage("long")
    # Baseline tăng ~bậc hai theo số lượt; Advanced bị chặn bởi summary + recent.
    assert 0 < adv_prompt < base_prompt / 3
    # Token hội thoại (user + assistant) không phụ thuộc memory: cùng input → cùng cỡ.
    assert abs(advanced.token_usage("long") - baseline.token_usage("long")) < baseline.token_usage("long") * 0.2


def test_correction_and_noise_out_of_dataset(tmp_path: Path) -> None:
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    agent.reply("ha", "learn", "Em tên Thu Hà. Em đang sống ở Hải Phòng và làm giáo viên.")
    agent.reply("ha", "learn", "Trước đây em làm giáo viên, giờ em làm kỹ sư phần mềm.")
    agent.reply("ha", "learn", "Em đã chuyển từ Hải Phòng về Đà Lạt.")
    agent.reply("ha", "learn", "Tuần sau em đi công tác ở Singapore.")
    agent.reply("ha", "learn", "Sếp em ở Hà Nội.")
    agent.reply("ha", "q", "Em có còn ở Hải Phòng không?")
    answer = ask(agent, "ha", "fresh", "Hiện tại em ở đâu và làm nghề gì?")
    assert "đà lạt" in answer and "kỹ sư phần mềm" in answer
    for stale in ("hải phòng", "singapore", "hà nội", "giáo viên"):
        assert stale not in answer


def test_same_thread_id_does_not_leak_between_users(tmp_path: Path) -> None:
    agent = BaselineAgent(make_config(tmp_path), force_offline=True)
    agent.reply("a", "shared", "Mình tên là Lan Anh.")
    assert "lan anh" not in ask(agent, "b", "shared", "Mình tên gì?")
