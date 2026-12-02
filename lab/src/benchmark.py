from __future__ import annotations

import json
import sys
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import estimate_tokens

COLUMNS = (
    "Agent",
    "Agent tokens only",
    "Prompt tokens processed",
    "Cross-session recall",
    "Response quality",
    "Memory growth (bytes)",
    "Compactions",
)

QUALITY_FORMULA = (
    "Response quality (0–5) = 3 × (tỷ lệ chuỗi kỳ vọng xuất hiện) "
    "+ 1 nếu câu trả lời không rỗng và không báo thiếu thông tin "
    "+ 1 nếu độ dài 1–120 token (ngắn gọn). Heuristic offline, không phải đánh giá ngữ nghĩa của LLM."
)

_MISSING_MARKERS = ("chưa có thông tin", "không biết", "không nhớ")


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a list of conversations")
    return data


def _hit_ratio(answer: str, expected: list[str]) -> float:
    if not expected:
        return 0.0
    normalized = _norm(answer)
    return sum(1 for item in expected if _norm(item) in normalized) / len(expected)


def recall_points(answer: str, expected: list[str]) -> float:
    """1 nếu đủ mọi chuỗi kỳ vọng, 0.5 nếu một phần, 0 nếu không có (expected rỗng → 0)."""

    ratio = _hit_ratio(answer, expected)
    if ratio == 1.0:
        return 1.0
    return 0.5 if ratio > 0 else 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Xem `QUALITY_FORMULA`. Luôn nằm trong [0, 5]."""

    if not (answer or "").strip():
        return 0.0
    score = 3.0 * _hit_ratio(answer, expected)
    if not any(marker in _norm(answer) for marker in _MISSING_MARKERS):
        score += 1.0
    if 1 <= estimate_tokens(answer) <= 120:
        score += 1.0
    return round(min(5.0, max(0.0, score)), 2)


def _thread_names(index: int, conv: dict[str, Any]) -> tuple[str, list[str]]:
    prefix = f"{conv['user_id']}:{index:02d}-{conv.get('id', 'conv')}"
    return f"{prefix}:train", [f"{prefix}:recall-{k}" for k in range(len(conv.get("recall_questions", [])))]


def all_thread_ids(conversations: list[dict[str, Any]]) -> list[str]:
    ids: list[str] = []
    for index, conv in enumerate(conversations):
        train, recalls = _thread_names(index, conv)
        ids += [train, *recalls]
    return ids


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Chạy một agent qua toàn bộ suite theo giao thức trong docs/contracts.md."""

    user_ids = list(dict.fromkeys(conv["user_id"] for conv in conversations))
    size_before = {user: agent.memory_file_size(user) for user in user_ids}
    thread_ids: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for index, conv in enumerate(conversations):
        user = conv["user_id"]
        train_thread, recall_threads = _thread_names(index, conv)
        thread_ids.append(train_thread)
        for turn in conv["turns"]:
            agent.reply(user, train_thread, turn)

        # Recall ngay sau conversation, mỗi câu một thread mới; expected chỉ dùng để chấm.
        for recall_thread, item in zip(recall_threads, conv.get("recall_questions", [])):
            thread_ids.append(recall_thread)
            answer = agent.reply(user, recall_thread, item["question"])["response"]
            expected = list(item.get("expected_contains", []))
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    def mean(values: list[float]) -> float:
        return round(sum(values) / len(values), 3) if values else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(t) for t in thread_ids),
        prompt_tokens_processed=sum(agent.prompt_token_usage(t) for t in thread_ids),
        recall_score=mean(recall_scores),
        response_quality=mean(quality_scores),
        memory_growth_bytes=sum(agent.memory_file_size(u) - size_before[u] for u in user_ids),
        compactions=sum(agent.compaction_count(t) for t in thread_ids),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    table = [
        [r.agent_name, r.agent_tokens_only, r.prompt_tokens_processed, f"{r.recall_score:.3f}",
         f"{r.response_quality:.2f}", r.memory_growth_bytes, r.compactions]
        for r in rows
    ]
    try:
        from tabulate import tabulate

        return tabulate(table, headers=COLUMNS, tablefmt="github")
    except ImportError:
        lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
        lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in table]
        return "\n".join(lines)


def _suite_stats(conversations: list[dict[str, Any]]) -> str:
    turns = sum(len(c["turns"]) for c in conversations)
    recalls = sum(len(c.get("recall_questions", [])) for c in conversations)
    return f"{len(conversations)} conversation · {turns} lượt · {recalls} câu recall"


def run_suite(config, conversations: list[dict[str, Any]], live: bool = False
              ) -> tuple[list[BenchmarkRow], list[tuple[str, int, int]]]:
    """Mỗi agent có state tạm riêng, tự xoá sau khi chạy → lần chạy sau luôn sạch.

    Trả về (rows, provider_usage) — provider_usage = [(agent, input_tokens, output_tokens)] chỉ có ý nghĩa ở live.
    """

    rows, usage = [], []
    for name, cls in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
        with tempfile.TemporaryDirectory(prefix=f"day18-{name.lower()}-") as tmp:
            suite_config = replace(config, state_dir=Path(tmp))
            agent = cls(suite_config, force_offline=not live)
            if live and agent.langchain_agent is None:
                raise RuntimeError("Live mode chưa bật: cần LLM_PROVIDER + API key trong .env và LAB_FORCE_OFFLINE=0.")
            rows.append(run_agent_benchmark(name, agent, conversations, suite_config))
            if live:
                pairs = [agent.provider_token_usage(t) for t in all_thread_ids(conversations)]
                usage.append((name, sum(p[0] for p in pairs), sum(p[1] for p in pairs)))
    return rows, usage


# Giá tham khảo (USD / 1M token) — kiểm tra lại trang giá của provider trước khi dùng con số này.
REFERENCE_PRICE_PER_M = {"gpt-4o-mini": (0.15, 0.60)}


B1_SCENARIOS = (
    ("chỉ có câu dè dặt", [
        "Mình tên là Bảo Ngọc. Mình đang sống ở Huế và làm data analyst.",
        "Có lẽ tháng sau mình sẽ chuyển sang sống ở Đà Lạt.",
        "Mình đang cân nhắc chuyển sang làm product manager.",
    ], ["Huế", "data analyst"], ["Đà Lạt", "product manager"]),
    ("dè dặt rồi xác nhận", [
        "Mình tên là Bảo Ngọc. Mình đang sống ở Huế và làm data analyst.",
        "Có lẽ tháng sau mình sẽ chuyển sang sống ở Đà Lạt.",
        "Giờ mình đã chuyển sang sống ở Đà Lạt rồi.",
    ], ["Đà Lạt", "data analyst"], ["Huế"]),
)
B1_QUESTION = "Hiện tại mình đang ở đâu và làm nghề gì?"

B2_TIMELINE = (  # (ngày, message)
    (0, "Mình tên là Bảo Ngọc. Mình nuôi một con mèo tên Mướp. Món ăn yêu thích là bún bò."),
    (10, "Món ăn yêu thích là bún bò."),
    (20, "Món ăn yêu thích là bún bò."),
)
B2_QUESTION_DAY = 45
B2_QUESTION = "Mình tên gì, món ăn yêu thích là gì và mình nuôi con gì?"


def _correct(answer: str, must: list[str], forbidden: list[str]) -> bool:
    return recall_points(answer, must) == 1.0 and not any(_norm(x) in _norm(answer) for x in forbidden)


def run_bonus_demo(config) -> str:
    """B1/B2: so sánh trước/sau trên kịch bản ngoài dataset, offline và xác định."""

    from memory_store import DAY_SECONDS, DecayPolicy

    lines = ["## Bonus B1 — confidence threshold\n"]
    table = []
    for threshold in (0.0, config.confidence_threshold):
        for name, turns, must, forbidden in B1_SCENARIOS:
            with tempfile.TemporaryDirectory(prefix="day18-b1-") as tmp:
                agent = AdvancedAgent(replace(config, state_dir=Path(tmp), confidence_threshold=threshold),
                                      force_offline=True)
                rejected = 0
                for index, turn in enumerate(turns):
                    rejected += len(agent.reply("b1", f"learn-{index}", turn)["low_confidence"])
                answer = agent.reply("b1", "ask", B1_QUESTION)["response"]
                table.append([threshold, name, rejected, answer.replace("\n", " "),
                              "đúng" if _correct(answer, must, forbidden) else "SAI"])
    lines.append(_tab(table, ["Threshold", "Kịch bản", "Fact bị loại", "Trả lời ở thread mới", "Kết quả"]))

    lines.append("\n## Bonus B2 — memory decay (TTL 30 ngày, cần ≥ 2 lần xác nhận, tên được bảo vệ)\n")
    table = []
    for label, policy in (("tắt", None), ("bật", DecayPolicy(ttl_seconds=30 * DAY_SECONDS, min_confirmations=2))):
        with tempfile.TemporaryDirectory(prefix="day18-b2-") as tmp:
            agent = AdvancedAgent(replace(config, state_dir=Path(tmp)), force_offline=True)
            agent.decay_policy = policy
            now = [0.0]
            agent.clock = lambda: now[0]
            for day, message in B2_TIMELINE:
                now[0] = day * DAY_SECONDS
                agent.reply("b2", f"day-{day}", message)
            size_before = agent.memory_file_size("b2")
            now[0] = B2_QUESTION_DAY * DAY_SECONDS
            result = agent.reply("b2", "ask", B2_QUESTION)
            table.append([label, ", ".join(result["forgotten"]) or "—", size_before,
                          agent.memory_file_size("b2"), result["response"].replace("\n", " "),
                          f"{recall_points(result['response'], ['Bảo Ngọc', 'bún bò', 'mèo']):.1f}"])
    lines.append(_tab(table, ["Decay", "Đã quên (ngày 45)", "User.md trước (B)", "User.md sau (B)",
                              "Trả lời ngày 45", "Recall"]))
    return "\n".join(lines)


def _tab(rows: list[list[Any]], headers: list[str]) -> str:
    try:
        from tabulate import tabulate

        return tabulate(rows, headers=headers, tablefmt="github")
    except ImportError:
        return "\n".join(" | ".join(str(c) for c in row) for row in [headers, *rows])


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    config = load_config(root)
    if "--bonus" in sys.argv[1:]:
        print(run_bonus_demo(config))
        return
    live = "--live" in sys.argv[1:]
    if live:
        # Chỉ in tên provider/model, không bao giờ in key.
        print(f"LIVE mode: provider={config.model.provider}, model={config.model.model_name}, "
              f"temperature={config.model.temperature}")
    suites = (
        ("Standard benchmark", root / "lab/raw-data/conversations.json"),
        ("Long-context stress benchmark", root / "lab/raw-data/advanced_long_context.json"),
    )
    print(f"Compact threshold = {config.compact_threshold_tokens} tokens, keep = {config.compact_keep_messages} messages")
    for title, path in suites:
        conversations = load_conversations(path)
        print(f"\n## {title} ({_suite_stats(conversations)})\n")
        rows, usage = run_suite(config, conversations, live=live)
        print(format_rows(rows))
        if live:
            price = REFERENCE_PRICE_PER_M.get(config.model.model_name)
            table = []
            for name, tokens_in, tokens_out in usage:
                cost = f"{(tokens_in * price[0] + tokens_out * price[1]) / 1e6:.4f}" if price else "n/a"
                table.append([name, tokens_in, tokens_out, cost])
            print("\nToken thật do provider báo (usage_metadata):\n")
            print(_tab(table, ["Agent", "Provider input tokens", "Provider output tokens", "Chi phí ước tính (USD)"]))
    print(f"\n{QUALITY_FORMULA}")


if __name__ == "__main__":
    main()
