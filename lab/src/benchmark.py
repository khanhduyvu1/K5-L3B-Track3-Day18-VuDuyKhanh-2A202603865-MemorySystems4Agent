from __future__ import annotations

import json
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from tabulate import tabulate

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
# Cụm cho thấy agent không trả lời được (dùng trong heuristic quality).
_UNCERTAIN_MARKERS = ("không biết", "chưa có thông tin", "không rõ", "chưa rõ", "không nhớ")


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


@dataclass
class RecallDetail:
    conversation_id: str
    question: str
    answer: str
    recall: float
    quality: float


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Đọc dataset JSON (UTF-8) và kiểm tra cấu trúc tối thiểu; không sửa dữ liệu."""

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path}: dataset phải là list conversation")
    for conversation in data:
        if not isinstance(conversation, dict) or not {"id", "user_id", "turns"} <= conversation.keys():
            raise ValueError(f"{path}: conversation thiếu id/user_id/turns")
    return data


def recall_points(answer: str, expected: list[str]) -> float:
    """1 nếu chứa đủ mọi chuỗi kỳ vọng, 0.5 nếu chứa một phần, 0 nếu không có (expected rỗng -> 0).

    So khớp sau khi chuẩn hoá Unicode NFC + casefold.
    """

    if not expected:
        return 0
    normalized = _norm(answer)
    hits = sum(1 for item in expected if _norm(item) in normalized)
    if hits == len(expected):
        return 1
    return 0.5 if hits else 0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Điểm chất lượng 0–5 cho chế độ offline (heuristic, KHÔNG phải đánh giá ngữ nghĩa của model thật).

    quality = 3 × recall_points            (đúng fact kỳ vọng: 0 / 1.5 / 3)
            + 1 × concise                  (1 nếu 1–60 token, 0.5 nếu 61–120, 0 nếu rỗng hoặc dài hơn)
            + 1 × direct                   (1 nếu không né tránh: không chứa "chưa có thông tin", "không biết"...)
    Câu trả lời rỗng = 0. Giới hạn: không phát hiện fact cũ sai đi kèm, không chấm văn phong hay tính tự nhiên.
    """

    if not (answer or "").strip():
        return 0.0
    tokens = estimate_tokens(answer)
    concise = 1.0 if tokens <= 60 else 0.5 if tokens <= 120 else 0.0
    direct = 0.0 if any(marker in _norm(answer) for marker in _UNCERTAIN_MARKERS) else 1.0
    return round(min(5.0, max(0.0, 3 * recall_points(answer, expected) + concise + direct)), 2)


def run_agent_benchmark_detailed(
    agent_name: str, agent, conversations: list[dict[str, Any]], config
) -> tuple[BenchmarkRow, list[RecallDetail]]:
    """Chạy giao thức benchmark và trả thêm chi tiết từng câu recall."""

    users = list(dict.fromkeys(conversation["user_id"] for conversation in conversations))
    size_before = {user: agent.memory_file_size(user) for user in users}
    threads: list[str] = []
    details: list[RecallDetail] = []
    for index, conversation in enumerate(conversations, start=1):
        user = conversation["user_id"]
        prefix = f"{agent_name.lower()}-{index:02d}-{conversation['id']}"
        training_thread = f"{prefix}-train"
        threads.append(training_thread)
        for turn in conversation["turns"]:
            agent.reply(user, training_thread, turn)
        # Recall ngay sau conversation, mỗi câu hỏi một thread mới chưa có message nào.
        for q_index, item in enumerate(conversation.get("recall_questions", []), start=1):
            recall_thread = f"{prefix}-recall-{q_index:02d}"
            threads.append(recall_thread)
            answer = agent.reply(user, recall_thread, item["question"])["response"]
            expected = list(item.get("expected_contains", []))  # chỉ hàm chấm dùng, agent không thấy
            details.append(
                RecallDetail(
                    conversation_id=str(conversation["id"]),
                    question=item["question"],
                    answer=answer,
                    recall=recall_points(answer, expected),
                    quality=heuristic_quality(answer, expected),
                )
            )
    row = BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(thread) for thread in threads),
        prompt_tokens_processed=sum(agent.prompt_token_usage(thread) for thread in threads),
        recall_score=round(sum(d.recall for d in details) / len(details), 4) if details else 0.0,
        response_quality=round(sum(d.quality for d in details) / len(details), 4) if details else 0.0,
        memory_growth_bytes=sum(agent.memory_file_size(user) - size_before[user] for user in users),
        compactions=sum(agent.compaction_count(thread) for thread in threads),
    )
    return row, details


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Đánh giá một agent trên nhiều conversation theo giao thức thống nhất.

    1. Nạp `turns` của từng conversation vào một training thread riêng.
    2. Ngay sau đó hỏi từng câu recall trong một thread mới riêng (không đưa `expected_contains` vào agent).
    3. Cộng token / prompt / compaction của mọi training + recall thread.
    4. Recall và quality lấy trung bình theo câu hỏi.
    5. Memory growth = tổng kích thước hồ sơ của các user sau trừ trước.
    """

    row, _ = run_agent_benchmark_detailed(agent_name, agent, conversations, config)
    return row


def format_rows(rows: list[BenchmarkRow]) -> str:
    table = [
        [
            row.agent_name,
            row.agent_tokens_only,
            row.prompt_tokens_processed,
            f"{row.recall_score:.3f}",
            f"{row.response_quality:.2f}",
            row.memory_growth_bytes,
            row.compactions,
        ]
        for row in rows
    ]
    return tabulate(table, headers=list(COLUMNS), tablefmt="github", disable_numparse=True)


def _format_details(details: dict[str, list[RecallDetail]]) -> str:
    names = list(details)
    table = []
    for position, item in enumerate(details[names[0]]):
        question = item.question if len(item.question) <= 70 else item.question[:69] + "…"
        table.append([item.conversation_id, question, *(f"{details[name][position].recall:g}" for name in names)])
    return tabulate(table, headers=["Conversation", "Câu hỏi recall", *names], tablefmt="github", disable_numparse=True)


def run_suite(title: str, conversations: list[dict[str, Any]], base_config) -> tuple[list[BenchmarkRow], str]:
    """Mỗi agent của suite chạy trên một thư mục state tạm mới; thư mục tự xoá khi xong."""

    rows: list[BenchmarkRow] = []
    details: dict[str, list[RecallDetail]] = {}
    for name, agent_class in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
        with tempfile.TemporaryDirectory(prefix="day18-benchmark-") as tmp:
            suite_config = replace(base_config, state_dir=Path(tmp))
            agent = agent_class(suite_config, force_offline=True)
            row, details[name] = run_agent_benchmark_detailed(name, agent, conversations, suite_config)
            rows.append(row)
    turns = sum(len(c["turns"]) for c in conversations)
    questions = sum(len(c.get("recall_questions", [])) for c in conversations)
    lines = [
        f"## {title}",
        f"{len(conversations)} conversation · {turns} lượt · {questions} câu recall · "
        f"compact threshold={base_config.compact_threshold_tokens} token, keep={base_config.compact_keep_messages} message",
        "",
        format_rows(rows),
        "",
        "Recall theo từng câu hỏi:",
        "",
        _format_details(details),
    ]
    return rows, "\n".join(lines)


def main() -> None:
    """Chạy hai suite Standard và Long-Context Stress, in bảng so sánh Baseline/Advanced (6 chỉ số)."""

    config = load_config(Path(__file__).resolve().parents[2])
    suites = (
        ("Standard benchmark (conversations.json)", config.data_dir / "conversations.json"),
        ("Long-context stress benchmark (advanced_long_context.json)", config.data_dir / "advanced_long_context.json"),
    )
    print("# Day18 Track3 — Memory benchmark (offline, force_offline=True)\n")
    for title, path in suites:
        _, report = run_suite(title, load_conversations(path), config)
        print(report)
        print()
    print(
        "Ghi chú: token là ước lượng ceil(ký tự/4) dùng chung cho mọi bộ đếm, không phải hoá đơn API. "
        "Recall so khớp chuỗi (NFC + casefold); quality là heuristic offline 0–5 (xem heuristic_quality)."
    )


if __name__ == "__main__":
    main()
