from __future__ import annotations

import unicodedata
from dataclasses import replace
from pathlib import Path

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens


def norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path, threshold: int = 120, keep: int = 2):
    """Config cô lập cho test: state nằm trong tmp_path, ngưỡng compact nhỏ để compact xảy ra sớm."""

    config = load_config(tmp_path)
    return replace(
        config,
        state_dir=tmp_path / "state",
        compact_threshold_tokens=threshold,
        compact_keep_messages=keep,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """User.md: tạo, đọc lại, sửa đúng một lần, tách user, chặn đường dẫn, correction sửa đúng dòng."""

    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("khanh") == "" and store.file_size("khanh") == 0

    path = store.write_text("khanh", "# User.md\n\n- Nơi ở hiện tại [location]: Cần Thơ\n- Ghi chú: Cần Thơ\n")
    assert path.name == "User.md" and path.is_relative_to((tmp_path / "profiles").resolve())
    assert store.edit_text("khanh", "Cần Thơ", "Vũng Tàu") is True
    content = store.read_text("khanh")
    assert content.count("Vũng Tàu") == 1 and content.count("Cần Thơ") == 1  # chỉ thay lần đầu
    assert store.edit_text("khanh", "Hải Phòng", "x") is False
    assert store.file_size("khanh") == len(content.encode("utf-8"))

    # Hai ID chỉ khác hoa/thường không dùng chung file (an toàn cả trên ổ không phân biệt hoa/thường).
    store.write_text("Khanh", "hồ sơ khác")
    assert store.path_for("Khanh") != store.path_for("khanh")
    assert "Vũng Tàu" in store.read_text("khanh")
    with pytest.raises(ValueError):
        store.path_for("../escape")

    # Agent ghi fact có cấu trúc; correction "từ A sang B" sửa đúng dòng location, không thêm dòng mới.
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    agent.reply("minh_thu", "t1", "Mình tên là Minh Thư. Mình sống ở Cần Thơ.")
    agent.reply("minh_thu", "t1", "Mình đã chuyển từ Cần Thơ sang Vũng Tàu.")
    profile = agent.profile_store.read_text("minh_thu")
    assert profile.count("[location]") == 1
    assert "Vũng Tàu" in profile and "Cần Thơ" not in profile
    assert agent.profile_store.facts("minh_thu")["name"] == "Minh Thư"


def test_compact_trigger(tmp_path: Path) -> None:
    """Thread dài kích hoạt compact: giữ đúng recent, summary kế thừa fact cũ và ngắn hơn phần bị thay."""

    quiet = CompactMemoryManager(threshold_tokens=1000, keep_messages=2)
    for text in ("chào", "mình ổn", "cảm ơn"):
        quiet.append("short", "user", text)
    assert quiet.compaction_count("short") == 0 and len(quiet.context("short")["messages"]) == 3

    manager = CompactMemoryManager(threshold_tokens=60, keep_messages=3)
    messages = ["Mình tên là Hoài Nam. Mình sống ở Quy Nhơn."]
    messages += [f"Ghi chú dài số {i}: " + "nội dung kỹ thuật lặp lại " * 8 for i in range(8)]
    for text in messages:
        manager.append("long", "user", text)

    context = manager.context("long")
    assert manager.compaction_count("long") >= 2 and context["compactions"] == manager.compaction_count("long")
    assert context["messages"] == [{"role": "user", "content": text} for text in messages[-3:]]
    assert "hoài nam" in norm(context["summary"]) and "quy nhơn" in norm(context["summary"])
    replaced = sum(estimate_tokens(text) for text in messages[:-3])
    assert 0 < estimate_tokens(context["summary"]) < replaced
    assert manager.context("other") == {"messages": [], "summary": "", "compactions": 0}
    assert manager.compaction_count("other") == 0


def test_cross_session_recall(tmp_path: Path) -> None:
    """Advanced nhớ qua instance + thread mới (đọc User.md trên đĩa); Baseline chỉ nhớ trong thread cũ."""

    config = make_config(tmp_path)
    advanced = AdvancedAgent(config, force_offline=True)
    advanced.reply("thu", "onboarding", "Chào bạn, mình tên là Minh Thư. Mình đang sống ở Cần Thơ và làm data engineer.")
    advanced.reply("thu", "onboarding", "Đồ uống yêu thích của mình là trà đào.")
    advanced.reply("thu", "onboarding", "Mình đã chuyển từ Cần Thơ sang Vũng Tàu.")

    restarted = AdvancedAgent(config, force_offline=True)
    answer = norm(restarted.reply("thu", "new-session", "Mình tên gì, đang sống ở đâu và làm nghề gì?")["response"])
    assert "minh thư" in answer and "vũng tàu" in answer and "data engineer" in answer
    assert "cần thơ" not in answer
    assert "trà đào" in norm(restarted.reply("thu", "drink", "Đồ uống yêu thích của mình là gì?")["response"])
    assert "minh thư" not in norm(restarted.reply("lam", "new-session", "Mình tên gì?")["response"])

    baseline = BaselineAgent(config, force_offline=True)
    baseline.reply("thu", "onboarding", "Chào bạn, mình tên là Minh Thư.")
    assert "minh thư" in norm(baseline.reply("thu", "onboarding", "Mình tên gì?")["response"])
    assert "minh thư" not in norm(baseline.reply("thu", "new-session", "Mình tên gì?")["response"])
    assert baseline.memory_file_size("thu") == 0 and restarted.memory_file_size("thu") > 0


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Cùng một luồng dài: Advanced compact nên prompt thấp hơn hẳn Baseline mà vẫn nhớ fact đầu luồng."""

    config = make_config(tmp_path, threshold=200, keep=4)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    turns = ["Mình tên là Hoài Nam và mình sống ở Quy Nhơn."]
    turns += [f"Đoạn log số {i}: " + "pipeline huấn luyện, số liệu đánh giá và ghi chú vận hành. " * 6 for i in range(30)]
    last = {}
    for text in turns:
        last["baseline"] = baseline.reply("nam", "long", text)["prompt_tokens"]
        last["advanced"] = advanced.reply("nam", "long", text)["prompt_tokens"]

    assert advanced.compaction_count("long") > 0 and baseline.compaction_count("long") == 0
    assert 0 < advanced.prompt_token_usage("long") < baseline.prompt_token_usage("long") / 2
    assert last["advanced"] < last["baseline"] / 3  # prompt từng lượt không còn tăng tuyến tính
    answer = norm(advanced.reply("nam", "long", "Mình tên gì và sống ở đâu?")["response"])
    assert "hoài nam" in answer and "quy nhơn" in answer
