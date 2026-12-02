"""Ca kiểm tra bổ sung ngoài dataset: nhiễu, correction, tách user, Unicode, tính xác định và bonus B1."""

from __future__ import annotations

import unicodedata
from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import extract_profile_signals, extract_profile_updates, is_question


def norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path, **overrides):
    return replace(load_config(tmp_path), state_dir=tmp_path / "state", **overrides)


def test_acronym_ai_at_sentence_end_is_not_a_question() -> None:
    # Lỗi đã gặp: "...cho startup AI." từng bị coi là câu hỏi vì "ai" (who) -> mất fact nghề/nơi ở.
    assert not is_question("Mình ở Đà Nẵng và đang làm backend engineer cho startup AI.")
    assert is_question("Người đó là ai.")
    facts = extract_profile_updates("Mình ở Đà Nẵng và đang làm backend engineer cho startup AI.")
    assert facts == {"location": "Đà Nẵng", "profession": "backend engineer"}


def test_noise_third_person_and_hypothetical_are_not_facts() -> None:
    assert extract_profile_updates("Anh ấy là data scientist ở Hà Nội.") == {}
    assert extract_profile_updates("Nếu mình chuyển ra Hà Nội thì sẽ làm product manager.") == {}
    assert extract_profile_updates("Tuần sau mình đi công tác ở Singapore.") == {}
    assert extract_profile_updates("Quê mình ở Nam Định.") == {}
    assert extract_profile_updates("Mình nuôi con gì nhỉ?") == {}


def test_unknown_location_and_vietnamese_role() -> None:
    facts = extract_profile_updates("Mình đang sống ở Quảng Ngãi và làm kỹ sư phần mềm.")
    assert facts == {"location": "Quảng Ngãi", "profession": "kỹ sư phần mềm"}


def test_retraction_without_replacement_removes_fact(tmp_path: Path) -> None:
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    agent.reply("ha", "t", "Mình sống ở Đà Lạt.")
    agent.reply("ha", "t", "Mình không còn ở Đà Lạt nữa.")
    assert "location" not in agent.profile_store.facts("ha")
    answer = norm(agent.reply("ha", "fresh", "Mình đang ở đâu?")["response"])
    assert "đà lạt" not in answer and "chưa có thông tin" in answer


def test_same_thread_name_is_isolated_between_users(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    for agent in (BaselineAgent(config, force_offline=True), AdvancedAgent(config, force_offline=True)):
        agent.reply("a", "chat", "Mình tên là Thảo Vy.")
        answer = norm(agent.reply("b", "chat", "Mình tên gì?")["response"])
        assert "thảo vy" not in answer
        assert agent.token_usage("chat") > 0  # counter theo thread_id cộng cả hai user


def test_nfd_input_is_normalized(tmp_path: Path) -> None:
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    agent.reply("anh", "t", unicodedata.normalize("NFD", "Mình tên là Ngọc Ánh. Mình sống ở Hội An."))
    answer = agent.reply("anh", "fresh", "Mình tên gì và sống ở đâu?")["response"]
    assert "Ngọc Ánh" in answer and "Hội An" in answer


def test_offline_is_deterministic(tmp_path: Path) -> None:
    script = ["Mình tên là Quốc Bảo.", "Mình làm QA engineer.", "Mình tên gì và làm nghề gì?"]
    runs = []
    for index in range(2):
        agent = AdvancedAgent(make_config(tmp_path / str(index)), force_offline=True)
        responses = [agent.reply("bao", "t", text)["response"] for text in script]
        runs.append((responses, agent.token_usage("t"), agent.prompt_token_usage("t"), agent.memory_file_size("bao")))
    assert runs[0] == runs[1]


def test_bonus_confidence_threshold_filters_hedged_facts(tmp_path: Path) -> None:
    """B1: fact nói nước đôi ("hình như") có confidence thấp, chỉ được ghi khi hạ ngưỡng."""

    hedged, certain = "Hình như mình ở Đà Lạt.", "Mình sống ở Đà Lạt."
    assert extract_profile_signals(hedged, threshold=0.7).updates == {}
    assert extract_profile_signals(hedged, threshold=0.4).updates == {"location": "Đà Lạt"}
    assert extract_profile_signals(certain, threshold=0.7).updates == {"location": "Đà Lạt"}

    strict = AdvancedAgent(make_config(tmp_path / "strict", confidence_threshold=0.7), force_offline=True)
    loose = AdvancedAgent(make_config(tmp_path / "loose", confidence_threshold=0.4), force_offline=True)
    for agent in (strict, loose):
        agent.reply("vy", "t", hedged)
    assert strict.memory_file_size("vy") == 0
    assert loose.profile_store.facts("vy") == {"location": "Đà Lạt"}
