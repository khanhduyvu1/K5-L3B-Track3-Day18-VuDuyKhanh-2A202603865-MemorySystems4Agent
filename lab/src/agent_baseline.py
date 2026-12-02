from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    ProfileSignals,
    acknowledge,
    answer_from_memory,
    estimate_tokens,
    extract_profile_signals,
    merge_facts,
)
from model_provider import build_chat_model

BASELINE_SYSTEM_PROMPT = "Bạn là trợ lý tiếng Việt. Chỉ dùng lịch sử của thread hiện tại để trả lời."


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A — chỉ có within-session memory.

    - Lịch sử tách theo (user, thread): cùng thread nhớ được, thread mới bắt đầu trắng.
    - Không có `User.md`, không đọc hồ sơ của Advanced; memory growth luôn 0.
    - Mỗi lượt đưa lại toàn bộ lịch sử thread vào prompt, nên prompt tăng tuyến tính theo độ dài thread.
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        # Fact đã thấy trong từng session (suy ra từ chính lịch sử thread đó, không ghi ra đĩa).
        self._session_facts: dict[str, dict[str, str]] = {}
        # thread_id -> các session key (một thread_id có thể được nhiều user dùng).
        self._keys_by_thread: dict[str, list[str]] = {}

        # Live mode là bonus B3, không triển khai: agent luôn chạy đường offline xác định.
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Trả về `{"response": str, ...}`; luôn dùng đường offline xác định (không gọi mạng)."""

        if not isinstance(message, str):
            raise TypeError("message phải là chuỗi")
        key = self._session_key(user_id, thread_id)
        result = self._reply_offline(key, message)
        result.update({"user_id": user_id, "thread_id": thread_id})
        return result

    def token_usage(self, thread_id: str) -> int:
        """Tổng token user + assistant của thread (mỗi message tính đúng một lần)."""

        return sum(self.sessions[key].token_usage for key in self._keys_by_thread.get(thread_id, []))

    def prompt_token_usage(self, thread_id: str) -> int:
        """Tổng prompt đã xử lý: system + toàn bộ lịch sử (gồm message hiện tại) ở mỗi lượt."""

        return sum(self.sessions[key].prompt_tokens_processed for key in self._keys_by_thread.get(thread_id, []))

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _session_key(self, user_id: str, thread_id: str) -> str:
        key = json.dumps([str(user_id), str(thread_id)], ensure_ascii=False)
        if key not in self.sessions:
            self.sessions[key] = SessionState()
            self._session_facts[key] = {}
            self._keys_by_thread.setdefault(str(thread_id), []).append(key)
        return key

    def _build_prompt(self, session: SessionState) -> str:
        history = "\n".join(f"{m['role']}: {m['content']}" for m in session.messages)
        return f"{BASELINE_SYSTEM_PROMPT}\n\n{history}"

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """Một lượt offline của Baseline.

        `thread_id` ở đây là session key nội bộ (user + thread) do `reply` tạo ra.
        1. Thêm message user vào session.
        2. Prompt = system + toàn bộ lịch sử thread -> cộng vào prompt counter.
        3. Fact chỉ suy ra từ lịch sử của chính thread này (không mang sang thread khác).
        4. Sinh câu trả lời xác định, lưu vào session, cộng token user + assistant.
        """

        if thread_id not in self.sessions:  # gọi trực tiếp không qua reply()
            self.sessions[thread_id] = SessionState()
            self._session_facts[thread_id] = {}
            self._keys_by_thread.setdefault(thread_id, []).append(thread_id)
        session = self.sessions[thread_id]
        session.messages.append({"role": "user", "content": message})
        prompt_tokens = estimate_tokens(self._build_prompt(session))

        signals: ProfileSignals = extract_profile_signals(message, self.config.confidence_threshold)
        facts = merge_facts(self._session_facts[thread_id], signals)
        self._session_facts[thread_id] = facts
        earlier_user_text = [m["content"] for m in session.messages[:-1] if m["role"] == "user"]
        response = answer_from_memory(message, facts, earlier_user_text, "Theo cuộc trò chuyện này")
        if response is None:
            response = acknowledge(signals, "Đã ghi nhận trong phiên này")

        session.messages.append({"role": "assistant", "content": response})
        session.prompt_tokens_processed += prompt_tokens
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        return {"response": response, "mode": "offline", "prompt_tokens": prompt_tokens}

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — không triển khai trong bài này.

        Hướng làm nếu bổ sung: `create_agent(build_chat_model(self.config.model))` + `InMemorySaver`
        với `thread_id` = session key để giữ cùng phạm vi nhớ như đường offline.
        """

        raise NotImplementedError("Live mode (bonus B3) chưa được triển khai; dùng force_offline=True.")
