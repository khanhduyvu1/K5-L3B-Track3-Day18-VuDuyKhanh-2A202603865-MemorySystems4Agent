from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    acknowledge,
    answer_from_memory,
    estimate_tokens,
    extract_profile_signals,
)
from model_provider import build_chat_model

ADVANCED_SYSTEM_PROMPT = (
    "Bạn là trợ lý tiếng Việt có bộ nhớ. Ưu tiên fact trong User.md; dùng tóm tắt và tin nhắn gần đây làm ngữ cảnh."
)


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B — ba lớp memory.

    1. within-session: message gần nhất của thread (trong `CompactMemoryManager`);
    2. persistent: `User.md` riêng từng user dưới `state_dir/profiles` (đọc lại được sau khi tạo instance mới);
    3. compact: summary thay cho lịch sử cũ khi thread vượt ngưỡng token.
    Thread được khoá theo (user, thread) nên hai user dùng trùng tên thread không thấy lịch sử của nhau.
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
        self._keys_by_thread: dict[str, list[str]] = {}

        # Live mode là bonus B3, không triển khai: agent luôn chạy đường offline xác định.
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Trả về `{"response": str, ...}`; luôn dùng đường offline xác định (không gọi mạng)."""

        if not isinstance(message, str):
            raise TypeError("message phải là chuỗi")
        result = self._reply_offline(user_id, thread_id, message)
        context = AgentContext(user_id=user_id, memory_path=str(self.profile_store.path_for(user_id)))
        result.update({"user_id": context.user_id, "thread_id": thread_id, "memory_path": context.memory_path})
        return result

    def token_usage(self, thread_id: str) -> int:
        return sum(self.thread_tokens.get(key, 0) for key in self._keys_by_thread.get(thread_id, []))

    def prompt_token_usage(self, thread_id: str) -> int:
        return sum(self.thread_prompt_tokens.get(key, 0) for key in self._keys_by_thread.get(thread_id, []))

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return sum(self.compact_memory.compaction_count(key) for key in self._keys_by_thread.get(thread_id, []))

    def _thread_key(self, user_id: str, thread_id: str) -> str:
        key = json.dumps([str(user_id), str(thread_id)], ensure_ascii=False)
        keys = self._keys_by_thread.setdefault(str(thread_id), [])
        if key not in keys:
            keys.append(key)
        return key

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Một lượt offline của Advanced.

        1. Trích fact ổn định (kể cả correction) từ message.
        2. Ghi vào `User.md` (đĩa) — không giữ fact riêng trong RAM của agent.
        3. Thêm message user vào compact memory (có thể kích hoạt compact).
        4. Đo prompt: system + User.md + summary + recent (đã gồm message hiện tại đúng một lần).
        5. Sinh câu trả lời từ hồ sơ đã lưu.
        6. Thêm câu trả lời vào compact memory, cộng token user + assistant.
        """

        key = self._thread_key(user_id, thread_id)
        signals = extract_profile_signals(message, self.config.confidence_threshold)
        updated = self.profile_store.apply_signals(user_id, signals) if signals else {}
        self.compact_memory.append(key, "user", message)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        response = self._offline_response(user_id, thread_id, message)
        self.compact_memory.append(key, "assistant", response)

        self.thread_prompt_tokens[key] = self.thread_prompt_tokens.get(key, 0) + prompt_tokens
        self.thread_tokens[key] = self.thread_tokens.get(key, 0) + estimate_tokens(message) + estimate_tokens(response)
        return {"response": response, "mode": "offline", "prompt_tokens": prompt_tokens, "profile_updates": updated}

    def _build_prompt(self, user_id: str, thread_id: str) -> str:
        context = self.compact_memory.context(self._thread_key(user_id, thread_id))
        parts = [ADVANCED_SYSTEM_PROMPT]
        profile = self.profile_store.read_text(user_id).strip()
        if profile:
            parts.append(f"## User.md\n{profile}")
        if context["summary"]:
            parts.append(f"## Tóm tắt hội thoại cũ\n{context['summary']}")
        recent = "\n".join(f"{m['role']}: {m['content']}" for m in context["messages"])
        parts.append(f"## Tin nhắn gần đây\n{recent}")
        return "\n\n".join(parts)

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Token của prompt thực sự dựng cho lượt này (User.md + summary + recent + system)."""

        return estimate_tokens(self._build_prompt(user_id, thread_id))

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Trả lời xác định từ memory đã lưu.

        - Câu hỏi recall (tên, nơi ở, nghề, style, đồ uống, món ăn, thú cưng...) -> đọc `User.md`.
        - Câu hỏi khác -> tìm câu liên quan trong summary + recent của thread.
        - Lượt kể thông tin -> xác nhận ngắn các fact vừa lưu.
        """

        facts = self.profile_store.facts(user_id)
        context = self.compact_memory.context(self._thread_key(user_id, thread_id))
        earlier = [m["content"] for m in context["messages"][:-1] if m["role"] == "user"]
        texts = ([context["summary"]] if context["summary"] else []) + earlier
        answer = answer_from_memory(message, facts, texts, "Theo hồ sơ đã lưu")
        if answer is not None:
            return answer
        return acknowledge(extract_profile_signals(message, self.config.confidence_threshold), "Đã lưu vào hồ sơ")

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — không triển khai trong bài này.

        Hướng làm nếu bổ sung: model từ `build_chat_model(self.config.model)`, `InMemorySaver`, tool đọc/ghi
        `User.md` qua `UserProfileStore`, prompt động chèn hồ sơ và middleware tóm tắt thread dài.
        """

        raise NotImplementedError("Live mode (bonus B3) chưa được triển khai; dùng force_offline=True.")
