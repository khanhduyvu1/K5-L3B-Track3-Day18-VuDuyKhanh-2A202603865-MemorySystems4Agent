"""CP1 — các lớp memory dùng chung cho hai agent.

Ba lớp memory của bài:
1. short-term: các message gần nhất của một thread (`CompactMemoryManager` giữ nguyên văn);
2. persistent: hồ sơ `User.md` riêng từng user trên đĩa (`UserProfileStore`);
3. compact: summary thay cho phần lịch sử cũ của thread (`CompactMemoryManager.summary`).

Mọi hàm ở đây chạy offline, xác định (cùng input -> cùng output) và không gọi mạng.
"""

from __future__ import annotations

import contextlib
import hashlib
import math
import os
import re
import tempfile
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from config import DEFAULT_CONFIDENCE_THRESHOLD
from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

# Field bổ sung: sở thích ngoài kỹ thuật (chạy bộ, nghe nhạc...) để không lẫn vào `interests`.
EXTRA_FIELDS = {"hobbies": "Sở thích ngoài kỹ thuật"}
FIELD_LABELS = {**PROFILE_FIELDS, **EXTRA_FIELDS}

# Field dạng danh sách: fact mới được gộp vào thay vì ghi đè toàn bộ.
LIST_FIELDS = frozenset({"response_style", "interests", "hobbies"})
LIST_CAPS = {"response_style": 8, "interests": 8, "hobbies": 6}
LIST_SEPARATOR = ", "

PROFILE_HEADER = "# User.md\n\n"
SUMMARY_MAX_NOTES = 6
NOTE_MAX_CHARS = 110


# ---------------------------------------------------------------------------
# Estimator
# ---------------------------------------------------------------------------


def estimate_tokens(text: str) -> int:
    """Ước lượng token: ceil(số ký tự / 4) sau khi chuẩn hoá NFC và gộp khoảng trắng.

    - Chuỗi rỗng hoặc chỉ có khoảng trắng -> 0; chuỗi có nội dung -> số nguyên dương.
    - Chuẩn hoá NFC để cùng một câu tiếng Việt gõ dạng NFD hay NFC cho cùng kết quả.
    - Đây là xấp xỉ, không phải tokenizer thật; mọi bộ đếm trong lab dùng chung hàm này.
    """

    cleaned = normalize_text(text if isinstance(text, str) else str(text or ""))
    if not cleaned:
        return 0
    return math.ceil(len(cleaned) / 4)


# ---------------------------------------------------------------------------
# Helpers văn bản
# ---------------------------------------------------------------------------


def _fold(text: str) -> str:
    return normalize_text(text).casefold()


def _same(a: str | None, b: str | None) -> bool:
    return a is not None and b is not None and _fold(a) == _fold(b)


def _ascii_fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.replace("đ", "d").replace("Đ", "D"))
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _truncate(text: str, limit: int) -> str:
    text = normalize_text(text)
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0].rstrip(",;:")
    return cut + "…"


def _clean_value(value: str, max_chars: int = 200) -> str:
    """Giá trị fact nằm trên đúng một dòng của User.md (không cho chèn dòng giả)."""

    return _truncate(re.sub(r"[\r\n]+", " ", value or "").strip(" .,:;-"), max_chars)


def split_items(value: str) -> list[str]:
    return [item.strip() for item in (value or "").split(",") if item.strip()]


# ---------------------------------------------------------------------------
# Persistent profile: User.md
# ---------------------------------------------------------------------------

_SAFE_USER_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
_FACT_LINE = re.compile(r"^- (?P<label>[^\n\[]*?)\[(?P<key>[a-z_]+)\]: (?P<value>[^\n]*)$", re.M)


@dataclass
class UserProfileStore:
    """Lưu hồ sơ bền vững: mỗi user một file `<root_dir>/<slug>/User.md`.

    Mỗi fact là một dòng `- <Nhãn> [<key>]: <giá trị>`; correction thay đúng dòng cũ bằng
    `edit_text`, nên file luôn chỉ chứa fact hiện hành.
    """

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        """Ánh xạ user id -> đường dẫn, không bao giờ thoát khỏi `root_dir`.

        - ID có dấu phân cách đường dẫn, NUL hoặc bắt đầu bằng "." -> `ValueError`.
        - ID "an toàn" (a-z, 0-9, `_`, `-`) dùng trực tiếp làm tên thư mục.
        - ID khác (chữ hoa, dấu tiếng Việt, khoảng trắng...) -> slug ASCII + 12 ký tự SHA-256,
          để hai ID khác nhau (kể cả chỉ khác hoa/thường) không dùng chung file.
        """

        if not isinstance(user_id, str):
            raise ValueError("user_id phải là chuỗi")
        raw = unicodedata.normalize("NFC", user_id).strip()
        if not raw or raw.startswith(".") or any(ch in raw for ch in ("/", "\\", "\x00")):
            raise ValueError(f"user_id không an toàn: {user_id!r}")
        if _SAFE_USER_ID.fullmatch(raw):
            slug = raw
        else:
            base = re.sub(r"[^a-z0-9_-]+", "-", _ascii_fold(raw).lower()).strip("-_")[:40] or "user"
            slug = f"{base}-{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:12]}"
        root = Path(self.root_dir).resolve()
        path = (root / slug / "User.md").resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"user_id không an toàn: {user_id!r}")
        return path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.is_file():
            return ""
        return path.read_bytes().decode("utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        """Ghi nguyên byte UTF-8 (không đổi xuống dòng), qua file tạm rồi `os.replace`."""

        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".User.md.", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write((content or "").encode("utf-8"))
            os.replace(tmp_name, path)
        except BaseException:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(tmp_name)
            raise
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        """Thay đúng lần xuất hiện đầu tiên; không thấy (hoặc chuỗi tìm rỗng) -> False."""

        if not search_text:
            return False
        content = self.read_text(user_id)
        if search_text not in content:
            return False
        self.write_text(user_id, content.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.is_file() else 0

    # --- helper có cấu trúc dựa trên CRUD ở trên ---------------------------------

    def facts(self, user_id: str) -> dict[str, str]:
        """Đọc các dòng fact `- Nhãn [key]: value` trong User.md."""

        return {m["key"]: m["value"].strip() for m in _FACT_LINE.finditer(self.read_text(user_id))}

    def upsert_fact(self, user_id: str, key: str, value: str) -> bool:
        line = f"- {FIELD_LABELS.get(key, key)} [{key}]: {_clean_value(value)}"
        content = self.read_text(user_id)
        for match in _FACT_LINE.finditer(content):
            if match["key"] == key:
                return match.group(0) != line and self.edit_text(user_id, match.group(0), line)
        if not content.strip():
            content = PROFILE_HEADER
        elif not content.endswith("\n"):
            content += "\n"
        self.write_text(user_id, content + line + "\n")
        return True

    def remove_fact(self, user_id: str, key: str) -> bool:
        content = self.read_text(user_id)
        for match in _FACT_LINE.finditer(content):
            if match["key"] == key:
                line = match.group(0)
                target = line + "\n" if content[match.end() : match.end() + 1] == "\n" else line
                return self.edit_text(user_id, target, "")
        return False

    def apply_signals(self, user_id: str, signals: "ProfileSignals") -> dict[str, str]:
        """Gộp correction + fact mới vào User.md. Trả về các field đã đổi (giá trị mới, '' nếu xoá)."""

        current = self.facts(user_id)
        merged = merge_facts(current, signals)
        changed: dict[str, str] = {}
        for key in [k for k in current if k not in merged]:
            if self.remove_fact(user_id, key):
                changed[key] = ""
        for key, value in merged.items():
            if current.get(key) != value and self.upsert_fact(user_id, key, value):
                changed[key] = value
        return changed


# ---------------------------------------------------------------------------
# Trích fact từ câu người dùng
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FactCandidate:
    """Một fact ứng viên trích từ câu nói, kèm độ tin cậy (0–1) và chiều (đặt mới / rút lại)."""

    field: str
    value: str
    confidence: float
    retract: bool = False


@dataclass
class ProfileSignals:
    """Kết quả trích từ một message: fact mới và các giá trị cũ bị đính chính/rút lại."""

    updates: dict[str, str] = field(default_factory=dict)
    retractions: dict[str, list[str]] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return bool(self.updates or self.retractions)


_QUESTION_TAIL = re.compile(
    r"(?:^|\s)(?:không|chưa|gì|nào|đâu|sao|hả|nhỉ|chăng|à|ai|mấy|bao nhiêu)\s*[.!…]*$"
)
_QUESTION_HEAD = re.compile(r"^(?:tại sao|vì sao|làm sao|bao giờ|khi nào|ở đâu|có phải)(?!\w)")
_HYPOTHETICAL_HEAD = re.compile(
    r"^(?:(?:à|ừ|ờ|thì)[,\s]+)?(?:nếu|giả sử|giả như|lỡ như|ví dụ|chẳng hạn|trong trường hợp)(?!\w)"
)
_HEDGE = re.compile(r"(?<!\w)(?:hình như|có lẽ|chắc là|không chắc|có thể là|đoán là|nghe nói)(?!\w)")
_CLAUSE_SPLIT = re.compile(r"\s*[,;:]\s*|\s+(?:nhưng|chứ|mà|dù|tuy|song)\s+", re.I)

# Nhiễu: nơi đi họp/công tác, quê, câu đùa, giả định, người khác... -> không phải fact của user.
_NOISE = re.compile(
    r"(?<!\w)(?:đi họp|ra họp|vào họp|tới họp|đến họp|chỉ là nơi|nơi đi|công tác|du lịch|đi chơi|"
    r"ghé qua|ghé thăm|đi thăm|quê|đến từ|sinh ra|đùa|giỡn|nói vui|như ví dụ|ví dụ cũ|giả sử|"
    r"hay là chuyển|mơ ước|ước mơ|muốn trở thành|anh ấy|chị ấy|bạn ấy|cô ấy|ông ấy|bà ấy|"
    r"vợ mình|chồng mình|bạn mình|vợ tôi|chồng tôi|bạn tôi|sếp mình|sếp tôi)(?!\w)",
    re.I,
)
# Phủ định / thông tin cũ -> rút lại giá trị (correction).
_NEGATIVE = re.compile(
    r"(?<!\w)(?:không còn|không phải|không sống|không ở|không làm|chưa từng|từng|trước đó|trước đây|"
    r"trước kia|lúc đầu|ban đầu|cũ|đã rời|rời khỏi|đừng|thôi không)(?!\w)",
    re.I,
)
_BACKREF = re.compile(r"(?<!\w)(?:đó|ấy|nó|kia)(?!\w)", re.I)

# --- location ---
_LOC_FROM = re.compile(r"(?<!\w)từ\s*$", re.I)
_LOC_FROM_TO_GAP = re.compile(r"^\s*(?:chuyển\s+)?(?:sang|qua|đến|tới|về|ra|vào)\s+(?:sống\s+)?(?:ở\s+|tại\s+)?$", re.I)
_LOC_WEAK_TAIL = re.compile(r"(?<!\w)(?:làm việc|làm|công tác|học)\s+(?:ở|tại)\s*$", re.I)
_LOC_STRONG_TAIL = re.compile(
    r"(?:(?<!\w)(?:sống|cư trú|định cư|chuyển\s+(?:sang|qua|đến|tới|về|ra|vào)(?:\s+sống)?|"
    r"dọn\s+(?:sang|qua|đến|tới|về))(?:\s+(?:ở|tại))?|(?<!\w)nơi ở(?:\s+\S+){0,4}?\s+(?:là|ở))\s*$",
    re.I,
)
_LOC_MEDIUM_TAIL = re.compile(
    r"(?<!\w)(?:mình|tôi|em|tớ|hiện|giờ|đang|vẫn|nay|đã)\s+(?:\S+\s+){0,2}?(?:ở|tại)\s*$", re.I
)
_LOC_UNKNOWN = re.compile(
    r"(?<!\w)(?:(?P<strong>sống\s+(?:ở|tại)|chuyển\s+(?:đến|tới|về)(?:\s+sống)?(?:\s+(?:ở|tại))?|"
    r"nơi ở(?:\s+\S+){0,3}?\s+là)|(?:mình|tôi|em)\s+(?:(?:đang|hiện|vẫn|giờ)\s+)?(?:ở|tại))\s+(?P<rest>.+)$",
    re.I,
)

# --- profession ---
_ROLE_HEAD_EN = re.compile(
    r"(?<![\w-])(?:engineer|developer|programmer|manager|scientist|designer|analyst|architect|researcher|"
    r"consultant|tester|intern|specialist|administrator|director|founder|officer|lecturer|teacher|"
    r"student|writer|marketer|freelancer|lead)s?(?![\w-])",
    re.I,
)
_ROLE_MODIFIERS = frozenset(
    """backend back-end frontend front-end fullstack full-stack full stack data software ml mlops devops ai
    machine learning deep product project program senior junior staff principal lead qa test cloud security
    platform site reliability sre mobile ios android web research solutions solution sales marketing ux ui
    game embedded network systems system database prompt applied infrastructure infra technical engineering
    analytics business computer vision nlp llm robotics hardware firmware growth content graphic
    interaction visual account community operations ops""".split()
)
_ROLE_VI = re.compile(
    r"(?<!\w)(?:kỹ sư|kĩ sư|lập trình viên|giáo viên|giảng viên|bác sĩ|y tá|dược sĩ|nghiên cứu sinh|"
    r"sinh viên|học sinh|kế toán|luật sư|kiến trúc sư|nhà thiết kế|nhà nghiên cứu|nhà báo|"
    r"nhà khoa học dữ liệu|nhà phát triển|nhân viên|chuyên viên|trưởng nhóm|trưởng phòng|"
    r"thực tập sinh|giám đốc|quản lý|kỹ thuật viên)(?!\w)",
    re.I,
)
_ROLE_TRIGGER_TAIL = re.compile(
    r"(?<!\w)(?P<trigger>làm|là|nghề(?:\s+nghiệp)?|chuyển\s+(?:sang|qua)(?:\s+làm)?|công việc|vị trí|chức danh)"
    r"(?:\s+(?:của|mình|tôi|em|hiện|tại|bây|giờ|mới|chính|thì|vẫn|là|đang|một|làm|cũng|chỉ))*\s*$",
    re.I,
)
_VALUE_STOPWORDS = frozenset(
    """ở tại cho và nhưng vì để của với từ trong khi nữa rồi mà thì là hiện đang nhé nha ạ mình tôi em được
    đã sẽ không chứ hay hoặc cũng vẫn rất""".split()
)

# --- name ---
_NAME_TRIGGER = re.compile(
    r"(?:(?<!\w)(?:mình|tôi|em|tớ)\s+tên(?:\s+là)?|(?<!\w)tên\s+(?:của\s+)?(?:mình|tôi|em|tớ)\s+là|"
    r"(?<!\w)(?:gọi|kêu)\s+(?:mình|tôi|em|tớ)\s+là|(?<!\w)đổi tên\s+(?:thành|sang)|^tên(?:\s+là)?)\s+",
    re.I,
)
_NAME_STOPWORDS = frozenset("gì ai nào là mình tôi em của và nhé nha ạ thì đó này".split())

# --- favorites / pet ---
_VALUE_CUT = re.compile(
    r"\s+(?:và|nhưng|vì|để|mỗi|như|nhé|nha|nữa|rồi|khi|còn|cho|từ)(?!\w)|[,.;:!?()]", re.I
)
_FAV_DRINK = re.compile(
    r"(?:đồ uống|thức uống|nước uống)\s+(?:yêu thích|ưa thích|ruột|thích nhất)(?:\s+(?:của\s+)?(?:mình|tôi|em))?"
    r"(?:\s+(?:vẫn|hiện tại|bây giờ|giờ|luôn))*\s+(?:là|:)\s+(?P<v>.+)",
    re.I,
)
_FAV_FOOD = re.compile(
    r"(?:món ăn|đồ ăn|món)\s+(?:yêu thích|ưa thích|ruột|khoái khẩu|thích nhất)(?:\s+(?:của\s+)?(?:mình|tôi|em))?"
    r"(?:\s+(?:vẫn|hiện tại|bây giờ|giờ|luôn))*\s+(?:là|:)\s+(?P<v>.+)",
    re.I,
)
_LIKE_CONSUME = re.compile(
    r"(?<!\w)(?:mình|tôi|em|tớ)\s+(?:(?:rất|vẫn|cũng|đặc biệt)\s+)*(?:thích|mê|nghiện)\s+(?P<kind>uống|ăn)\s+(?P<v>.+)",
    re.I,
)
_PET = re.compile(
    r"(?<!\w)(?:mình|tôi|em|tớ)\s+(?:(?:đang|có|vẫn|cũng)\s+)*nuôi\s+(?:(?:một|1|hai|2|ba|3)\s+)?"
    r"(?:(?:bé|con|chú|cô|em)\s+)?(?P<v>.+)",
    re.I,
)

# --- interests / hobbies ---
_INTEREST = re.compile(
    r"(?:^|(?<=[\s,:;]))(?:mình|tôi|em|tớ)\s+(?:(?:vẫn|rất|cũng|còn|đặc biệt|đang|hiện|luôn|khá|thật sự)\s+)*"
    r"(?P<verb>yêu thích|thích|quan tâm(?:\s+(?:nhiều|nhất|chủ yếu))?(?:\s+(?:đến|tới))?|đam mê|mê|"
    r"học(?:\s+thêm)?\s+về|tìm hiểu(?:\s+thêm)?\s+về)\s+(?!hơn(?!\w)|uống(?!\w)|ăn(?!\w))(?P<v>.+)$",
    re.I,
)
_INTEREST_CUT = re.compile(
    r"\s+(?:vì|để|khi|nên|nhưng|hơn là|mà|nếu|cho đỡ|chứ|thay vì|bởi vì)(?!\w)|[.;:!?()]", re.I
)
_ITEM_SPLIT = re.compile(r"\s*,\s*|\s+(?:và|hoặc|cùng|lẫn)\s+", re.I)
_ITEM_REJECT = re.compile(
    r"(?<!\w)(?:trả lời|giải thích|trình bày|cách|kiểu|style|văn phong|này|đó|kia|ấy|nó|gì|nào)(?!\w)", re.I
)
_DRINK_WORDS = re.compile(
    r"(?<!\w)(?:cà phê|cafe|coffee|trà|trà sữa|sữa|nước ép|sinh tố|bia|rượu|matcha|latte|cappuccino|espresso|soda|cacao)(?!\w)",
    re.I,
)
_FOOD_WORDS = re.compile(
    r"(?<!\w)(?:mì|phở|bún|cơm|bánh|lẩu|gỏi|chè|pizza|sushi|burger|xôi|hủ tiếu|nem|chả|cháo|miến)(?!\w)", re.I
)
_TECH_WORDS = re.compile(
    r"(?<!\w)(?:ai|ml|llm|rag|nlp|agent|python|java|rust|golang|sql|data|dữ liệu|code|lập trình|kỹ thuật|công nghệ|"
    r"thuật toán|benchmark|memory|evaluation|mlops|devops|cloud|backend|frontend|api|database|docker|kubernetes|"
    r"linux|git|markdown|machine learning|deep learning|bảo mật|security|web|mobile|robot)(?!\w)",
    re.I,
)

# --- response style ---
_STYLE_TRIGGER = re.compile(r"trả lời|giải thích|trình bày|style|phong cách|văn phong|format|định dạng", re.I)
_STYLE_FEATURES = (
    ("ngắn gọn", re.compile(r"ngắn gọn|(?<!\w)gọn(?!\w)|(?<!\w)ngắn(?!\w)|súc tích", re.I)),
    ("chi tiết", re.compile(r"chi tiết|cặn kẽ", re.I)),
    ("rõ ý", re.compile(r"rõ ý|rõ ràng|dễ hiểu", re.I)),
    ("dạng bullet", re.compile(r"bullet|gạch đầu dòng", re.I)),
    ("có cấu trúc", re.compile(r"có cấu trúc", re.I)),
    ("có ví dụ thực tế", re.compile(r"ví dụ thực (?:tế|chiến)|có ví dụ", re.I)),
    ("có số liệu minh họa", re.compile(r"số liệu|định lượng", re.I)),
    ("so sánh trade-off", re.compile(r"trade-?off", re.I)),
)
_STYLE_ORDER = [name for name, _ in _STYLE_FEATURES]
_STYLE_CONFLICTS = {"ngắn gọn": "chi tiết", "chi tiết": "ngắn gọn"}
_NOT_RAMBLING = re.compile(r"(?<!\w)(?:không|đừng|tránh)\s+(?:\S+\s+){0,5}?lan man", re.I)
_BULLET_COUNT = re.compile(r"(?<!\w)(\d+)\s*(?:bullet|gạch đầu dòng)", re.I)
_STYLE_NEGATOR = re.compile(r"(?<!\w)(?:không cần|không dùng|không muốn|đừng|bỏ|tránh)(?:\s+\S+){0,3}\s*$", re.I)


def is_question(sentence: str) -> bool:
    """Câu hỏi: có '?', hoặc kết bằng tiểu từ nghi vấn (không/gì/đâu...), hoặc mở đầu bằng từ hỏi.

    Từ nghi vấn cuối câu so khớp phân biệt hoa/thường: "...cho startup AI." không bị hiểu là "ai" (who).
    """

    text = normalize_text(sentence)
    if not text:
        return False
    return "?" in text or bool(_QUESTION_TAIL.search(text) or _QUESTION_HEAD.match(text.casefold()))


def _value_tokens(text: str, limit: int) -> list[str]:
    tokens: list[str] = []
    for token in text.split():
        if token.casefold() in _VALUE_STOPWORDS or len(tokens) >= limit:
            break
        tokens.append(token)
    return tokens


def _cut_value(raw: str, max_words: int = 6) -> str | None:
    value = _VALUE_CUT.split(raw, maxsplit=1)[0].strip()
    words = value.split()
    if not words or len(words) > max_words or _fold(words[0]) in {"gì", "nào", "ai", "đâu"}:
        return None
    return value


def _extract_name(clause: str) -> list[FactCandidate]:
    match = _NAME_TRIGGER.search(clause)
    if not match:
        return []
    rest = re.split(r"[,.;:!?()\"“”]", clause[match.end() :], maxsplit=1)[0]
    tokens = rest.split()
    picked: list[str] = []
    for token in tokens[:6]:
        if token[:1].isupper() or (picked and token[:1].isdigit()):
            picked.append(token)
        else:
            break
    confidence = 0.95 if "tên" in _fold(match.group(0)) and "là" in _fold(match.group(0)) else 0.85
    if not picked:  # tên viết thường: lấy tối đa 4 từ tới stopword, độ tin cậy thấp hơn
        if not tokens or _fold(tokens[0]) in _NAME_STOPWORDS:
            return []
        picked = [t for t in _value_tokens(rest, 4) if _fold(t) not in _NAME_STOPWORDS] or [tokens[0]]
        confidence = 0.7
    return [FactCandidate("name", " ".join(picked), confidence)]


def _location_score(prefix: str) -> float:
    if _LOC_WEAK_TAIL.search(prefix):
        return 0.6
    if _LOC_STRONG_TAIL.search(prefix):
        return 0.9
    if _LOC_MEDIUM_TAIL.search(prefix):
        return 0.8
    return 0.0


def _extract_locations(clause: str, negative: bool) -> list[FactCandidate]:
    found = find_known_locations(clause)
    if not found:
        # Dự phòng cho địa danh ngoài danh sách: cần động từ cư trú rõ + cụm viết hoa không thuộc chức danh.
        match = None if negative else _LOC_UNKNOWN.search(clause)
        if not match:
            return []
        words = []
        for token in re.split(r"[,.;:!?()]", match["rest"], maxsplit=1)[0].split():
            if token[:1].isupper() or (words and token.isdigit()):
                words.append(token)
            else:
                break
        roles = [_fold(phrase) for _, phrase in _english_roles(clause) + _vietnamese_roles(clause)]
        if not words or any(_fold(words[0]) in role.split() for role in roles):
            return []
        return [FactCandidate("location", " ".join(words[:4]), 0.75 if match["strong"] else 0.7)]

    candidates: list[FactCandidate] = []
    handled: set[int] = set()
    # "từ A sang B": A là nơi cũ, B là nơi mới.
    for (old, old_pos), (new, new_pos) in zip(found, found[1:]):
        gap = clause[old_pos + len(old) : new_pos]
        if _LOC_FROM.search(clause[:old_pos]) and _LOC_FROM_TO_GAP.match(gap):
            candidates += [FactCandidate("location", old, 0.9, True), FactCandidate("location", new, 0.9)]
            handled |= {old_pos, new_pos}
    for name, pos in found:
        if pos in handled:
            continue
        if negative:
            candidates.append(FactCandidate("location", name, 0.85, True))
            continue
        score = _location_score(clause[:pos])
        if score:
            candidates.append(FactCandidate("location", name, score))
    return candidates


def _english_roles(clause: str) -> list[tuple[int, str]]:
    """Chức danh tiếng Anh: tối đa 3 từ bổ nghĩa ASCII (lexicon hoặc có chữ hoa/số) + head noun."""

    roles = []
    for match in _ROLE_HEAD_EN.finditer(clause):
        spans = list(re.finditer(r"\S+", clause[: match.start()]))
        start, modifiers = match.start(), []
        while spans and len(modifiers) < 3:
            token = spans[-1].group(0)
            ascii_word = re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9+#./-]*", token)
            if ascii_word and (token.lower() in _ROLE_MODIFIERS or any(c.isupper() or c.isdigit() for c in token)):
                modifiers.insert(0, token)
                start = spans.pop().start()
            else:
                break
        roles.append((start, " ".join(modifiers + [match.group(0)])))
    return roles


def _vietnamese_roles(clause: str) -> list[tuple[int, str]]:
    roles = []
    for match in _ROLE_VI.finditer(clause):
        following = re.split(r"[,.;:!?()]", clause[match.end() :], maxsplit=1)[0]
        phrase = " ".join([match.group(0), *_value_tokens(following, 3)])
        roles.append((match.start(), phrase))
    return roles


def _extract_professions(clause: str, negative: bool) -> list[FactCandidate]:
    candidates = []
    for start, phrase in sorted(_english_roles(clause) + _vietnamese_roles(clause)):
        trigger = _ROLE_TRIGGER_TAIL.search(clause[:start])
        if not trigger:
            continue
        if negative:
            candidates.append(FactCandidate("profession", phrase, 0.85, True))
        else:
            candidates.append(FactCandidate("profession", phrase, 0.8 if _fold(trigger["trigger"]) == "là" else 0.9))
    return candidates


def _extract_style(sentence: str) -> list[FactCandidate]:
    if not _STYLE_TRIGGER.search(sentence):
        return []
    candidates = []
    for name, pattern in _STYLE_FEATURES:
        for match in pattern.finditer(sentence):
            negated = bool(_STYLE_NEGATOR.search(sentence[: match.start()]))
            if name == "dạng bullet":
                count = _BULLET_COUNT.search(sentence)
                value = f"{count.group(1)} bullet" if count and not negated else name
            else:
                value = name
            candidates.append(FactCandidate("response_style", value, 0.85, negated))
            break
    if _NOT_RAMBLING.search(sentence):
        candidates.append(FactCandidate("response_style", "ngắn gọn", 0.85))
    return candidates


def _extract_favorites(sentence: str) -> list[FactCandidate]:
    candidates = []
    for pattern, key in ((_FAV_DRINK, "favorite_drink"), (_FAV_FOOD, "favorite_food")):
        match = pattern.search(sentence)
        value = _cut_value(match["v"]) if match else None
        if value:
            candidates.append(FactCandidate(key, value, 0.95))
    match = _LIKE_CONSUME.search(sentence)
    value = _cut_value(match["v"]) if match else None
    if value:
        key = "favorite_drink" if _fold(match["kind"]) == "uống" else "favorite_food"
        candidates.append(FactCandidate(key, value, 0.85))
    match = _PET.search(sentence)
    value = _cut_value(match["v"], max_words=5) if match else None
    if value:
        candidates.append(FactCandidate("pet", value, 0.9))
    return candidates


def _extract_interests(sentence: str) -> list[FactCandidate]:
    match = _INTEREST.search(sentence)
    if not match:
        return []
    confidence = 0.6 if re.match(r"học|tìm hiểu", match["verb"], re.I) else 0.8
    body = _INTEREST_CUT.split(match["v"], maxsplit=1)[0]
    candidates = []
    for raw in _ITEM_SPLIT.split(body):
        item = re.sub(r"^(?:và|cả|các|những|thêm)\s+", "", raw.strip(), flags=re.I).strip()
        words = item.split()
        if not words or len(words) > 4 or _ITEM_REJECT.search(item):
            continue
        if _DRINK_WORDS.search(item):
            candidates.append(FactCandidate("favorite_drink", item, 0.75))
        elif _FOOD_WORDS.search(item):
            candidates.append(FactCandidate("favorite_food", item, 0.75))
        elif _TECH_WORDS.search(item) or re.search(r"[A-Z]", item):
            candidates.append(FactCandidate("interests", item, confidence))
        else:
            candidates.append(FactCandidate("hobbies", item, confidence))
    return candidates


def _best_per_field(candidates: list[FactCandidate]) -> list[FactCandidate]:
    """Trong một câu: field đơn trị chỉ giữ ứng viên tin cậy nhất (hoà -> ứng viên sau)."""

    best: dict[str, FactCandidate] = {}
    kept: list[FactCandidate] = []
    for cand in candidates:
        if cand.field in LIST_FIELDS or cand.retract:
            kept.append(cand)
        elif cand.field not in best or cand.confidence >= best[cand.field].confidence:
            best[cand.field] = cand
    return kept + list(best.values())


def extract_fact_candidates(message: str) -> list[FactCandidate]:
    """Tách câu -> bỏ câu hỏi -> tách mệnh đề -> gán fact kèm độ tin cậy và chiều correction."""

    results: list[FactCandidate] = []
    for sentence in split_sentences(message):
        if is_question(sentence):
            continue
        folded = _fold(sentence)
        hypothetical = bool(_HYPOTHETICAL_HEAD.match(folded))
        penalty = 0.3 if _HEDGE.search(folded) else 0.0
        found: list[FactCandidate] = _extract_style(sentence)
        if not hypothetical:
            found += _extract_favorites(sentence) + _extract_interests(sentence)
            previous: list[FactCandidate] = []
            for clause in (c for c in _CLAUSE_SPLIT.split(sentence) if c.strip()):
                noise = bool(_NOISE.search(clause))
                negative = bool(_NEGATIVE.search(clause))
                clause_facts = _extract_name(clause) if not negative else []
                clause_facts += _extract_locations(clause, negative) + _extract_professions(clause, negative)
                if not clause_facts and previous and (noise or (negative and _BACKREF.search(clause))):
                    # "..., nhưng đó chỉ là câu đùa" / "..., mình không sống ở đó" -> vô hiệu mệnh đề trước.
                    found = [c for c in found if c not in previous]
                if noise:
                    clause_facts = []
                found += clause_facts
                previous = clause_facts
        for cand in _best_per_field(found):
            confidence = round(max(0.0, cand.confidence - penalty), 2)
            results.append(FactCandidate(cand.field, _clean_value(cand.value), confidence, cand.retract))
    return [c for c in results if c.value]


def extract_profile_signals(message: str, threshold: float = DEFAULT_CONFIDENCE_THRESHOLD) -> ProfileSignals:
    """Gộp ứng viên theo thứ tự xuất hiện; chỉ nhận ứng viên có confidence >= threshold."""

    updates: dict[str, list[str]] = {}
    retractions: dict[str, list[str]] = {}
    for cand in extract_fact_candidates(message):
        if cand.confidence < threshold:
            continue
        target, other = (retractions, updates) if cand.retract else (updates, retractions)
        if cand.field not in LIST_FIELDS and not cand.retract:
            target[cand.field] = []
        values = target.setdefault(cand.field, [])
        if not any(_same(v, cand.value) for v in values):
            values.append(cand.value)
        if cand.field in other:
            other[cand.field] = [v for v in other[cand.field] if not _same(v, cand.value)]
            if not other[cand.field]:
                del other[cand.field]
    return ProfileSignals(
        updates={k: LIST_SEPARATOR.join(v) for k, v in updates.items() if v},
        retractions={k: v for k, v in retractions.items() if v},
    )


def extract_profile_updates(message: str) -> dict[str, str]:
    """Chuyển câu người dùng thành fact ổn định `{field: value}`.

    - Bỏ câu hỏi, câu giả định ("Nếu..."), nơi đi họp/công tác, câu đùa, chuyện của người khác.
    - Đính chính ("không còn ở A, giờ ở B", "từ A sang B") chỉ trả về giá trị mới.
    - Chỉ trả fact có độ tin cậy >= ngưỡng mặc định của lab (0.7).
    Muốn biết cả giá trị bị rút lại, dùng `extract_profile_signals`.
    """

    return dict(extract_profile_signals(message).updates)


def _style_rank(item: str) -> int:
    canonical = "dạng bullet" if item.endswith("bullet") else item
    return _STYLE_ORDER.index(canonical) if canonical in _STYLE_ORDER else len(_STYLE_ORDER)


def _merge_list(key: str, existing: list[str], new: list[str]) -> list[str]:
    """Gộp danh sách: mục nhắc lại được đưa về cuối (mới nhất); style có luật riêng.

    - "N bullet" thay mọi mục bullet cũ; "dạng bullet" chung chung không ghi đè "3 bullet".
    - "ngắn gọn" và "chi tiết" loại trừ nhau.
    """

    result = list(existing)
    for item in new:
        if key == "response_style":
            if item.endswith("bullet"):
                if item == "dạng bullet" and any(re.fullmatch(r"\d+ bullet", r) for r in result):
                    continue
                result = [r for r in result if not r.endswith("bullet")]
            result = [r for r in result if r != _STYLE_CONFLICTS.get(item)]
        result = [r for r in result if not _same(r, item)] + [item]
    if key == "response_style":
        result.sort(key=_style_rank)
    return result[-LIST_CAPS.get(key, 8) :]


def merge_facts(current: dict[str, str], signals: ProfileSignals) -> dict[str, str]:
    """Áp correction trước (xoá giá trị cũ khớp), rồi ghi fact mới; field danh sách được gộp."""

    facts = dict(current)
    for key, values in signals.retractions.items():
        if key in LIST_FIELDS:
            kept = [item for item in split_items(facts.get(key, "")) if not any(_same(item, v) for v in values)]
            if kept:
                facts[key] = LIST_SEPARATOR.join(kept)
            else:
                facts.pop(key, None)
        elif any(_same(facts.get(key), v) for v in values):
            facts.pop(key)
    for key, value in signals.updates.items():
        if key in LIST_FIELDS:
            facts[key] = LIST_SEPARATOR.join(_merge_list(key, split_items(facts.get(key, "")), split_items(value)))
        else:
            facts[key] = value
    return facts


# ---------------------------------------------------------------------------
# Compact memory
# ---------------------------------------------------------------------------


def _salience(sentence: str) -> int:
    """Số token mang thông tin: viết hoa (không tính chữ đầu câu) hoặc có chữ số."""

    tokens = sentence.split()
    return sum(1 for i, t in enumerate(tokens) if any(c.isdigit() for c in t) or (i and t[:1].isupper()))


def _key_points(messages: list[dict[str, str]]) -> list[str]:
    """Mỗi message user -> một câu khẳng định giàu thông tin nhất, cắt ngắn."""

    notes: list[str] = []
    for message in messages:
        if message.get("role") != "user":
            continue
        sentences = [s for s in split_sentences(message.get("content", "")) if not is_question(s)]
        sentences = [s for s in sentences if len(s.split()) >= 3] or sentences
        if not sentences:
            continue
        best = max(sentences, key=lambda s: (_salience(s), -sentences.index(s)))
        note = _truncate(best, NOTE_MAX_CHARS)
        if note and note not in notes:
            notes.append(note)
    return notes


def _facts_line(facts: dict[str, str]) -> str:
    return "; ".join(f"{FIELD_LABELS.get(k, k)}={v}" for k, v in facts.items())


def _render_summary(facts: dict[str, str], notes: list[str], compressed: int, budget: int | None = None,
                    max_items: int = SUMMARY_MAX_NOTES) -> tuple[str, list[str]]:
    """Render summary: fact luôn giữ; ghi chú mới nhất được ưu tiên trong ngân sách token."""

    head = [f"Đã nén {compressed} tin nhắn cũ."]
    if facts:
        head.append(f"Fact: {_facts_line(facts)}")
    kept: list[str] = []
    for note in reversed(notes):
        if len(kept) >= max_items:
            break
        candidate = "\n".join(head + ["Ý chính: " + " | ".join([note, *kept])])
        if budget is not None and kept and estimate_tokens(candidate) > budget:
            break
        kept.insert(0, note)
    lines = head + (["Ý chính: " + " | ".join(kept)] if kept else [])
    return "\n".join(lines), kept


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Summary heuristic cho một đoạn lịch sử cũ.

    - Dòng `Fact:` gộp fact ổn định trích từ các message user (đã xử lý correction).
    - Dòng `Ý chính:` giữ tối đa `max_items` câu giàu thông tin nhất (mỗi message một câu, cắt ngắn).
    Không chép nguyên văn lịch sử nên summary ngắn hơn phần bị thay thế ở luồng dài.
    """

    if not messages:
        return ""
    facts: dict[str, str] = {}
    for message in messages:
        if message.get("role") == "user":
            facts = merge_facts(facts, extract_profile_signals(message.get("content", "")))
    summary, _ = _render_summary(facts, _key_points(messages), len(messages), max_items=max_items)
    return summary


@dataclass
class CompactMemoryManager:
    """Compact memory theo thread.

    - Giữ nguyên văn `keep_messages` message gần nhất.
    - Khi (summary + messages) vượt `threshold_tokens` và có phần cũ hơn recent: chuyển phần cũ
      vào summary, kế thừa fact/ghi chú của summary trước, tăng counter đúng thread đó.
    - `threshold_tokens` là ngưỡng kích hoạt, không phải trần tuyệt đối (recent có thể dài hơn).
    """

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _thread(self, thread_id: str) -> dict[str, object]:
        return self.state.setdefault(
            thread_id,
            {"messages": [], "summary": "", "compactions": 0, "facts": {}, "notes": [], "compressed": 0},
        )

    def _context_tokens(self, thread: dict[str, object]) -> int:
        return estimate_tokens(thread["summary"]) + sum(estimate_tokens(m["content"]) for m in thread["messages"])

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self._thread(thread_id)
        thread["messages"].append({"role": str(role), "content": str(content)})
        if self._context_tokens(thread) > self.threshold_tokens:
            self._compact(thread)

    def _compact(self, thread: dict[str, object]) -> bool:
        keep = max(0, int(self.keep_messages))
        messages: list[dict[str, str]] = thread["messages"]
        if len(messages) <= keep:
            return False  # không có lịch sử cũ để nén -> không tăng counter
        split = len(messages) - keep
        old, recent = messages[:split], messages[split:]
        facts = thread["facts"]
        for message in old:
            if message["role"] == "user":
                facts = merge_facts(facts, extract_profile_signals(message["content"]))
        thread["facts"] = facts
        thread["compressed"] += len(old)
        budget = max(32, int(self.threshold_tokens) // 3)
        new_notes = _key_points(old)
        notes = [n for n in thread["notes"] if n not in new_notes] + new_notes  # bỏ trùng, giữ bản mới nhất
        thread["summary"], thread["notes"] = _render_summary(facts, notes, thread["compressed"], budget)
        thread["messages"] = list(recent)
        thread["compactions"] += 1
        return True

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self.state.get(thread_id)
        if thread is None:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": [dict(m) for m in thread["messages"]],
            "summary": thread["summary"],
            "compactions": thread["compactions"],
        }

    def compaction_count(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        return int(thread["compactions"]) if thread else 0


# ---------------------------------------------------------------------------
# Truy xuất memory cho câu hỏi recall (dùng chung cho hai agent offline)
# ---------------------------------------------------------------------------

ANSWER_LABELS = {
    "name": "tên",
    "location": "nơi ở hiện tại",
    "profession": "nghề nghiệp hiện tại",
    "response_style": "style trả lời bạn thích",
    "interests": "mối quan tâm kỹ thuật",
    "hobbies": "sở thích khác",
    "favorite_drink": "đồ uống yêu thích",
    "favorite_food": "món ăn yêu thích",
    "pet": "thú cưng",
}
_RECALL_INTENTS = (
    ("name", re.compile(r"(?<!\w)tên(?!\w)", re.I)),
    ("location", re.compile(r"nơi ở|ở đâu|đang sống|đang ở|còn ở|sống ở|chỗ ở|nơi .{0,15}sống|địa chỉ|ở chỗ nào", re.I)),
    ("profession", re.compile(r"nghề|làm gì|công việc", re.I)),
    ("response_style", re.compile(r"style|kiểu trả lời|cách trả lời|phong cách|trả lời (?:như thế nào|ra sao|thế nào)", re.I)),
    ("interests", re.compile(r"quan tâm|thích gì|đam mê", re.I)),
    ("hobbies", re.compile(r"sở thích|ngoài kỹ thuật|thích làm gì", re.I)),
    ("favorite_drink", re.compile(r"đồ uống|thức uống|nước uống|uống gì", re.I)),
    ("favorite_food", re.compile(r"món ăn|đồ ăn|ăn gì|món (?:yêu thích|ruột)", re.I)),
    ("pet", re.compile(r"nuôi|thú cưng|con gì", re.I)),
)
_IDENTITY = re.compile(r"là ai|về mình|biết .{0,40} không|giới thiệu", re.I)
_IDENTITY_FIELDS = ("name", "profession", "location", "interests")
_RECALL_REQUEST = re.compile(
    r"^(?:bạn\s+)?(?:(?:hãy|thử|có thể|giúp mình)\s+)*(?:nhắc lại|nhớ lại|tóm tắt|kể lại|liệt kê|cho (?:mình|tôi|em) biết)"
    r"|(?:nhắc lại|nhớ lại|tóm tắt|kể lại|liệt kê)\s+(?:giúp|cho|hộ)\s+(?:mình|tôi|em)",
    re.I,
)
_YES_NO_LOCATION = re.compile(r"(?:còn|có|vẫn|đang)\s+(?:sống\s+)?ở\s+.+\s+không\s*\??$", re.I)
_RETRIEVAL_STOPWORDS = frozenset(
    """mình bạn tôi em là gì và có không của cho với được đã đang sẽ thì này đó nào như một các những
    lại giúp nhắc nhớ hãy thử về trong ở từ khi nếu""".split()
)


def is_recall_request(message: str) -> bool:
    return any(is_question(s) or _RECALL_REQUEST.search(_fold(s)) for s in split_sentences(message))


def detect_recall_fields(message: str) -> list[str]:
    """Field mà câu hỏi đang hỏi, theo thứ tự xuất hiện trong câu."""

    hits = []
    for key, pattern in _RECALL_INTENTS:
        match = pattern.search(message)
        if match:
            hits.append((match.start(), key))
    fields = [key for _, key in sorted(hits)]
    if _IDENTITY.search(message):
        fields += [key for key in _IDENTITY_FIELDS if key not in fields]
    return fields


def _content_terms(text: str) -> set[str]:
    return {w for w in re.findall(r"\w+", _fold(text)) if len(w) > 1 and w not in _RETRIEVAL_STOPWORDS}


def retrieve_snippet(question: str, texts: list[str], min_overlap: int = 2) -> str | None:
    """Tìm câu khẳng định trùng nhiều từ nội dung nhất với câu hỏi (short-term / summary)."""

    terms = _content_terms(question)
    best, best_score = None, 0
    for text in texts:
        for sentence in split_sentences(text.replace(" | ", "\n")):
            if is_question(sentence):
                continue
            score = len(terms & _content_terms(sentence))
            if score > best_score:
                best, best_score = sentence, score
    return _truncate(best, 160) if best and best_score >= min_overlap else None


def answer_from_memory(message: str, facts: dict[str, str], context_texts: list[str], source: str) -> str | None:
    """Trả lời câu hỏi recall từ fact đã nhớ; None nếu message không phải câu hỏi/yêu cầu nhắc lại."""

    fields = detect_recall_fields(message) if is_recall_request(message) else []
    if fields:
        known = [k for k in fields if facts.get(k)]
        missing = [ANSWER_LABELS[k] for k in fields if not facts.get(k)]
        prefix = ""
        if "location" in known and _YES_NO_LOCATION.search(_fold(message)):
            asked = {_fold(name) for name, _ in find_known_locations(message)}
            prefix = "Đúng, " if _fold(facts["location"]) in asked else "Không, "
        parts = [f"{ANSWER_LABELS[k]}: {facts[k]}" for k in known]
        if parts:
            lead = f"{prefix}{source[:1].lower()}{source[1:]}" if prefix else source
            text = f"{lead}: " + "; ".join(parts) + "."
            return text + (f" Chưa có thông tin về {', '.join(missing)}." if missing else "")
        return f"{source}, mình chưa có thông tin về {', '.join(missing)}."
    if "?" in message:
        snippet = retrieve_snippet(message, context_texts)
        return f"Trong ngữ cảnh hiện có: {snippet}" if snippet else "Mình chưa có thông tin để trả lời câu này."
    return None


def acknowledge(signals: ProfileSignals, scope: str) -> str:
    """Phản hồi ngắn cho lượt không phải câu hỏi."""

    if signals.updates:
        return f"{scope}: " + "; ".join(f"{ANSWER_LABELS.get(k, k)}: {v}" for k, v in signals.updates.items()) + "."
    if signals.retractions:
        return "Đã bỏ thông tin cũ về " + ", ".join(ANSWER_LABELS.get(k, k) for k in signals.retractions) + "."
    return "Đã ghi nhận."
