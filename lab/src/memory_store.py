from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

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

# Field dạng "danh sách": giữ N ghi chú gần nhất thay vì ghi đè (preference thường được nói
# nhiều lần với cách diễn đạt khác nhau). Field còn lại là single-value: giá trị mới thay cũ.
LIST_FIELDS = {"response_style": 5, "interests": 3}
LIST_SEPARATOR = " | "


def estimate_tokens(text: str) -> int:
    """Ước lượng token ổn định: ~4 ký tự / token, làm tròn lên; chuỗi rỗng → 0.

    Dùng chung cho cả hai agent và benchmark để mọi con số cùng một thước đo.
    """

    stripped = (text or "").strip()
    if not stripped:
        return 0
    return max(1, math.ceil(len(stripped) / 4))


# ---------------------------------------------------------------------------
# Persistent profile: một `User.md` cho mỗi user
# ---------------------------------------------------------------------------

_SAFE_ID = re.compile(r"[^A-Za-z0-9_-]+")
_FACT_LINE = re.compile(r"^- ([a-z_]+): (.*)$", re.MULTILINE)
PROFILE_HEADER = "# User Profile\n\n"


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md`: `<root_dir>/<slug(user_id)>/User.md`."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        raw = str(user_id or "")
        slug = _SAFE_ID.sub("_", raw).strip("_")
        if not slug:
            raise ValueError(f"Unsafe or empty user id: {user_id!r}")
        if slug != raw:
            # ID đã bị chuẩn hoá: thêm hash của ID gốc để hai ID khác nhau
            # (vd. `a.b` và `a_b`) không bao giờ dùng chung một file.
            slug = f"{slug}-{hashlib.sha1(raw.encode('utf-8')).hexdigest()[:8]}"
        root = Path(self.root_dir).resolve()
        path = (root / slug / "User.md").resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"User path escapes profile root: {user_id!r}")
        return path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_bytes().decode("utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Ghi bytes để không bị Windows đổi `\n` → `\r\n` (file_size phải khớp nội dung).
        path.write_bytes(content.encode("utf-8"))
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        current = self.read_text(user_id)
        if search_text not in current:
            return False
        self.write_text(user_id, current.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0

    # --- helper có cấu trúc -------------------------------------------------

    def facts(self, user_id: str) -> dict[str, str]:
        return parse_profile_facts(self.read_text(user_id))

    def upsert_fact(self, user_id: str, key: str, value: str) -> None:
        """Thêm hoặc thay một dòng `- key: value` (correction ghi đè đúng dòng cũ)."""

        current = self.read_text(user_id)
        new_line = f"- {key}: {value}"
        for match in _FACT_LINE.finditer(current):
            if match.group(1) == key:
                if match.group(0) != new_line:
                    self.edit_text(user_id, match.group(0), new_line)
                return
        if not current:
            current = PROFILE_HEADER
        elif not current.endswith("\n"):
            current += "\n"
        self.write_text(user_id, current + new_line + "\n")

    def apply_updates(self, user_id: str, updates: dict[str, str]) -> dict[str, str]:
        """Gộp updates vào hồ sơ (list field được nối, single field bị thay). Trả về facts mới."""

        if not updates:
            return self.facts(user_id)
        merged = merge_facts(self.facts(user_id), updates)
        for key, value in merged.items():
            self.upsert_fact(user_id, key, value)
        return merged


def parse_profile_facts(text: str) -> dict[str, str]:
    return {m.group(1): m.group(2).strip() for m in _FACT_LINE.finditer(text or "")}


def merge_facts(existing: dict[str, str], updates: dict[str, str]) -> dict[str, str]:
    merged = dict(existing)
    for key, value in updates.items():
        value = normalize_text(value)
        if not value:
            continue
        if key in LIST_FIELDS:
            items = [x for x in merged.get(key, "").split(LIST_SEPARATOR) if x]
            if value in items:
                items.remove(value)
            items.append(value)
            merged[key] = LIST_SEPARATOR.join(items[-LIST_FIELDS[key]:])
        else:
            merged[key] = value
    return merged


# ---------------------------------------------------------------------------
# Fact extraction
# ---------------------------------------------------------------------------

_FIRST_PERSON = re.compile(r"\b(mình|tôi|tớ|em)\b")
_THIRD_PARTY = re.compile(
    r"\b(sếp|đồng nghiệp|bố|mẹ|vợ|chồng|anh trai|chị gái|em gái|em trai|bạn bè|bạn mình|gia đình|công ty|khách hàng)\b"
)
_QUESTION = re.compile(
    r"\b(phải không|đúng không|là gì|tên gì|nghề gì|làm gì|ở đâu|như thế nào|thế nào|bao nhiêu|là ai|con gì|có biết)\b"
)
_RECALL_REQUEST = re.compile(
    r"\b(?:nhắc(?: lại)?|tóm tắt|kể lại|liệt kê)\s+(?:giúp|cho|xem|ngắn|style|tên|nơi|nghề|đồ|món|về)"
)
_CONDITIONAL = re.compile(r"^(nếu|giả sử|lỡ như|trong trường hợp)\b")
_CLAUSE_SPLIT = re.compile(r"[,;:]|\s(?:chứ|nhưng|tuy nhiên)\s")  # không dùng "còn": trùng "không còn"

# Nhiễu ở cấp mệnh đề: địa điểm/nghề xuất hiện cùng các từ này không phải fact ổn định.
_NOISE = re.compile(r"(đùa|họp|công tác|du lịch|đi chơi|ghé|thăm|ví dụ|giả sử)")
_OLD_MARKER = re.compile(
    r"(không còn|không sống|không ở|không phải|không làm|chưa từng|đã từng|\btừng\b|trước đây|trước đó|lúc đầu|ban đầu|\bcũ\b|đừng)"
)
_POST_NEGATION = re.compile(r"^\s*(chỉ là|như ví dụ|không phải|là nơi đi|là chỗ đi|trước đây)")

_LOCATION_CUE_END = re.compile(
    r"(\bở|\bsống tại|\btại|\bsang|\bđến|\btới|\bvề|nơi ở(?: hiện tại)?(?: là|:)?)\s*$"
)
# Cue phải đứng ngay trước chức danh: "làm X", "là X", "nghề X", "chuyển sang X".
_PROFESSION_CUE_END = re.compile(
    r"(\blàm|\blà|\bnghề(?: nghiệp)?|chuyển sang|\bsang|\bas)(?:\s+(?:một|1|a|an))?\s*$"
)
_PROFESSION_TITLE = re.compile(
    r"\b(?:[a-z0-9+#./-]+\s+)?(?:engineer|developer|scientist|manager|designer|analyst|architect|researcher|consultant)\b"
    r"|\b(?:kỹ sư(?:\s+(?:phần mềm|dữ liệu|ai|máy học|hệ thống))?|lập trình viên|giáo viên|giảng viên|bác sĩ|y tá|luật sư|kế toán|nhà thiết kế|nhà nghiên cứu|sinh viên)\b"
)
_NAME = re.compile(
    r"(?:^|[,:;]\s*|\b(?:mình|tôi|tớ|em)\s+)tên(?:\s+(?:mình|tôi|tớ|em))?(?:\s+là|:)?\s+"
    r"([^\s,.;:!?]+(?:\s+[^\s,.;:!?]+){0,3})"
)
_STYLE_TOPIC = re.compile(r"(trả lời|style|giải thích|trình bày|phong cách)")
_STYLE_CUE = re.compile(r"\b(muốn|hãy|ưu tiên|(?<!giải )(?<!yêu )thích)\b")
_INTEREST = re.compile(
    r"\b(?:mình|tôi|tớ|em)(?:\s+(?:đang|vẫn|rất|còn|cũng|thường|hay))*\s+(?:thích|quan tâm(?:\s+(?:nhiều|nhất))?(?:\s+(?:đến|tới))?|đam mê)\s+(.+)"
)
_DRINK = re.compile(
    r"(?:đồ uống|thức uống|nước uống)\s+(?:yêu thích|ưa thích|ruột|thích nhất)(?:\s+của\s+(?:mình|tôi))?(?:\s+nhất)?\s*(?:là|:)\s*(.+)"
)
_FOOD = re.compile(
    r"(?:món ăn|món)\s+(?:yêu thích|ưa thích|ruột|khoái khẩu|thích nhất)(?:\s+của\s+(?:mình|tôi))?(?:\s+nhất)?\s*(?:là|:)\s*(.+)"
)
_PET = re.compile(
    r"\b(?:mình|tôi|tớ|em)\s+(?:có\s+|đang\s+)?nuôi\s+(?:một\s+|1\s+)?(?:con\s+|bé\s+|chú\s+|em\s+)?(.+)"
)
_VALUE_STOP = re.compile(r"\s+(?:nhưng|vì|để|như|chứ)\s+|[,;!?]|\.\s|\.$")


def _cut_value(text: str, stop: re.Pattern[str] = _VALUE_STOP) -> str:
    match = stop.search(text)
    value = text[: match.start()] if match else text
    return value.strip(" .,:;!?")


def is_question(sentence: str) -> bool:
    low = normalize_text(sentence).lower()
    return low.endswith("?") or bool(_QUESTION.search(low)) or bool(_RECALL_REQUEST.search(low))


def _clause_bounds(low: str, pos: int) -> tuple[int, int]:
    start, end = 0, len(low)
    for match in _CLAUSE_SPLIT.finditer(low):
        if match.end() <= pos:
            start = match.end()
        elif match.start() >= pos:
            end = match.start()
            break
    return start, end


def _entity_status(low: str, start: int, end: int, prev_end: int, cue_end: re.Pattern[str] | None,
                   cue_any: re.Pattern[str] | None) -> str:
    """Phân loại một thực thể trong câu: 'current' | 'old' | 'neutral'."""

    c_start, c_end = _clause_bounds(low, start)
    clause = low[c_start:c_end]
    local_pre = low[max(c_start, prev_end):start]
    clause_pre = low[c_start:start]
    post = low[end:c_end]

    if _NOISE.search(clause) or _OLD_MARKER.search(local_pre) or re.search(r"\btừ\s*$", local_pre):
        return "old"
    if _POST_NEGATION.search(post):
        return "old"
    if _THIRD_PARTY.search(clause_pre):
        return "neutral"
    # Tiếng Việt hay lược chủ ngữ ở mệnh đề sau ("Mình không còn làm X, giờ chuyển sang Y"),
    # nên chủ ngữ ngôi thứ nhất được tìm trong toàn bộ phần câu phía trước thực thể.
    has_subject = bool(_FIRST_PERSON.search(low[:start])) or bool(re.search(r"(hiện ở|nơi ở|nghề)", clause_pre))
    if not has_subject:
        return "neutral"
    if cue_end is not None and cue_end.search(local_pre):
        return "current"
    if cue_any is not None and cue_any.search(clause_pre):
        return "current"
    return "neutral"


def _extract_location(low: str, sentence: str) -> str | None:
    current: str | None = None
    prev_end = 0
    for name, pos in find_known_locations(sentence):
        end = pos + len(name)
        if _entity_status(low, pos, end, prev_end, _LOCATION_CUE_END, None) == "current":
            current = name
        prev_end = end
    return current


def _extract_profession(low: str, sentence: str) -> str | None:
    current: str | None = None
    prev_end = 0
    for match in _PROFESSION_TITLE.finditer(low):
        status = _entity_status(low, match.start(), match.end(), prev_end, _PROFESSION_CUE_END, None)
        if status == "current":
            current = sentence[match.start():match.end()]
        prev_end = match.end()
    return current


def _extract_name(sentence: str, low: str) -> str | None:
    match = _NAME.search(low)
    if not match:
        return None
    words = sentence[match.start(1):match.end(1)].split()
    name_words: list[str] = []
    for word in words:
        if not word[:1].isupper():
            break
        name_words.append(word)
    return " ".join(name_words) or None


def _extract_style(sentence: str, low: str) -> str | None:
    if not _STYLE_TOPIC.search(low):
        return None
    cues = list(_STYLE_CUE.finditer(low))
    if not cues:
        return None
    snippet = sentence[cues[-1].end():].strip(" .,:;!?")
    snippet = re.sub(r"^(bạn|mình)\s+", "", snippet, flags=re.IGNORECASE)
    # "muốn bạn nhớ style..." là yêu cầu ghi nhớ, không mô tả style cụ thể.
    if len(snippet.split()) < 2 or "nhớ" in snippet.lower():
        return None
    return snippet


def _extract_interest(sentence: str, low: str) -> str | None:
    if re.search(r"không\s+(?:còn\s+)?(?:thích|quan tâm)", low):
        return None
    match = _INTEREST.search(low)
    if not match:
        return None
    value = _cut_value(sentence[match.start(1):], re.compile(r"\s+(?:vì|để|nhưng)\s+|[;!?]|\.\s|\.$"))
    if not value or re.match(r"(cách|câu trả lời|các câu trả lời|style|kiểu|không|hơn|là)\b", value.lower()):
        return None
    return value[:120]


def extract_profile_updates(message: str) -> dict[str, str]:
    """Chuyển lời người dùng thành fact ổn định theo `PROFILE_FIELDS`.

    - Bỏ câu hỏi và câu yêu cầu nhắc lại (không lưu câu hỏi thành fact).
    - Câu điều kiện ("Nếu ...") không tạo fact về tên/nơi ở/nghề.
    - Địa điểm/nghề được xét theo mệnh đề: "không còn ở X", "từ X sang Y", "trước đó có nhắc X"
      → X là fact cũ; "X chỉ là nơi đi họp", "X chỉ là câu đùa" → nhiễu; chỉ giá trị "current"
      cuối cùng trong message được ghi (đính chính luôn thắng giá trị cũ).
    """

    return {key: value for key, (value, _conf) in extract_scored_profile_updates(message).items()}


# ---------------------------------------------------------------------------
# Bonus B1 — confidence cho từng fact
# ---------------------------------------------------------------------------

# Câu dè dặt / dự định tương lai: chưa phải fact hiện tại.
_HEDGE = re.compile(
    r"\b(có lẽ|hình như|chắc là|không chắc|có thể|đang cân nhắc|cân nhắc|dự định|định|sắp|sẽ|"
    r"tháng sau|tuần sau|năm sau|sau này|biết đâu|đang tính)\b"
)
# Câu khẳng định mạnh / đính chính tường minh.
_STRONG = re.compile(r"(đính chính|không còn|hiện tại|hiện ở|\bgiờ\b|nhớ là|vẫn là|vẫn ở|chính xác là)")
CONF_HEDGED = 0.4
CONF_STRONG = 0.95
CONF_DEFAULT = 0.8
CONF_PREFERENCE = 0.75  # style/interests: trích nguyên văn nên kém chắc chắn hơn field có cấu trúc


def sentence_confidence(sentence: str, key: str) -> float:
    low = normalize_text(sentence).lower()
    if _HEDGE.search(low):
        return CONF_HEDGED
    if _STRONG.search(low):
        return CONF_STRONG
    return CONF_PREFERENCE if key in LIST_FIELDS else CONF_DEFAULT


def extract_scored_profile_updates(message: str) -> dict[str, tuple[str, float]]:
    """Như `extract_profile_updates` nhưng kèm confidence 0–1 cho mỗi fact.

    Trong cùng message, giá trị sau thay giá trị trước (đính chính thắng), trừ khi giá trị sau
    là câu dè dặt còn giá trị trước thì chắc chắn.
    """

    updates: dict[str, tuple[str, float]] = {}

    def put(key: str, value: str, sentence: str) -> None:
        conf = sentence_confidence(sentence, key)
        previous = updates.get(key)
        if previous and conf < 0.5 <= previous[1]:
            return
        updates[key] = (value, conf)

    for sentence in split_sentences(message):
        if is_question(sentence):
            continue
        low = sentence.lower()
        style = _extract_style(sentence, low)
        if style:
            put("response_style", style, sentence)
        interest = _extract_interest(sentence, low)
        if interest:
            put("interests", interest, sentence)
        if _CONDITIONAL.search(low):
            continue
        name = _extract_name(sentence, low)
        if name:
            put("name", name, sentence)
        location = _extract_location(low, sentence)
        if location:
            put("location", location, sentence)
        profession = _extract_profession(low, sentence)
        if profession:
            put("profession", profession, sentence)
        for key, pattern in (("favorite_drink", _DRINK), ("favorite_food", _FOOD), ("pet", _PET)):
            match = pattern.search(low)
            if match:
                value = _cut_value(sentence[match.start(1):])
                if value and not re.match(r"(gì|con gì|nào)\b", value.lower()):
                    put(key, value, sentence)
    return updates


def filter_by_confidence(scored: dict[str, tuple[str, float]], threshold: float
                         ) -> tuple[dict[str, str], dict[str, tuple[str, float]]]:
    """Tách fact đủ tin cậy (ghi vào User.md) và fact bị loại (chỉ báo lại, không ghi)."""

    accepted = {k: v for k, (v, c) in scored.items() if c >= threshold}
    rejected = {k: (v, c) for k, (v, c) in scored.items() if c < threshold}
    return accepted, rejected


# ---------------------------------------------------------------------------
# Bonus B2 — memory decay có kiểm soát
# ---------------------------------------------------------------------------

DAY_SECONDS = 86_400


@dataclass(frozen=True)
class DecayPolicy:
    """Fact bị quên khi: không được nhắc lại quá `ttl_seconds` VÀ số lần xác nhận < `min_confirmations`.

    Fact được nhắc nhiều lần (đủ `min_confirmations`) coi là ổn định và không decay.
    `protected_fields` (mặc định: tên) không bao giờ decay.
    """

    ttl_seconds: float = 30 * DAY_SECONDS
    min_confirmations: int = 2
    protected_fields: frozenset[str] = frozenset({"name"})


def _meta_path(store: UserProfileStore, user_id: str) -> Path:
    return store.path_for(user_id).with_name("User.meta.json")


def read_fact_meta(store: UserProfileStore, user_id: str) -> dict[str, dict[str, float]]:
    path = _meta_path(store, user_id)
    if not path.exists():
        return {}
    return json.loads(path.read_bytes().decode("utf-8"))


def _write_fact_meta(store: UserProfileStore, user_id: str, meta: dict[str, dict[str, float]]) -> None:
    path = _meta_path(store, user_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json.dumps(meta, ensure_ascii=False, sort_keys=True).encode("utf-8"))


def touch_facts(store: UserProfileStore, user_id: str, keys: list[str], now: float) -> None:
    """Ghi nhận các field vừa được người dùng khẳng định lại tại thời điểm `now`."""

    if not keys:
        return
    meta = read_fact_meta(store, user_id)
    for key in keys:
        entry = meta.setdefault(key, {"count": 0, "last": now})
        entry["count"] = int(entry["count"]) + 1
        entry["last"] = now
    _write_fact_meta(store, user_id, meta)


def remove_fact(store: UserProfileStore, user_id: str, key: str) -> bool:
    for match in _FACT_LINE.finditer(store.read_text(user_id)):
        if match.group(1) == key:
            return store.edit_text(user_id, match.group(0) + "\n", "") or store.edit_text(user_id, match.group(0), "")
    return False


def apply_decay(store: UserProfileStore, user_id: str, policy: DecayPolicy, now: float) -> list[str]:
    """Xoá fact hết hạn khỏi User.md; trả về danh sách field đã quên. Xác định theo `now`."""

    meta = read_fact_meta(store, user_id)
    forgotten = []
    for key in list(store.facts(user_id)):
        entry = meta.get(key)
        if key in policy.protected_fields or entry is None:
            continue  # không có metadata → không đủ căn cứ để quên
        expired = now - float(entry["last"]) > policy.ttl_seconds
        if expired and int(entry["count"]) < policy.min_confirmations and remove_fact(store, user_id, key):
            forgotten.append(key)
            meta.pop(key, None)
    if forgotten:
        _write_fact_meta(store, user_id, meta)
    return forgotten


# ---------------------------------------------------------------------------
# Trả lời từ facts (dùng chung cho offline response của cả hai agent)
# ---------------------------------------------------------------------------

_FIELD_QUERIES = {
    "name": r"\btên\b|là ai",
    "location": r"ở đâu|nơi ở|\bsống\b|đang ở|còn ở|chỗ ở",
    "profession": r"nghề|làm gì|công việc|là ai",
    "response_style": r"style|kiểu trả lời|trả lời|phong cách",
    "interests": r"quan tâm|sở thích|là ai",
    "favorite_drink": r"đồ uống|thức uống|\buống\b",
    "favorite_food": r"món ăn|ăn gì|\bmón\b",
    "pet": r"\bnuôi\b|thú cưng|con gì",
}


def requested_fields(message: str) -> list[str]:
    low = normalize_text(message).lower()
    return [key for key, pattern in _FIELD_QUERIES.items() if re.search(pattern, low)]


def answer_from_facts(facts: dict[str, str], message: str) -> str:
    """Câu trả lời xác định: nếu là câu hỏi/yêu cầu nhắc lại → liệt kê đúng field được hỏi."""

    asks = requested_fields(message)
    if not asks or not any(is_question(s) for s in split_sentences(message)):
        return ""
    lines, missing = [], []
    for key in asks:
        value = facts.get(key)
        if value:
            lines.append(f"- {PROFILE_FIELDS[key]}: {value.replace(LIST_SEPARATOR, '; ')}")
        else:
            missing.append(PROFILE_FIELDS[key])
    if missing:
        lines.append(f"- Chưa có thông tin: {', '.join(missing)}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Compact memory
# ---------------------------------------------------------------------------

NOTE_CHARS = 90


def _collect_facts(messages: list[dict[str, str]], facts: dict[str, str] | None = None) -> dict[str, str]:
    result = dict(facts or {})
    for message in messages:
        if message.get("role") == "user":
            result = merge_facts(result, extract_profile_updates(message.get("content", "")))
    return result


def _make_note(message: dict[str, str]) -> str:
    text = normalize_text(message.get("content", ""))
    if len(text) > NOTE_CHARS:
        text = text[:NOTE_CHARS].rstrip() + "…"
    return f"{message.get('role', 'user')}: {text}"


def _render_summary(facts: dict[str, str], notes: list[str]) -> str:
    parts = []
    if facts:
        parts.append("Facts: " + "; ".join(f"{PROFILE_FIELDS.get(k, k)}={v}" for k, v in facts.items()))
    if notes:
        parts.append("Earlier: " + " / ".join(notes))
    return "\n".join(parts)


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Summary heuristic: fact ổn định (không bao giờ bị cắt) + ghi chú ngắn của `max_items` message cuối."""

    notes = [_make_note(m) for m in messages][-max_items:] if max_items > 0 else []
    return _render_summary(_collect_facts(messages), notes)


@dataclass
class CompactMemoryManager:
    """Giữ nguyên `keep_messages` message gần nhất; khi context vượt ngưỡng, nén phần cũ vào summary.

    Summary có hai phần: `facts` (kế thừa qua mọi lần nén, correction ghi đè) và `notes`
    (cửa sổ cuộn `max_notes` ghi chú ngắn) nên kích thước summary bị chặn trên.
    """

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)
    max_notes: int = 6

    def _thread(self, thread_id: str) -> dict[str, object]:
        return self.state.setdefault(
            thread_id, {"messages": [], "summary": "", "compactions": 0, "facts": {}, "notes": []}
        )

    def context_tokens(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        if not thread:
            return 0
        return estimate_tokens(thread["summary"]) + sum(estimate_tokens(m["content"]) for m in thread["messages"])

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self._thread(thread_id)
        thread["messages"].append({"role": role, "content": content})
        keep = max(0, self.keep_messages)
        if self.context_tokens(thread_id) > self.threshold_tokens and len(thread["messages"]) > keep:
            self._compact(thread, keep)

    def _compact(self, thread: dict[str, object], keep: int) -> None:
        messages: list[dict[str, str]] = thread["messages"]
        cut = len(messages) - keep
        old, thread["messages"] = messages[:cut], messages[cut:]
        thread["facts"] = _collect_facts(old, thread["facts"])
        thread["notes"] = (thread["notes"] + [_make_note(m) for m in old])[-self.max_notes:]
        thread["summary"] = _render_summary(thread["facts"], thread["notes"])
        thread["compactions"] += 1

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self.state.get(thread_id)
        if not thread:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": [dict(m) for m in thread["messages"]],
            "summary": thread["summary"],
            "compactions": thread["compactions"],
        }

    def compaction_count(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        return int(thread["compactions"]) if thread else 0
