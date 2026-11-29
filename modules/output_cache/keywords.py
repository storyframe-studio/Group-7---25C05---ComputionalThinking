"""Topic keywords for the Output Cache / Reuse Manager (presentation, Pattern 1: same question, different format).

Abstraction used to derive the module:
  REMOVE  what differs between two requests for the same content: the format, the duration, the budget and the
          request wording ("Make a 90-second infographic video about ...").
  KEEP    what repeats: the content words of the topic.
  BUILD   a small, deterministic KEY (a set of terms) that two requests for the same topic share.

No LLM, no network, no randomness: the same text always gives the same key (R2, "transparent and testable").

Three levels of normalisation, so the benchmark can show what each one buys (docs/iteration-log-cache.md):
  v0  the whole text, lower-cased, punctuation removed         -> equality only
  v1  request frame removed + stop words removed               -> set of words
  v2  v1 + Vietnamese tone marks folded + English suffix rules  -> set of stems

The request frame is removed ONLY where it works as a frame (leading verb, "... video about", "as an animation",
"60 seconds", "low budget"). A format word inside the topic itself ("how animation works") is kept, the same
principle as Router v3 (e): the topic must not act as a command.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Optional

from modules.scene_segmenter.segmenter import STOPWORDS as _EN_STOP
from modules.voice_library.language import detect_language

_WORD = re.compile(r"[^\W_]+", re.UNICODE)

_FORMAT = r"info-?graphics?|inforgraphics?|đồ họa thông tin|animat(?:ion|ed|e)s?|hoạt hình|hybrid"
_MEDIUM = r"video|videos|clip|clips|film|phim"

# ---- request frame (everything here is removed from the text BEFORE tokenising) --------------------------------
_BRACKET_FMT = re.compile(rf"[\[(]\s*(?:{_FORMAT})\s*[\])]")
_QTY_WORD = re.compile(r"(?<![\w.,])\d+(?:[.,]\d+)*\s*-?\s*(?:seconds?|secs?|minutes?|mins?|hours?|hrs?|credits?|"
                       r"giây|phút|giờ|tín dụng)(?!\w)")
_QTY_ATTACHED = re.compile(r"(?<![\w.,])\d{1,3}[sh]\b")                 # 150s, 2h  (never 1990s: at most 3 digits)
_BUDGET = re.compile(r"\b(?:low|small|tiny|cheap|limited|tight|high|big|large)[\s-]+budget\b"
                     r"|\bngân sách\s+(?:thấp|nhỏ|ít|cao|lớn)\b")
_MAKE_IT = re.compile(rf"\b(?:make|convert|turn|render|produce|create)\s+(?:it|this|that|the video)\s+"
                      rf"(?:(?:in|as|into|to)\s+)?(?:an?\s+)?(?:{_FORMAT})(?:\s+(?:{_MEDIUM}|format|style|version))?\b")
_TAIL_FMT = re.compile(rf"\b(?:in|as|into|to|using|with|sang|dạng|kiểu|bản|định dạng)\s+(?:an?\s+)?(?:{_FORMAT})"
                       rf"(?:\s+(?:{_MEDIUM}|format|style|version))?\b")
_FMT_MEDIUM = re.compile(rf"\b(?:{_FORMAT})\s+(?:{_MEDIUM}|format|style|version)\b")
_TAIL_MEDIUM = re.compile(r"\b(?:in|as)\s+an?\s+(?:short\s+)?(?:video|clip)\b")
_LEAD_VERB = re.compile(r"^\s*(?:(?:please|hãy|vui lòng|giúp tôi)\s+)*"
                        r"(?:make|create|generate|build|produce|show|tell|explain|describe|turn|convert|"
                        r"tạo|làm|dựng|giải thích)\b\s*(?:me\s+|cho tôi\s+)?")
_LEAD_FRAME = re.compile(rf"^\s*(?:an?\s+|the\s+|một\s+)?(?:(?:short|quick|simple|ngắn)\s+)?"
                         rf"(?:(?:{_FORMAT})\s+)?(?:(?:{_MEDIUM})\s+)?(?:(?:{_FORMAT})\s+)?"
                         r"(?:(?:about|on|of|regarding|explaining|that explains|which explains|covering|về)\b\s*)")

# ---- stop words -----------------------------------------------------------------------------------------------------
_VI_EXTRA = frozenset("đến từ về ở bị rất sẽ đã đang nên vì do sao tại như thế nào gì ra".split())
_EN_EXTRA = frozenset("please".split())


def fold(text: str) -> str:
    """Lower-case, remove tone marks (Vietnamese 'giấc ngủ' -> 'giac ngu'), keep everything else."""
    s = unicodedata.normalize("NFD", text.lower().replace("đ", "d").replace("Đ", "d"))
    return unicodedata.normalize("NFC", "".join(ch for ch in s if unicodedata.category(ch) != "Mn"))


_EN_STOP_ALL = frozenset(_EN_STOP) | _EN_EXTRA
_VI_STOP_RAW = (frozenset(w for w in _EN_STOP if not w.isascii() or w in {"và", "của"}) | _VI_EXTRA)
_VI_STOP_FOLDED = frozenset(fold(w) for w in _VI_STOP_RAW)


def strip_frame(text: str) -> str:
    """Text without the request frame (format, duration, budget, 'make a video about'). Lower-cased."""
    s = unicodedata.normalize("NFC", text).lower()
    for rx in (_BRACKET_FMT, _MAKE_IT, _QTY_WORD, _QTY_ATTACHED, _BUDGET, _TAIL_FMT, _FMT_MEDIUM, _TAIL_MEDIUM):
        s = rx.sub(" ", s)
    s = _LEAD_VERB.sub("", s, count=1)
    s = _LEAD_FRAME.sub("", s, count=1)
    return " ".join(s.split())


def stem(w: str) -> str:
    """Small English suffix rules: prices/price, rising/rises/rise, affects/affecting/affected -> one stem."""
    if len(w) <= 3 or not w.isalpha():
        return w
    if w.endswith("ies") and len(w) > 4:
        w = w[:-3] + "y"
    elif w.endswith(("sses", "ches", "shes", "xes", "zes")):
        w = w[:-2]
    elif w.endswith("s") and not w.endswith(("ss", "us", "is")):
        w = w[:-1]
    for suf in ("ing", "ed"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            w = w[:-len(suf)]
            if len(w) >= 3 and w[-1] == w[-2] and w[-1] not in "lsz":       # runn -> run
                w = w[:-1]
            break
    if w.endswith("e") and len(w) > 3:
        w = w[:-1]
    return w


@dataclass(frozen=True)
class TopicKey:
    terms: frozenset[str]
    language: str                  # "en" | "vi"
    text: str                      # the normalised text the terms came from (for debugging and the UI)

    @property
    def empty(self) -> bool:
        return not self.terms


def _plain(text: str) -> str:
    return " ".join(_WORD.findall(unicodedata.normalize("NFC", text).lower()))


def topic_key(text: str, level: str = "v2") -> TopicKey:
    """Key of a request text. `level` is "v0" (whole text), "v1" (frame + stop words) or "v2" (+ folding + stems)."""
    text = text or ""
    language = detect_language(text) or "en"
    if level == "v0":
        plain = _plain(text)
        return TopicKey(frozenset({plain}) if plain else frozenset(), language, plain)
    body = strip_frame(text)
    if level == "v2":
        body = fold(body) if language == "vi" else body
        stop = (_VI_STOP_FOLDED | _EN_STOP_ALL) if language == "vi" else _EN_STOP_ALL
    else:
        stop = (_VI_STOP_RAW | _EN_STOP_ALL) if language == "vi" else _EN_STOP_ALL
    terms = []
    for w in _WORD.findall(body):
        if w in stop or (len(w) < 2 and not w.isdigit()):
            continue
        terms.append(stem(w) if level == "v2" and language != "vi" else w)
    return TopicKey(frozenset(terms), language, " ".join(sorted(set(terms))))


def reference_hash(reference: Optional[str]) -> str:
    """'' for no reference text, else a short hash of the whitespace-normalised text (the text itself is not stored)."""
    import hashlib
    norm = " ".join((reference or "").split())
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()[:16] if norm else ""
