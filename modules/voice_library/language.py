"""Tiny deterministic language detector for narration text: English or Vietnamese.

Used only to catch a wrong pairing (an English voice asked to read Vietnamese claims, or the
other way round) before anything is synthesised. It is a heuristic, not a language model:
Vietnamese is recognised by its letters (đ, ă, â, ê, ô, ơ, ư) and tone marks, which plain
English text almost never contains.
"""
from __future__ import annotations

import unicodedata
from typing import Optional

# Combining marks of Vietnamese: grave, acute, circumflex, tilde, breve, hook above, horn, dot below.
_VI_MARKS = frozenset("̛̣̀́̂̃̆̉")
VI_TOKEN_SHARE = 0.25        # a text is Vietnamese when >= 25% of its words carry such a letter


def _has_vietnamese_letter(token: str) -> bool:
    if "đ" in token or "Đ" in token:
        return True
    return any(ch in _VI_MARKS for ch in unicodedata.normalize("NFD", token))


# Vietnamese typed WITHOUT tone marks ("tai sao gia ca tang") has no special letter to see. These are very common
# Vietnamese function words written in plain ASCII that are not (or are rare) English words. ASSUMPTION: our own list.
_VI_ASCII_WORDS = frozenset(
    "tai sao nhu nao gi cua khong duoc nhung nguoi viec trong ngoai voi cho cac mot hai ba nhieu rat lam "
    "khi thi va hay hoac neu vi nen ma minh ban chung toi ho nay kia dau day roi chua cung van dang se da "
    "giac ngu gia ca tang giam lam phat thanh pho ngap mua tien hoc sinh tre em suc khoe".split())
VI_ASCII_SHARE = 0.4         # unmarked text is Vietnamese when >= 40% of its words are on that list


def _clean(token: str) -> str:
    return "".join(ch for ch in token.lower() if ch.isalpha())


def detect_language(text: str) -> Optional[str]:
    """'vi' or 'en'; None when the text has no alphabetic word to judge."""
    tokens = [t for t in text.split() if any(ch.isalpha() for ch in t)]
    if not tokens:
        return None
    share = sum(_has_vietnamese_letter(t) for t in tokens) / len(tokens)
    if share >= VI_TOKEN_SHARE:
        return "vi"
    if len(tokens) >= 3 and sum(_clean(t) in _VI_ASCII_WORDS for t in tokens) / len(tokens) >= VI_ASCII_SHARE:
        return "vi"
    return "en"


# ------------------------------------------------------------------------------------ mixed languages
# One video is narrated by one voice, so a text that mixes Vietnamese and English cannot be read correctly. The check is
# done per sentence (not per word) so that Vietnamese text with English terms ("blockchain", "AI") and English text with
# Vietnamese names ("Nguyễn Du") are NOT reported. ASSUMPTION: the English word list below is our own.
_EN_WORDS = frozenset("the of and is are was were that for with by from this it when which what why how does not will have has or "
                      "than then they their there would should could more most been into about also but his her its who these those "
                      "all any each some such very".split())
MIXED_VI_SHARE, MIXED_EN_SHARE = 0.2, 0.1   # a sentence is "mixed" only when Vietnamese and English words are both this share of it
MIX_MINORITY_SHARE = 0.25    # the other language is this share of the sentences (or 2+ sentences): an error, not a warning
UNKNOWN_ASCII_SHARE = 0.2    # a sentence with this share of Vietnamese-ASCII words may be unmarked Vietnamese: not counted as English


def _is_lower_marked(token: str) -> bool:
    """A lower-case word with a Vietnamese letter: a Vietnamese word, not a capitalised name."""
    first = next((ch for ch in token if ch.isalpha()), "")
    return first.islower() and _has_vietnamese_letter(token)


def unit_language(text: str) -> Optional[str]:
    """'vi', 'en', 'mixed' (both languages inside the sentence) or None (too short or unclear). Stricter than detect_language."""
    words = [t for t in text.split() if any(ch.isalpha() for ch in t)]
    if len(words) < 3:
        return None
    vi_words, en_words = sum(_is_lower_marked(w) for w in words), sum(_clean(w) in _EN_WORDS for w in words)
    if vi_words >= 2 and en_words >= 2 and vi_words / len(words) >= MIXED_VI_SHARE and en_words / len(words) >= MIXED_EN_SHARE:
        return "mixed"             # both sides are a real part of the sentence: an English sentence quoting "chữ Nôm" is not
    if vi_words / len(words) >= VI_TOKEN_SHARE:
        return "vi"
    if sum(_has_vietnamese_letter(w) for w in words) / len(words) >= VI_TOKEN_SHARE:
        return None                                  # capitalised Vietnamese (a title, a list of names): cannot tell
    if sum(_clean(w) in _VI_ASCII_WORDS for w in words) / len(words) >= UNKNOWN_ASCII_SHARE:
        return None                                  # may be Vietnamese typed without tone marks
    return "en"


def language_mix(sentences) -> dict:
    """How many sentences are Vietnamese, English or mixed inside: {"vi": n, "en": n, "mixed": n}. Unclear ones are skipped."""
    counts = {"vi": 0, "en": 0, "mixed": 0}
    for s in sentences:
        lang = unit_language(s)
        if lang:
            counts[lang] += 1
    return counts


def first_mixed(sentences) -> Optional[str]:
    """The first sentence that has both languages inside, to show the user where the problem is."""
    return next((s for s in sentences if unit_language(s) == "mixed"), None)


def mix_level(counts: dict) -> Optional[str]:
    """'err' when both languages are clearly there (a mixed sentence, 2+ sentences of the other language, or a quarter of
    the sentences); 'warn' for a lone sentence in a long text (a quote or a wrong guess); None for one language."""
    minority, total = min(counts["vi"], counts["en"]), counts["vi"] + counts["en"]
    if counts["mixed"] or minority >= 2 or (minority and minority / total >= MIX_MINORITY_SHARE):
        return "err"
    return "warn" if minority == 1 else None
