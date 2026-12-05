"""Video length of a New Project: asked for in the question, else following the script (never set by hand).

The estimate here (words / planning speaking rate) is what the form shows and plans the cost with. Without a length in the
question, `make_video(auto_duration=True)` replaces it with the length of the narration measured with the real voice."""
from __future__ import annotations

import re
import unicodedata
from typing import Optional, Sequence

from core.config import DEFAULT_T_TARGET
from modules.router.intent_parser import parse_intent_v3
from modules.router.router import T_MAX, T_MIN


def clamp(seconds: float) -> int:
    return int(round(min(max(seconds, T_MIN), T_MAX)))


# "video 60 về …": the unit left out. Only right after "video"/"clip" and right before the subject (or the end), and only
# a plausible length, so "video 360", "video 100 sự thật" or a year are not read as one.
_BARE = re.compile(r"\b(?:video|clip)\s+(?:(?:dài|khoảng|tầm)\s+)?(\d{2,3})(?=\s+(?:về|nói về|giải thích|about|on|explaining)\b"
                   r"|\s*(?:[,.:;!?]|$))", re.IGNORECASE)
_BARE_RANGE = (30, 180)


def _bare_seconds(topic: str) -> Optional[int]:
    m = _BARE.search(unicodedata.normalize("NFC", topic))
    n = int(m.group(1)) if m else 0
    return n if _BARE_RANGE[0] <= n <= _BARE_RANGE[1] else None


def requested_seconds(topic: str) -> tuple[Optional[int], bool, Optional[int]]:
    """(length to use or None, True if it was moved into 60-120 s, length as typed)."""
    asked = parse_intent_v3(topic or "").t_target
    if asked is None:
        asked = _bare_seconds(topic or "")
    if asked is None:
        return None, False, None
    return clamp(asked), clamp(asked) != asked, asked


def estimate_seconds(texts: Sequence[str], wpm: float) -> int:
    words = sum(len(t.split()) for t in texts)
    return clamp(words * 60.0 / wpm) if words else DEFAULT_T_TARGET
