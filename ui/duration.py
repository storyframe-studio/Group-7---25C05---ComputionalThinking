"""Video length of a New Project: asked for in the question, else following the script (never set by hand).

The estimate here (words / planning speaking rate) is what the form shows and plans the cost with. Without a length in the
question, `make_video(auto_duration=True)` replaces it with the length of the narration measured with the real voice."""
from __future__ import annotations

from typing import Optional, Sequence

from core.config import DEFAULT_T_TARGET
from modules.router.intent_parser import parse_intent_v3
from modules.router.router import T_MAX, T_MIN


def clamp(seconds: float) -> int:
    return int(round(min(max(seconds, T_MIN), T_MAX)))


def requested_seconds(topic: str) -> tuple[Optional[int], bool, Optional[int]]:
    """(length to use or None, True if it was moved into 60-120 s, length as typed)."""
    asked = parse_intent_v3(topic or "").t_target
    if asked is None:
        return None, False, None
    return clamp(asked), clamp(asked) != asked, asked


def estimate_seconds(texts: Sequence[str], wpm: float) -> int:
    words = sum(len(t.split()) for t in texts)
    return clamp(words * 60.0 / wpm) if words else DEFAULT_T_TARGET
