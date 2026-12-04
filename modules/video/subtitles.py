"""Subtitles (report 5.9.8, option H1): cues cut from the narration, timed in proportion to length.

H1 spreads the real audio duration of a scene over its cues by character count. It is the simple
option; H2 (timestamps from the TTS) would be more exact and is not used here. The SRT file is also
muxed into the MP4 as a soft subtitle track, and optionally burned into the picture (always
readable, no player support needed).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw

from modules.video import labels as L
from modules.video.composer import Style, fit_text, wrap
from modules.video.fonts import get_font
from modules.voice_segmenter.segmenter import split_sentences

MAX_CUE_WORDS = 12
SHORT_CUE_WORDS = 3


@dataclass(frozen=True)
class Cue:
    text: str
    start_s: float
    end_s: float


_LIST_LEAD = L._DANGLING | frozenset({"when", "if", "such", "including", "like", "khi", "như", "gồm"})


def _in_list(ws: Sequence[str], c: int) -> bool:
    """True when a cut before ws[c] splits a list such as "materials, | energy, or wages"."""
    if c <= 0 or c >= len(ws) or not ws[c - 1].endswith(","):
        return False
    ahead = ws[c:c + 4]
    if L.norm(ahead[0]) in ("and", "or", "và", "hoặc"):
        return True
    return any(L.norm(b) in ("and", "or", "và", "hoặc") and a.endswith(",") for a, b in zip(ahead, ahead[1:]))


def _list_start(ws: Sequence[str], c: int, lo: int) -> int:
    """Where the clause holding the list around cut c starts: before the first item and its lead-in word ("when")."""
    a = c - 1
    while a - 1 > lo and ws[a - 1].endswith(","):
        a -= 1
    while a - 1 > lo and L.norm(ws[a - 1]) in _LIST_LEAD:
        a -= 1
    return a


def _cuts(ws: Sequence[str], k: int) -> list[int]:
    """Word positions where a long sentence is cut (a position starts the next cue).

    The positions come from labels.split_chunks (natural boundaries: commas, linking words), but the cue TEXT is
    always the original words between two cuts, so case, punctuation and every spoken word are kept. split_chunks
    may drop a leading linking word of a part ("so", "and"); that word then starts the next cue instead of being lost.
    A cut that would split a list ("materials, energy, or wages") moves back to the start of that clause.
    """
    n = len(ws)
    parts = [p for p in L.split_chunks(" ".join(ws), k, L.LOOP_CONN | L.COMPARE_CONN | L.STEP_CONN) if p]
    wn = [L.norm(w) for w in ws]
    cuts, pos = [], 0
    for part in parts:
        pw = [L.norm(w) for w in part.split()]
        j = next((j for j in range(pos, min(n, pos + 3)) if wn[j:j + len(pw)] == pw), None)
        if j is None:                                         # cannot map the part back: cut by word count
            size = math.ceil(n / k)
            return list(range(size, n, size))
        pos = j + len(pw)
        cuts.append(pos)
    cuts = [c for c in cuts[:-1] if 0 < c < n]
    for i, c in enumerate(cuts):
        if _in_list(ws, c):
            lo = cuts[i - 1] if i else 0
            hi = cuts[i + 1] if i + 1 < len(cuts) else n
            a = _list_start(ws, c, lo)
            if a - lo >= L.MIN_WORDS and hi - a >= L.MIN_WORDS:
                cuts[i] = a
    return sorted(set(cuts))


def cue_texts(narration: str, max_words: int = MAX_CUE_WORDS) -> list[str]:
    """Sentences, each cut at natural boundaries when longer than `max_words`. Every cue is a run of the
    narration's own words, unchanged (same case and punctuation), so the subtitles say exactly what is spoken."""
    out: list[str] = []
    for sentence in split_sentences(narration):
        ws = sentence.split()
        n = len(ws)
        if n <= max_words:
            out.append(sentence.strip())
            continue
        bounds = [0] + _cuts(ws, math.ceil(n / max_words)) + [n]
        out.extend(" ".join(ws[a:b]) for a, b in zip(bounds, bounds[1:]) if b > a)
    return out


def make_cues(entries) -> list[Cue]:
    """One list of cues for the whole timeline (H1: proportional to characters)."""
    cues: list[Cue] = []
    for e in entries:
        texts = cue_texts(e.narration)
        if not texts:
            continue
        total_chars = sum(len(t) for t in texts)
        t = e.start_s
        for text in texts:
            d = e.audio_duration_s * len(text) / total_chars
            cues.append(Cue(text, round(t, 3), round(t + d, 3)))
            t += d
    return cues


def short_cues(cues: Sequence[Cue], max_words: int = SHORT_CUE_WORDS) -> list[Cue]:
    """Each cue cut into pieces of at most `max_words` words, also after punctuation. A cue's time is
    shared by character count (the same estimate as H1, not word timestamps from the voice)."""
    out: list[Cue] = []
    for cue in cues:
        pieces, cur = [], []
        for word in cue.text.split():
            cur.append(word)
            if len(cur) == max_words or word[-1] in ",;:.!?":
                pieces.append(" ".join(cur))
                cur = []
        if cur:
            pieces.append(" ".join(cur))
        total = sum(map(len, pieces))
        done, start = 0, cue.start_s
        for piece in pieces:
            done += len(piece)
            end = round(cue.start_s + (cue.end_s - cue.start_s) * done / total, 3)
            out.append(Cue(piece, start, end))
            start = end
    return out


def srt_time(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def to_srt(cues: Sequence[Cue]) -> str:
    return "".join(f"{i}\n{srt_time(c.start_s)} --> {srt_time(c.end_s)}\n{c.text}\n\n"
                   for i, c in enumerate(cues, 1))


def balanced_lines(text: str, size: int, max_w: float) -> list[str]:
    """Greedy wrapping fills the first line and can leave a single word on the last one ("... around /
    you"). Keep the same number of lines but make them even: narrow the width as far as it goes without
    needing one more line."""
    font = get_font(size)
    lines = wrap(text, font, max_w)
    if len(lines) < 2:
        return lines
    lo, hi, best = max(font.getlength(w) for w in text.split()), max_w, lines
    for _ in range(16):
        mid = (lo + hi) / 2
        cand = wrap(text, font, mid)
        if len(cand) <= len(lines):
            best, hi = cand, mid
        else:
            lo = mid
    return best


def cue_band(text: str, st: Style = Style(), short: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Burned-in subtitle: (rgb float32, alpha float32) of the bottom band (sub_h x width)."""
    w, h = st.size[0], st.sub_h
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    if short:                                                    # big outlined words, no dark box
        size = 56
        while size > st.min_font and get_font(size).getlength(text) > w - 140:
            size -= 2
        d.text((w / 2, h / 2), text, font=get_font(size), anchor="mm", fill=(255, 255, 255, 255),
               stroke_width=5, stroke_fill=(10, 14, 26, 255))
        arr = np.asarray(img, dtype=np.float32)
        return arr[:, :, :3], arr[:, :, 3:4] / 255.0
    d.rectangle((0, 0, w, h), fill=(10, 14, 26, 170))
    lines, size, _ = fit_text(text, w - 140, h - 24, 34, st.min_font)
    lines = balanced_lines(text, size, w - 140)                  # no one-word last line
    font = get_font(size)
    total = len(lines) * size * 1.25
    y = (h - total) / 2
    for line in lines:
        d.text(((w - font.getlength(line)) / 2, y), line, font=font, fill=(255, 255, 255, 255))
        y += size * 1.25
    arr = np.asarray(img, dtype=np.float32)
    return arr[:, :, :3], arr[:, :, 3:4] / 255.0
