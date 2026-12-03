"""Ready-made pictures for objects the code does not draw: a filtered set of OpenMoji SVGs (openmoji/, CC BY-SA 4.0,
see openmoji/ATTRIBUTION.md). The AI only NAMES a thing; `find` looks the name up and registers the picture as a
Visual Engine object ("x_om_<name>"), moved by the motion library of glyphs.py. Offline and deterministic.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Optional

from modules.visual_engine import glyphs as G

FOLDER = Path(__file__).with_name("openmoji")
# head nouns that often mean something else after another word ("sea horse", "river bank", "steering wheel")
NO_HEAD = frozenset({"wheel", "lamp", "horse", "box", "map", "bank", "ring", "pick", "scale", "bow", "cart"})


@lru_cache(maxsize=1)
def _names() -> dict:
    """name or alias -> (file code, main name, motion)."""
    index = json.loads((FOLDER / "index.json").read_text(encoding="utf-8"))
    return {n: (code, e["names"][0], e["motion"]) for code, e in index.items() for n in e["names"]}


def _lookup(name: str) -> Optional[tuple]:
    """Exact name, then without a plural 's', then the head noun ("old telescope" -> "telescope")."""
    names = _names()
    words = name.lower().split()
    if not words:
        return None
    tries = [" ".join(words)]
    if len(words) > 1 and words[-1] not in NO_HEAD:
        tries.append(words[-1])
    for t in tries:
        for cand in (t, t[:-1] if t.endswith("s") else t):
            if cand in names:
                return names[cand]
    return None


def find(name: str) -> Optional[str]:
    """Registered object key for `name`, or None when the library has no picture of it."""
    hit = _lookup(name)
    if hit is None:
        return None
    code, main, motion = hit
    svg = (FOLDER / f"{code}.svg").read_text(encoding="utf-8")
    # OpenMoji already has its own black lines: no extra outline
    return G.register(G.make_glyph("om " + main, svg, motion, outline=False), source="OpenMoji")
