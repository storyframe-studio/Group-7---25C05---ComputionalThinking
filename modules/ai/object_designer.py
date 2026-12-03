"""AI object designer (ANIMATION): draws the objects the fixed menu does not have, as small SVG designs.

The AI object picker (object_picker.py) may ask for a NEW object ("guitar", "volcano", "espresso machine") when no
menu object shows what the narrator talks about. This module asks the LLM to DESIGN those objects - one call for
all of them - and turns every design into a code-drawn, animated object (modules/visual_engine/glyphs.py).

    {"designs": [{"name": "guitar", "motion": "swing", "ground": true,
                  "svg": "<svg viewBox='0 0 200 200'> ... </svg>"}]}

Safety and robustness rules (the model only DESCRIBES shapes; code draws and animates them):
  * the SVG is parsed with a strict whitelist (glyphs.parse_svg): no text, images, scripts or links are drawn;
  * the motion must be one of glyphs.MOTIONS; the drawing is re-framed and re-outlined by code (same look as the
    hand-drawn objects);
  * every accepted design is cached on disk by name (cache_dir/<name>.json), so a topic that comes back does not ask
    the LLM again and gets the same picture;
  * `design_objects` never raises: a provider error or a bad design simply leaves that object out (the scene keeps
    the menu objects).
Privacy: only the object NAMES and the topic are sent (the narration was already sent by the picker, same consent).
ASSUMPTIONS (not measured): the prompt wording, MAX_NEW = 6.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

from modules.ai.llm import LLM
from modules.ai.net import AIError
from modules.ai.reader import _complete, _extract_json
from modules.visual_engine import glyphs as G
from modules.visual_engine import library

MAX_NEW = 6
VERSION = 3                        # bump to ignore the cached designs - v3: drop the weak designs made so far
# names that have a fixed drawing: used instead of asking the AI to design them (modules/visual_engine/objects_heritage.py)
BUILTIN = {
    "mountain": ("mountain", "mountains", "mountain peak", "mountain range"),
    "fire": ("fire", "campfire", "bonfire", "camp fire", "flame", "flames", "ring of fire"),
    "river": ("river", "water", "stream", "canal", "river stream", "irrigation canal", "water source"),
    "sword": ("sword", "ancient sword", "bronze sword"),
    "pottery": ("pottery", "pot", "clay pot", "jar", "clay jar", "vase", "ceramic vase", "porcelain vase", "ceramic pot",
                "pottery jar"),
    "temple": ("temple", "pagoda", "shrine", "ancient temple", "bell tower", "temple tower"),
    "stele": ("stele", "stone stele", "stone tablet", "stone inscription", "carved stone", "stone carving"),
    "drum": ("bronze drum", "dong son drum", "ancient drum"),
}

SYSTEM = """You are an illustrator for a flat 2D cartoon explainer video. Draw each requested OBJECT as one small SVG icon.
Rules for every SVG:
- viewBox="0 0 200 200"; the object fills most of the box; side or 3/4 view; one object only, no background, no ground
- ONLY these elements: <g> <path> <circle> <ellipse> <rect> <polygon> <polyline> <line>; transform is allowed
- flat solid fill colours given as #rrggbb (2 to 6 colours, friendly and saturated); add a lighter shape or two as
  highlights and a darker shape for shade, so the object looks solid, not flat
- 10 to 40 shapes, big simple forms first, then details on top; the shapes must touch/overlap to form ONE recognisable object
- draw the FEATURES that make it recognisable at a glance (a woven basket shows the criss-cross weave and a handle, a rope
  shows a coil with twisted strands, a stone tool shows chipped facets, a telescope shows the tube, lens and tripod);
  a child must be able to name it without any caption
- a hand holding a tool is allowed (simple cartoon hand, skin tone #f2c6a0), but no people, no faces
- do NOT draw outlines yourself (no stroke on filled shapes) - code adds a bold outline; use stroke only for thin
  parts such as strings, wires, antennas, handles (stroke-width 4-8, fill="none")
- NO text, letters, numbers, logos, brand marks, faces, flags or symbols with meaning beyond the object
Also choose how it moves from this list and whether it stands on the ground (true) or is drawn in the air (false):
{motions}
Answer with JSON only:
{{"designs":[{{"name":"<the requested name>","motion":"bob","ground":true,"svg":"<svg viewBox='0 0 200 200' xmlns='http://www.w3.org/2000/svg'>...</svg>"}}]}}
Example of a good design (a steaming coffee cup):
{{"name":"coffee cup","motion":"steam","ground":true,"svg":"<svg viewBox='0 0 200 200'><ellipse cx='100' cy='182' rx='78' ry='12' fill='#d9dde6'/><path d='M40 70 H150 L140 170 Q138 180 128 180 H62 Q52 180 50 170 Z' fill='#e2574c'/><path d='M150 90 Q185 92 182 120 Q178 148 145 146' fill='none' stroke='#e2574c' stroke-width='12'/><rect x='40' y='62' width='110' height='16' rx='6' fill='#b8433a'/><path d='M58 90 L62 160' stroke='#f3a39b' stroke-width='8' fill='none'/><ellipse cx='95' cy='70' rx='48' ry='6' fill='#6b3f2a'/></svg>"}}"""


@dataclass
class DesignResult:
    keys: dict = field(default_factory=dict)          # requested name -> registered object key ("x_guitar")
    info: dict = field(default_factory=dict)          # JSON-safe summary for the report


def _motions_menu() -> str:
    return "\n".join(f"- {k}: {v[2]}" for k, v in G.MOTIONS.items())


def _cache_path(cache_dir: Optional[Path], name: str) -> Optional[Path]:
    if cache_dir is None or not G.slug(name):
        return None
    return Path(cache_dir) / f"v{VERSION}_{G.slug(name)}.json"


def _load(cache_dir: Optional[Path], name: str) -> Optional[G.Glyph]:
    p = _cache_path(cache_dir, name)
    if p is None or not p.is_file():
        return None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        return G.make_glyph(d["name"], d["svg"], d.get("motion", G.DEFAULT_MOTION), d.get("ground"))
    except (OSError, ValueError, KeyError, TypeError, G.GlyphError):
        return None


def _save(cache_dir: Optional[Path], name: str, design: dict) -> None:
    p = _cache_path(cache_dir, name)
    if p is None:
        return
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(design, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass                                           # a read-only disk only costs a new request next time


def clean_name(name) -> str:
    """An object name as the picker gave it: 1-4 plain words, lower case ('' when unusable)."""
    words = [w for w in "".join(ch if ch.isalnum() or ch in " -'" else " " for ch in str(name or "")).lower().split()]
    if not words or len(words) > 4 or not G.slug(" ".join(words)):
        return ""
    return " ".join(words)[:40]


def design_objects(llm: Optional[LLM], names: Sequence[str], topic: str = "", cache_dir: Optional[Path] = None,
                   max_new: int = MAX_NEW) -> DesignResult:
    """Register an object for each name: built-in drawing, library picture, cache, then ONE LLM call for the rest
    (llm=None: the rest is left out - what make_video does). Never raises."""
    wanted = list(dict.fromkeys(n for n in (clean_name(x) for x in names) if n))[:max_new]
    info = {"provider": getattr(llm, "name", "none"), "requested": wanted, "designed": [], "cached": [], "rejected": [],
            "notes": []}
    keys: dict = {}
    todo = []
    for n in wanted:
        fixed = next((k for k, names_ in BUILTIN.items() if n in names_), None)
        if fixed:
            keys[n] = fixed
            info.setdefault("builtin", []).append(n)
            continue
        ready = library.find(n)                        # a ready-made picture beats an AI drawing
        if ready:
            keys[n] = ready
            info.setdefault("library", []).append(n)
            continue
        g = _load(cache_dir, n)
        if g is not None:
            keys[n] = G.register(g)
            info["cached"].append(n)
        else:
            todo.append(n)
    if not todo:
        return DesignResult(keys, info)
    if llm is None:
        info["notes"].append("no ready-made picture, left out: " + ", ".join(todo))
        return DesignResult(keys, info)
    system = SYSTEM.format(motions=_motions_menu())
    user = f"TOPIC OF THE VIDEO: {topic}\nOBJECTS TO DRAW: " + json.dumps(todo, ensure_ascii=False)
    try:
        data = _extract_json(_complete(llm, system, user))
        items = data.get("designs") if isinstance(data, dict) else None
        if not isinstance(items, list):
            raise ValueError("no 'designs' list in the answer")
    except (AIError, ValueError, KeyError, TypeError) as exc:
        info["notes"].append(f"AI object designer ({info['provider']}) failed: {exc}; the menu objects are used.")
        return DesignResult(keys, info)
    by_name = {}
    for it in items:
        if isinstance(it, dict):
            n = clean_name(it.get("name"))
            if n and n not in by_name:
                by_name[n] = it
    for i, n in enumerate(todo):
        it = by_name.get(n)
        if it is None and len(items) == len(todo) and isinstance(items[i], dict):
            it = items[i]                              # the model renamed it slightly: the answers are in order
        if it is None:
            info["rejected"].append(f"{n}: no design in the answer")
            continue
        svg, motion, ground = str(it.get("svg", "")), it.get("motion", G.DEFAULT_MOTION), it.get("ground")
        ground = ground if isinstance(ground, bool) else None
        try:
            g = G.make_glyph(n, svg, motion, ground)
        except G.GlyphError as exc:
            info["rejected"].append(f"{n}: {exc}")
            continue
        keys[n] = G.register(g)
        info["designed"].append(n)
        _save(cache_dir, n, {"name": n, "svg": svg, "motion": g.motion, "ground": g.ground})
    return DesignResult(keys, info)
