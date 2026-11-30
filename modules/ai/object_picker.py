"""AI object picker for the topic-aware Visual Engine (ANIMATION): an LLM reads each scene and chooses which of the
CODE-DRAWN objects best shows what the narrator says, so unusual topics ("why do people love supercars?",
"how does a coffee machine work?") still get meaningful pictures instead of the domain's default kit.

The keyword lists in visual_engine/topic.py stay the first choice (deterministic, offline). The LLM only adds what
they miss: a paraphrase, a word that is not listed, a picture that fits the MEANING of the sentence. It answers:

    {"domain": "transport",
     "scenes": [{"scene": 3, "objects": [{"key": "car", "word": 4}, {"key": "gauge", "word": 11}]}]}

Safety rules (like the AI director, the model only picks from a menu; it never draws anything itself):
  * keys must be in visual_engine.objects.OBJECTS; "word" must be inside the narration (else the object is not
    tied to a word and appears early in the scene); at most MAX_PER_SCENE objects, at most one wide object;
  * "domain" must be one of visual_engine.topic.DOMAINS; it is used only when the keyword analysis found none;
  * `pick_objects` never raises: a provider error gives no picks and a note, and the video is made as before.
Privacy: the narration is sent to an online LLM, so callers must have the user's consent (same as the AI director).
ASSUMPTION (not measured): the prompt wording and MAX_PER_SCENE = 3.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Sequence

from modules.ai.llm import LLM
from modules.ai.net import AIError
from modules.ai.reader import _complete, _extract_json
from modules.visual_engine.objects import OBJECTS
from modules.visual_engine.topic import CONCEPTS, DOMAINS

MAX_PER_SCENE = 3


def catalog() -> list[dict]:
    """What each drawable object shows (its English keywords) and how it moves, for the prompt."""
    out = []
    for key in sorted(OBJECTS):
        kws = [w.rstrip("$") for w in CONCEPTS.get(key, ((), []))[1] if w.isascii()][:6]
        out.append({"key": key, "shows": ", ".join(kws) or key, "motion": OBJECTS[key].motion,
                    "wide": OBJECTS[key].wide})
    return out


SYSTEM = """You choose the pictures of a 2D explainer video. Every picture is an object drawn by code from a FIXED menu.
For each scene you get the narration with every word numbered ("0:The 1:engine 2:roars ...").
Pick 1 to {max_n} objects from the menu that best SHOW what the narrator says in that scene, each tied to the word
at which it should appear. Prefer objects that depict the concrete thing being talked about; use a symbolic object
(magnifier for curiosity, gem for luxury, trophy for success, shield for safety, house for home) only when nothing
concrete fits. At most one object with "wide": true per scene. Different scenes may reuse objects, but vary them.
Also choose the topic domain of the whole video from: {domains}.
Answer with JSON only:
{{"domain":"...","scenes":[{{"scene":0,"objects":[{{"key":"car","word":3}}]}}]}}
MENU (key, what it shows, how it moves):
{menu}"""


@dataclass
class PickResult:
    picks: dict = field(default_factory=dict)        # scene_id -> [(key, word index or None)]
    domain: str = ""                                 # "" when the model gave none / an unknown one
    info: dict = field(default_factory=dict)         # JSON-safe summary for the report


def _items(scenes: Sequence, topic: str) -> list:
    return [{"scene": s.scene_id, "words": " ".join(f"{k}:{w}" for k, w in enumerate(s.narration.split()))} for s in scenes]


def _check(raw, n_words: int, max_n: int) -> tuple:
    """([(key, word)], [why dropped]) for one scene."""
    good, why, wide = [], [], False
    if not isinstance(raw, list):
        return [], ["objects is not a list"]
    for o in raw:
        if not isinstance(o, dict):
            why.append("an object is not a JSON object")
            continue
        key = str(o.get("key", "")).strip().lower()
        if key not in OBJECTS:
            why.append(f"unknown object {key!r}")
            continue
        if any(k == key for k, _ in good):
            continue
        if OBJECTS[key].wide:
            if wide:
                why.append(f"{key}: a second wide object")
                continue
            wide = True
        try:
            w = int(o.get("word"))
            w = w if 0 <= w < n_words else None
        except (TypeError, ValueError):
            w = None
        good.append((key, w))
    return good[:max_n], why


def pick_objects(llm: LLM, scenes: Sequence, topic: str = "", max_n: int = MAX_PER_SCENE) -> PickResult:
    """Objects per scene from an LLM. Never raises; scenes without a valid answer are simply absent."""
    info = {"provider": getattr(llm, "name", "llm"), "scenes": len(scenes), "scenes_picked": 0, "rejected": [], "notes": []}
    if not scenes:
        return PickResult({}, "", info)
    menu = "\n".join(f"- {c['key']}: {c['shows']} | {c['motion']}" + (" | wide" if c["wide"] else "") for c in catalog())
    system = SYSTEM.format(max_n=max_n, domains=", ".join(DOMAINS), menu=menu)
    user = f"TOPIC: {topic}\nSCENES:\n" + json.dumps(_items(scenes, topic), ensure_ascii=False)
    try:
        data = _extract_json(_complete(llm, system, user))
        items = data.get("scenes") if isinstance(data, dict) else None
        if not isinstance(items, list):
            raise ValueError("no 'scenes' list in the answer")
    except (AIError, ValueError, KeyError, TypeError) as exc:
        info["notes"].append(f"AI object picker ({info['provider']}) failed: {exc}; the keyword choice is used.")
        return PickResult({}, "", info)
    info["provider"] = getattr(llm, "name", info["provider"])
    domain = str(data.get("domain", "")).strip().lower()
    domain = domain if domain in DOMAINS else ""
    words = {s.scene_id: len(s.narration.split()) for s in scenes}
    out = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        try:
            sid = int(item.get("scene"))
        except (TypeError, ValueError):
            continue
        if sid not in words or sid in out:
            continue
        objs, why = _check(item.get("objects"), words[sid], max_n)
        info["rejected"] += [f"scene {sid}: {w}" for w in why]
        if objs:
            out[sid] = objs
    info["scenes_picked"], info["domain"] = len(out), domain
    info["picks"] = {str(k): [o for o, _ in v] for k, v in out.items()}
    return PickResult(out, domain, info)
