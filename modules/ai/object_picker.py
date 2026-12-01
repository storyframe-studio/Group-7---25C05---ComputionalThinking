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
  * v3: when nothing on the menu shows a CONCRETE thing of the narration, the model may ask for a NEW object
    ({"new": "guitar", "word": 5}); modules/ai/object_designer.py then designs it and code draws it (at most MAX_NEW
    per video). It also returns a people-free SETTING and colours for the background of the video (kits/backdrops);
  * `pick_objects` never raises: a provider error gives no picks and a note, and the video is made as before.
Privacy: the narration is sent to an online LLM, so callers must have the user's consent (same as the AI director).
ASSUMPTION (not measured): the prompt wording, MAX_PER_SCENE = 3 and MAX_NEW = 6 (v4: was 4; the picker preferred
far-fetched menu objects - a house for 'a village craftsman' - over asking for the real thing).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Optional, Sequence

from modules.ai.llm import LLM
from modules.ai.net import AIError
from modules.ai.reader import _complete, _extract_json
from modules.visual_engine.objects import OBJECTS
from modules.visual_engine.topic import CONCEPTS, DOMAINS

MAX_PER_SCENE = 3
MAX_NEW = 6                                          # different AI-designed objects per video (object_designer.py)


def catalog() -> list[dict]:
    """What each drawable object shows (its English keywords) and how it moves, for the prompt."""
    out = []
    for key in sorted(OBJECTS):
        if key.startswith("x_"):                     # AI-designed objects of earlier videos are not on the menu
            continue
        kws = [w.rstrip("$") for w in CONCEPTS.get(key, ((), []))[1] if w.isascii()][:6]
        out.append({"key": key, "shows": ", ".join(kws) or key, "motion": OBJECTS[key].motion,
                    "wide": OBJECTS[key].wide})
    return out


SYSTEM = """You choose the pictures of a 2D explainer video. Every picture is an object drawn by code from a FIXED menu.
For each scene you get the narration with every word numbered ("0:The 1:engine 2:roars ...").
Pick 1 to {max_n} objects that best SHOW what the narrator says in that scene, each tied to the word at which it
should appear. Fewer is better than a weak one: ONE object that shows the exact thing beats two vague ones.
ORDER OF PREFERENCE for every scene:
 1. the concrete thing the sentence NAMES, if it is on the menu (book for "a book", animal for "an elephant");
 2. else a NEW object for that concrete thing (see below) - e.g. "woven basket" for "weaving baskets", "stone tool"
    for "holding a stone", "rope" for "tying a rope", "shirt button" for "buttoning a shirt", "telescope", "volcano";
 3. only when the sentence names nothing concrete, a symbolic menu object (magnifier = observing/curiosity,
    bulb = idea/imagining, gem = luxury, trophy = success, shield = safety, clock = time, heart = feelings).
Never use a menu object for something it does NOT show: "animal" is a four-legged beast, never people or a human group;
"house" is one home, not a village of workers; "sound" is a loudspeaker, not a person talking. PEOPLE (a group, a child,
a teacher, a craftsman) are acted by the stick-figure presenter: do not show them with objects - show the THING they
use or make instead. At most one object with "wide": true per scene. Do not show the same object in more than 3 scenes
of the video, and never in two scenes in a row unless the narration names it again.
NEW OBJECTS: {{"new":"woven basket","word":5}} - an English noun of 1 to 3 words naming ONE drawable thing (an object, a
tool, a plant, a building, an animal species, a single hand holding a tool is fine; no people, no faces, no text, no
brands or logos). Ask for one whenever step 2 applies, instead of a far-fetched menu object.
Use at most {max_new} different new names in the whole video and reuse the same name in other scenes.
Also choose the topic domain of the whole video from: {domains}.
Also describe the SETTING: one people-free place where this topic happens, as the background of the video
(6 to 20 English words, e.g. "a race track with grandstands and pit garages under a clear sky"), and its colours:
"sky" = [top colour, bottom colour] and "ground" = one colour, as #rrggbb (soft, light colours).
Answer with JSON only:
{{"domain":"...","setting":"...","sky":["#a8d0f0","#eef4f8"],"ground":"#9aa3b0",
 "scenes":[{{"scene":0,"objects":[{{"key":"car","word":3}},{{"new":"race track","word":7}}]}}]}}
MENU (key, what it shows, how it moves):
{menu}"""


@dataclass
class PickResult:
    picks: dict = field(default_factory=dict)        # scene_id -> [(key, word index or None)]
    domain: str = ""                                 # "" when the model gave none / an unknown one
    new: dict = field(default_factory=dict)          # scene_id -> [(new object name, word index or None)]
    setting: str = ""                                # people-free background place for the topic ("" = none)
    palette: Optional[tuple] = None                  # (sky top, sky bottom, ground) RGB colours, or None
    info: dict = field(default_factory=dict)         # JSON-safe summary for the report


def _items(scenes: Sequence, topic: str) -> list:
    return [{"scene": s.scene_id, "words": " ".join(f"{k}:{w}" for k, w in enumerate(s.narration.split()))} for s in scenes]


def _word(o: dict, n_words: int):
    try:
        w = int(o.get("word"))
        return w if 0 <= w < n_words else None
    except (TypeError, ValueError):
        return None


def _check(raw, n_words: int, max_n: int, new_out: Optional[list] = None) -> tuple:
    """([(key, word)], [why dropped]) for one scene. {"new": name} entries go to `new_out` as (name, word)."""
    good, why, wide = [], [], False
    if not isinstance(raw, list):
        return [], ["objects is not a list"]
    for o in raw:
        if not isinstance(o, dict):
            why.append("an object is not a JSON object")
            continue
        if o.get("new") is not None and not o.get("key"):
            from modules.ai.object_designer import clean_name
            name = clean_name(o.get("new"))
            if not name:
                why.append(f"unusable new object name {o.get('new')!r}")
            elif new_out is not None and all(n != name for n, _ in new_out):
                new_out.append((name, _word(o, n_words)))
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
        good.append((key, _word(o, n_words)))
    return good[:max_n], why


def pick_objects(llm: LLM, scenes: Sequence, topic: str = "", max_n: int = MAX_PER_SCENE) -> PickResult:
    """Objects per scene from an LLM. Never raises; scenes without a valid answer are simply absent."""
    info = {"provider": getattr(llm, "name", "llm"), "scenes": len(scenes), "scenes_picked": 0, "rejected": [], "notes": []}
    if not scenes:
        return PickResult({}, "", info=info)
    menu = "\n".join(f"- {c['key']}: {c['shows']} | {c['motion']}" + (" | wide" if c["wide"] else "") for c in catalog())
    system = SYSTEM.format(max_n=max_n, max_new=MAX_NEW, domains=", ".join(DOMAINS), menu=menu)
    user = f"TOPIC: {topic}\nSCENES:\n" + json.dumps(_items(scenes, topic), ensure_ascii=False)
    try:
        data = _extract_json(_complete(llm, system, user))
        items = data.get("scenes") if isinstance(data, dict) else None
        if not isinstance(items, list):
            raise ValueError("no 'scenes' list in the answer")
    except (AIError, ValueError, KeyError, TypeError) as exc:
        info["notes"].append(f"AI object picker ({info['provider']}) failed: {exc}; the keyword choice is used.")
        return PickResult({}, "", info=info)
    info["provider"] = getattr(llm, "name", info["provider"])
    domain = str(data.get("domain", "")).strip().lower()
    domain = domain if domain in DOMAINS else ""
    words = {s.scene_id: len(s.narration.split()) for s in scenes}
    out, new = {}, {}
    names: list = []
    for item in items:
        if not isinstance(item, dict):
            continue
        try:
            sid = int(item.get("scene"))
        except (TypeError, ValueError):
            continue
        if sid not in words or sid in out:
            continue
        fresh: list = []
        objs, why = _check(item.get("objects"), words[sid], max_n, fresh)
        info["rejected"] += [f"scene {sid}: {w}" for w in why]
        if objs:
            out[sid] = objs
        kept = []
        for name, w in fresh:                                  # at most MAX_NEW different names in the video
            if name not in names and len(names) >= MAX_NEW:
                info["rejected"].append(f"scene {sid}: new object {name!r} over the limit of {MAX_NEW}")
                continue
            if name not in names:
                names.append(name)
            kept.append((name, w))
        if kept:
            new[sid] = kept[:max_n]
    setting, palette = clean_setting(data.get("setting")), clean_palette(data.get("sky"), data.get("ground"))
    info["scenes_picked"], info["domain"] = len(out), domain
    info["picks"] = {str(k): [o for o, _ in v] for k, v in out.items()}
    info["new_objects"] = names
    info["setting"] = setting
    return PickResult(out, domain, new=new, setting=setting, palette=palette, info=info)


def clean_setting(text) -> str:
    """A background description the image prompt can use: plain English words, 3-25 of them ('' otherwise)."""
    if any(ch.isalpha() and not ch.isascii() for ch in str(text or "")):
        return ""                                              # the image prompt is English (Vietnamese is ignored)
    s = "".join(ch if (ch.isascii() and (ch.isalnum() or ch in " ,'-")) else " " for ch in str(text or ""))
    words = s.split()
    if not 3 <= len(words) <= 25:
        return ""
    banned = {"person", "people", "man", "woman", "men", "women", "child", "children", "text", "logo", "sign", "signs",
              "letters", "words", "crowd", "face", "faces"}
    words = [w for w in words if w.lower().strip(",'-") not in banned]
    return " ".join(words)[:200] if len(words) >= 3 else ""


def clean_palette(sky, ground) -> Optional[tuple]:
    """((r,g,b) sky top, sky bottom, ground) from the model's colours, or None when any is missing/unusable."""
    from modules.visual_engine.glyphs import parse_color
    try:
        top, bottom = (parse_color(sky[0]), parse_color(sky[1])) if isinstance(sky, list) and len(sky) >= 2 else (None, None)
    except (TypeError, IndexError):
        return None
    gr = parse_color(ground) if isinstance(ground, str) else None
    if not (top and bottom and gr):
        return None
    if not all(isinstance(ground, str) and str(c).startswith("#") for c in (sky[0], sky[1], ground)):
        return None                                            # only explicit hex colours (a name could be anything)
    return (top, bottom, gr)
