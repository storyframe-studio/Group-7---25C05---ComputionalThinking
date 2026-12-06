"""AI storyboard (ANIMATION, v4 phase 1): ONE LLM call plans every scene - the objects, the stick figure's gestures
AND its faces - so they agree with each other and with the narration.

Before, three separate calls each read the narration on their own (director.py = gestures, object_picker.py = objects,
backdrops = setting), so the figure could point at nothing, smile at bad news or wave at an object that appears later.
Here one answer decides everything per scene:

    {"domain": "generic", "setting": "...", "sky": ["#..", "#.."], "ground": "#..",
     "scenes": [{"scene": 9, "emotion": "curious",
                 "objects": [{"key": "bulb", "word": 3}, {"new": "stone tool", "word": 10}],
                 "beats": [{"word": 0, "action": "talk", "face": "think"},
                           {"word": 10, "action": "present", "face": "happy", "target": "stone tool"}]}]}

Code then makes the plan CONSISTENT (the model only proposes, code decides):
  * every value must be on its menu (objects.OBJECTS / new names, director.ALLOWED, stickman.EXPRESSIONS);
  * a gesture that aims at an object ("point"/"present") gets a target that is IN the scene; without one it aims at the
    object shown at that moment (with no planned object at all it aims at what the keyword rules show);
  * an object never appears AFTER the gesture that shows it: its word is moved to the gesture's word;
  * a beat without a face gets the scene's emotion; the emotion is also the figure's resting face (mood).
`plan_storyboard` never raises: a provider error gives no plan and a note; the caller then uses the old separate
director + object picker (or the keyword rules). Privacy: same consent as the director (the narration is sent).
ASSUMPTIONS (not measured): the prompt wording, MAX_BEATS = 5, EMOTIONS -> faces table.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Optional, Sequence

from modules.ai.director import ACTION_HELP, ALLOWED
from modules.ai.llm import LLM
from modules.ai.net import AIError
from modules.ai.object_picker import MAX_NEW, MAX_PER_SCENE, _check as _check_objects, catalog, clean_palette, clean_setting
from modules.ai.reader import _complete, _extract_json
from modules.video.stickman import AIMED, EXPRESSIONS, LISTEN_ACTIONS, SECOND_KINDS
from modules.visual_engine.topic import DOMAINS

MAX_BEATS = 5
MAX_SECOND_SHARE = 0.4     # v4 phase 4: at most this share of the scenes get a second figure (the rest: the presenter alone)
MAX_REACTIONS = 3
MAX_LOCATIONS = 3          # v4 phase 2: AI backgrounds per video (each one is cached on disk by its description)
# the scene's feeling -> the figure's resting face (stickman.EXPRESSIONS)
EMOTIONS = {"neutral": "neutral", "curious": "think", "thoughtful": "think", "happy": "happy", "excited": "laugh",
            "proud": "smirk", "confident": "smirk", "surprised": "surprised", "worried": "worried", "nervous": "sweat",
            "sad": "sad", "angry": "angry", "funny": "laugh"}
FACE_HELP = {"neutral": "calm explaining", "happy": "good news, friendly", "think": "wondering, a question",
             "worried": "a problem, doubt", "surprised": "unexpected fact", "angry": "unfair, frustrating",
             "smirk": "confident, clever", "laugh": "funny, delighted", "sweat": "risk, awkward, nervous",
             "sad": "loss, bad news"}

SYSTEM = """You are the storyboard artist of a 2D explainer video: a stick-figure presenter stands on the left or right
and code-drawn objects appear next to it. For every scene you get the narration with every word numbered
("0:The 1:engine 2:roars ..."). Plan what the viewer SEES so that it shows exactly what the narrator SAYS.

For EACH scene give:
1. "emotion": the feeling of the scene, one of: {emotions}
2. "objects": 1 to {max_n} pictures, each tied to the word at which it appears ({{"key":"book","word":3}}).
   ORDER OF PREFERENCE: (1) the concrete thing the sentence NAMES, if it is on the MENU; (2) else a NEW object for that
   concrete thing: {{"new":"woven basket","word":5}} (an English noun of 1-3 words naming ONE drawable thing: an object,
   tool, plant, building, animal species, or a single hand holding a tool; no people, no faces, no text, no brands);
   (3) only when nothing concrete is named, a symbolic menu object (magnifier = observing, bulb = idea, heart = feelings,
   clock = time, trophy = success, shield = safety). Never use a menu object for something it does not show: "animal"
   is a four-legged beast, never people; "house" is one home; "sound" is a loudspeaker. PEOPLE are acted by the stick
   figure, never shown as objects. Fewer is better than a weak picture. At most one "wide" object per scene.
   A MENU object counts only if it is the SAME thing the sentence names, not a related one (a rocket is not a
   satellite, gears are not a steam engine, noodles are not bread, a price tag is not fire): then use a NEW name.
   At most {max_new} different new names in the whole video; reuse a name in other scenes.
   MATCH THE TIME of the story: for history or old times never show modern things (no "building" skyscrapers, no
   "sound" loudspeaker, no phone, car or camera) - use what existed then (temple, drum, pottery, a NEW "wooden house").
   A weapon, tool or object belongs only in a scene whose words are about it: never carry it over to another subject.
3. "beats": 2 to {max_beats} gestures of the stick figure, in order, the first at word 0, at least 4 words apart:
   {{"word":0,"action":"talk","face":"think"}}. A gesture that shows an object ("point" or "present") MUST name it:
   {{"word":5,"action":"present","face":"happy","target":"woven basket"}} - use "present" when the narrator introduces
   the thing, "point" when he refers back to it. The face must show the feeling of THOSE words.
   actions: {actions}
   faces: {faces}
   Rules: think for a question, idea for an insight, shrug for doubt, surprised for an unexpected fact, sad/nervous/angry
   only when the words carry that feeling (at most one per scene), never the same action twice in a row, jump and cheer
   rarely; the first scene starts with wave, the last ends with nod or cheer.
4. "location": the id of the place where this scene happens (see LOCATIONS below).
5. "second" (OPTIONAL, usually leave it out): a SECOND stick figure that only listens and reacts, for a scene where the
   narration clearly involves ANOTHER PERSON who watches, learns, listens or is told something (a teacher and a child, a
   craftsman and an apprentice, a friend, an audience). {{"kind":"child","reactions":[{{"word":6,"action":"nod","face":"happy"}}]}}
   kind: {kinds}. reactions: 1 to {max_react} reactions of THAT figure at the words where it reacts, actions:
   {listen}. It never talks and never points. Use it in at most {share}% of the scenes, never in two scenes in a row.
Do not show the same object in more than 3 scenes, nor in two scenes in a row unless the narration names it again.
Also for the whole video: "domain" (one of: {domains}) and "locations": 1 to {max_loc} people-free PLACES that the
narration moves through, in order of first use. Each: "id" (one short English word), "setting" (6 to 20 English
words describing the place as a calm background: no people, no animals, no text) and its soft light colours
"sky" = [top, bottom] and "ground" as #rrggbb. Use ONE location when the whole video stays in one place or talks in
general; add another when the narration moves to another place or time (a cave long ago -> a village market -> a
royal citadel; a street -> a cafe -> a launch stage), so a story that changes place does not keep one background. Neighbouring scenes in the same place share the id; do not jump back and forth.
Answer with JSON only:
{{"domain":"generic","locations":[{{"id":"cave","setting":"a quiet prehistoric cave entrance in a green valley",
"sky":["#a8d0f0","#eef4f8"],"ground":"#9aa3b0"}}],"scenes":[{{"scene":0,"location":"cave",
"emotion":"curious","objects":[{{"key":"bulb","word":4}}],"beats":[{{"word":0,"action":"wave","face":"happy"}},
{{"word":4,"action":"present","face":"think","target":"bulb"}}]}}]}}
MENU (key, what it shows, how it moves):
{menu}"""


@dataclass
class StoryboardResult:
    ok: bool = False                                   # True when at least half of the scenes got a usable plan
    picks: dict = field(default_factory=dict)          # scene_id -> [(menu key, word)]
    new: dict = field(default_factory=dict)            # scene_id -> [(new object name, word)]
    directions: dict = field(default_factory=dict)     # scene_id -> [(action, word, face or None, target or None)]
    moods: dict = field(default_factory=dict)          # scene_id -> resting face (stickman.EXPRESSIONS)
    domain: str = ""
    setting: str = ""
    palette: Optional[tuple] = None
    second: dict = field(default_factory=dict)         # v4 phase 4: scene_id -> (kind, [(action, word, face)])
    locations: dict = field(default_factory=dict)      # v4 phase 2: location id -> (setting, palette or None)
    scene_location: dict = field(default_factory=dict) # scene_id -> location id
    info: dict = field(default_factory=dict)


def _items(scenes: Sequence) -> list:
    n, out = len(scenes), []
    for i, s in enumerate(scenes):
        role = "first" if i == 0 else "last" if i == n - 1 else "middle"
        out.append({"scene": s.scene_id, "role": role,
                    "words": " ".join(f"{k}:{w}" for k, w in enumerate(s.narration.split()))})
    return out


def _int(v) -> Optional[int]:
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _name(v) -> str:
    from modules.ai.object_designer import clean_name
    return clean_name(v)


def check_beats(raw, n_words: int, shown: list, mood: str, max_beats: int = MAX_BEATS) -> tuple:
    """([(action, word, face, target)], [why dropped], {object: earliest gesture word}) for one scene.
    shown: [(object name or key, word or None)] of the scene, in the order the model listed them."""
    good, why = [], []
    if not isinstance(raw, list):
        return [], ["beats is not a list"], {}
    names = [o for o, _ in shown]
    for b in raw:
        if not isinstance(b, dict):
            why.append("a beat is not an object")
            continue
        action, w = str(b.get("action", "")).strip().lower(), _int(b.get("word", b.get("from_word")))
        face = str(b.get("face", "") or "").strip().lower() or None
        if action not in ALLOWED:
            why.append(f"unknown action {action!r}")
            continue
        if w is None or not 0 <= w < n_words:
            why.append(f"{action}: word {b.get('word')!r} is outside the narration ({n_words} words)")
            continue
        if face is not None and face not in EXPRESSIONS:
            why.append(f"{action}: unknown face {face!r}")
            face = None
        target = None
        if action in AIMED:
            t = b.get("target")
            t = (str(t).strip().lower() if t is not None else "")
            t = t if t in names else (_name(t) if _name(t) in names else "")
            if not t and names:                        # aim at what is on screen at that moment (else the first one)
                visible = [o for o, ow in shown if ow is None or ow <= w]
                t = visible[-1] if visible else names[0]
                why.append(f"{action} at word {w}: target set to {t!r}")
            target = t or None                         # no planned object: it aims at what the keyword rules show
        good.append((action, w, face or mood, target))
    good.sort(key=lambda x: x[1])
    merged = []
    for g in good:                                     # a repeat of the previous action adds nothing
        if not merged or merged[-1][0] != g[0]:
            merged.append(g)
    merged = merged[:max_beats]
    first_show: dict = {}
    for action, w, _, target in merged:
        if target and target not in first_show:
            first_show[target] = w
    return merged, why, first_show


def plan_storyboard(llm: LLM, scenes: Sequence, topic: str = "", max_n: int = MAX_PER_SCENE,
                    max_beats: int = MAX_BEATS) -> StoryboardResult:
    """One consistent plan (objects + gestures + faces) per scene. Never raises."""
    info = {"provider": getattr(llm, "name", "llm"), "scenes": len(scenes), "scenes_planned": 0, "rejected": [],
            "fixed": [], "notes": []}
    if not scenes:
        return StoryboardResult(info=info)
    menu = "\n".join(f"- {c['key']}: {c['shows']} | {c['motion']}" + (" | wide" if c["wide"] else "") for c in catalog())
    system = SYSTEM.format(emotions=", ".join(EMOTIONS), max_n=max_n, max_new=MAX_NEW, max_beats=max_beats,
                           kinds=", ".join(SECOND_KINDS), max_react=MAX_REACTIONS, listen=", ".join(LISTEN_ACTIONS),
                           share=int(MAX_SECOND_SHARE * 100),
                           max_loc=MAX_LOCATIONS,
                           actions=", ".join(f"{a} ({ACTION_HELP[a]})" for a in ALLOWED),
                           faces=", ".join(f"{f} ({FACE_HELP.get(f, f)})" for f in EXPRESSIONS),
                           domains=", ".join(DOMAINS), menu=menu)
    user = f"TOPIC: {topic}\nSCENES:\n" + json.dumps(_items(scenes), ensure_ascii=False)
    items, exc = None, None
    for attempt in range(2):                           # a free model sometimes breaks the JSON beyond repair: ask once more
        try:
            data = _extract_json(_complete(llm, system, user))
            items = data.get("scenes") if isinstance(data, dict) else None
            if not isinstance(items, list):
                raise ValueError("no 'scenes' list in the answer")
            break
        except AIError as e:                           # quota / network: asking again only burns more requests
            items, exc = None, e
            break
        except (ValueError, KeyError, TypeError) as e:
            items, exc = None, e
    if items is None:
        info["notes"].append(f"AI storyboard ({info['provider']}) failed: {exc}; the separate director and object "
                             "picker are used instead.")
        return StoryboardResult(info=info)
    info["provider"] = getattr(llm, "name", info["provider"])
    words = {s.scene_id: len(s.narration.split()) for s in scenes}
    res = StoryboardResult(info=info)
    names: list = []                                   # new object names of the whole video (at most MAX_NEW)
    loc_raw: dict = {}                                 # scene_id -> the location id the model gave
    for item in items:
        if not isinstance(item, dict):
            continue
        sid = _int(item.get("scene"))
        if sid not in words or sid in res.directions or sid in res.picks or sid in res.new:
            continue
        n = words[sid]
        emotion = str(item.get("emotion", "") or "").strip().lower()
        mood = EMOTIONS.get(emotion, emotion if emotion in EXPRESSIONS else "neutral")
        fresh: list = []
        objs, why = _check_objects(item.get("objects"), n, max_n, fresh)
        info["rejected"] += [f"scene {sid}: {w}" for w in why]
        kept = []
        for name, w in fresh:
            if name not in names and len(names) >= MAX_NEW:
                info["rejected"].append(f"scene {sid}: new object {name!r} over the limit of {MAX_NEW}")
                continue
            if name not in names:
                names.append(name)
            kept.append((name, w))
        shown = [(k, w) for k, w in objs] + kept[:max_n]
        beats, why, first_show = check_beats(item.get("beats"), n, shown, mood, max_beats)
        info["rejected"] += [f"scene {sid}: {w}" for w in why if "set to" not in w]
        info["fixed"] += [f"scene {sid}: {w}" for w in why if "set to" in w]

        def sync(o, w):                                # never appear after the gesture that shows it
            g = first_show.get(o)
            if g is not None and (w is None or w > g):
                info["fixed"].append(f"scene {sid}: {o!r} now appears at word {g} (when it is shown)")
                return g
            return w
        objs = [(k, sync(k, w)) for k, w in objs]
        kept = [(nm, sync(nm, w)) for nm, w in kept[:max_n]]
        if objs:
            res.picks[sid] = objs
        if kept:
            res.new[sid] = kept
        if beats:
            res.directions[sid] = beats
        res.moods[sid] = mood
        loc_raw[sid] = item.get("location")
        sec = check_second(item.get("second"), n, mood)
        if sec:
            res.second[sid] = sec
        elif item.get("second"):
            info["rejected"].append(f"scene {sid}: unusable 'second' figure")
    limit_second(res.second, [s.scene_id for s in scenes], info)
    planned = set(res.directions) | set(res.picks) | set(res.new)
    info["scenes_planned"] = len(planned)
    res.ok = len(planned) * 2 >= len(scenes)
    domain = str(data.get("domain", "")).strip().lower()
    res.domain = domain if domain in DOMAINS else ""
    res.locations, res.scene_location = check_locations(data, loc_raw, [s.scene_id for s in scenes], info)
    first = next(iter(res.locations.values()), None)
    res.setting = first[0] if first else clean_setting(data.get("setting"))      # the first place = the video's
    res.palette = (first[1] if first else None) or clean_palette(data.get("sky"), data.get("ground"))
    info.update(domain=res.domain, setting=res.setting, new_objects=names,
                second={str(k): v[0] for k, v in res.second.items()},
                locations={k: v[0] for k, v in res.locations.items()},
                scene_location={str(k): v for k, v in res.scene_location.items()},
                picks={str(k): [o for o, _ in v] for k, v in res.picks.items()},
                moods={str(k): v for k, v in res.moods.items()})
    missing = sorted(set(words) - planned)
    if missing:
        info["notes"].append(f"No storyboard for scene(s) {missing}: they use the keyword rules.")
    return res


def check_second(raw, n_words: int, mood: str) -> Optional[tuple]:
    """(kind, [(action, word, face)]) of a valid second figure, else None. Unknown kind -> 'listener'; reactions that are
    not listening actions, or outside the narration, are dropped; same action twice in a row adds nothing."""
    if not isinstance(raw, dict):
        return None
    kind = str(raw.get("kind", "") or "").strip().lower()
    kind = kind if kind in SECOND_KINDS else "listener"
    out: list = []
    for r in raw.get("reactions") if isinstance(raw.get("reactions"), list) else []:
        if not isinstance(r, dict):
            continue
        action, w = str(r.get("action", "")).strip().lower(), _int(r.get("word"))
        face = str(r.get("face", "") or "").strip().lower()
        if action not in LISTEN_ACTIONS or w is None or not 0 <= w < n_words:
            continue
        if not out or out[-1][0] != action:
            out.append((action, w, face if face in EXPRESSIONS else mood))
    out.sort(key=lambda x: x[1])
    return kind, out[:MAX_REACTIONS]


def limit_second(second: dict, scene_ids: Sequence, info: dict) -> None:
    """In place: at most MAX_SECOND_SHARE of the scenes (rounded up, at least 1 when asked), never two scenes in a row."""
    cap = max(1, int(len(scene_ids) * MAX_SECOND_SHARE + 0.999))
    prev, kept = None, 0
    for sid in scene_ids:
        if sid not in second:
            prev = None
            continue
        if kept >= cap or prev is not None:
            info["fixed"].append(f"scene {sid}: second figure removed ({'limit' if kept >= cap else 'two in a row'})")
            del second[sid]
            prev = None
            continue
        kept += 1
        prev = sid


def _loc_id(v) -> str:
    return "".join(ch for ch in str(v or "").strip().lower().replace(" ", "_") if ch.isascii() and (ch.isalnum() or ch == "_"))[:24]


def check_locations(data, loc_raw: dict, scene_ids: Sequence, info: dict) -> tuple:
    """({location id: (setting, palette)}, {scene_id: location id}).
    Rules (code decides): at most MAX_LOCATIONS usable places (setting must pass clean_setting); a scene with an unknown
    or missing id stays in the place of the scene before it (the first scene: the first place); a place no scene uses
    is dropped; a one-scene detour between two scenes of the same place is merged back (no back-and-forth).
    Without "locations" the old single "setting" becomes the only place."""
    locs: dict = {}
    raw = data.get("locations") if isinstance(data, dict) else None
    for it in raw if isinstance(raw, list) else []:
        if not isinstance(it, dict) or len(locs) >= MAX_LOCATIONS:
            continue
        lid, setting = _loc_id(it.get("id")), clean_setting(it.get("setting"))
        if not lid or lid in locs:
            continue
        if not setting:
            info["rejected"].append(f"location {lid!r}: unusable setting")
            continue
        locs[lid] = (setting, clean_palette(it.get("sky"), it.get("ground")))
    if not locs:
        setting = clean_setting(data.get("setting")) if isinstance(data, dict) else ""
        if not setting:
            return {}, {}
        locs["main"] = (setting, clean_palette(data.get("sky"), data.get("ground")))
    order = list(locs)
    where: dict = {}
    prev = order[0]
    for sid in scene_ids:
        lid = _loc_id(loc_raw.get(sid))
        if lid not in locs:
            if loc_raw.get(sid) is not None and len(locs) > 1:
                info["fixed"].append(f"scene {sid}: unknown location {loc_raw.get(sid)!r} -> {prev!r}")
            lid = prev
        where[sid] = prev = lid
    ids = list(scene_ids)
    for i in range(1, len(ids) - 1):                   # A B A -> A A A (a one-scene detour flickers)
        a, b, c = where[ids[i - 1]], where[ids[i]], where[ids[i + 1]]
        if a == c and b != a:
            info["fixed"].append(f"scene {ids[i]}: one-scene detour to {b!r} merged into {a!r}")
            where[ids[i]] = a
    used = set(where.values())
    return {k: v for k, v in locs.items() if k in used}, where


def resolve_targets(directions: dict, keys: dict) -> dict:
    """Targets named by NEW object names -> the registered object keys ("stone tool" -> "x_stone_tool").
    A target whose object could not be designed is dropped (the gesture then aims straight ahead)."""
    from modules.visual_engine.objects import OBJECTS
    out = {}
    for sid, beats in directions.items():
        row = []
        for action, w, face, target in beats:
            if target is not None:
                target = keys[target] if target in keys else (target if target in OBJECTS else None)
            row.append((action, w, face, target))
        out[sid] = row
    return out
