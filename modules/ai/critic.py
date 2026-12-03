"""AI critic (ANIMATION, v4 phase 3): a vision model LOOKS at one drawn frame per scene next to its narration, scores
how well they match, and proposes small fixes. Code validates every fix and applies it ONCE (no endless loop).

    frames (1 per scene, JPEG)  +  narration + what the plan says is shown
        -> ONE vision call -> {"scenes": [{"scene": 4, "score": 2, "problem": "narration is about a basket, the picture
           shows a house", "remove": ["house"], "add_new": ["woven basket"], "face": "happy"}]}

Fixes (the model only proposes, code decides):
  * only scenes scoring below PASS_SCORE are touched, at most MAX_FIXES per video (the worst first);
  * "remove" must name an object that IS in that scene; the last object of a scene is only removed when a new one comes;
  * "add_new" is a clean 1-4 word name; at most MAX_ADD per video and never above the object designer's MAX_NEW;
  * "face" must be a known expression.
The critic never raises: a provider that cannot look at pictures, an error or an unreadable answer gives no review and a
note; the video is built as it was planned. Privacy: the frames and narration go to the same online AI the user agreed to.
ASSUMPTIONS (not measured): PASS_SCORE 4, MAX_FIXES 4, MAX_ADD 2, 640x360 JPEG, frame at 85 % of the narration.
"""
from __future__ import annotations

import io
import json
from dataclasses import dataclass, field
from typing import Mapping, Optional, Sequence

from PIL import Image

from modules.ai.llm import supports_vision
from modules.ai.net import AIError
from modules.ai.object_designer import clean_name
from modules.ai.object_picker import MAX_NEW
from modules.ai.reader import _extract_json
from modules.video.stickman import EXPRESSIONS

PASS_SCORE = 4
MAX_FIXES = 4
MAX_ADD = 2
FRAME_SIZE = (640, 360)
FRAME_AT = 0.85

SYSTEM = """You review a 2D explainer video made of code-drawn pictures: a stick-figure presenter plus a few objects on a
background. For each scene you get its narration, the objects the plan says are shown, and ONE picture of the scene.
Judge ONLY whether the picture helps a viewer understand THE NARRATION of that scene.
Score 1-5: 5 = the picture shows what is said; 4 = fine, small detail off; 3 = vague or generic (symbols only);
2 = shows something else or an object nobody can recognise; 1 = misleading (the opposite, a wrong object for people).
Also look for: objects overlapping or cut by the picture edge, an object that cannot be recognised, a face that does not
fit the words. For every scene scoring 3 or less propose ONE small fix using only:
  "remove": [object keys from the list given for that scene that do not belong],
  "add_new": [at most one English noun of 1-3 words naming ONE concrete drawable thing the narration names],
  "face": one of {faces} (only if the face is clearly wrong).
Answer with JSON only: {{"scenes":[{{"scene":0,"score":5,"problem":"","remove":[],"add_new":[],"face":""}}]}}
Give an entry for every scene, in the same order. Keep "problem" under 20 words, in English."""


@dataclass
class CriticResult:
    ok: bool = False                                    # True when the model returned a usable review
    scores: dict = field(default_factory=dict)          # scene_id -> 1..5
    problems: dict = field(default_factory=dict)        # scene_id -> short text
    remove: dict = field(default_factory=dict)          # scene_id -> [object keys to drop]
    add_new: dict = field(default_factory=dict)         # scene_id -> [new object names]
    face: dict = field(default_factory=dict)            # scene_id -> expression
    info: dict = field(default_factory=dict)

    @property
    def changes(self) -> bool:
        return bool(self.remove or self.add_new or self.face)


def render_frames(composed: Mapping, entries: Sequence, st) -> dict:
    """{scene_id: JPEG bytes} - one frame per ANIMATION scene (pure PIL/numpy, a fraction of a second per scene)."""
    out = {}
    for i, e in enumerate(entries):
        cs = composed.get(e.scene_id)
        if cs is None or not hasattr(cs, "make_renderer"):
            continue
        r = cs.make_renderer(e.duration_s, e.audio_duration_s, i, st)
        t = max(0.0, min(e.duration_s * 0.98, max(e.audio_duration_s, 0.5) * FRAME_AT))
        img = Image.fromarray(r.frame(t)).convert("RGB").resize(FRAME_SIZE, Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=80)
        out[e.scene_id] = buf.getvalue()
    return out


def _int(v) -> Optional[int]:
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def review_scenes(llm, scenes: Sequence, frames: Mapping[int, bytes], shown: Mapping[int, Sequence[str]],
                  max_new: int = MAX_NEW) -> CriticResult:
    """One vision call over every scene that has a frame. Never raises."""
    info = {"provider": getattr(llm, "name", "llm"), "scenes": len(frames), "rejected": [], "notes": [], "calls": 0}
    todo = [s for s in scenes if s.scene_id in frames]
    if not todo:
        return CriticResult(info=info)
    if llm is None or not supports_vision(llm):
        info["notes"].append("This AI provider cannot look at pictures: the scenes were not reviewed.")
        return CriticResult(info=info)
    parts: list = ["Review these scenes. Reply with one JSON entry per scene."]
    for s in todo:
        objs = ", ".join(shown.get(s.scene_id, ())) or "(none)"
        parts.append(f"SCENE {s.scene_id}\nNarration: {s.narration}\nObjects the plan shows: {objs}")
        parts.append(frames[s.scene_id])
    try:
        info["calls"] = 1
        data = _extract_json(llm.complete_vision(SYSTEM.format(faces=", ".join(EXPRESSIONS)), parts))
        items = data.get("scenes") if isinstance(data, dict) else None
        if not isinstance(items, list):
            raise ValueError("no 'scenes' list in the answer")
    except (AIError, ValueError, KeyError, TypeError) as exc:
        info["provider"] = getattr(llm, "name", info["provider"])
        info["notes"].append(f"AI critic ({info['provider']}) failed: {exc}; the video keeps its plan.")
        return CriticResult(info=info)
    info["provider"] = getattr(llm, "name", info["provider"])
    res = CriticResult(info=info)
    known = {s.scene_id for s in todo}
    for it in items:
        if not isinstance(it, dict):
            continue
        sid, score = _int(it.get("scene")), _int(it.get("score"))
        if sid not in known or score is None or not 1 <= score <= 5 or sid in res.scores:
            continue
        res.scores[sid] = score
        prob = str(it.get("problem") or "").strip()[:160]
        if prob and score < 5:
            res.problems[sid] = prob
    res.ok = len(res.scores) * 2 >= len(todo)
    if not res.ok:
        info["notes"].append("The review covered fewer than half of the scenes: it was ignored.")
        res.scores, res.problems = {}, {}
        return res
    worst = sorted((sc, sid) for sid, sc in res.scores.items() if sc < PASS_SCORE)[:MAX_FIXES]
    by_id = {it.get("scene") if not isinstance(it.get("scene"), str) else _int(it.get("scene")): it
             for it in items if isinstance(it, dict)}
    added: list = []
    for score, sid in worst:
        it = by_id.get(sid) or {}
        have = list(shown.get(sid, ()))
        new = [n for n in (clean_name(x) for x in (it.get("add_new") or []) if isinstance(x, str))
               if n][:1] if isinstance(it.get("add_new"), list) else []
        new = [n for n in new if n in added or len(added) < MAX_ADD]
        if new and new[0] not in added:
            if len(added) >= max_new:
                new = []
            else:
                added.append(new[0])
        rem = [k for k in (it.get("remove") or []) if isinstance(k, str) and k in have] if isinstance(it.get("remove"), list) else []
        bad = [k for k in (it.get("remove") or []) if isinstance(k, str) and k not in have] if isinstance(it.get("remove"), list) else []
        if bad:
            info["rejected"].append(f"scene {sid}: cannot remove {bad} (not in the scene)")
        if rem and len(rem) >= len(have) and not new:
            rem = rem[:len(have) - 1]                         # the last object stays unless something replaces it
        face = str(it.get("face") or "").strip().lower()
        if face and face not in EXPRESSIONS:
            info["rejected"].append(f"scene {sid}: unknown face {face!r}")
            face = ""
        if rem:
            res.remove[sid] = rem
        if new:
            res.add_new[sid] = new
        if face:
            res.face[sid] = face
    info.update(scores={str(k): v for k, v in res.scores.items()}, problems={str(k): v for k, v in res.problems.items()},
                fixes={"remove": {str(k): v for k, v in res.remove.items()},
                       "add_new": {str(k): v for k, v in res.add_new.items()},
                       "face": {str(k): v for k, v in res.face.items()}},
                mean_score=round(sum(res.scores.values()) / len(res.scores), 2))
    return res
