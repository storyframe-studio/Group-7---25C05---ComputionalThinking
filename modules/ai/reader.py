"""Read the user's input with an LLM and turn it into scenes: claim + a picture description of THAT claim.

Two input cases, two trust levels (the project rule is "no invented facts"):
  * REFERENCE TEXT given: every claim must be traceable to it. A claim is kept only when at least 85 % of its
    words occur in the reference text (so the model may trim a sentence but not add facts or numbers).
    Claims that fail are dropped and listed in `rejected`.
  * TOPIC ONLY: the model writes the claims itself. `grounded` is False and the UI should say so. For a factual
    subject they are checked against Wikipedia (modules/reason/verify.py); unconfirmed numbers are rejected.
If the model fails, returns bad JSON, or too few claims survive, `read_input` falls back to the extractive
baseline (modules/video/claims.py) and still gives every claim a locally built picture description.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field, replace
from typing import Optional

from modules.ai.llm import LLM
from modules.ai.net import AIError
from modules.scene_segmenter.segmenter import Claim
from modules.voice_segmenter.segmenter import split_sentences

MIN_CLAIMS = 6
MIN_WORDS, MAX_WORDS = 8, 24
GROUND_RATIO = 0.85
_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_STOP = frozenset("the a an of to in on at and or but is are was were be it its this that with for as by from "
                  "which than then so can may will during over into your you we they their".split())

SYSTEM = """You prepare scenes for an explainer video. Read the user's input and answer with JSON only:
{{"subject":"...","scenes":[{{"claim":"...","facet":"...","importance":0.0,"needs_previous":false,"pattern":"...","visual":"..."}}]}}
Rules:
- Give between {n_lo} and {n_hi} scenes (never fewer than {n_lo}) in the order the video should tell them.
- "claim": ONE sentence of {long_w}-{max_w} words (aim for about 18), in the same language as the input. Short
  sentences are not enough: the narration of all claims together must fill the whole video.
  Every claim must make sense on its own: it may be dropped to fit the length, so never refer back to another claim
  (no "they", "their", "this", "those", "then" for something named in an earlier claim): name the subject again.
{claim_rule}
- "facet": one or two lowercase words naming the theme (e.g. science, health, daily life, economy).
- "importance": number from 0 to 1.
- "needs_previous": true only if the claim still leans on the claim before it (a pronoun or "then"); else false.
- "pattern": one of cause_effect, comparison, step_by_step, trend, analogy.
- "visual": an ENGLISH description (max 30 words) of ONE simple picture that shows exactly what the claim says:
  the main objects, what they do, and the setting. No text, letters, numbers, logos or real people's names.
  Keep it family-friendly and symbolic: prefer objects, icons and simple scenes (moon, brain, clock, plant, cup) and
  avoid people lying down, bodies or skin, because image services reject such prompts.
  If the claim is abstract (an attitude, a skill, a trend of ideas), do not describe the idea itself: choose exactly
  ONE concrete, familiar metaphor object or scene that a child would recognise (a tree bending in the wind but not
  breaking for flexibility, a key for persistence, a light bulb for an idea, a seed growing for learning) and say what
  it is doing. Never describe landscapes, abstract shapes or lines with no clear subject.
  The picture generator PRINTS every word it reads onto the objects, so the description must not contain objects that
  carry writing (price tags, signs, labels, documents, forms, receipts, calendars, books, screens, charts, dials with
  words, banknotes) nor words such as price, tax, rate, percent, and never a digit or a currency symbol. Use coins,
  baskets, market stalls, buildings, gears, scales, plants and arrows instead. Never name what a building is
  (bank, school, hospital, shop, hotel): the generator paints that word on its front. Describe its shape instead
  (a building with stone columns, a small building with a bell tower)."""

_RULE_REF = ('- The claim MUST be a sentence of the reference text, copied or only trimmed. Never add a fact, a number '
             'or a word that is not in the reference text.')
_RULE_TOPIC = ('- There is no reference text: write well-established facts only, told literally (no similes, no '
               'metaphors in "claim"). Never write a statistic or invent studies. "subject": for a specific real person, '
               'company, product, place or historical event, the title of its Wikipedia article; then tell its real story '
               'with widely known names and years you are sure of. Otherwise "subject" is "" and claims contain no names '
               'of real people or companies and no digits.')


@dataclass
class ReadResult:
    claims: list[Claim]
    visuals: dict[str, str]                 # claim_id -> English picture description
    used_ai: bool
    grounded: bool                          # True: every claim comes from the user's reference text
    reader: str                             # provider name or "extractive"
    notes: list[str] = field(default_factory=list)
    rejected: list[str] = field(default_factory=list)


def _tokens(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text)]


def grounding(claim: str, reference: str) -> float:
    """Share of the claim's words that occur in the reference text (1.0 = fully contained)."""
    ref = set(_tokens(reference))
    toks = _tokens(claim)
    return sum(t in ref for t in toks) / len(toks) if toks else 0.0


def repeats(a: str, b: str) -> bool:
    """One sentence only retells the other: nearly all words of the shorter are in the longer, which adds either
    several words or the shorter adds none. Sentences that differ by one swapped word are not repeats."""
    short, long = sorted((set(_tokens(a)), set(_tokens(b))), key=len)
    return bool(short) and len(short & long) / len(short) >= 0.9 and (len(long - short) >= 3 or short <= long)


def local_visual(text: str) -> str:
    """Offline picture description: the claim's content words. Used when no LLM wrote a better one."""
    words = [w for w in _tokens(text) if w not in _STOP and not w.isdigit() and len(w) > 2][:8]
    return "a simple family-friendly symbolic icon scene showing " + ", ".join(words) if words else "a simple abstract scene"


def _repair_json(text: str, max_fixes: int = 60) -> dict:
    """Free text models often break JSON in small ways: a missing comma, a trailing comma, an unescaped quote inside a
    string, an answer cut off before the closing brackets. Fix what the parser points at, one error at a time."""
    for _ in range(max_fixes):
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            pos, msg = exc.pos, exc.msg
            before = text[:pos].rstrip()
            if "trailing comma" in msg and text[pos:pos + 1] == ",":
                text = text[:pos] + text[pos + 1:]
            elif "delimiter" in msg and "','" in msg:
                if before.endswith('"') and pos < len(text) and text[pos] not in '"{[0-9-tfn':
                    q = len(before) - 1                      # an unescaped quote closed the string too early
                    text = text[:q] + '\\"' + text[q + 1:]
                else:                                         # a comma is missing between two values
                    text = before + "," + text[len(before):]
            elif "':'" in msg and before.endswith('"'):
                q = len(before) - 1
                text = text[:q] + '\\"' + text[q + 1:]
            elif "double quotes" in msg or "Expecting property name" in msg:
                if before.endswith(","):                      # a trailing comma before } or ]
                    text = before[:-1] + text[len(before):]
                else:
                    raise
            elif "Unterminated string" in msg or "Expecting value" in msg or pos >= len(text.rstrip()):
                closed = _close_open(text)                    # the answer was cut off
                if closed == text:
                    raise
                text = closed
            else:
                raise
    return json.loads(text)


def _close_open(text: str) -> str:
    """Close an unfinished string, drop a dangling comma/colon and close every bracket that is still open."""
    stack, in_str, esc = [], False, False
    for ch in text:
        if in_str:
            esc = (ch == "\\") and not esc
            if ch == '"' and not esc:
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]" and stack:
            stack.pop()
    out = text + ('"' if in_str else "")
    out = re.sub(r"[,:\s]+$", "", out)
    return out + "".join(reversed(stack))


def _extract_json(raw: str) -> dict:
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.M).strip()
    try:
        return json.loads(raw)
    except ValueError:
        a = raw.find("{")
        if a < 0:
            raise
        b = raw.rfind("}")
        body = raw[a:b + 1] if b > a else raw[a:]
        try:
            return json.loads(body)
        except ValueError:
            return _repair_json(body)


SLEEP = time.sleep
RETRY_WAITS = (4.0, 10.0, 20.0)          # a busy provider ("503 high demand") is usually back within seconds


def _complete(llm: LLM, system: str, user: str) -> str:
    for wait in (*RETRY_WAITS, None):
        try:
            return llm.complete(system, user)
        except AIError as exc:
            if wait is None or not exc.retryable:
                raise
            SLEEP(exc.retry_after or wait)
    raise AIError("unreachable")


_PATTERNS = {"cause_effect", "comparison", "step_by_step", "trend", "analogy"}


def _from_llm(llm: LLM, topic: str, reference: str, n_scenes: int) -> ReadResult:
    n_lo = max(MIN_CLAIMS, n_scenes - 1)
    if reference.strip():                  # asking for more scenes than there are sentences makes the model repeat
        n_lo = max(MIN_CLAIMS, min(n_lo, len(split_sentences(reference))))
    system = SYSTEM.format(n_lo=n_lo, n_hi=n_scenes + 3, long_w=15, max_w=MAX_WORDS,
                           claim_rule=_RULE_REF if reference.strip() else _RULE_TOPIC)
    user = f"TOPIC / REQUEST:\n{topic.strip()}\n\n" + (f"REFERENCE TEXT:\n{reference.strip()}\n" if reference.strip()
                                                       else "REFERENCE TEXT: (none)\n")
    data = _extract_json(_complete(llm, system, user))
    scenes = data.get("scenes") if isinstance(data, dict) else None
    if not isinstance(scenes, list):
        raise ValueError("no 'scenes' list in the answer")
    grounded = bool(reference.strip())
    claims, visuals, rejected, seen, leaning = [], {}, [], set(), set()
    for item in scenes:
        if not isinstance(item, dict):
            continue
        text = " ".join(str(item.get("claim", "")).split())
        n = len(text.split())
        why = ""
        if not MIN_WORDS <= n <= MAX_WORDS:
            why = f"{n} words (need {MIN_WORDS}-{MAX_WORDS})"
        elif text.lower() in seen or any(repeats(text, c.text) for c in claims):
            why = "duplicate"
        elif grounded and grounding(text, reference) < GROUND_RATIO:
            why = f"not found in the reference text (only {grounding(text, reference):.0%} of its words)"
        if why:
            rejected.append(f"{text[:60]!r}: {why}")
            continue
        seen.add(text.lower())
        if item.get("needs_previous") is True:
            leaning.add(text)
        i = len(claims)
        try:
            imp = float(item.get("importance", 0.6))
        except (TypeError, ValueError):
            imp = 0.6
        pattern = item.get("pattern") if item.get("pattern") in _PATTERNS else "cause_effect"
        facet = " ".join(str(item.get("facet") or "general").lower().split())[:24] or "general"
        cid = f"AI{i + 1:02d}"
        claims.append(Claim(claim_id=cid, text=text, facet=facet, importance=round(min(0.99, max(0.05, imp)), 3),
                            explain_pattern=pattern, has_figure=bool(re.search(r"\d", text)), order=i))
        vis = " ".join(str(item.get("visual", "")).split())
        visuals[cid] = vis[:300] if vis else local_visual(text)
    notes = []
    if not grounded and claims:                       # topic mode: nothing else backs these facts up
        from modules.reason.verify import verify
        from modules.voice_library.language import detect_language
        check = verify(llm, data.get("subject"), [c.text for c in claims], detect_language(topic) or "en")
        rejected += [f"{claims[i].text[:60]!r}: {why}" for i, why in check.drop.items()]
        kept = [c for i, c in enumerate(claims) if i not in check.drop]
        new_vis = {}
        for i, c in enumerate(kept):                  # ids stay AI01, AI02, ... without gaps
            cid = f"AI{i + 1:02d}"
            new_vis[cid] = visuals[c.claim_id]
            kept[i] = replace(c, claim_id=cid, order=i)
        claims, visuals = kept, new_vis
        notes = [check.note] if check.note else []
    for i in range(len(claims) - 1, 0, -1):          # a claim that leans on the one before is never dropped without it
        if claims[i].text in leaning:                # (the lower importance goes first when time must be cut)
            claims[i - 1] = replace(claims[i - 1], importance=round(min(0.99, max(claims[i - 1].importance,
                                                                                  claims[i].importance + 0.01)), 3))
    return ReadResult(claims, visuals, True, grounded, llm.name, notes=notes, rejected=rejected)


def claims_for_duration(t_target_s: float, wpm: float = 165.0, avg_words: float = 18.0) -> int:
    """How many claims of about 18 words fill `t_target_s` seconds of narration (90 s -> 14)."""
    return max(MIN_CLAIMS, round(t_target_s * wpm / 60.0 / avg_words))


def read_input(topic: str, reference: str = "", llm: Optional[LLM] = None, n_scenes: int = 14) -> ReadResult:
    """Claims + picture descriptions for the user's input. Never raises: it falls back to the extractive baseline."""
    notes: list[str] = []
    if llm is not None:
        try:
            res = _from_llm(llm, topic, reference, n_scenes)
            if MIN_CLAIMS <= len(res.claims) < int(n_scenes * 0.7):         # too little narration for the duration: ask once more
                again = _from_llm(llm, topic, reference, n_scenes + 4)
                if len(again.claims) > len(res.claims):
                    res = again
            if len(res.claims) >= MIN_CLAIMS:
                if res.rejected:
                    res.notes.append(f"{len(res.rejected)} AI sentence(s) were dropped by the checks.")
                if not res.grounded:
                    res.notes.append("No reference text: the claims were written by the AI and are NOT verified.")
                return res
            notes.append(f"AI reader ({llm.name}): only {len(res.claims)} usable claim(s) after the checks "
                         f"(need {MIN_CLAIMS}); using the extractive baseline.")
            notes.extend(res.rejected[:3])
        except (AIError, ValueError, KeyError, TypeError) as exc:
            notes.append(f"AI reader ({llm.name}) failed: {exc}; using the extractive baseline.")
    if reference.strip():
        from modules.video.claims import claims_from_text
        claims = claims_from_text(reference)
        vis = {c.claim_id: local_visual(c.text) for c in claims}
        return ReadResult(claims, vis, False, True, "extractive", notes)
    return ReadResult([], {}, False, False, "extractive",
                      notes + ["No reference text and no AI reader: nothing to build the claims from."])
