"""Where the cache meets the pipeline: the two AI steps that spend LLM tokens and whose result does not depend on the
output format.

    read_with_cache      modules/ai/reader.read_input   claims (narration order) + one picture description per claim
    research_with_cache  modules/reason.research_topic  reference text written from a bare question

Same question, new format (presentation, slide 7): the second request skips the claim and scene generation and only the
format-specific visuals are produced. Rules that keep this safe:
  * only AI results are stored (`used_ai`): the extractive fallback is free and deterministic, and a degraded result
    must not be pinned in the cache;
  * a result is stored only if it passed the reader's own checks (that is the only thing that ever reaches here);
  * `grounded` and the reader's notes ("NOT verified") travel with the claims, so a reused claim is as honest as the
    original; the reuse is announced in `notes` (the UI and the report show them).
Both functions never raise because of the cache: any cache problem means the original function runs as before.
"""
from __future__ import annotations

import dataclasses
import time
from typing import Callable, Optional

from modules.ai.reader import MIN_CLAIMS, ReadResult, read_input
from modules.output_cache.manager import Code, Lookup, OutputCacheManager
from modules.scene_segmenter.segmenter import Claim

NEED_RATIO = 0.7        # same threshold as modules/ai/reader.read_input ("too little narration for the duration")


def read_need(n_scenes: int) -> int:
    """Claims a cached answer must have to fill a video that asks for `n_scenes` claims."""
    return max(MIN_CLAIMS, int(n_scenes * NEED_RATIO))


def _day(ts: float) -> str:
    return time.strftime("%Y-%m-%d", time.localtime(ts))


def read_payload(res: ReadResult) -> dict:
    return {"claims": [dataclasses.asdict(c) for c in res.claims], "visuals": dict(res.visuals),
            "grounded": res.grounded, "reader": res.reader,
            "notes": [n for n in res.notes if "were dropped by the checks" not in n]}


def read_from_entry(e) -> Optional[ReadResult]:
    """Rebuild a ReadResult from an entry; None when the stored data is not usable (then the AI is called as usual)."""
    try:
        claims = [Claim(claim_id=str(c["claim_id"]), text=str(c["text"]), facet=str(c["facet"]),
                        importance=float(c["importance"]), explain_pattern=str(c.get("explain_pattern", "cause_effect")),
                        has_figure=bool(c.get("has_figure", False)), order=int(c.get("order", i)))
                  for i, c in enumerate(e.payload["claims"])]
        visuals = {str(k): str(v) for k, v in e.payload["visuals"].items()}
    except (KeyError, TypeError, ValueError, AttributeError):
        return None
    if len(claims) < MIN_CLAIMS or {c.claim_id for c in claims} - set(visuals):
        return None
    notes = list(e.payload.get("notes", []))
    notes.append(f"Claims reused from the output cache (made {_day(e.created_at)}, reused {e.hits} time(s) so far): "
                 "the AI reader was not called again.")
    return ReadResult(claims, visuals, True, bool(e.payload.get("grounded", False)),
                      str(e.payload.get("reader", "cache")) + " (cache)", notes)


def read_with_cache(cache: Optional[OutputCacheManager], topic: str, reference: str, llm, n_scenes: int,
                    reader: Callable = read_input) -> tuple[ReadResult, Optional[Lookup]]:
    """(ReadResult, Lookup). `reader` is the function that really calls the AI (injectable for tests)."""
    if cache is None or llm is None:
        return reader(topic, reference, llm, n_scenes), None
    try:
        look = cache.lookup("read", topic, reference=reference, need=read_need(n_scenes), asked=n_scenes)
        if look.hit:
            res = read_from_entry(look.entry)
            if res is not None:
                return res, look
    except Exception as exc:                                      # a cache bug must not stop the video
        return reader(topic, reference, llm, n_scenes), Lookup(Code.MISS_ERROR, message=f"cache error: {exc}")
    res = reader(topic, reference, llm, n_scenes)
    if res.used_ai and len(res.claims) >= MIN_CLAIMS:
        try:
            cache.save("read", topic, read_payload(res), size=len(res.claims), reference=reference,
                       meta={"requested": n_scenes})
        except Exception:
            pass
    return res, look


def research_with_cache(cache: Optional[OutputCacheManager], question: str, llm, *, instructions: str = "",
                        language: Optional[str] = None, t_target_s: float = 90.0, research: Optional[Callable] = None):
    """ResearchResult (modules/reason). A reused text carries provider '<name> (cache)'."""
    from modules.reason import research_topic
    from modules.reason.research import MIN_SENTENCES, ResearchResult, sentence_count, speaking_wpm
    from modules.voice_library.language import detect_language
    research = research or research_topic
    kw = dict(instructions=instructions, language=language, t_target_s=t_target_s)
    if cache is None or llm is None:
        return research(question, llm, **kw)
    text = " ".join((question or "").split()) + (". " + " ".join(instructions.split()) if instructions.strip() else "")
    asked = sentence_count(t_target_s, speaking_wpm(language or detect_language(question) or "en"))
    need = max(MIN_SENTENCES, int(asked * NEED_RATIO))
    try:
        look = cache.lookup("research", text, language=language, need=need, asked=asked)
        if look.hit:
            p = look.entry.payload
            sentences = [str(s) for s in p["sentences"]]
            return ResearchResult(True, str(p["text"]), str(p.get("title", "")), sentences, look.entry.language,
                                  str(p.get("provider", "cache")) + " (cache)", [],
                                  notes=[str(n) for n in p.get("notes", [])])
    except Exception:
        pass
    res = research(question, llm, **kw)
    if res.ok:
        try:
            cache.save("research", text, {"text": res.text, "title": res.title, "sentences": list(res.sentences),
                                          "provider": res.provider, "notes": list(getattr(res, "notes", []))}, size=len(res.sentences), language=res.language,
                       meta={"requested": asked})
        except Exception:
            pass
    return res
