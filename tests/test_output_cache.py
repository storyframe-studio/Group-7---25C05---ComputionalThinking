"""Output Cache / Reuse Manager: keywords, matching versions (with before/after evidence), store, guards, reuse wrappers.
No test touches the network or the real outputs/ folder: LLMs are fakes, every store lives in tmp_path."""
import json

import pytest

from evaluation.cache_benchmark import outcome, run, tally
from evaluation.cache_cases import CASES
from modules.ai.net import AIError
from modules.ai.reader import MIN_CLAIMS
from modules.ai.setup import prepare_ai
from modules.output_cache import Code, OutputCacheManager, compare_texts, read_with_cache, research_with_cache
from modules.output_cache.keywords import fold, reference_hash, stem, strip_frame, topic_key
from modules.output_cache.matcher import ALGORITHMS, compare, key_for
from modules.output_cache.store import CacheEntry, EntryStore
from modules.reason.research import ResearchResult

SENTENCES = [
    "Sleep is an active process during which the brain sorts memories and clears waste built up during the day.",
    "The night is split into repeating cycles of light sleep, deep sleep and dream sleep each lasting about ninety minutes.",
    "Going without enough sleep makes it harder to concentrate, remember new facts and react quickly to what happens around you.",
    "Keeping the same bedtime and wake-up time, even on weekends, helps the body clock settle into a steady rhythm.",
    "Bright screens late in the evening can delay sleepiness because light tells the brain that it is still daytime.",
    "A cool dark quiet bedroom makes it easier to fall asleep and to stay asleep through the whole night.",
    "Caffeine taken in the afternoon can stay in the body for many hours and make falling asleep much harder.",
]


def scenes_json(sentences=SENTENCES):
    return json.dumps({"scenes": [{"claim": s, "facet": "Health", "importance": 0.7, "pattern": "cause_effect",
                                   "visual": f"a moon, scene {i}"} for i, s in enumerate(sentences)]})


class FakeLLM:
    name = "fake-llm"

    def __init__(self, answer=None, exc=None):
        self.answer, self.exc, self.calls = answer if answer is not None else scenes_json(), exc, []

    def complete(self, system, user):
        self.calls.append(user)
        if self.exc:
            raise self.exc
        return self.answer


class Clock:
    def __init__(self, t=1_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


def mgr(tmp_path, **kw):
    return OutputCacheManager(tmp_path / "cache", **kw)


# ------------------------------------------------------------------------------------------------- keywords
def test_request_frame_is_removed_but_the_topic_stays():
    t = "How inflation affects people's daily life"
    for text in ["Make a 90-second infographic video about " + t.lower(), "[Animation] " + t,
                 t + ". Make it an animation, 60 seconds, low budget", "Tạo video hoạt hình 60 giây về lạm phát"]:
        assert "second" not in strip_frame(text) and "budget" not in strip_frame(text) and "[" not in strip_frame(text)
    assert topic_key("Make a 90-second infographic video about " + t).terms == topic_key(t).terms


def test_a_format_word_inside_the_topic_is_not_a_command():
    """Router v3 (e) principle: 'how animation works' is about animation."""
    assert "animation" in topic_key("How animation works").terms
    assert "animation" in topic_key("Make an animation video about how animation works").terms
    assert "1990s" in topic_key("World War 2 in the 1990s").terms          # '1990s' is not a duration


def test_tone_marks_are_folded_for_vietnamese_and_stems_conflate_inflections():
    assert fold("Giấc ngủ, Đà Nẵng") == "giac ngu, da nang"
    assert topic_key("Vì sao TP.HCM ngập khi mưa lớn?").terms == topic_key("tai sao TP.HCM ngap khi mua lon").terms
    assert stem("prices") == stem("price") and stem("rising") == stem("rises") == stem("rise")
    assert stem("affects") == stem("affecting") == stem("affected") and stem("running") == stem("run")
    assert stem("analysis") == "analysis" and stem("class") == "class"


def test_empty_and_reference_hash():
    assert topic_key("").empty and topic_key("Make a 90-second video about").empty
    assert reference_hash("") == "" and reference_hash("  a   b ") == reference_hash("a b") != reference_hash("a c")


# ------------------------------------------------------------------------------------- matching versions
def test_history_each_version_exists_because_the_previous_one_failed():
    """Before / after evidence in the spirit of tests/test_router.py: one failing case per step."""
    a, b = "How inflation affects people's daily life", "Make a 90-second infographic video about " + \
        "how inflation affects people's daily life"
    assert not compare_texts(a, b, "v0_exact").matched and compare_texts(a, b, "v1_keywords").matched      # v0 -> v1
    vi_a, vi_b = "Vì sao TP.HCM ngập khi mưa lớn?", "tai sao TP.HCM ngap khi mua lon"
    assert not compare_texts(vi_a, vi_b, "v1_keywords").matched and compare_texts(vi_a, vi_b, "v2_normalized").matched
    w1, w2 = "Causes of World War 1", "Causes of World War 2"
    assert compare_texts(w1, w2, "v2_normalized").matched                                                   # v2: wrong
    assert not compare_texts(w1, w2, "v3_number_guard").matched                                             # v3: fixed


def test_one_term_keys_must_be_equal_not_similar():
    assert not compare_texts("How animation works", "How photography works", "v2_normalized").matched
    assert compare_texts("Why do we sleep?", "why we sleep", "v3_number_guard").matched


def test_unknown_algorithm_and_bad_arguments_fail_loudly(tmp_path):
    with pytest.raises(ValueError):
        key_for("x", "v9")
    with pytest.raises(ValueError):
        OutputCacheManager(tmp_path, algorithm="v9")
    with pytest.raises(ValueError):
        OutputCacheManager(tmp_path, threshold=0)
    with pytest.raises(ValueError):
        OutputCacheManager(tmp_path, max_entries=0)


def test_empty_keys_never_match():
    for a in ALGORITHMS:
        assert not compare(key_for("", a), key_for("", a), a).matched


# ------------------------------------------------------------------------- benchmark as regression test
@pytest.mark.parametrize("case", [c for c in CASES if "limit" not in c.tags and "added_after_first_run" not in c.tags
                                  or "added_after_first_run" in c.tags], ids=lambda c: c.id)
def test_final_version_matches_every_label_except_the_documented_limits(case):
    rows = [r for r in run(("v3_number_guard",), cases=[case])]
    expected_ok = "limit" not in case.tags
    if expected_ok:
        assert rows[0]["outcome"] in ("reuse_ok", "correct_miss"), rows[0]


def test_documented_limits_are_safe_misses_not_wrong_reuse():
    for case in [c for c in CASES if "limit" in c.tags]:
        assert run(("v3_number_guard",), cases=[case])[0]["outcome"] in ("missed", "reuse_ok")


def test_versions_improve_and_the_final_one_never_reuses_a_wrong_topic():
    rows = run()
    ok = {a: tally([r for r in rows if r["algorithm"] == a])["reuse_ok"] for a in ALGORITHMS}
    wrong = {a: tally([r for r in rows if r["algorithm"] == a])["wrong_reuse"] for a in ALGORITHMS}
    assert ok["v0_exact"] < ok["v1_keywords"] < ok["v2_normalized"] and ok["v2_normalized"] == ok["v3_number_guard"]
    assert wrong["v3_number_guard"] == 0 and wrong["v2_normalized"] > 0
    assert outcome(None, None) == "correct_miss" and outcome("a", "b") == "wrong_reuse" and outcome("a", None) == "missed"


# -------------------------------------------------------------------------------------------------- store
def entry(eid="abc123", **kw):
    base = dict(entry_id=eid, kind="read", topic_text="t", language="en", reference_hash="", payload={"x": 1},
                created_at=1.0, last_used_at=1.0, size=3)
    return CacheEntry(**{**base, **kw})


def test_store_roundtrip_atomic_write_and_bad_ids(tmp_path):
    s = EntryStore(tmp_path / "c")
    s.put(entry())
    assert s.get("abc123").payload == {"x": 1} and [p.name for p in (tmp_path / "c").iterdir()] == ["abc123.json"]
    assert s.delete("abc123") and not s.delete("abc123") and s.get("abc123") is None
    with pytest.raises(ValueError):
        s.put(entry("../evil"))


def test_damaged_and_foreign_files_are_skipped_not_fatal(tmp_path):
    s = EntryStore(tmp_path / "c")
    s.put(entry("good"))
    (tmp_path / "c" / "broken.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "c" / "future.json").write_text(json.dumps({**entry("future").to_json(), "schema": 99}), encoding="utf-8")
    (tmp_path / "c" / "other.json").write_text(json.dumps(entry("different").to_json()), encoding="utf-8")   # id != name
    (tmp_path / "c" / "list.json").write_text("[1, 2]", encoding="utf-8")
    assert [e.entry_id for e in s.load_all()] == ["good"] and s.skipped == 4


# ----------------------------------------------------------------------------------------------- manager
def save_sleep(m, size=14, **kw):
    return m.save("read", "Why do we sleep?", {"claims": [], "visuals": {}}, size=size, **kw)


def test_same_question_in_another_format_is_a_hit_and_counts_reuses(tmp_path):
    m = mgr(tmp_path)
    assert m.lookup("read", "Why do we sleep?").code == Code.MISS_NO_MATCH
    save_sleep(m)
    for text in ["Make a 90-second animation about why we sleep", "[Infographic] Why do we sleep?", "why we sleep"]:
        assert m.lookup("read", text).hit
    assert m.summary()["reuses_total"] == 3 and m.summary()["session"]["HIT"] == 3
    assert not m.lookup("read", "How do vaccines work?").hit


def test_kinds_do_not_mix(tmp_path):
    m = mgr(tmp_path)
    save_sleep(m)
    assert m.lookup("research", "Why do we sleep?").code == Code.MISS_NO_MATCH


def test_guard_language(tmp_path):
    m = mgr(tmp_path)
    m.save("read", "Vì sao TP.HCM ngập khi mưa lớn?", {}, size=9)
    look = m.lookup("read", "Vì sao TP.HCM ngập khi mưa lớn?", language="en")        # caller says: English narration
    assert look.code == Code.MISS_LANGUAGE and look.near is not None


def test_guard_reference_text_privacy_and_grounding(tmp_path):
    m = mgr(tmp_path)
    save_sleep(m, reference="my own notes about sleep")
    assert m.lookup("read", "Why do we sleep?", reference="my own notes about sleep").hit
    assert m.lookup("read", "Why do we sleep?", reference="  my own   notes about sleep ").hit    # whitespace only
    assert m.lookup("read", "Why do we sleep?", reference="someone else's text").code == Code.MISS_REFERENCE
    assert m.lookup("read", "Why do we sleep?").code == Code.MISS_REFERENCE                       # topic-only != with text
    assert "my own notes" not in json.dumps([e.to_json() for e in m.entries()])                    # text is not stored


def test_guard_age_and_pruning(tmp_path):
    clock = Clock()
    m = mgr(tmp_path, ttl_days=30, clock=clock)
    save_sleep(m)
    clock.t += 29 * 86400
    assert m.lookup("read", "Why do we sleep?").hit
    clock.t += 2 * 86400
    assert m.lookup("read", "Why do we sleep?").code == Code.MISS_STALE
    m.save("read", "How do vaccines work?", {}, size=9)                                           # a save prunes old entries
    assert [e.topic_text for e in m.entries()] == ["How do vaccines work?"] and m.counters["EXPIRED"] == 1


def test_guard_coverage_then_upgrade_keeps_one_entry_and_its_reuse_count(tmp_path):
    m = mgr(tmp_path)
    save_sleep(m, size=8)
    assert m.lookup("read", "Why do we sleep?", need=8).hit
    look = m.lookup("read", "Why do we sleep?", need=12)
    assert look.code == Code.MISS_COVERAGE and look.near.size == 8
    up = save_sleep(m, size=18)
    assert up.entry_id == look.near.entry_id and len(m.entries()) == 1 and up.hits == 1 and up.size == 18
    assert m.lookup("read", "Why do we sleep?", need=12).hit


def test_an_answer_that_was_already_the_ais_best_for_a_big_request_is_reused(tmp_path):
    m = mgr(tmp_path)
    m.save("read", "Why do we sleep?", {}, size=7, meta={"requested": 14})              # asked 14, the AI gave 7
    assert m.lookup("read", "Why do we sleep?", need=9, asked=14).hit                    # same request again: reuse
    assert m.lookup("read", "Why do we sleep?", need=9, asked=9).hit                     # a smaller request: reuse
    assert m.lookup("read", "Why do we sleep?", need=12, asked=18).code == Code.MISS_COVERAGE    # a bigger one: ask again
    assert m.lookup("read", "Why do we sleep?", need=9).code == Code.MISS_COVERAGE      # no `asked` given: size decides


def test_disabled_and_empty_key_and_unknown_kind(tmp_path):
    off = mgr(tmp_path, enabled=False)
    assert save_sleep(off) is None and off.lookup("read", "Why do we sleep?").code == Code.MISS_DISABLED
    m = mgr(tmp_path)
    assert m.lookup("read", "Make a 90-second video about").code == Code.MISS_EMPTY_KEY
    assert m.save("read", "", {}, size=5) is None and m.save("read", "Why do we sleep?", {}, size=0) is None
    with pytest.raises(ValueError):
        m.lookup("video", "x")


def test_least_recently_used_entry_is_evicted(tmp_path):
    clock = Clock()
    m = mgr(tmp_path, max_entries=2, clock=clock)
    for i, t in enumerate(["Why do we sleep?", "How do vaccines work?"]):
        clock.t += 10
        m.save("read", t, {}, size=9)
    clock.t += 10
    assert m.lookup("read", "Why do we sleep?").hit                       # touch: the vaccine entry is now the oldest
    clock.t += 10
    m.save("read", "How does photography work?", {}, size=9)
    assert sorted(e.topic_text for e in m.entries()) == ["How does photography work?", "Why do we sleep?"]
    assert m.counters["EVICTED"] == 1


def test_a_failing_disk_never_raises(tmp_path, monkeypatch):
    m = mgr(tmp_path)

    def boom(_):
        raise OSError("disk full")
    monkeypatch.setattr(m.store, "put", boom)
    assert save_sleep(m) is None and m.counters["SAVE_FAILED"] == 1
    assert m.clear() == 0


def test_clear(tmp_path):
    m = mgr(tmp_path)
    save_sleep(m)
    m.save("read", "How do vaccines work?", {}, size=9)
    assert m.clear() == 2 and m.entries() == []


# -------------------------------------------------------------------------------------------------- reuse
def test_second_request_for_the_same_topic_skips_the_llm(tmp_path):
    m, llm = mgr(tmp_path), FakeLLM()
    first, look1 = read_with_cache(m, "Make a 90-second infographic video about sleep and rest", "", llm, 9)
    assert len(llm.calls) == 1 and first.used_ai and look1.code == Code.MISS_NO_MATCH and len(m.entries()) == 1
    second, look2 = read_with_cache(m, "Make an animation about sleep and rest", "", llm, 9)       # other format, other wording
    assert len(llm.calls) == 1 and look2.hit
    assert [c.text for c in second.claims] == [c.text for c in first.claims] and second.visuals == first.visuals
    assert second.used_ai and not second.grounded and second.reader == "fake-llm (cache)"
    assert any("reused from the output cache" in n for n in second.notes)
    assert any("NOT verified" in n for n in second.notes)                    # the honesty label travels with the claims


def test_reference_text_claims_are_reused_only_for_the_same_reference(tmp_path):
    m, llm = mgr(tmp_path), FakeLLM()
    ref = " ".join(SENTENCES)
    r1, _ = read_with_cache(m, "sleep video about rest", ref, llm, 9)
    assert r1.grounded
    r2, look = read_with_cache(m, "make a video about sleep rest", ref, llm, 9)
    assert look.hit and r2.grounded and len(llm.calls) == 1
    _, look3 = read_with_cache(m, "sleep video about rest", ref + " Another sentence of the same text.", llm, 9)
    assert look3.code == Code.MISS_REFERENCE and len(llm.calls) == 2


def test_failed_or_fallback_reads_are_not_stored(tmp_path):
    m = mgr(tmp_path)
    res, look = read_with_cache(m, "sleep and rest", "", FakeLLM(exc=AIError("busy")), 9)
    assert not res.used_ai and m.entries() == []
    ref = " ".join(SENTENCES)
    res, _ = read_with_cache(m, "sleep and rest", ref, FakeLLM(exc=AIError("busy")), 9)     # extractive fallback: free
    assert res.reader == "extractive" and m.entries() == []


def test_a_longer_video_than_the_stored_answer_regenerates_and_upgrades(tmp_path):
    m = mgr(tmp_path)
    short = FakeLLM(scenes_json(SENTENCES[:6]))
    read_with_cache(m, "sleep and rest", "", short, 9)
    assert m.entries()[0].size == 6
    more = [f"Regular sleep helps the brain and the body to recover well after a long day of work number {w}."
            for w in ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen")]
    big = FakeLLM(scenes_json(more))
    res, look = read_with_cache(m, "sleep and rest", "", big, 18)                        # 18 claims asked: need 12 > 6
    assert look.code == Code.MISS_COVERAGE and len(big.calls) == 1 and len(res.claims) == 13
    assert len(m.entries()) == 1 and m.entries()[0].size == 13


def test_no_cache_or_no_llm_is_the_original_behaviour(tmp_path):
    llm = FakeLLM()
    res, look = read_with_cache(None, "sleep and rest", "", llm, 9)
    assert res.used_ai and look is None and len(llm.calls) == 1
    m = mgr(tmp_path)
    res, look = read_with_cache(m, "sleep and rest", "", None, 9)                         # no LLM: nothing to cache
    assert look is None and m.entries() == []


def test_a_broken_entry_or_cache_bug_falls_back_to_the_ai(tmp_path, monkeypatch):
    m, llm = mgr(tmp_path), FakeLLM()
    read_with_cache(m, "sleep and rest", "", llm, 9)
    e = m.entries()[0]
    e.payload = {"claims": "garbage"}
    m.store.put(e)
    res, _ = read_with_cache(m, "sleep and rest", "", llm, 9)
    assert len(llm.calls) == 2 and len(res.claims) == len(SENTENCES)
    monkeypatch.setattr(m, "lookup", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("bug")))
    res, look = read_with_cache(m, "sleep and rest", "", llm, 9)
    assert len(llm.calls) == 3 and look.code == Code.MISS_ERROR and "bug" in look.message


def test_research_text_is_reused_for_the_same_question(tmp_path):
    m, calls = mgr(tmp_path), []
    text = " ".join(SENTENCES)

    def fake_research(question, llm, **kw):
        calls.append(question)
        return ResearchResult(True, text, "Sleep", SENTENCES + SENTENCES[:3], "en", "fake", [])
    r1 = research_with_cache(m, "Why do we sleep?", object(), research=fake_research)
    r2 = research_with_cache(m, "explain why we sleep", object(), instructions="make it an infographic, 90 seconds",
                             research=fake_research)
    assert len(calls) == 1 and r2.ok and r2.text == r1.text and r2.provider == "fake (cache)"
    r3 = research_with_cache(m, "Why do we sleep?", object(), t_target_s=120, research=fake_research)   # asks for more
    assert len(calls) == 2 and r3.provider == "fake"
    assert research_with_cache(m, "Why do we sleep?", object(), t_target_s=120, research=fake_research).provider == "fake (cache)"
    bad = research_with_cache(m, "How do vaccines work?", object(),
                              research=lambda q, llm, **kw: ResearchResult(False, error="no"))
    assert not bad.ok and len(m.entries()) == 1                                        # failures are not stored


# --------------------------------------------------------------------------------------- pipeline hook
def test_prepare_ai_with_cache_calls_the_reader_once_for_two_formats(tmp_path, monkeypatch):
    import modules.ai.setup as S
    llm = FakeLLM()
    monkeypatch.setattr(S, "make_llm", lambda kind: llm)
    m = mgr(tmp_path)
    p1 = prepare_ai("Make a 90-second infographic video about sleep and rest", "", [], read_kind="pollinations",
                    allow_online=True, cache=m, n_scenes=9)
    p2 = prepare_ai("Make an animation about sleep and rest", "", [], read_kind="pollinations", allow_online=True, cache=m,
                    n_scenes=9)
    assert len(llm.calls) == 1 and p1.cache.code == Code.MISS_NO_MATCH and p2.cache.hit
    assert [c.text for c in p2.claims] == [c.text for c in p1.claims] and any("output cache" in n for n in p2.notes)
    p3 = prepare_ai("sleep and rest", "", [], read_kind="pollinations", allow_online=True, n_scenes=9)   # default: no cache
    assert len(llm.calls) == 2 and p3.cache is None


def test_cache_still_asks_for_online_consent_first(tmp_path):
    with pytest.raises(AIError):
        prepare_ai("sleep", "", [], read_kind="pollinations", allow_online=False, cache=mgr(tmp_path))


def test_min_claims_constant_is_the_one_the_reader_uses():
    assert MIN_CLAIMS == 6
