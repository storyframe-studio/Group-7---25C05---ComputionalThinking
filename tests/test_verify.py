"""Fact check of AI-written sentences (modules/reason/verify.py); no network."""
import json

from modules.ai import reader
from modules.ai.net import AIError
from modules.reason import verify as V

SOURCE = ("Lamborghini (vi.wikipedia.org)", "Ferruccio Lamborghini founded the company in 1963. It first made tractors.")
S = ["He founded the company in 1963.", "He founded the company in 1970.", "The first cars were very angular.",
     "People admire these cars."]


class LLM:
    name = "fake"

    def __init__(self, answer):
        self.answer, self.calls = answer, 0

    def complete(self, system, user):
        self.calls += 1
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def verdicts(*v):
    return json.dumps({"results": [{"i": i, "verdict": x} for i, x in enumerate(v)]})


def test_contradicted_and_unconfirmed_numbers_are_dropped():
    r = V.verify(LLM(verdicts("supported", "supported", "contradicted", "unknown")), "Lamborghini", S, "en",
                 fetch=lambda *a: SOURCE)
    assert set(r.drop) == {1, 2}                      # 1970 is not in the source whatever the judge says
    assert "1 of 4" in r.note and "1 not verified" in r.note


def test_without_a_source_or_verdict_numbers_never_pass():
    llm = LLM(AIError("down"))
    for r in (V.verify(llm, "Lamborghini", S, "en", fetch=lambda *a: None),
              V.verify(llm, "Lamborghini", S, "en", fetch=lambda *a: SOURCE)):
        assert set(r.drop) == {0, 1} and r.note.startswith("NOT verified")
    r = V.verify(llm, "", S, "en", fetch=lambda *a: SOURCE)
    assert set(r.drop) == {0, 1} and r.note == "" and llm.calls == 1


def test_wiki_article_parses_the_api_and_survives_errors(monkeypatch):
    seen = []

    def fake(url, **kw):
        seen.append(url)
        if url.startswith("https://vi."):
            raise AIError("offline")
        return json.dumps({"query": {"pages": {"1": {"title": "Lamborghini", "extract": "x" * 9000}}}}).encode()

    monkeypatch.setattr(V, "http_request", fake)
    title, text = V.wiki_article("Lamborghini", "vi")
    assert title == "Lamborghini (en.wikipedia.org)" and len(text) == V.SOURCE_CHARS and len(seen) == 2
    monkeypatch.setattr(V, "http_request", lambda *a, **k: b'{"batchcomplete": ""}')
    assert V.wiki_article("nothing", "en") is None


def test_topic_mode_reader_drops_what_the_check_rejects(monkeypatch):
    claims = [f"This is the plain narration sentence number word {w} about the famous car maker." for w in
              "alpha beta gamma delta epsilon zeta eta theta iota kappa".split()]
    answers = [json.dumps({"subject": "Lamborghini", "scenes": [{"claim": c, "visual": "a car"} for c in claims]}),
               verdicts("contradicted", *["supported"] * 9)]

    class Two:
        name = "fake"

        def complete(self, system, user):
            return answers.pop(0)

    monkeypatch.setattr(V, "wiki_article", lambda *a: SOURCE)
    res = reader.read_input("tiểu sử lamborghini", "", Two(), n_scenes=10)
    assert [c.claim_id for c in res.claims] == [f"AI{i:02d}" for i in range(1, 10)]
    assert claims[0] not in [c.text for c in res.claims] and set(res.visuals) == {c.claim_id for c in res.claims}
    assert any(n.startswith("Fact check against") for n in res.notes)
