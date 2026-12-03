"""Gemini quota: a daily 429 is not retried, Gemini is skipped until it resets, and the user is told."""
import io
import json
import urllib.error

import pytest

from modules.ai import llm as L
from modules.ai import net as N
from modules.ai import reader as R


@pytest.fixture(autouse=True)
def _fresh():
    L.reset_quota_memory()
    yield
    L.reset_quota_memory()


def _serve(monkeypatch, code, body, headers=None):
    calls = []

    def urlopen(req, timeout=None):
        calls.append(req.full_url)
        raise urllib.error.HTTPError(req.full_url, code, "x", headers or {}, io.BytesIO(body.encode()))
    monkeypatch.setattr(N.urllib.request, "urlopen", urlopen)
    return calls


def _error(monkeypatch, code, body, headers=None):
    _serve(monkeypatch, code, body, headers)
    with pytest.raises(N.AIError) as exc:
        N.http_request("https://example.test/x", data=b"{}")
    return exc.value


DAILY = json.dumps({"error": {"code": 429, "message": "You exceeded your current quota. Please retry in 23h43m26.5s."}})


@pytest.mark.parametrize("body,headers,wait", [
    (DAILY, None, 23 * 3600 + 43 * 60 + 26.5),
    ('{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}', None, 0),
    ("x" * 1500 + '{"retryDelay": "84206s"}', None, 84206),
    ("slow down", {"Retry-After": "3600"}, 3600),
])
def test_a_long_quota_is_not_retryable(monkeypatch, body, headers, wait):
    e = _error(monkeypatch, 429, body, headers)
    assert e.quota_exhausted and not e.retryable and e.retry_after == pytest.approx(wait)


@pytest.mark.parametrize("body,wait", [("Please retry in 37.5s.", 37.5), ("retry in 600ms", 0.6),
                                       ("retry after 45 s", 45), ("Please try again in 7.66s.", 7.66),
                                       ("GenerateRequestsPerMinute FreeTier", 0)])
def test_a_short_rate_limit_is_still_retried(monkeypatch, body, wait):
    e = _error(monkeypatch, 429, body)
    assert e.retryable and not e.quota_exhausted and e.retry_after == pytest.approx(wait)


def test_gemini_is_not_called_again_until_the_quota_is_back(monkeypatch):
    calls, now, slept = _serve(monkeypatch, 429, DAILY), [1000.0], []
    monkeypatch.setattr(L, "CLOCK", lambda: now[0])
    monkeypatch.setattr(R, "SLEEP", slept.append)
    for _ in range(3):                                       # a new object each time, like each run of the app
        with pytest.raises(N.AIError):
            R._complete(L.GeminiLLM(api_key="k"), "s", "u")
    with pytest.raises(N.AIError):
        L.GeminiLLM(api_key="k").complete_vision("s", ["t"])
    assert len(calls) == 1 and slept == []
    with pytest.raises(N.AIError):                           # another key has its own quota
        L.GeminiLLM(api_key="other").complete("s", "u")
    assert len(calls) == 2
    now[0] += 24 * 3600
    with pytest.raises(N.AIError):
        L.GeminiLLM(api_key="k").complete("s", "u")
    assert len(calls) == 3


def test_auto_goes_to_the_backup_and_says_why(monkeypatch):
    class Backup:
        name = "backup"

        def complete(self, system, user):
            return "{}"
    calls = _serve(monkeypatch, 429, DAILY)
    gemini = L.GeminiLLM(api_key="k")
    chain = L.FallbackLLM([gemini, Backup()])
    assert L.quota_notice(chain) == ""
    assert chain.complete("s", "u") == "{}" and chain.complete("s", "u") == "{}" and len(calls) == 1
    assert "backup AI" in L.quota_notice(chain) and "built-in rules instead" in L.quota_notice(gemini)
    assert L.quota_notice(Backup()) == "" and L.quota_notice(None) == ""


def test_frames_are_not_sent_to_anonymous_pollinations(monkeypatch):
    from modules.ai.critic import review_scenes
    from core.models import Scene
    monkeypatch.delenv("POLLINATIONS_API_KEY", raising=False)
    calls = _serve(monkeypatch, 429, DAILY)
    chain = L.FallbackLLM([L.GeminiLLM(api_key="k"), L.PollinationsLLM()])
    chain.name = "auto(groq-text)"                           # left over from the storyboard
    scene = Scene(scene_id=0, narration="n", explain_pattern="example", importance=0.5, facet="science")
    for _ in range(2):
        info = review_scenes(chain, [scene], {0: b"\xff\xd8x"}, {}).info
        assert "quota" in info["notes"][0] and info["provider"] == "auto(no vision answer)"
    assert len(calls) == 1 and "generativelanguage" in calls[0]
