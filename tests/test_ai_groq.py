"""Groq as the backup text AI (no network: http_request is replaced)."""
import json

import pytest

from modules.ai import llm as L
from modules.ai.net import AIError

OK = json.dumps({"choices": [{"message": {"content": "{}"}}]}).encode()


def test_auto_chain_uses_groq_only_with_a_key(monkeypatch):
    for k in ("GEMINI_API_KEY", "GROQ_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    assert [p.name for p in L.make_llm("auto").providers] == ["pollinations-text"]
    monkeypatch.setenv("GROQ_API_KEY", "g")
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    chain = L.make_llm("auto")
    assert [p.name for p in chain.providers] == ["gemini-text", "groq-text", "pollinations-text"]
    assert not L.supports_vision(L.GroqLLM())


def test_groq_request_and_one_short_wait(monkeypatch):
    sent, slept = [], []

    def fake(url, *, data=None, headers=None, timeout=0):
        sent.append((url, json.loads(data), headers))
        if len(sent) == 1:
            raise AIError("HTTP 429", True, 7.0)
        return OK
    monkeypatch.setattr(L, "http_request", fake)
    assert L.GroqLLM(api_key="g", sleep=slept.append).complete("Answer in JSON", "u") == "{}"
    url, body, headers = sent[-1]
    assert url.startswith("https://api.groq.com/") and headers["Authorization"] == "Bearer g"
    assert body["model"] == "openai/gpt-oss-120b" and body["reasoning_effort"] == "low" and slept == [7.5]


@pytest.mark.parametrize("error", [AIError("daily", False, 900.0, quota_exhausted=True), AIError("busy", True, 45.0),
                                   AIError("too large", False)])
def test_groq_does_not_wait_for_long_or_permanent_errors(monkeypatch, error):
    calls, slept = [], []

    def fake(*a, **k):
        calls.append(1)
        raise error
    monkeypatch.setattr(L, "http_request", fake)
    with pytest.raises(AIError):
        L.GroqLLM(api_key="g", sleep=slept.append).complete("s", "u")
    assert len(calls) == 1 and slept == []
