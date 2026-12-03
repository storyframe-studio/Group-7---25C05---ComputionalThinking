"""Free text-model providers. Both return the model's raw text; `reader.py` parses and validates it.

PollinationsLLM  no key (anonymous tier, rate limited). The prompt is sent to Pollinations.
GroqLLM          free key (GROQ_API_KEY), backup after Gemini in "auto"; text only.
GeminiLLM        free key from Google AI Studio (GEMINI_API_KEY). Free tier text models only; the free tier
                 may use your prompts to improve Google products (see Google's pricing page).
Both send the user's text to an online service: the caller must have the user's consent (`allow_online`).
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import time
from typing import Optional, Protocol

from modules.ai.net import LONG_WAIT_S, AIError, http_request


class LLM(Protocol):
    name: str

    def complete(self, system: str, user: str) -> str: ...


# v4 phase 3: providers that can LOOK at pictures also have
#     complete_vision(system, parts) -> str     parts = [str | bytes (a JPEG/PNG picture)], in order
# (`supports_vision(llm)` tells whether one does). Used by modules/ai/critic.py to check the drawn scenes.
def supports_vision(llm) -> bool:
    return callable(getattr(llm, "complete_vision", None)) and getattr(llm, "vision", True)


def _mime(data: bytes) -> str:
    return "image/png" if data[:8] == b"\x89PNG\r\n\x1a\n" else "image/jpeg"


class PollinationsLLM:
    """OpenAI-compatible chat endpoint of Pollinations (anonymous tier)."""
    name = "pollinations-text"

    def __init__(self, url: str = "https://text.pollinations.ai/openai", model: str = "openai",
                 api_key: Optional[str] = None, timeout: float = 120.0):
        self.url, self.model, self.timeout = url, model, timeout
        self.api_key = api_key if api_key is not None else os.environ.get("POLLINATIONS_API_KEY", "")

    def complete(self, system: str, user: str) -> str:
        body = {"model": self.model, "temperature": 0.2, "seed": 7,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        raw = http_request(self.url, data=json.dumps(body).encode("utf-8"), headers=headers, timeout=self.timeout)
        try:
            return json.loads(raw)["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise AIError(f"unexpected answer from Pollinations: {raw[:120]!r}") from exc

    def complete_vision(self, system: str, parts: list) -> str:
        """OpenAI-style message with image_url data URLs (the anonymous tier may refuse pictures: AIError then)."""
        content = []
        for p in parts:
            if isinstance(p, (bytes, bytearray)):
                url = f"data:{_mime(bytes(p))};base64,{base64.b64encode(bytes(p)).decode()}"
                content.append({"type": "image_url", "image_url": {"url": url}})
            else:
                content.append({"type": "text", "text": str(p)})
        body = {"model": self.model, "temperature": 0.2, "seed": 7,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}]}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        raw = http_request(self.url, data=json.dumps(body).encode("utf-8"), headers=headers, timeout=self.timeout)
        try:
            return json.loads(raw)["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise AIError(f"unexpected answer from Pollinations (vision): {raw[:120]!r}") from exc


# Circuit breaker: after a "quota used up" answer, Gemini is not called again until the quota is expected back.
# Kept in memory only (one entry per model + key), shared by every run of this process, forgotten on restart.
CLOCK = time.monotonic
UNKNOWN_BLOCK_S = 3600.0             # the server gave no usable retry time: try again after an hour
MAX_BLOCK_S = 24 * 3600.0
_BLOCKED: dict = {}                  # (model, key hash) -> CLOCK() value when calls may start again


def reset_quota_memory() -> None:
    _BLOCKED.clear()


class GeminiLLM:
    """Gemini API through a free AI Studio key. The model name can change: set GEMINI_TEXT_MODEL to override."""
    name = "gemini-text"

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None, timeout: float = 120.0):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self.model = model or os.environ.get("GEMINI_TEXT_MODEL", "gemini-3.8-flash")
        self.timeout = timeout
        if not self.api_key:
            raise AIError("GEMINI_API_KEY is not set (create a free key at https://aistudio.google.com/apikey)")

    def _quota_key(self) -> tuple:
        return self.model, hashlib.sha1(self.api_key.encode("utf-8")).hexdigest()[:12]

    def blocked_for(self) -> float:
        """Seconds until this model + key may be called again (0 = now)."""
        return max(0.0, _BLOCKED.get(self._quota_key(), 0.0) - CLOCK())

    def _request(self, url: str, body: dict) -> bytes:
        left = self.blocked_for()
        if left:
            raise AIError(f"Gemini quota used up: not called again for about {_span(left)}", quota_exhausted=True,
                          retry_after=left)
        try:
            return http_request(url, data=json.dumps(body).encode("utf-8"), timeout=self.timeout,
                                headers={"Content-Type": "application/json", "x-goog-api-key": self.api_key})
        except AIError as exc:
            if exc.quota_exhausted:
                wait = exc.retry_after if exc.retry_after > LONG_WAIT_S else UNKNOWN_BLOCK_S
                _BLOCKED[self._quota_key()] = CLOCK() + min(wait, MAX_BLOCK_S)
            raise

    def complete(self, system: str, user: str) -> str:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        body = {"systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json"}}
        raw = self._request(url, body)
        try:
            return json.loads(raw)["candidates"][0]["content"]["parts"][0]["text"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise AIError(f"unexpected answer from Gemini: {raw[:120]!r}") from exc

    def complete_vision(self, system: str, parts: list) -> str:
        """Text and pictures in one request (Gemini models read images; inline data, no upload)."""
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        gparts = [{"inline_data": {"mime_type": _mime(bytes(p)), "data": base64.b64encode(bytes(p)).decode()}}
                  if isinstance(p, (bytes, bytearray)) else {"text": str(p)} for p in parts]
        body = {"systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": gparts}],
                "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json"}}
        raw = self._request(url, body)
        try:
            return json.loads(raw)["candidates"][0]["content"]["parts"][0]["text"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise AIError(f"unexpected answer from Gemini (vision): {raw[:120]!r}") from exc


class GroqLLM:
    """Groq's OpenAI-compatible API with a free key (GROQ_API_KEY). Text only here (no complete_vision).
    The free plan limits tokens per minute, so one short "try again in N s" is waited out."""
    name = "groq-text"
    URL = "https://api.groq.com/openai/v1/chat/completions"
    MAX_WAIT_S = 30.0

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None, timeout: float = 120.0,
                 sleep=time.sleep):
        self.api_key = (api_key or os.environ.get("GROQ_API_KEY", "")).strip()
        self.model = model or os.environ.get("GROQ_TEXT_MODEL", "openai/gpt-oss-120b")
        self.timeout, self._sleep = timeout, sleep
        if not self.api_key:
            raise AIError("GROQ_API_KEY is not set (create a free key at https://console.groq.com/keys)")

    def complete(self, system: str, user: str) -> str:
        body = {"model": self.model, "temperature": 0.2, "response_format": {"type": "json_object"},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if "gpt-oss" in self.model:
            body["reasoning_effort"] = "low"                 # reasoning tokens count against the free limits
        data = json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}",
                   "User-Agent": "StoryFrameStudio/1.0"}     # not urllib's default, which web firewalls often refuse
        try:
            raw = http_request(self.URL, data=data, headers=headers, timeout=self.timeout)
        except AIError as exc:
            if not (exc.retryable and 0 < exc.retry_after <= self.MAX_WAIT_S):
                raise
            self._sleep(exc.retry_after + 0.5)
            raw = http_request(self.URL, data=data, headers=headers, timeout=self.timeout)
        try:
            return json.loads(raw)["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise AIError(f"unexpected answer from Groq: {raw[:120]!r}") from exc


class FallbackLLM:
    """Try the providers in order; the first one that answers wins (Gemini busy -> Pollinations)."""
    name = "auto"

    def __init__(self, providers: list):
        self.providers, self.used = providers, ""

    def complete(self, system: str, user: str) -> str:
        last: Optional[AIError] = None
        for p in self.providers:
            try:
                out = p.complete(system, user)
                self.used = p.name
                self.name = f"auto({p.name})"
                return out
            except AIError as exc:
                last = exc
        raise last or AIError("no AI reader is available")

    def complete_vision(self, system: str, parts: list) -> str:
        """The first provider that can look at pictures and answers wins."""
        last: Optional[AIError] = None
        for p in self.providers:
            # anonymous Pollinations refuses a request this big (HTTP 413, 16,000 characters): do not send the frames
            if not supports_vision(p) or (isinstance(p, PollinationsLLM) and not p.api_key):
                continue
            try:
                out = p.complete_vision(system, parts)
                self.name = f"auto({p.name})"
                return out
            except AIError as exc:
                last = exc
        self.name = "auto(no vision answer)"                  # not the name left over from an earlier text call
        raise last or AIError("no AI provider here can look at pictures (set GEMINI_API_KEY)")


def _span(seconds: float) -> str:
    return f"{seconds / 3600:.0f} h" if seconds >= 5400 else f"{max(1, round(seconds / 60))} min"


def quota_notice(llm) -> str:
    """One sentence for the user when a Gemini behind `llm` is out of quota, else "" (never calls anything)."""
    for p in getattr(llm, "providers", [llm]):
        left = p.blocked_for() if isinstance(p, GeminiLLM) else 0.0
        if left:
            other = ("a backup AI was tried instead, and built-in rules cover what it could not do"
                     if len(getattr(llm, "providers", [])) > 1 else "the AI steps use built-in rules instead")
            return (f"Gemini has used up its quota (expected back in about {_span(left)}): {other}. "
                    "The video may match the narration less closely.")
    return ""


LLM_CHOICES = ("off", "auto", "pollinations", "gemini")


def make_llm(kind: str) -> Optional[LLM]:
    if kind == "off":
        return None
    if kind == "auto":                                   # Gemini, then Groq (each when its key is set), then Pollinations
        chain: list = []
        if os.environ.get("GEMINI_API_KEY", "").strip():
            chain.append(GeminiLLM())
        if os.environ.get("GROQ_API_KEY", "").strip():
            chain.append(GroqLLM())
        return FallbackLLM(chain + [PollinationsLLM()])
    if kind == "pollinations":
        return PollinationsLLM()
    if kind == "gemini":
        return GeminiLLM()
    raise AIError(f"unknown AI reader {kind!r}; choose one of {', '.join(LLM_CHOICES)}")
