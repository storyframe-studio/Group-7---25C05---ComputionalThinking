"""Tiny HTTP helper on the standard library (no new dependency)."""
from __future__ import annotations

import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Optional


class AIError(RuntimeError):
    """A provider could not answer. `retryable` is True for rate limits and temporary server errors."""

    def __init__(self, message: str, retryable: bool = False, retry_after: float = 0.0, content_filtered: bool = False,
                 quota_exhausted: bool = False):
        super().__init__(message)
        self.retryable = retryable
        self.retry_after = retry_after            # seconds the server asked us to wait (0 = unknown)
        self.content_filtered = content_filtered  # the provider's safety filter refused THIS prompt (the provider itself is fine)
        self.quota_exhausted = quota_exhausted    # a long (daily) quota is used up: waiting a few seconds cannot help


LONG_WAIT_S = 60.0       # a 429 asking for more than this is not worth waiting for inside one video
_DURATION = r"((?:\d+(?:\.\d+)?\s*(?:ms|h|m|s)\s*)+)"
_UNIT_S = {"h": 3600.0, "m": 60.0, "s": 1.0, "ms": 0.001}


def _asked_wait(body: str, header: Optional[str]) -> float:
    """Seconds the server asked us to wait (0 = unknown). Reads "retry after 45 s", Gemini's
    "Please retry in 23h43m26.5s" / "retryDelay": "84206s", and the Retry-After header; the longest one wins."""
    waits = [0.0]
    for text in re.findall(r"(?:(?:retry (?:after|in)|try again in)\s+|\"retryDelay\"\s*:\s*\")" + _DURATION, body, re.I):
        waits.append(sum(float(n) * _UNIT_S[u.lower()] for n, u in re.findall(r"(\d+(?:\.\d+)?)\s*(ms|h|m|s)", text, re.I)))
    if header and header.strip().isdigit():
        waits.append(float(header))
    return max(waits)


def http_request(url: str, *, data: Optional[bytes] = None, headers: Optional[dict] = None,
                 timeout: float = 90.0) -> bytes:
    req = urllib.request.Request(url, data=data, headers=headers or {}, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read(4000).decode("utf-8", "replace")
        except Exception:
            pass
        retry_after = _asked_wait(body, exc.headers.get("Retry-After") if exc.headers else None)
        exhausted = exc.code == 429 and (retry_after > LONG_WAIT_S or bool(re.search(r"per[ _]?day", body, re.I)))
        # Pollinations answers 402 FREE_LIMIT ("1 image every 45 seconds per IP") when you are too fast: wait and retry
        retry = exc.code in (408, 425, 429) or exc.code >= 500 or (exc.code == 402 and "FREE_LIMIT" in body)
        retry = retry and not exhausted
        hint = " (rate limit: wait a little or register a free key)" if exc.code == 429 else ""
        if exhausted:
            hint = " (quota used up)"
        raise AIError(f"HTTP {exc.code} from {urllib.parse.urlsplit(url).netloc}{hint} {body[:600]}".strip(), retry, retry_after,
                       content_filtered=("NSFW" in body.upper() or '"code":8007' in body),
                      quota_exhausted=exhausted) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise AIError(f"cannot reach {urllib.parse.urlsplit(url).netloc}: {getattr(exc, 'reason', exc)}", True) from exc
