"""Output Cache / Reuse Manager: decide whether an earlier output can be reused for a new request, and keep the store.

    new request -> topic key (keywords.py) -> candidates with a matching key (matcher.py) -> guards G1..G4 -> HIT / MISS

Pseudocode of `lookup` (the deterministic part of the module; no AI is involved):

    key  = topic_key(topic_text)
    if cache disabled:        MISS_DISABLED
    if key has no term:       MISS_EMPTY_KEY             # nothing to compare: the request is not cacheable
    for entry in store, best similarity first:
        if entry.kind != kind or not matches(key, entry): continue
        G1  entry.language == request language          else remember MISS_LANGUAGE
        G2  entry.reference_hash == request reference   else remember MISS_REFERENCE   (privacy + "no invented facts")
        G3  entry is younger than ttl                   else remember MISS_STALE
        G4  entry.size >= need  OR  it was asked for at least `asked` items   else remember MISS_COVERAGE
            (a 60 s answer cannot fill 120 s; but an answer that was ALREADY the AI's best for a request this big is reused)
        all guards pass -> HIT
    first remembered failure, or MISS_NO_MATCH

The guards are RULES (deontic reasoning, as in the Router and Budget Validation), not similarity scores: they can only
turn a HIT into a MISS, never the other way round, whatever the matching version.

Never raises: a damaged file or a full disk is a MISS / a skipped save with a message. The cache is an optimisation;
the video must be made with or without it ("fallback that never stops the video", like modules/ai).
"""
from __future__ import annotations

import hashlib
import time
from collections import Counter
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Callable, Optional

from core.config import OUTPUT_DIR
from modules.output_cache.keywords import reference_hash, topic_key
from modules.output_cache.matcher import DEFAULT_ALGORITHM, DEFAULT_THRESHOLD, compare, key_for
from modules.output_cache.store import KINDS, CacheEntry, EntryStore

DEFAULT_DIR = OUTPUT_DIR / "output_cache"
# ASSUMPTIONS (not measured on real users): an AI answer older than 30 days may be out of date; 200 small files.
DEFAULT_TTL_DAYS = 30.0
DEFAULT_MAX_ENTRIES = 200
DAY_S = 86400.0


class Code(str, Enum):
    HIT = "HIT"
    MISS_DISABLED = "MISS_DISABLED"
    MISS_EMPTY_KEY = "MISS_EMPTY_KEY"
    MISS_NO_MATCH = "MISS_NO_MATCH"
    MISS_LANGUAGE = "MISS_LANGUAGE"
    MISS_REFERENCE = "MISS_REFERENCE"
    MISS_STALE = "MISS_STALE"
    MISS_COVERAGE = "MISS_COVERAGE"
    MISS_ERROR = "MISS_ERROR"


_GUARD_MESSAGE = {
    Code.MISS_LANGUAGE: "a similar topic is stored, but in another language",
    Code.MISS_REFERENCE: "a similar topic is stored, but it was made from different reference text",
    Code.MISS_STALE: "a similar topic is stored, but it is older than the allowed age",
    Code.MISS_COVERAGE: "a similar topic is stored, but it has too little content for this duration",
}


@dataclass
class Lookup:
    code: Code
    entry: Optional[CacheEntry] = None       # the entry to reuse (HIT)
    score: float = 0.0
    message: str = ""
    near: Optional[CacheEntry] = None        # matched by keywords but failed a guard (MISS_COVERAGE: will be upgraded)

    @property
    def hit(self) -> bool:
        return self.code == Code.HIT


class OutputCacheManager:
    def __init__(self, root: Optional[Path] = None, *, algorithm: str = DEFAULT_ALGORITHM,
                 threshold: float = DEFAULT_THRESHOLD, ttl_days: float = DEFAULT_TTL_DAYS,
                 max_entries: int = DEFAULT_MAX_ENTRIES, enabled: bool = True,
                 clock: Callable[[], float] = time.time):
        if not 0.0 < threshold <= 1.0:
            raise ValueError("threshold must be in (0, 1]")
        if max_entries < 1 or ttl_days <= 0:
            raise ValueError("max_entries must be >= 1 and ttl_days > 0")
        key_for("x", algorithm)                                  # validates the algorithm name
        self.store = EntryStore(Path(root) if root else DEFAULT_DIR)
        self.algorithm, self.threshold = algorithm, threshold
        self.ttl_s, self.max_entries, self.enabled, self.clock = ttl_days * DAY_S, max_entries, enabled, clock
        self.counters: Counter = Counter()                       # this object's lookups, by Code value

    # ------------------------------------------------------------------ lookup
    def lookup(self, kind: str, topic_text: str, *, reference: str = "", language: Optional[str] = None,
               need: int = 0, asked: int = 0) -> Lookup:
        """Entry of `kind` that can be reused for this request.

        `need`  least content (claims / sentences) an entry must hold;
        `asked` how many items this request asks the AI for: an entry that was made for a request at least this big is
                accepted even when it holds fewer than `need` (the AI already gave its best; asking again is no better)."""
        res = self._lookup(kind, topic_text, reference, language, need, asked)
        self.counters[res.code.value] += 1
        return res

    def _lookup(self, kind, topic_text, reference, language, need, asked) -> Lookup:
        if not self.enabled:
            return Lookup(Code.MISS_DISABLED, message="the output cache is switched off")
        if kind not in KINDS:
            raise ValueError(f"unknown cache kind {kind!r}")
        key = key_for(topic_text, self.algorithm)
        if key.empty:
            return Lookup(Code.MISS_EMPTY_KEY, message="the request has no topic words to compare")
        lang, ref, now = language or key.language, reference_hash(reference), self.clock()
        scored = []
        for e in self.store.load_all():
            if e.kind != kind:
                continue
            m = compare(key, key_for(e.topic_text, self.algorithm), self.algorithm, self.threshold)
            if m.matched:
                scored.append((m.score, e.size, e.last_used_at, e))
        scored.sort(key=lambda t: t[:3], reverse=True)
        failure: Optional[Lookup] = None
        for score, _, _, e in scored:
            code = self._guard(e, lang, ref, now, need, asked)
            if code is None:
                self._touch(e, now)
                return Lookup(Code.HIT, e, round(score, 3), f"same topic as an earlier request (similarity {score:.2f})")
            if failure is None:
                failure = Lookup(code, None, round(score, 3), _GUARD_MESSAGE[code], near=e)
        return failure or Lookup(Code.MISS_NO_MATCH, message="no stored topic is similar enough")

    def _guard(self, e: CacheEntry, lang: str, ref: str, now: float, need: int, asked: int) -> Optional[Code]:
        if e.language != lang:
            return Code.MISS_LANGUAGE
        if e.reference_hash != ref:
            return Code.MISS_REFERENCE
        if now - e.created_at > self.ttl_s:
            return Code.MISS_STALE
        if e.size < need and not (asked and int(e.meta.get("requested", 0)) >= asked):
            return Code.MISS_COVERAGE
        return None

    def _touch(self, e: CacheEntry, now: float) -> None:
        e.hits += 1
        e.last_used_at = now
        try:
            self.store.put(e)
        except OSError:
            pass                                                 # bookkeeping only: never fail a hit for it

    # -------------------------------------------------------------------- save
    @staticmethod
    def entry_id(kind: str, language: str, ref_hash: str, topic_text: str) -> str:
        """Same kind + language + reference + v2 key -> same id, so a new answer UPGRADES the old entry."""
        terms = " ".join(sorted(topic_key(topic_text, "v2").terms))
        return hashlib.sha1(f"{kind}|{language}|{ref_hash}|{terms}".encode("utf-8")).hexdigest()[:12]

    def save(self, kind: str, topic_text: str, payload: dict, *, size: int, reference: str = "",
             language: Optional[str] = None, meta: Optional[dict] = None) -> Optional[CacheEntry]:
        """Store (or upgrade) an entry. None when the cache is off, the key is empty, or the disk refuses."""
        if not self.enabled or kind not in KINDS:
            return None
        key = topic_key(topic_text, "v2")
        if key.empty or size <= 0:
            return None
        lang, ref, now = language or key.language, reference_hash(reference), self.clock()
        eid = self.entry_id(kind, lang, ref, topic_text)
        old = self.store.get(eid)
        entry = CacheEntry(entry_id=eid, kind=kind, topic_text=" ".join(topic_text.split()), language=lang,
                           reference_hash=ref, payload=payload, created_at=now, last_used_at=now,
                           hits=old.hits if old else 0, size=size, meta=dict(meta or {}))
        try:
            self.store.put(entry)
            self._prune(now)
        except OSError:
            self.counters["SAVE_FAILED"] += 1
            return None
        self.counters["SAVED"] += 1
        return entry

    def _prune(self, now: float) -> None:
        """Drop entries older than the age limit, then the least recently used ones above max_entries."""
        entries = self.store.load_all()
        for e in entries:
            if now - e.created_at > self.ttl_s and self.store.delete(e.entry_id):
                self.counters["EXPIRED"] += 1
        entries = self.store.load_all()
        for e in sorted(entries, key=lambda x: x.last_used_at)[: max(0, len(entries) - self.max_entries)]:
            if self.store.delete(e.entry_id):
                self.counters["EVICTED"] += 1

    # ------------------------------------------------------------------- admin
    def entries(self) -> list[CacheEntry]:
        return self.store.load_all()

    def clear(self) -> int:
        n = 0
        for e in self.store.load_all():
            n += self.store.delete(e.entry_id)
        return n

    def summary(self) -> dict:
        es = self.store.load_all()
        return {"entries": len(es), "by_kind": dict(Counter(e.kind for e in es)),
                "reuses_total": sum(e.hits for e in es), "unreadable_files": self.store.skipped,
                "session": dict(self.counters), "algorithm": self.algorithm, "threshold": self.threshold,
                "ttl_days": self.ttl_s / DAY_S, "max_entries": self.max_entries}
