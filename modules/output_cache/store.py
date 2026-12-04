"""Data Storage of the Output Cache: one small JSON file per entry (no database, same spirit as ui/storage.py).

Why one file per entry: two Streamlit sessions can write different entries at the same time without overwriting each
other; a damaged file loses one entry, not the whole cache; deleting the folder is a complete reset. Writes are atomic
(temp file + os.replace), reads never raise: an unreadable or foreign-schema file is skipped and counted.

What an entry holds (presentation, slide 7: "keywords + claims + scene order"):
  kind            "read"     the claims (in narration order) and picture descriptions written by the AI reader
                  "research" the reference text written by the REASON step
  topic_text      the request text the entry was made for (matching recomputes the key from it, so the stored data
                  does not depend on the matching version)
  language        "en" | "vi"
  reference_hash  hash of the user's reference text ('' = topic only). The text itself is NOT stored here.
  payload         kind-specific content (see reuse.py)
Privacy: the claims of a "read" entry may contain sentences of a user's own reference text, so such an entry is only ever
returned for the IDENTICAL reference text (manager.py rule G2). The folder is git-ignored (outputs/output_cache/).
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

SCHEMA = 2          # 2: entries made before the fact check are ignored
KINDS = ("read", "research")


@dataclass
class CacheEntry:
    entry_id: str
    kind: str
    topic_text: str
    language: str
    reference_hash: str
    payload: dict
    created_at: float
    last_used_at: float
    hits: int = 0
    size: int = 0                       # how much content the entry has: claims (read) or sentences (research)
    schema: int = SCHEMA
    meta: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_json(data: object) -> Optional["CacheEntry"]:
        """None for anything that is not a valid entry of this schema (never raises)."""
        if not isinstance(data, dict) or data.get("schema") != SCHEMA or data.get("kind") not in KINDS:
            return None
        try:
            payload = data["payload"]
            if not isinstance(payload, dict):
                return None
            return CacheEntry(entry_id=str(data["entry_id"]), kind=data["kind"], topic_text=str(data["topic_text"]),
                              language=str(data["language"]), reference_hash=str(data.get("reference_hash", "")),
                              payload=payload, created_at=float(data["created_at"]),
                              last_used_at=float(data["last_used_at"]), hits=int(data.get("hits", 0)),
                              size=int(data.get("size", 0)), meta=dict(data.get("meta") or {}))
        except (KeyError, TypeError, ValueError):
            return None


class EntryStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.skipped = 0                # unreadable / foreign files seen by the last load_all()

    def _path(self, entry_id: str) -> Path:
        if not entry_id.isalnum():
            raise ValueError(f"bad entry id {entry_id!r}")
        return self.root / f"{entry_id}.json"

    def load_all(self) -> list[CacheEntry]:
        self.skipped = 0
        if not self.root.is_dir():
            return []
        out = []
        for p in sorted(self.root.glob("*.json")):
            try:
                entry = CacheEntry.from_json(json.loads(p.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                entry = None
            if entry is None or entry.entry_id != p.stem:
                self.skipped += 1
                continue
            out.append(entry)
        return out

    def get(self, entry_id: str) -> Optional[CacheEntry]:
        try:
            return CacheEntry.from_json(json.loads(self._path(entry_id).read_text(encoding="utf-8")))
        except (OSError, ValueError):
            return None

    def put(self, entry: CacheEntry) -> None:
        """Atomic: a reader sees the old file or the new one, never half of it. Raises OSError on failure."""
        self.root.mkdir(parents=True, exist_ok=True)
        path = self._path(entry.entry_id)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
        try:
            tmp.write_text(json.dumps(entry.to_json(), ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)

    def delete(self, entry_id: str) -> bool:
        try:
            self._path(entry_id).unlink()
            return True
        except (OSError, ValueError):
            return False
