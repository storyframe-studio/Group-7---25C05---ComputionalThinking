"""Output Cache benchmark (R8). Usage: python -m evaluation.cache_benchmark [--sweep]

Runs every case of evaluation/cache_cases.py through the REAL decision path (OutputCacheManager.lookup with a store
seeded from the catalogue), once per matching version. Offline, deterministic, no LLM.

Outcome of a case:
  reuse_ok      expected a stored topic and got exactly that one          (tokens saved)
  missed        expected a stored topic but got a miss                    (safe loss: one extra LLM call)
  wrong_reuse   returned a stored topic that is NOT the expected one      (UNSAFE: claims of another question)
  correct_miss  expected no reuse and got a miss
Headline numbers: wrong_reuse (should be 0) and recall = reuse_ok / (reuse_ok + missed).
`--sweep` prints the similarity-threshold sweep on the 'dev' cases (what the default is judged on) and on 'test'.
"""
from __future__ import annotations

import csv
import sys
import tempfile
from pathlib import Path

from core.config import OUTPUT_DIR
from evaluation.cache_cases import CASES, CATALOGUE
from modules.output_cache.manager import OutputCacheManager
from modules.output_cache.matcher import ALGORITHMS, DEFAULT_THRESHOLD

OUTCOMES = ("reuse_ok", "missed", "wrong_reuse", "correct_miss")


def seed(root: Path) -> dict[str, str]:
    """Store the catalogue; returns entry_id -> catalogue id."""
    m = OutputCacheManager(root)
    ids = {}
    for cid, text in CATALOGUE.items():
        e = m.save("read", text, {"claims": [], "visuals": {}}, size=14)
        ids[e.entry_id] = cid
    return ids


def outcome(expect, got) -> str:
    if expect is None:
        return "correct_miss" if got is None else "wrong_reuse"
    return "reuse_ok" if got == expect else ("missed" if got is None else "wrong_reuse")


def run(algorithms=ALGORITHMS, threshold: float = DEFAULT_THRESHOLD, cases=CASES) -> list[dict]:
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        ids = seed(Path(tmp))
        for a in algorithms:
            mgr = OutputCacheManager(Path(tmp), algorithm=a, threshold=threshold)
            for c in cases:
                look = mgr.lookup("read", c.query)
                got = ids.get(look.entry.entry_id) if look.hit else None
                rows.append({"algorithm": a, "threshold": threshold, "case": c.id, "split": c.split,
                             "tags": "|".join(sorted(c.tags)), "expected": c.expect or "", "got": got or "",
                             "code": look.code.value, "score": look.score, "outcome": outcome(c.expect, got)})
    return rows


def tally(rows) -> dict:
    t = {k: sum(r["outcome"] == k for r in rows) for k in OUTCOMES}
    hits = t["reuse_ok"] + t["missed"]
    t["recall"] = f"{t['reuse_ok']}/{hits}"
    t["n"] = len(rows)
    return t


def summary(rows, algorithms=ALGORITHMS) -> str:
    out = ["| Algorithm | Split | Reuse OK | Missed (safe) | WRONG reuse | Correct miss |", "|---|---|---|---|---|---|"]
    for a in algorithms:
        for split in ("all", "dev", "test"):
            r = [x for x in rows if x["algorithm"] == a and (split == "all" or x["split"] == split)]
            t = tally(r)
            out.append(f"| {a} | {split} | {t['reuse_ok']} | {t['missed']} | {t['wrong_reuse']} | {t['correct_miss']} |")
    return "\n".join(out)


def sweep(split: str) -> str:
    cases = [c for c in CASES if c.split == split]
    out = ["| Algorithm | Threshold | Reuse OK | Missed | WRONG reuse | Correct miss |", "|---|---|---|---|---|---|"]
    for a in ("v1_keywords", "v2_normalized", "v3_number_guard"):
        for th in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
            t = tally(run((a,), th, cases))
            out.append(f"| {a} | {th} | {t['reuse_ok']} | {t['missed']} | {t['wrong_reuse']} | {t['correct_miss']} |")
    return "\n".join(out)


if __name__ == "__main__":
    rows = run()
    OUTPUT_DIR.mkdir(exist_ok=True)
    with open(OUTPUT_DIR / "cache_benchmark.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"cases={len(CASES)} (dev {sum(c.split == 'dev' for c in CASES)}, test {sum(c.split == 'test' for c in CASES)}), "
          f"threshold={DEFAULT_THRESHOLD} -> outputs/cache_benchmark.csv\n")
    print(summary(rows))
    if "--sweep" in sys.argv:
        print("\nThreshold sweep on the dev cases (used to choose the threshold):\n")
        print(sweep("dev"))
        print("\nThe same sweep on the test cases (for information only, not used to choose):\n")
        print(sweep("test"))
    last = ALGORITHMS[-1]
    print(f"\nNon-reuse_ok cases of {last}:")
    for x in rows:
        if x["algorithm"] == last and x["outcome"] in ("missed", "wrong_reuse"):
            print(f"  - {x['case']}: {x['outcome']}; expected {x['expected'] or 'miss'}, got {x['got'] or 'miss'} "
                  f"[{x['code']}, score {x['score']}]")
