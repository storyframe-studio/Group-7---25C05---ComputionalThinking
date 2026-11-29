"""Matching two request texts: "is this the same question?" (Output Cache / Reuse Manager, step 'search for a match').

Four versions, kept side by side like the other modules (budget optimizer, router, voice segmenter) so the benchmark
`evaluation/cache_benchmark.py` can show before / after numbers:

  v0_exact        the normalised whole text must be identical
  v1_keywords     content words (request frame and stop words removed); Jaccard similarity >= threshold
  v2_normalized   v1 on stems with Vietnamese tone marks folded; a key with a single term must be equal, not merely
                  similar ("how animation works" must not match "how photography works")
  v3_number_guard v2 + the NUMBERS of the two requests must be identical ("causes of World War 1" is not
                  "causes of World War 2" although 3 of their 4 terms are shared)

Similarity is Jaccard on the term sets: |A and B| / |A or B|. It is symmetric, in [0, 1], deterministic and cheap.
Why not "overlap" (|A and B| / min(|A|,|B|))? A short query would then match every long entry that contains its
words ("inflation" vs "inflation and daily life"), and WRONG reuse is worse than a wasted LLM call: the user would
get a video about another question.

ASSUMPTION: DEFAULT_THRESHOLD = 0.6 was fixed BEFORE the benchmark and not tuned: the dev sweep of
evaluation/cache_benchmark.py is flat for v3 between 0.4 and 0.9 (the dev cases are too easy to separate thresholds), so
the data cannot justify a better value. On the test cases 0.6-0.8 give no wrong reuse, 0.4-0.5 do (docs/iteration-log-cache.md).
It is a trade-off, not a measured optimum for real users.
"""
from __future__ import annotations

from dataclasses import dataclass

from modules.output_cache.keywords import TopicKey, topic_key

ALGORITHMS = ("v0_exact", "v1_keywords", "v2_normalized", "v3_number_guard")
DEFAULT_ALGORITHM = "v3_number_guard"
DEFAULT_THRESHOLD = 0.6
_LEVEL = {"v0_exact": "v0", "v1_keywords": "v1", "v2_normalized": "v2", "v3_number_guard": "v2"}


@dataclass(frozen=True)
class Match:
    matched: bool
    score: float


def key_for(text: str, algorithm: str = DEFAULT_ALGORITHM) -> TopicKey:
    if algorithm not in _LEVEL:
        raise ValueError(f"unknown cache matching algorithm {algorithm!r}; choose one of {ALGORITHMS}")
    return topic_key(text, _LEVEL[algorithm])


def jaccard(a: frozenset, b: frozenset) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _numbers(k: TopicKey) -> frozenset:
    return frozenset(t for t in k.terms if any(ch.isdigit() for ch in t))


def compare(a: TopicKey, b: TopicKey, algorithm: str = DEFAULT_ALGORITHM, threshold: float = DEFAULT_THRESHOLD) -> Match:
    """Both keys must have been built with the same `algorithm`."""
    if a.empty or b.empty:                                  # nothing to compare: never a match
        return Match(False, 0.0)
    if algorithm == "v0_exact":
        same = a.terms == b.terms
        return Match(same, 1.0 if same else 0.0)
    score = jaccard(a.terms, b.terms)
    if algorithm in ("v2_normalized", "v3_number_guard") and min(len(a.terms), len(b.terms)) < 2 and a.terms != b.terms:
        return Match(False, score)                          # one-term keys are too weak to be called "similar"
    if algorithm == "v3_number_guard" and _numbers(a) != _numbers(b):
        return Match(False, score)                          # a different number is a different question
    return Match(score >= threshold, score)


def compare_texts(x: str, y: str, algorithm: str = DEFAULT_ALGORITHM, threshold: float = DEFAULT_THRESHOLD) -> Match:
    return compare(key_for(x, algorithm), key_for(y, algorithm), algorithm, threshold)
