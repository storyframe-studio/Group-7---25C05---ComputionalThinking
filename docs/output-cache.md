# Output Cache / Reuse Manager (`modules/output_cache/`)

Pattern 1 of the presentation (slides 6-7): *many users ask the same question but choose different formats; instead of
generating a new result, reuse the old one to save tokens.* This document is the design pack for that module
(architecture, contracts, pseudocode, rules, risks). Evidence: `docs/iteration-log-cache.md`, `evaluation/cache_benchmark.py`,
`tests/test_output_cache.py`.

## 1. What it does (and what it does not)

| | |
|---|---|
| Reuses | the **claims in narration order + one picture description per claim** written by the AI reader (`modules/ai/reader.py`, kind `read`), and the **reference text** written by the REASON step (`modules/reason`, kind `research`) |
| Why these two | they are the only steps that spend LLM tokens, and their result does **not** depend on the output format (INFOGRAPHIC / ANIMATION) |
| Still done per request | Router, Scene Segmenter, Budget Optimizer, Voice, Timeline, the format-specific visuals (slide 7: "generate only the animation visuals") |
| Not reused | the final MP4 (format, voice, subtitles, budget all change it); the extractive fallback (free and deterministic); anything made without a working LLM |
| Switched off by | `--no-cache` (CLI), `GenParams.use_cache = False` / `runner.output_cache(False)` (UI code), or deleting `outputs/output_cache/` |

Tokens saved are **not measured** (no real LLM calls were made while building this). The benchmark counts reuse decisions on
a synthetic catalogue, not tokens and not real traffic.

## 2. Computational thinking in this module (rubric: the 4 pillars)

* **Pattern recognition** - the same question comes back in other formats and wordings (slide 6).
* **Abstraction** - REMOVE what differs (format, duration, budget, request wording); KEEP what repeats (topic words, claims,
  order); BUILD a small key (`keywords.py`): a set of normalised terms + language.
* **Decomposition** - `keywords.py` (key) -> `matcher.py` (same question?) -> `store.py` (Data Storage) -> `manager.py`
  (rules, bookkeeping) -> `reuse.py` (the two pipeline hooks). Each part is testable alone.
* **Algorithm design** - three matching versions + a number rule, evaluated on 43 labelled cases; guard rules; TTL + LRU
  eviction; atomic writes. Alternatives that were considered:

| Alternative | Why it was not chosen (yet) |
|---|---|
| Exact string match (v0) | kept as the baseline: misses 22 of 31 reusable requests (log) |
| Embedding similarity | needs a model or an API, is not deterministic, harder to test; the benchmark shows what lexical matching still misses (t18, t19) - the evidence to decide on it later |
| Ask an LLM "is this the same question?" | costs tokens (defeats the purpose), not repeatable |
| Cache the finished video | formats, voices, subtitles and budget change it; the slide asks to reuse claims + scene order |
| SQLite | no new dependency needed for <= 200 small entries; one JSON file per entry survives a damaged file and two sessions writing at once (same spirit as `ui/storage.py`) |

## 3. Architecture

```mermaid
sequenceDiagram
    actor U as User
    participant UI as UI runner / CLI
    participant C as OutputCacheManager
    participant S as EntryStore (outputs/output_cache/*.json)
    participant R as AI reader (LLM)
    U->>UI: topic, format, duration ...
    UI->>C: lookup("read", request text, reference, need, asked)
    C->>S: load_all()
    C-->>UI: HIT(entry) or MISS(code)
    alt HIT
        UI->>UI: claims + visuals from the entry (no LLM call)
    else MISS
        UI->>R: read_input(...)
        R-->>UI: ReadResult (claims checked by the reader)
        UI->>C: save("read", ...)
        C->>S: put (atomic) then prune (age, LRU)
    end
    UI->>UI: Router -> Scenes -> Budget -> Voice -> Timeline -> format-specific visuals
```

Where it is wired (default behaviour without a cache is unchanged):
`modules/ai/setup.prepare_ai(..., cache=None)` -> `reuse.read_with_cache`; `ui/runner.generate` (`GenParams.use_cache`, default
True); `ui/runner.research(..., use_cache=True)` -> `reuse.research_with_cache`; CLI `modules/video/make_video.py` (`--no-cache`).
A reuse is announced in `AIPlan.notes` -> `report["ai_notes"]`; a reused research text shows the provider as `<name> (cache)`.

## 4. Decision procedure (`manager.lookup`)

```
key  = topic_key(request_text)                       # keywords.py, deterministic
if cache disabled:   MISS_DISABLED
if key has no term:  MISS_EMPTY_KEY                   # "Make a 90-second video about" has no topic
candidates = entries of this kind whose key matches   # matcher.py, version + threshold
for entry in candidates, best score first (ties: more content, more recent):
    G1 language       entry.language == request language           else MISS_LANGUAGE
    G2 reference      entry.reference_hash == hash(request ref.)   else MISS_REFERENCE
    G3 age            now - entry.created_at <= ttl                else MISS_STALE
    G4 coverage       entry.size >= need  or  entry was asked for >= `asked` items   else MISS_COVERAGE
    all pass -> HIT (hits += 1)
return the first remembered failure, or MISS_NO_MATCH
```

The guards are **rules** (deontic reasoning, like the Router and Budget Validation), not scores: they can only turn a HIT into
a MISS. G2 is both a privacy rule and the project's "no invented facts" rule: claims that were checked against *one* reference
text must never be shown for another, and an entry made from someone's own text is returned only for the identical text
(the text itself is not stored, only a hash).

`need` / `asked` come from `reuse.read_need(n_scenes)` = `max(6, int(0.7 * n_scenes))`, the same 70 % the reader uses to decide that
an answer is too short. `asked` fixes a loop found by a test: an answer the AI already gave for a request this big is reused,
otherwise a short answer would be regenerated on every repeat.

Matching versions (`matcher.py`, selectable per manager): `v0_exact`, `v1_keywords` (Jaccard on content words),
`v2_normalized` (+ tone-mark folding, English suffix rules, one-term keys must be equal), `v3_number_guard` (+ numbers must be
identical). Default `v3_number_guard`, threshold 0.6 (an assumption, see the log).

## 5. Interface contracts

```python
OutputCacheManager(root=None, *, algorithm="v3_number_guard", threshold=0.6, ttl_days=30.0, max_entries=200,
                   enabled=True, clock=time.time)
  .lookup(kind, topic_text, *, reference="", language=None, need=0, asked=0) -> Lookup   # never raises (except bad kind)
  .save(kind, topic_text, payload, *, size, reference="", language=None, meta=None) -> CacheEntry | None
  .entries() / .clear() / .summary()
Lookup(code: Code, entry, score, message, near)      # .hit; Code = HIT | MISS_DISABLED | MISS_EMPTY_KEY | MISS_NO_MATCH |
                                                     #   MISS_LANGUAGE | MISS_REFERENCE | MISS_STALE | MISS_COVERAGE | MISS_ERROR
reuse.read_with_cache(cache, topic, reference, llm, n_scenes, reader=read_input) -> (ReadResult, Lookup | None)
reuse.research_with_cache(cache, question, llm, *, instructions="", language=None, t_target_s=90.0) -> ResearchResult
```

Entry file (`outputs/output_cache/<id>.json`, schema 1): `entry_id, kind, topic_text, language, reference_hash, payload,
created_at, last_used_at, hits, size, meta`. `read` payload: `claims` (Claim fields, narration order), `visuals`
(claim_id -> English picture description), `grounded`, `reader`, `notes`. `entry_id` = hash of kind, language, reference hash and
the v2 key, so a new answer for the same topic **upgrades** the old entry instead of adding a second one.

## 6. Reliability and safeguards (R7)

| Risk | Safeguard | State |
|---|---|---|
| Cache bug or damaged file stops the video | every public path falls back to the normal AI call; unreadable / foreign-schema files are skipped and counted; writes are atomic | tested |
| Wrong reuse (claims of another question) | Jaccard (not overlap), one-term rule, number rule, threshold, guards G1-G4; benchmark counts it separately (target 0) | 0 on the 43 cases; **not** proven for real traffic |
| Private reference text leaks to another user | G2 + only a hash of the text is stored; folder is git-ignored | tested |
| A degraded answer is pinned | only `used_ai` results with >= 6 claims are stored; the extractive fallback never is | tested |
| Out-of-date facts | TTL 30 days (assumption) | tested with a fake clock |
| Unbounded growth | `max_entries` 200, least recently used first | tested |
| Unverified AI claims look verified after reuse | `grounded` and the reader's notes ("NOT verified") are stored and shown again | tested |
| Someone edits the cache folder by hand | **unresolved**: a stored claim is not re-checked against the reference text when reused | open |
| One shared cache for all users of a deployed app | **unresolved**: an entry made by user A is reused for user B (topic-only entries); no per-user isolation, no manual "forget this topic" in the UI | open |
| Lexical matching misses synonyms | safe miss (one extra AI call); benchmark cases t18, t19 | open, documented |

## 7. Failures found while building it (for the failure catalogue)

| id | Module | Failure | Found by | Evidence | Fix | State |
|---|---|---|---|---|---|---|
| C-01 | matcher v0 | any request wrapped in format / duration words misses | benchmark | 22 of 31 reusable requests missed | v1 strips the request frame | fixed |
| C-02 | matcher v1 | no match for Vietnamese without tone marks, `works` vs `work` | benchmark | d12, d14, t02, t03, t05, t17 | v2 folds tone marks, adds suffix rules | fixed |
| C-03 | matcher v2 | "Causes of World War 1" reuses the "World War 2" claims (similarity 0.6); "Top 10 reasons..." reuses "Top 5 reasons..." (0.714) | benchmark | d22, t13, t21; 3 wrong reuses | v3 requires identical numbers | fixed |
| C-04 | manager | a short AI answer (fewer than 70 % of the claims asked for) was regenerated on every repeat | integration test failed | `test_prepare_ai_with_cache_calls_the_reader_once_for_two_formats` | `asked` rule in G4 | fixed |
| C-05 | matcher | synonyms and paraphrases are not recognised | benchmark | t18, t19 (missed, safe) | none; embeddings are the candidate | open |

## 8. Run

```
python -m evaluation.cache_benchmark [--sweep]      # -> outputs/cache_benchmark.csv
python -m pytest tests/test_output_cache.py -q
python -m modules.video.make_video "Make a 90-second infographic video about sleep" --ai-read pollinations --allow-online ...
python -m modules.video.make_video "Make an animation about sleep" --ai-read pollinations --allow-online ...   # reuses the claims
python -m modules.video.make_video ... --no-cache                                                           # switch off
```

## 9. Not built

Embedding / semantic matching; reuse of per-format render artefacts; a UI switch and a "cache hit" badge (the note already
appears in the report); per-user isolation; measuring real token savings (needs real LLM logs, see the Cost Estimator to-do).
