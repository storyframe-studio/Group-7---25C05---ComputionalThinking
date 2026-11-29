# Iteration log - Output Cache / Reuse Manager (presentation Pattern 1; criteria R3, R5, R7, R8)

Reproduce: `python -m evaluation.cache_benchmark --sweep` (CSV in `outputs/cache_benchmark.csv`). Test set:
`evaluation/cache_cases.py` - 43 cases over a catalogue of 14 stored topics (English and Vietnamese): same text, request
wrappers, rewording, no tone marks, near misses (same words, other question), numbers, an instruction that changes the content,
and 3 documented limits. 22 cases are `dev`, 21 are `test`.

**Label caveat (read first).** The labels follow the meaning of the questions and were written before the first run, but by one
author (an AI assistant) in one sitting, and nobody on the team has reviewed them. `test` is held out for the threshold only, it is
not independent evidence. The catalogue is invented, not real user data. Team: review the labels, change what you disagree with,
add your own cases. Case `t21` was added *after* the first run, on purpose (see finding 3).

Outcome of a case: **Reuse OK** = got the stored topic that was expected; **Missed** = expected reuse, got a miss (costs one extra AI
call, safe); **WRONG reuse** = returned another question's claims (unsafe); **Correct miss** = expected no reuse, got none.
Threshold 0.6 for v1-v3 (v0 has none).

| Version | Idea | Reuse OK (of 31) | Missed | WRONG reuse | Correct miss (of 12) |
|---|---|---|---|---|---|
| v0 | exact normalised text | 9 | 22 | 0 | 12 |
| v1 | + request frame and stop words removed, Jaccard on words | 23 | 8 | 3 | 9 |
| v2 | + tone-mark folding, suffix rules, one-term keys must be equal | 29 | 2 | 3 | 9 |
| v3 | + numbers must be identical | 29 | 2 | **0** | 12 |

Split view (Reuse OK / Missed / WRONG / Correct miss): v0 dev 7/11/0/4, test 2/11/0/8; v1 dev 16/2/1/3, test 7/6/2/6;
v2 dev 18/0/1/3, test 11/2/2/6; v3 dev 18/0/0/4, test 11/2/0/8.

## Findings (CT process)

1. **v0 -> v1 (abstraction):** exact text fails as soon as the request carries format, duration or budget words, which is exactly
   what changes between "same question, different format" (22 of 31 reusable requests missed, case ids in
   `outputs/cache_benchmark.csv`). Fix: remove the request frame and stop words, keep the topic words. The frame is removed only where
   it works as a frame; a format word inside the topic stays ("how animation works"), cases d15, d16.
2. **v1 -> v2 (error analysis):** v1 misses Vietnamese typed without tone marks (d12, t05), plural / tense (`works` vs `work`, d14,
   t03) and `explain ... in an infographic` (t02, t17). Fix: fold tone marks for Vietnamese, small English suffix rules, and require one-term keys to be
   equal (otherwise "how animation works" would match "how photography works" through the single word `work`).
3. **v2 -> v3 (wrong reuse):** v2 reuses the claims of "Causes of World War 2" for "Causes of World War 1" (3 of 5 terms shared, 0.6) and
   "Top 5 reasons ..." for "Top 10 reasons ..." (0.714). Fix: the numbers of both requests must be identical. **Caveat:** the sweep
   shows the World-War error also disappears at threshold 0.7 for v2 (on dev), so that case alone would not justify a new rule; `t21`
   (longer key, similarity 0.714) was added after the first run to test exactly that. Result on `test`: v2 at 0.7 still gives 1
   wrong reuse, v3 gives 0. One extra case is thin evidence, not proof. Roman numerals ("World War II") are not handled.
4. **Threshold (honest):** 0.6 was fixed before the benchmark and is not tuned. On `dev`, v3 gives the same result at every
   threshold from 0.4 to 0.9 (18 / 0 / 0 / 4), so the dev cases cannot choose a value. On `test` (information only) v3 has 2 wrong
   reuses at 0.4, 1 at 0.5, none from 0.6 to 0.9, and loses one reuse from 0.7 up (11 -> 10, case t20). Raising the threshold
   trades safe misses for fewer wrong reuses; the real trade-off depends on how costly a wrong video is, which the benchmark cannot measure.
5. **Remaining errors (v3):** `t18` ("Why do humans sleep?") and `t19` ("What is the reason for sleeping?") are the same question as
   "Why do we sleep?" but share no key term: missed, safe. Lexical matching cannot see synonyms; embeddings would, at the price of a model
   and non-determinism. Case `t20` (effects vs affects) is tagged `limit` but is reused (4 of 6 stems shared): the tag was a prediction that did not hold.
6. **A bug the tests found, not the benchmark (C-04):** the first integration test failed because a (fake) AI answered with fewer claims than
   70 % of what was asked. The coverage rule then rejected the stored answer on every repeat and the AI was called again each time. Fix:
   an answer that was made for a request at least as big is reused (`asked`).
7. **Limits of this evidence:** matching decisions on a synthetic catalogue; no real LLM calls, so **no token saving was measured**; no
   real user traffic; 43 cases; one author. The guard rules (language, reference text, age, coverage) are covered by unit tests, not by the benchmark.

## Next steps

Team review of the labels and 5 new cases per member (tag `team_<name>`); measure token savings once real LLM logs exist (Cost
Estimator to-do); decide on embeddings using t18 / t19 style cases from real requests; a UI switch and a "reused" badge; per-user isolation.
