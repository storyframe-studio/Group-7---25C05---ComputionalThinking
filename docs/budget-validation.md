# Budget Validation & User Confirmation

Code: `modules/budget_validation/validator.py` · UI: step 4 of New Project (`ui/views/create.py`, `_budget_input`) ·
tests: `tests/test_budget_validation.py` (pure logic), `tests/test_budget_validation_ui.py` (Streamlit AppTest), `tests/test_ui_layer.py`.

## Why it exists (report R7, Reliability & safeguards)
The user types a budget in credits. A free text box is easy to get wrong (`abc`, `-5`, `60.5`, `1.000`), and even a valid
number can be a bad decision (a typo of `500` instead of `50`, or a budget so low that every scene gets the simplest mode).
So the number is checked by deterministic rules before the video is planned, and a doubtful one must be confirmed.
No AI is involved: correctness and repeatability matter more here than language understanding.

## Two stages
| Stage | Function | Checks | Result |
|---|---|---|---|
| 1 Input | `parse_budget` | whole number, 1 ≤ budget ≤ 1000; accepts `60`, `60 credits`, `1,000`, `1.000` (= 1000), `60.0` | `EMPTY`, `NOT_A_NUMBER`, `NOT_INTEGER`, `NOT_POSITIVE`, `ABOVE_MAX` block |
| 2 Feasibility | `validate_budget` | compare with this video's cost bounds | see below |

Cost bounds (`cost_bounds`, `ui.runner.budget_bounds`) come from the real plan, using the Budget Optimizer's own oracle:
`min_cost` = cheapest plan meeting the motion ratio, `max_cost` = every scene in its best allowed mode (credits above it can
never be spent), `recommended = min(2 × min_cost, max_cost)` (the same rule as the automatic budget).

| Status | When | What the user sees |
|---|---|---|
| `INVALID_INPUT` | stage 1 failed | red message, Create disabled |
| `BELOW_MINIMUM` | budget < `min_cost` | red message with the minimum, quick-pick buttons, Create disabled |
| `NEEDS_CONFIRMATION` (`TIGHT`) | budget < 1.25 × `min_cost` and below `max_cost` | amber message + checkbox "Yes, use N credits" |
| `NEEDS_CONFIRMATION` (`EXCESS`) | budget > `max_cost` | amber message + checkbox |
| `VALID` | otherwise | nothing extra |

The automatic budget never needs confirmation (property tested). A confirmation is bound to a token `(budget, min_cost, max_cost)`:
changing the number, the format, the duration or the voice speed (which changes the bounds) asks again.
`BELOW_MINIMUM` cannot be unlocked by confirming.

## Defence in depth
* The Create button uses one gate: `can_proceed(check, confirmed_token)`.
* `runner.generate` re-validates a given budget (stage 1) before doing any work, so a stale UI state cannot start a job.
* The Router still enforces `BUDGET_BELOW_MIN`, and the Budget Optimizer stays the final judge; a test checks that the boundary the user
  sees (`min_cost`, `min_cost − 1`) is exactly the boundary of the pipeline.

## Assumptions and limits
* `TIGHT_FACTOR = 1.25` is an **assumption** (not measured). Credit costs per mode are assumptions too (`core/config.py`).
* Bounds need claims. With "AI reads my input" and no reference text, the claims do not exist yet: only stage 1 runs, and the Router checks
  the minimum when the video is planned.
* Today ANIMATION runs without CLIP, so `min_cost == max_cost`: any budget above it asks for a confirmation (EXCESS).
* The Pipeline lab page and the CLI keep their own budget inputs (not changed).
