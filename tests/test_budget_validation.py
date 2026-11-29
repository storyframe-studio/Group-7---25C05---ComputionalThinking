"""Budget Validation & User Confirmation (modules/budget_validation): pure logic, no Streamlit, no FFmpeg."""
import random

import pytest

from core.config import PROFILES
from core.models import OutputFormat, Scene
from modules.budget_optimizer.optimizer import dp_motion_state
from modules.budget_validation import (
    MAX_BUDGET, BudgetStatus, can_proceed, confirmation_prompt, cost_bounds, is_confirmed, parse_budget, suggestions,
    validate_budget,
)


# ------------------------------------------------------------------------------------------- stage 1
@pytest.mark.parametrize("raw, value", [
    ("60", 60), (60, 60), (" 60 ", 60), ("60 credits", 60), ("60 Credit", 60), ("60.0", 60), (60.0, 60),
    ("1,000", 1000), ("1.000", 1000), ("1 000", 1000), ("+25", 25), ("1", 1), (str(MAX_BUDGET), MAX_BUDGET),
])
def test_parse_accepts_usable_budgets(raw, value):
    p = parse_budget(raw)
    assert p.value == value and p.code == "" and p.message == ""


@pytest.mark.parametrize("raw, code", [
    ("", "EMPTY"), ("   ", "EMPTY"), (None, "EMPTY"),
    ("abc", "NOT_A_NUMBER"), ("6o", "NOT_A_NUMBER"), ("12abc", "NOT_A_NUMBER"), ("1e3", "NOT_A_NUMBER"), (True, "NOT_A_NUMBER"),
    (float("nan"), "NOT_A_NUMBER"), (float("inf"), "NOT_A_NUMBER"), ([60], "NOT_A_NUMBER"),
    ("60.5", "NOT_INTEGER"), (60.5, "NOT_INTEGER"), ("0,5", "NOT_INTEGER"),
    ("0", "NOT_POSITIVE"), ("-5", "NOT_POSITIVE"), (-5, "NOT_POSITIVE"), ("- 5", "NOT_POSITIVE"),
    (str(MAX_BUDGET + 1), "ABOVE_MAX"), ("100000", "ABOVE_MAX"),
])
def test_parse_refuses_and_says_why(raw, code):
    p = parse_budget(raw)
    assert p.value is None and p.code == code and p.message


# ------------------------------------------------------------------------------------------- stage 2
LO, HI = 18, 36           # a typical 90 s infographic


def check(v, lo=LO, hi=HI):
    return validate_budget(v, min_cost=lo, max_cost=hi)


def test_below_minimum_is_blocked_and_names_the_minimum():
    c = check(LO - 1)
    assert c.status == BudgetStatus.BELOW_MINIMUM and c.blocking and str(LO) in c.messages[0]
    assert not can_proceed(c, c.token)                    # even a "confirmation" cannot unlock an infeasible budget


def test_exactly_the_minimum_is_tight_not_blocked():
    c = check(LO)
    assert c.status == BudgetStatus.NEEDS_CONFIRMATION and "TIGHT" in c.codes and not c.blocking


def test_tight_threshold_is_25_percent_above_the_minimum():
    assert check(22).status == BudgetStatus.NEEDS_CONFIRMATION        # ceil(1.25 * 18) = 23
    assert check(23).status == BudgetStatus.VALID


def test_recommended_budget_and_the_maximum_are_valid():
    assert check(2 * LO).status == BudgetStatus.VALID and check(HI).status == BudgetStatus.VALID
    assert check(LO).recommended == 2 * LO


def test_budget_above_the_best_plan_needs_confirmation():
    c = check(HI + 1)
    assert c.status == BudgetStatus.NEEDS_CONFIRMATION and "EXCESS" in c.codes and "1 of your" in c.messages[0]


def test_when_there_is_only_one_possible_plan_nothing_is_tight():
    # ANIMATION without CLIP: every scene must be LAYERED, so min == max
    assert check(48, 48, 48).status == BudgetStatus.VALID
    assert check(47, 48, 48).status == BudgetStatus.BELOW_MINIMUM
    assert check(49, 48, 48).status == BudgetStatus.NEEDS_CONFIRMATION


def test_the_best_plan_is_never_tight_even_when_it_is_close_to_the_minimum():
    assert check(7, 6, 7).status == BudgetStatus.VALID                  # no better plan exists above 7
    assert check(6, 6, 7).status == BudgetStatus.NEEDS_CONFIRMATION     # 6 is tight: 7 would buy the better plan


def test_invalid_input_never_reaches_stage_two():
    c = check("abc")
    assert c.status == BudgetStatus.INVALID_INPUT and c.value is None and c.blocking and not can_proceed(c)


def test_without_bounds_only_the_number_is_checked():
    c = validate_budget("60")
    assert c.status == BudgetStatus.VALID and c.value == 60 and "BOUNDS_UNKNOWN" in c.codes
    assert validate_budget("abc").status == BudgetStatus.INVALID_INPUT


def test_automatic_budget_rule_is_always_valid():
    """The pipeline's automatic budget (2 x cheapest, capped by the best plan) must never ask for a confirmation."""
    rng = random.Random(3)
    for _ in range(100):
        lo = rng.randint(6, 80)
        hi = lo + rng.randint(0, 120)
        c = validate_budget(MAX_BUDGET, min_cost=lo, max_cost=hi)        # only to read `recommended`
        assert validate_budget(c.recommended, min_cost=lo, max_cost=hi).status == BudgetStatus.VALID


# ------------------------------------------------------------------------------------ confirmation
def test_confirmation_is_bound_to_the_exact_budget_and_bounds():
    tight = check(19)
    assert not can_proceed(tight, "")                                   # nothing confirmed yet
    assert can_proceed(tight, tight.token)                              # confirmed
    assert not can_proceed(check(20), tight.token)                      # the user changed the number: ask again
    assert not can_proceed(check(19, LO, 40), tight.token)              # the bounds moved (other format/duration): ask again


def test_valid_budget_needs_no_confirmation():
    ok = check(30)
    assert confirmation_prompt(ok) is None and is_confirmed(ok, "") and can_proceed(ok, "")


def test_prompt_text_matches_the_problem():
    tight, excess = confirmation_prompt(check(19)), confirmation_prompt(check(50))
    assert "tight" in tight.title and "19" in tight.checkbox_label
    assert "wasteful" in excess.title and "50" in excess.checkbox_label


def test_quick_picks():
    assert suggestions(check(LO - 5)) == [("Cheapest", LO), ("Recommended", 2 * LO)]
    assert suggestions(check(5, 48, 48)) == [("Cheapest", 48)]          # min == max: one pick only
    assert suggestions(validate_budget("60")) == []                     # bounds unknown


# ---------------------------------------------------------------- agreement with the Budget Optimizer
@pytest.mark.parametrize("fmt", list(OutputFormat))
def test_bounds_match_the_optimizer_exactly(fmt):
    """min_cost is feasible and min_cost - 1 is not; no plan costs more than max_cost, whatever the budget."""
    rng = random.Random(7)
    profile = PROFILES[fmt]
    for _ in range(12):
        scenes = [Scene(scene_id=i, importance=round(rng.random(), 2)) for i in range(rng.randint(6, 12))]
        lo, hi = cost_bounds(scenes, profile)
        assert lo <= hi
        assert dp_motion_state(scenes, lo, profile).feasible
        assert not dp_motion_state(scenes, lo - 1, profile).feasible
        assert dp_motion_state(scenes, hi + 25, profile).total_cost <= hi


def test_cost_bounds_without_scenes_or_without_a_motion_mode():
    assert cost_bounds([], PROFILES[OutputFormat.INFOGRAPHIC]) is None
