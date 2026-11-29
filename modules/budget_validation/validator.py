"""Budget Validation & User Confirmation.

The user types a budget (credits) before the video is planned. This module decides, with plain rules and no AI,
whether that input can be used, and when the user must confirm it first. It runs in two stages:

  Stage 1  parse_budget      Is the text a whole number in [MIN_BUDGET, MAX_BUDGET]?   (input validation)
  Stage 2  validate_budget   Compared with this video's cost bounds, is the budget feasible, tight or wasteful?

Cost bounds come from the real plan (`cost_bounds`, built on the Budget Optimizer's feasibility oracle):

  min_cost   cheapest plan that satisfies the format's motion ratio (below this, nothing can be built)
  max_cost   every scene in its best allowed render mode (above this, extra credits can never be spent)
  recommended = min(AUTO_BUDGET_FACTOR * min_cost, max_cost)   (same rule as the automatic budget)

Verdicts (BudgetStatus):

  INVALID_INPUT       stage 1 failed                                  -> blocked, message says how to fix it
  BELOW_MINIMUM       budget < min_cost                               -> blocked, suggests the minimum
  NEEDS_CONFIRMATION  TIGHT   (< TIGHT_FACTOR x min_cost, and below the best plan)   -> user must confirm
                      EXCESS  (> max_cost: part of the budget can never be spent)    -> user must confirm
  VALID               feasible with room to spare                     -> goes through

A confirmation is bound to a token made of (budget, min_cost, max_cost). If the user edits the budget, or changes
the format / duration so that the bounds move, the token changes and the confirmation is asked again.

Everything here is a pure function: no Streamlit, no pipeline, no I/O (tests: tests/test_budget_validation.py).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Sequence

from core.config import MODE_COST
from core.models import FormatProfile, Scene
from modules.budget_optimizer.optimizer import min_cost_with_motion
from modules.pipeline.pipeline import AUTO_BUDGET_FACTOR

MIN_BUDGET = 1
MAX_BUDGET = 1000            # same upper limit the UI always had
# ASSUMPTION: "tight" = less than 25 % above the cheapest plan. Not measured; tune with the benchmark if needed.
TIGHT_FACTOR = 1.25


class BudgetStatus(str, Enum):
    VALID = "VALID"
    NEEDS_CONFIRMATION = "NEEDS_CONFIRMATION"
    BELOW_MINIMUM = "BELOW_MINIMUM"
    INVALID_INPUT = "INVALID_INPUT"


# --------------------------------------------------------------------------------------------- stage 1
@dataclass(frozen=True)
class ParsedBudget:
    value: Optional[int]                 # set only when the input is a usable budget
    code: str = ""                       # EMPTY | NOT_A_NUMBER | NOT_INTEGER | NOT_POSITIVE | ABOVE_MAX | ""
    message: str = ""


_UNIT = re.compile(r"\s*(credits?|cr)\.?\s*$", re.IGNORECASE)
_THOUSANDS = re.compile(r"^\d{1,3}(?:[,. ]\d{3})+$")        # 1,000  1.000 (Vietnamese)  1 000
_DECIMAL = re.compile(r"^\d+(?:[.,]\d+)?$")                 # 100  100.0  100,5


def _bad(code: str, message: str) -> ParsedBudget:
    return ParsedBudget(None, code, message)


def parse_budget(raw: object) -> ParsedBudget:
    """Turn what the user typed (or a number) into an int budget, or say exactly what is wrong.

    Accepted: 60, "60", " 60 credits ", "1,000" / "1.000" / "1 000" (thousands separators), "60.0".
    Refused:  empty, text, 60.5, 0, negatives, bool, NaN/inf, anything above MAX_BUDGET.
    Note: "1.000" is read as one thousand (Vietnamese notation), "1.5" as a decimal (refused)."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return _bad("EMPTY", "Enter your budget as a whole number of credits.")
    if isinstance(raw, bool):
        return _bad("NOT_A_NUMBER", "The budget must be a number.")
    if isinstance(raw, (int, float)):
        if isinstance(raw, float) and not math.isfinite(raw):
            return _bad("NOT_A_NUMBER", "The budget must be a finite number.")
        if isinstance(raw, float) and not raw.is_integer():
            return _bad("NOT_INTEGER", f"{raw:g} is not a whole number. Credits come in whole units.")
        return _range(int(raw))
    if not isinstance(raw, str):
        return _bad("NOT_A_NUMBER", "The budget must be a number.")

    text = _UNIT.sub("", raw.strip())
    sign = 1
    if text[:1] in "+-":
        sign = -1 if text[0] == "-" else 1
        text = text[1:].strip()
    if _THOUSANDS.match(text):
        return _range(sign * int(re.sub(r"[,. ]", "", text)))
    if _DECIMAL.match(text):
        number = float(text.replace(",", "."))
        if not number.is_integer():
            return _bad("NOT_INTEGER", f"{text} is not a whole number. Credits come in whole units.")
        return _range(sign * int(number))
    return _bad("NOT_A_NUMBER", f"“{raw.strip()}” is not a number. Type digits only, for example 60.")


def _range(value: int) -> ParsedBudget:
    if value < MIN_BUDGET:
        return _bad("NOT_POSITIVE", f"The budget must be at least {MIN_BUDGET} credit.")
    if value > MAX_BUDGET:
        return _bad("ABOVE_MAX", f"The budget cannot be above {MAX_BUDGET:,} credits.")
    return ParsedBudget(value)


# ------------------------------------------------------------------------------------------ cost bounds
def cost_bounds(scenes: Sequence[Scene], profile: FormatProfile) -> Optional[tuple[int, int]]:
    """(min_cost, max_cost) of this plan, or None if no plan exists for these scenes and render modes."""
    if not scenes:
        return None
    lo = min_cost_with_motion(scenes, profile)
    if lo is None:
        return None
    hi = len(scenes) * max(MODE_COST[m] for m in profile.allowed_modes)
    return lo, max(lo, hi)


# --------------------------------------------------------------------------------------------- stage 2
@dataclass
class BudgetCheck:
    status: BudgetStatus
    value: Optional[int] = None                  # the usable budget (None when the input is invalid)
    codes: set[str] = field(default_factory=set)
    messages: list[str] = field(default_factory=list)
    min_cost: Optional[int] = None
    max_cost: Optional[int] = None
    recommended: Optional[int] = None

    @property
    def blocking(self) -> bool:
        return self.status in (BudgetStatus.INVALID_INPUT, BudgetStatus.BELOW_MINIMUM)

    @property
    def needs_confirmation(self) -> bool:
        return self.status == BudgetStatus.NEEDS_CONFIRMATION

    @property
    def token(self) -> str:
        """What a confirmation is bound to. A different budget or different bounds = a different token."""
        return f"{self.value}|{self.min_cost}|{self.max_cost}"


def validate_budget(raw: object, *, min_cost: Optional[int] = None, max_cost: Optional[int] = None) -> BudgetCheck:
    """Both stages. `min_cost` / `max_cost` come from `cost_bounds`; without them (for example when an AI still has
    to write the claims) only stage 1 can run and the Router checks the minimum later."""
    parsed = parse_budget(raw)
    if parsed.value is None:
        return BudgetCheck(BudgetStatus.INVALID_INPUT, None, {parsed.code}, [parsed.message], min_cost, max_cost)
    v = parsed.value
    if min_cost is None:
        return BudgetCheck(BudgetStatus.VALID, v, {"BOUNDS_UNKNOWN"},
                           ["The cheapest plan is not known yet; it is checked when the video is planned."])
    max_cost = max(min_cost, max_cost if max_cost is not None else min_cost)
    rec = min(AUTO_BUDGET_FACTOR * min_cost, max_cost)

    def make(status: BudgetStatus, code: str, message: str) -> BudgetCheck:
        return BudgetCheck(status, v, {code} if code else set(), [message] if message else [], min_cost, max_cost, rec)

    if v < min_cost:
        return make(BudgetStatus.BELOW_MINIMUM, "BELOW_MIN",
                    f"{v} credits is below the cheapest plan that works ({min_cost}). Raise the budget to at least "
                    f"{min_cost}, shorten the video, or choose a cheaper format.")
    if v > max_cost:
        return make(BudgetStatus.NEEDS_CONFIRMATION, "EXCESS",
                    f"The best possible plan for this video costs {max_cost} credits, so {v - max_cost} of your {v} "
                    "credits can never be used.")
    # never tight at the best plan itself: when max_cost is close to min_cost no better plan exists above it
    if v < min(math.ceil(TIGHT_FACTOR * min_cost - 1e-9), max_cost):
        return make(BudgetStatus.NEEDS_CONFIRMATION, "TIGHT",
                    f"{v} credits is only just above the cheapest plan ({min_cost}). Almost every scene will get the "
                    f"simplest render mode. {rec} credits would leave room for better ones.")
    return make(BudgetStatus.VALID, "", "")


# ------------------------------------------------------------------------------------------ confirmation
@dataclass(frozen=True)
class ConfirmationPrompt:
    title: str
    text: str
    checkbox_label: str


def confirmation_prompt(check: BudgetCheck) -> Optional[ConfirmationPrompt]:
    """What to show the user when a confirmation is needed (None when it is not)."""
    if not check.needs_confirmation:
        return None
    what = "wasteful" if "EXCESS" in check.codes else "tight"
    return ConfirmationPrompt(
        title=f"Please confirm: this budget looks {what}",
        text=" ".join(check.messages),
        checkbox_label=f"Yes, use {check.value} credits")


def is_confirmed(check: BudgetCheck, confirmed_token: str = "") -> bool:
    """True when nothing needs confirming, or the user confirmed exactly this budget and these bounds."""
    if check.blocking:
        return False
    return not check.needs_confirmation or confirmed_token == check.token


def can_proceed(check: BudgetCheck, confirmed_token: str = "") -> bool:
    """The single gate for the Create button: a usable budget that needs no confirmation, or a confirmed one."""
    return check.value is not None and is_confirmed(check, confirmed_token)


def suggestions(check: BudgetCheck) -> list[tuple[str, int]]:
    """Quick picks [(label, credits)] when the bounds are known: the cheapest plan and the recommended budget."""
    if check.min_cost is None or check.recommended is None:
        return []
    picks = [("Cheapest", check.min_cost)]
    if check.recommended != check.min_cost:
        picks.append(("Recommended", check.recommended))
    return picks
