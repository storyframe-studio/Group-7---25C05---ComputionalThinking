"""Duration loop: when every claim is already in the script, planning for more words per minute adds nothing."""
from types import SimpleNamespace as NS

from core.models import OutputFormat
from modules.video import make_video as M


def short_result(n_selected):
    entries = [NS(audio_duration_s=5.5, scene_id=i) for i in range(n_selected)]
    return NS(timeline=NS(entries=entries, t_target=90.0, total_s=44.0),
              decision=NS(fmt=OutputFormat.ANIMATION), selection=NS(claims=[NS()] * n_selected), planning_wpm=232.0)


def test_no_replanning_when_there_is_no_claim_left_to_add():
    log, state = [], {"pad": 0.0, "tempo": 1.0}
    assert M._adjust(short_result(8), state, [NS()] * 8, log) is False
    assert "plan_wpm" not in state and "all 8 claims" in log[-1] and "wpm" not in log[-1]


def test_replanning_still_happens_when_claims_are_left_over():
    log, state = [], {"pad": 0.0, "tempo": 1.0}
    assert M._adjust(short_result(8), state, [NS()] * 12, log) is True
    assert state["plan_wpm"] > 232 and "re-planned" in log[-1]
