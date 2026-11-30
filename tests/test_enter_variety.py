"""The figure does not walk in at every scene: hook and every ENTER_EVERY-th scene only."""
import pytest

from core.models import Scene
from modules.video.motion_planner import ENTER_EVERY, plan_motion
from modules.video.stickman import beats_from_directions, choreograph

NARR = "Sleep helps the brain clean itself, and adults need seven hours every night."


def scene():
    return Scene(scene_id=0, narration=NARR)


def test_only_the_hook_and_every_nth_scene_walk_in():
    enters = [plan_motion(scene(), i, 12).enter for i in range(12)]
    assert enters[0] == "walk"
    assert [i for i, e in enumerate(enters) if e == "walk"] == list(range(0, 12, ENTER_EVERY))
    assert enters[1] == enters[2] == "stand"


@pytest.mark.parametrize("pose", ["wave", "point", "think", "shrug"])
@pytest.mark.parametrize("dur", [3.0, 6.0, 12.0])
@pytest.mark.parametrize("role", ["hook", "body", "summary"])
def test_standing_choreography_has_no_walk_and_covers_the_scene(pose, dur, role):
    beats = choreograph(pose, dur, 300, 1, role, 1.4, enter="stand")
    assert beats[0].t0 == 0.0 and beats[-1].t1 == pytest.approx(dur)
    assert all(b.action != "walk" for b in beats)
    assert all(a.t1 == pytest.approx(b.t0) for a, b in zip(beats, beats[1:]))


def test_default_choreography_still_walks_in():
    assert choreograph("point", 6.0, 300, 1)[0].action == "walk"


def test_directed_beats_without_walk_start_at_zero():
    beats = beats_from_directions([("surprised", 0), ("idea", 4)], NARR, 7.0, 8.0, 300, enter="stand")
    assert beats[0].t0 == 0.0 and beats[-1].t1 == pytest.approx(8.0)
    assert all(b.action != "walk" for b in beats)
    assert [b.action for b in beats][:2] == ["surprised", "idea"]
    assert beats_from_directions([("idea", 4)], NARR, 7.0, 8.0, 300)[0].action == "walk"
