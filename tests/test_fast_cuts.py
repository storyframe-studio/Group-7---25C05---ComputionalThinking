"""Fast cuts (optional): a scene is filmed as several shots of different size with hard cuts."""
import pytest

from modules.video import camera as cam
from modules.video.composer import Style
from ui import runner, storage

REGION = (0, 100, 1280, 600)


def plan(index=0):
    return cam.plan_camera(index, "body", 1.0, 300, 840, 540)


def test_a_long_scene_is_cut_between_wide_and_close_shots():
    p = cam.fast_cuts(plan(), 0, 7.0)
    assert len(p.shots) == 3
    widths = [p.box(t, 7.0, REGION) for t in (1.0, 3.5, 6.0)]
    wide, close_figure, close_prop = (x1 - x0 for x0, _, x1, _ in widths)
    assert wide > 1200 and close_figure < 950 and close_prop < 1150
    assert widths[1][0] != widths[2][0]                       # figure first, then the objects
    assert cam.fast_cuts(plan(1), 1, 7.0).box(0, 7.0, REGION) != p.box(0, 7.0, REGION)


def test_short_scenes_and_switched_off_camera_are_left_alone(monkeypatch):
    p = plan()
    assert cam.fast_cuts(p, 0, 2.5) is p
    monkeypatch.setattr(cam, "ENABLED", False)
    off = cam.plan_camera(0, "body", 1.0, 300, 840, 540)
    assert cam.fast_cuts(off, 0, 8.0) is off


def test_impact_shake_survives_the_cut():
    p = cam.with_impacts(cam.fast_cuts(plan(), 0, 6.0), (4.05,))
    assert p.state(4.08, 6.0)[3:] != (0.0, 0.0)


def test_the_default_style_keeps_the_old_camera():
    assert Style().fast_cuts is False


@pytest.mark.parametrize("on", [True, False])
def test_the_choice_reaches_the_renderer(monkeypatch, tmp_path, on):
    seen = {}

    def fake_make_video(*args, **kw):
        seen["style"] = kw["style"]
        raise RuntimeError("stop here")

    monkeypatch.setattr(runner, "make_video", fake_make_video)
    monkeypatch.setattr(storage, "videos_dir", lambda: tmp_path)
    p = runner.GenParams(topic="Why do we need sleep", instructions="", reference="", source="demo", pack="sleep",
                         fmt="ANIMATION", t_target=90, budget=None, voice_id="en-jenny", speed=1.0,
                         engine_kind="silent", allow_online=False, subtitles="short", topic_aware=True,
                         language="en", fast_cuts=on)
    with pytest.raises(RuntimeError, match="stop here"):
        runner.generate(p)
    assert seen["style"].fast_cuts is on
