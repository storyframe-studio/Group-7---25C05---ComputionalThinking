"""Fast cuts (optional): a scene is filmed as several shots of different size with hard cuts."""
import pytest

from core.models import Scene
from modules.video import camera as cam
from modules.video.composer import Style
from modules.visual_engine import analyse_topic, engine
from ui import runner, storage

REGION = (0, 100, 1280, 600)
FIGURE = (185, 245, 415, 420)
FIRST, LATE = (560, 300, 760, 540), (900, 300, 1100, 540)


def plan():
    return cam.plan_camera(0, "body", 1.0, 300, 840, 540)


def crop(p, t, dur=6.0):
    return p.box(t, dur, REGION)


def sliced(box, view):
    a, b, c, d = view
    overlaps = box[0] < c and box[2] > a and box[1] < d and box[3] > b
    return overlaps and not (box[0] >= a - 0.5 and box[1] >= b - 0.5 and box[2] <= c + 0.5 and box[3] <= d + 0.5)


def test_one_cut_when_a_picture_appears_wide_before_closer_after():
    p = cam.punch_in(plan(), 6.0, [(None, FIGURE), (0.5, FIRST), (3.2, LATE)], REGION)
    assert p.cut_s == 3.2 and len(p.shots) == 2
    wide = crop(p, 3.1)
    close = crop(p, 3.3)
    assert wide == REGION
    assert close[2] - close[0] <= 1280 / cam.MIN_CUT_ZOOM + 0.5
    assert crop(p, 5.9) == close                               # one cut, then the shot holds
    assert close[0] <= LATE[0] and close[2] >= LATE[2]         # the new picture is whole
    assert not any(sliced(b, close) for b in (FIGURE, FIRST, LATE))


def test_pictures_already_there_are_cut_to_at_a_pause_of_the_narration():
    items = [(None, FIGURE), (0.4, FIRST), (0.9, LATE)]
    p = cam.punch_in(plan(), 6.0, items, REGION, breaks=(1.0, 3.4))
    assert p.cut_s == 3.4
    close = crop(p, 4.0)
    assert close[0] <= LATE[0] and close[2] >= LATE[2]         # the newest picture
    assert not any(sliced(b, close) for _, b in items)


def test_no_cut_without_a_reason_or_without_room():
    p = plan()
    assert cam.punch_in(p, 6.0, [(None, FIGURE), (0.5, FIRST)], REGION) is p      # appears too early
    assert cam.punch_in(p, 6.0, [(None, FIGURE), (5.0, LATE)], REGION) is p       # appears too late
    assert cam.punch_in(p, 3.5, [(None, FIGURE), (1.8, LATE)], REGION) is p       # scene too short
    huge = (120, 120, 1180, 590)
    assert cam.punch_in(p, 6.0, [(3.0, huge)], REGION) is p                       # could not get closer


def test_switched_off_camera_is_left_alone(monkeypatch):
    monkeypatch.setattr(cam, "ENABLED", False)
    off = cam.plan_camera(0, "body", 1.0, 300, 840, 540)
    assert cam.punch_in(off, 8.0, [(4.0, LATE)], REGION) is off


def test_impact_shake_survives_the_cut():
    p = cam.with_impacts(cam.punch_in(plan(), 6.0, [(3.0, LATE)], REGION), (4.05,))
    assert p.state(4.08, 6.0)[3:] != (0.0, 0.0)


def test_a_rendered_scene_is_cut_once_at_a_moment_of_the_narration():
    scene = Scene(scene_id=0, narration="The new phone was announced to the world, and everyone wanted to try it.",
                  explain_pattern="example", importance=0.7, facet="science")
    prof = analyse_topic("phones", [scene.narration])
    st = Style(fast_cuts=True)
    ts = engine.compose_topic_scene(scene, scene.narration, prof, st, hints=[("phone", 2)])
    r = ts.make_renderer(7.0, 6.5, 0, st)
    moments = [round(s["appear_s"], 2) for s in ts.sync_log] + [round(b, 2) for b in r.scene.breaks]
    assert len(r.camera.shots) == 2
    assert round(r.camera.cut_s, 2) in moments
    assert cam.MIN_SHOT_S <= r.camera.cut_s <= 7.0 - cam.MIN_SHOT_S
    assert r.frame(r.camera.cut_s + 0.5).shape == (720, 1280, 3)
    assert ts.make_renderer(7.0, 6.5, 0, Style()).camera.shots == ()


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
