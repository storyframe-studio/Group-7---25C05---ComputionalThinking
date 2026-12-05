"""Connected scenes (ANIMATION): one backdrop per place, the figure stays, objects are pushed out / pulled in."""
from __future__ import annotations

import numpy as np
import pytest

from core.models import Scene
from modules.video import camera as cam
from modules.video import render
from modules.video.animation import check_animation
from modules.video.composer import Style
from modules.visual_engine import analyse_topic, compose_topic_scenes
from modules.visual_engine import transitions as tr
from ui import runner, storage

TEXTS = ["Money is kept in the bank for the future.",
         "The bank lends coins to the market every day.",
         "Prices of the basket rise when money grows.",
         "A tree grows slowly under the warm sun."]
D, AUDIO = 7.0, 6.5


def video(connected=True, locations=None, parallax=False):
    scenes = [Scene(scene_id=i, narration=t, explain_pattern="example", importance=0.7, facet="science")
              for i, t in enumerate(TEXTS)]
    st = Style(connected=connected, parallax=parallax)
    return compose_topic_scenes(scenes, analyse_topic("money", TEXTS), st, locations=locations), st


PLACES = {0: "bank", 1: "bank", 2: "bank", 3: "field"}


def test_off_by_default_and_nothing_is_linked():
    assert Style().connected is False
    composed, _ = video(connected=False)
    assert all(c.link is None for c in composed.values())
    assert [c.mirror for c in composed.values()] == [False, True, False, True]


def test_one_place_keeps_its_backdrop_and_the_figures_side():
    composed, st = video(locations=PLACES)
    a, b, c, d = composed.values()
    stage = slice(st.header_h, None)
    assert np.array_equal(np.asarray(a.base)[stage], np.asarray(b.base)[stage])
    assert np.array_equal(np.asarray(a.base)[stage], np.asarray(c.base)[stage])
    assert not np.array_equal(np.asarray(c.base)[stage], np.asarray(d.base)[stage])
    assert a.mirror == b.mirror == c.mirror
    assert [x.plan.enter for x in composed.values()] == ["walk", "stand", "stand", "stand"]


def test_links_follow_the_places():
    composed, _ = video(locations=PLACES)
    links = [c.link for c in composed.values()]
    assert [x.entering for x in links] == [False, True, True, False]
    assert [x.leaving for x in links] == [True, True, False, False]
    assert [x.pan != 0 for x in links] == [False, False, False, True]


def test_without_places_the_whole_video_is_one_place():
    composed, _ = video()
    assert [c.link.pan for c in composed.values()] == [0, 0, 0, 0]
    assert [c.link.entering for c in composed.values()] == [False, True, True, True]


def objects_at(ts, st, t):
    """{object: mean x of its visible layers} at second t."""
    ts.build_layers(D, AUDIO, st)
    out = {}
    key = (round(D, 3), round(AUDIO, 3))
    for choice, (_, layers) in zip(ts.choices, ts._pictures[key]):
        seen = [l.x(t / D) for l in layers if l.alpha(t / D) > 0.05 and l.scale(t / D) > 0.05]
        out[choice.key] = float(np.mean(seen)) if seen else None
    return out


def test_old_objects_leave_and_the_first_new_one_is_pulled_in():
    composed, st = video(locations=PLACES)
    scenes = list(composed.values())
    first, second = next((a, b) for a, b in zip(scenes, scenes[1:])
                         if b.link.entering and set(a.objects) - set(b.objects) and set(b.objects) - set(a.objects))
    leaving = [k for k in first.objects if k not in second.objects]
    end = objects_at(first, st, D)
    assert all(end[k] is None for k in leaving)                  # gone by the end of the scene
    new = next(k for k in second.objects if k not in first.objects)
    early, settled = objects_at(second, st, 0.15), objects_at(second, st, 2.5)
    assert early[new] is not None
    s = -1 if second.mirror else 1
    assert (early[new] - settled[new]) * s > 100                 # comes from the side away from the figure


def test_an_object_of_both_scenes_stays_and_slides_to_its_new_place():
    composed, st = video(locations=PLACES)
    scenes = list(composed.values())
    pairs = [(a, b, k) for a, b in zip(scenes, scenes[1:]) if b.link.entering for k in a.objects if k in b.objects]
    assert pairs, "the texts must share an object"
    a, b, key = pairs[0]
    assert objects_at(a, st, D)[key] is not None
    moved = b.link.from_x[key] - b.slots(st)[b.objects.index(key)]      # how far it has to slide
    start, settled = objects_at(b, st, 0.0)[key], objects_at(b, st, 2.5)[key]
    assert start - settled == pytest.approx(moved, abs=40)


def figure(ts, st):
    return next(l for l in ts.build_layers(D, AUDIO, st) if hasattr(l, "paint"))


def test_the_figure_pushes_at_the_end_and_pulls_at_the_start_without_jumping():
    composed, st = video(locations=PLACES)
    scenes = list(composed.values())
    a, b = next((a, b) for a, b in zip(scenes, scenes[1:]) if a.link.push)
    s = -1 if a.mirror else 1
    pa, xa = figure(a, st).pose_at(D, D)
    pb, xb = figure(b, st).pose_at(0.0, D)
    assert (xa - figure(a, st).stage.fx) * s == pytest.approx(tr.STEP_PX)
    assert xb == pytest.approx(xa)
    for name in ("sh_f", "el_f", "sh_b", "el_b", "lean"):
        assert getattr(pb, name) == pytest.approx(getattr(pa, name), abs=0.01), name
    later = figure(b, st).pose_at(3.0, D)[1]
    assert later == pytest.approx(figure(b, st).stage.fx)


def test_the_camera_is_wide_at_both_ends():
    plan = cam.CameraPlan("static", 1.2, 1.2, 300, 400, 300, 400, settle_in=0.4, settle_out=1.0)
    region = (0, 100, 1280, 600)
    assert plan.box(0.0, 6.0, region) == pytest.approx(region)
    assert plan.box(6.0, 6.0, region) == pytest.approx(region)
    assert plan.box(3.0, 6.0, region) == pytest.approx(cam.CameraPlan("static", 1.2, 1.2, 300, 400, 300, 400).box(3.0, 6.0, region))


def test_pan_slides_the_stage_and_leaves_header_and_subtitles():
    st = Style()
    old = np.full((720, 1280, 3), 10, np.uint8)
    new = np.full((720, 1280, 3), 200, np.uint8)
    mid = render.pan(old, new, 0.5, 1, st)
    assert (mid[:100] == 200).all() and (mid[600:] == 200).all()
    assert (mid[300, :600] == 10).all() and (mid[300, 700:] == 200).all()
    back = render.pan(old, new, 0.5, -1, st)
    assert (back[300, :600] == 200).all() and (back[300, 700:] == 10).all()
    assert np.array_equal(render.pan(old, new, 1.0, 1, st), new)


@pytest.mark.parametrize("parallax", [False, True])
def test_connected_scenes_stay_out_of_the_subtitle_band(parallax):
    from dataclasses import replace
    composed, st = video(locations=PLACES, parallax=parallax)
    for ts in composed.values():
        assert check_animation(ts, replace(st, fast_cuts=True)) == []


def test_fast_cuts_do_not_frame_objects_that_have_left():
    from dataclasses import replace
    composed, st = video(locations=PLACES)
    r = next(iter(composed.values())).make_renderer(D, AUDIO, 0, replace(st, fast_cuts=True))
    assert all(box[2] <= 1280 for _, box in r._items())


@pytest.mark.parametrize("on", [True, False])
def test_the_choice_reaches_the_renderer_and_the_video_id(monkeypatch, tmp_path, on):
    seen = {}

    def fake_make_video(*args, **kw):
        seen["style"] = kw["style"]
        raise RuntimeError("stop here")

    monkeypatch.setattr(runner, "make_video", fake_make_video)
    monkeypatch.setattr(storage, "videos_dir", lambda: tmp_path)
    key = storage.project_key
    monkeypatch.setattr(storage, "project_key", lambda *a: (seen.__setitem__("parts", a), key(*a))[1])
    p = runner.GenParams(topic="Why do we need sleep", instructions="", reference="", source="demo", pack="sleep",
                         fmt="ANIMATION", t_target=90, budget=None, voice_id="en-jenny", speed=1.0,
                         engine_kind="silent", allow_online=False, subtitles="short", topic_aware=True,
                         language="en", connected=on)
    with pytest.raises(RuntimeError, match="stop here"):
        runner.generate(p)
    assert seen["style"].connected is on
    assert ("connected" in seen["parts"]) is on


def test_the_figure_only_pushes_when_something_leaves_and_only_pulls_after_a_push():
    composed, st = video(locations=PLACES)
    scenes = list(composed.values())
    for i, ts in enumerate(scenes):
        goes = ts.link.leaving and bool(set(ts.objects) - ts.link.keep_out)
        came = i > 0 and figure(scenes[i - 1], st).push_s > 0
        assert (figure(ts, st).push_s > 0) is goes, i
        assert (figure(ts, st).pull_s > 0) is came, i
    assert any(figure(t, st).push_s > 0 for t in scenes)
    assert any(t.link.leaving and figure(t, st).push_s == 0 for t in scenes)
